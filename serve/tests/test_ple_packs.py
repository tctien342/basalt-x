"""Knowledge packs (serve/engine/ple_pack_file.py, ple_packs.py, serve/api/ple.py): the two file formats and what is refused, versions,
several packs on one alias with strengths, and the engine's side on a mock that answers `PLEPACK`."""
import hashlib
import json
import struct
import tempfile
import time
import unittest
from pathlib import Path
from types import SimpleNamespace

import numpy as np

from serve.api import ple as ple_api
from serve.engine import lora, lora_audit, lora_library as ll, ple_pack_file as pf, ple_packs as pp
from serve.engine.errors import EngineError
from serve.service_core import ServiceCore
from serve.tests.test_lora_library import Holder, MockEngine, registry

ROWS, WIDTH = 8192, 64


class Model:
    """A model file with a small table, as lora_audit.Pack shows it."""
    def __init__(self, folder, seed=0):
        rng = np.random.default_rng(seed)
        self.rows = pf.q8_0_encode(rng.normal(size=(ROWS, WIDTH)))
        self.path, self.goff = Path(folder) / f"model{seed}", 16
        self.path.write_bytes(b"\0" * 48 + self.rows.tobytes())
        self.tensors = {pf.TENSOR: {"type": "Q8_0", "shape": [WIDTH, ROWS], "bytes": self.rows.size, "offset": 32}}
        self.meta = {"gguf_kv": {"m.ple.layer_multipliers": [3, 5, 7], "m.ple.head_vocab_sizes": [ROWS // 16] * 16}}


class Engine(MockEngine):
    def __init__(self, bits):
        super().__init__(bits)
        self.gen, self.packs, self.sets, self.sent, self.bad = 1, {}, {}, [], set()

    def alive(self):
        return True

    def restart(self):
        self.gen, self.packs, self.sets = self.gen + 1, {}, {}

    def pack_command(self, text, timeout=0):
        w = text.split(" ", 3)
        if len(w) > 1:
            self.sent.append(text)
        if len(w) == 1:
            out = {"table": None, "rule": 1, "sets": [{"packs": k, **v} for k, v in self.sets.items()],
                   "packs": [{"digest": d, "state": "ready", "read": 200, "used": 50} for d in self.packs]}
            for s in self.sets.values():
                s["state"] = "ready" if s["state"] == "mixing" else s["state"]
            return json.dumps(out)
        if w[1] == "ADD":
            assert pf.digest(*pf.read_pack(w[3])[2:]) == w[2]
            self.packs[w[2]] = w[3]
        elif w[1] == "SET":
            for item in w[2].split(","):
                if item[:16] not in self.packs:
                    raise ValueError(f"the pack {item[:16]} is not loaded")
            self.sets.setdefault(w[2], {"state": "failed", "error": "no"} if w[2] in self.bad else {"state": "mixing"})
        elif self.packs.pop(w[2], None) is None:
            raise ValueError("not loaded")
        return "OK"


def pleo(path, ids, rows):
    ids = np.asarray(ids, "<i4")
    Path(path).write_bytes(b"PLEO" + struct.pack("<II", len(ids), rows.shape[1]) + ids.tobytes() + rows.astype("<f4").tobytes())
    return str(path)


class Files(unittest.TestCase):
    def setUp(self):
        self.tmp = Path(self.enterContext(tempfile.TemporaryDirectory()))
        self.model = Model(self.tmp)
        self.table = pf.table_identity(self.model)
        self.new = np.random.default_rng(9).normal(size=(3, WIDTH)).astype(np.float32)

    def convert(self, path):
        return pf.convert(path, self.table, lambda ids: pf.stock_rows(self.model, ids))

    def refused(self, path, why):
        with self.assertRaisesRegex(pf.PackError, why):
            self.convert(path)

    def test_encoder(self):
        """As ggml's quantize_row_q8_0_reference, written out value by value."""
        row = np.random.default_rng(1).normal(size=32).astype(np.float32) * 3
        row[5] = 0
        d = np.float32(np.abs(row).max() / np.float32(127))
        inv = np.float32(1) / d
        want = [int(np.floor(abs(float(np.float32(v * inv))) + 0.5) * np.sign(v)) for v in row]
        got = pf.q8_0_encode(row[None])[0]
        self.assertEqual(got[:2].tobytes(), np.float16(d).tobytes())
        self.assertEqual(got[2:].view(np.int8).tolist(), want)
        self.assertFalse(pf.q8_0_encode(np.zeros((1, 32), np.float32)).any())

    def test_pleo_becomes_a_pack(self):
        """Ids sorted, a row equal to the model's own dropped, the written file read back with the same digest."""
        path = self.tmp / "p.pleo"
        pleo(path, [70, 3, 9], self.new)
        self.model.rows[9] = pf.q8_0_encode(self.new[2:])[0]
        raw = bytearray(self.model.path.read_bytes())
        raw[48:] = self.model.rows.tobytes()
        self.model.path.write_bytes(raw)
        _, ids, rows, facts = self.convert(path)
        self.assertEqual((ids.tolist(), facts), ([3, 70], {"table_checked": False, "dropped": 1}))
        self.assertTrue((rows == pf.q8_0_encode(self.new[[1, 0]])).all())
        out = self.tmp / "p.plepatch"
        pf.write_pack(out, {"about": "é"}, self.table, ids, rows)
        self.assertEqual(out.stat().st_size, 128 + struct.unpack_from("<Q", out.read_bytes(), 40)[0] + 2 * (8 + 68))
        manifest, qtype, ids2, rows2 = pf.read_pack(out)
        self.assertEqual((manifest["about"], manifest["table"], qtype, pf.digest(ids2, rows2)),
                         ("é", self.table, 8, pf.digest(ids, rows)))
        self.assertEqual(pf.digest(ids, rows), hashlib.sha256(out.read_bytes()[-2 * 76:]).hexdigest()[:16])
        self.assertTrue(self.convert(out)[3]["table_checked"])
        with self.assertRaises(FileExistsError):
            pf.write_pack(out, {}, self.table, ids, rows)

    def test_refusals(self):
        p = self.tmp / "x"
        self.refused(pleo(p, [1, 2, 3], self.new[:, :32]), "another table: its rows have 32 values, this model's 64")
        self.refused(pleo(p, [1, 1, 3], self.new), "a row twice")
        self.refused(pleo(p, [1, 2, ROWS], self.new), "outside this model's table")
        self.refused(pleo(p, [-1, 2, 3], self.new), "outside this model's table")
        self.refused(pleo(p, [1, 2, 3], np.where(self.new > 1, np.inf, self.new)), "not finite")
        self.refused(pleo(p, [4], np.zeros((1, WIDTH)) + 1e9), "not finite")
        p.write_bytes(p.read_bytes()[:-1])
        self.refused(p, "does not have")
        p.write_bytes(b"\x80\x04cos\nsystem\n")
        self.refused(p, "neither")
        ids, rows = np.array([1, 2], np.uint64), pf.q8_0_encode(self.new[:2])
        good = self.tmp / "good"
        pf.write_pack(good, {}, self.table, ids, rows)
        raw = good.read_bytes()
        for at, value, why in ((8, b"\2\0", "version 2"), (32, b"\3", "its header says"), (56, b"x", "it replaces rows of"),
                               (40, b"\xff" * 8, "refuses"), (32, b"\xff" * 8, "refuses"), (16, b"\0", "refuses"), (12, b"\x0c", "ggml type 12"),
                               (128, b"[", "not JSON")):
            p.write_bytes(raw[:at] + value + raw[at + len(value):])
            self.refused(p, why)
        other = Model(self.tmp, seed=1)
        self.assertIs(pf.convert(good, pf.table_identity(other))[3]["table_checked"], False)      # another quantization of the table
        with self.assertRaisesRegex(pf.PackError, "another table: multipliers differ"):
            pf.convert(good, {**self.table, "multipliers": [1, 2, 3]})


class Library(unittest.TestCase):
    def setUp(self):
        self.tmp = Path(self.enterContext(tempfile.TemporaryDirectory()))
        self.model = Model(self.tmp)
        self.path = str(self.tmp / "registry.json")
        ll.save_registry(self.path, registry())
        self.engine, self.holder = Engine(["multi", "pi-agent", "test"]), Holder(registry())
        self.lib = ll.LoraLibrary(self.path, self.engine, replan=self.holder.replan, plan=lambda: self.holder.plan, kv=lambda: self.holder.kv,
                                  ask=None, geometry=lambda: None, cache=self.tmp / "cache", fetch=self.fetch, http=self.http)
        self.packs = self.lib.packs = pp.PackLibrary(self.lib, self.model)
        self.svc = SimpleNamespace(lora_library=self.lib, engine=self.engine)

    def file(self, ids, seed):
        return pleo(self.tmp / f"f{seed}.pleo", ids, np.random.default_rng(seed).normal(size=(len(ids), WIDTH)))

    def http(self, url):
        self.asked = url
        return {"sha": "c" * 40, "cardData": {"license": "mit"}}

    def fetch(self, repo, sha, files, dest, max_bytes=0):
        Path(dest).mkdir(parents=True)
        Path(self.file([5, 6], 7)).rename(Path(dest) / "k.pleo")
        return {files[0]: {"file": "k.pleo", "sha256": "d" * 64}}

    def text(self, alias):
        return self.holder.plan.aliases[alias].packs

    def post(self, path, **req):
        return ple_api.post(self.svc, "/v1/ple" + path, req)

    def test_two_packs_on_one_alias(self):
        a = self.packs.add_file(self.file([1, 2, 3], 1), "aa", name="A")
        b = self.packs.add_file(self.file([3, 4], 2), "bb", strength=0.5)
        self.assertEqual((a["status"], a["version"], a["rows"], a["origin"]["type"]), ("testing", "v1", 3, "upload"))
        on = lambda **s: [{"id": i, "on": v is not None, **({"strength": v} if v else {})} for i, v in s.items()]
        self.assertEqual(self.post("/aliases/set", alias="fam-multi", packs=on(aa=1.05, bb=0))[0], 200)
        sets = {d["digest"]: s for d, s in ((a, "1.04999995"), (b, "0.5"))}
        both = ",".join(f"{d}:{sets[d]}" for d in sorted(sets))
        self.assertEqual(self.text("fam-multi"), both)                    # float32 as the engine spells it; the default strength
        self.assertEqual(self.engine.sets[both]["state"], "ready")          # before the alias table switched
        self.assertEqual(self.text("fam-base"), "")
        code, view = ple_api.get(self.svc, "/v1/ple/packs", {})
        self.assertEqual((code, view["packs"]["aa"]["hit"], view["packs"]["aa"]["used_by"], view["aliases"]["fam-multi"][1]["strength"]),
                         (200, 0.25, [{"alias": "fam-multi", "on": True}], 0.5))
        self.assertEqual(ple_api.get(self.svc, "/v1/ple/shared", {"alias": ["fam-multi"]})[1],
                         {"rows": 4, "shared": 1, "pairs": [{"a": "aa", "b": "bb", "rows": 1, "stronger": "aa"}]})
        self.assertIsNone(ple_api.get(self.svc, "/v1/ple/shared", {"packs": ["aa:1,bb:1"]})[1]["pairs"][0]["stronger"])
        # B off: exactly what A alone gives; strength 0 is off too
        alone = f"{a['digest']}:1"
        self.post("/aliases/set", alias="fam-multi", packs=[{"id": "aa", "on": True}, {"id": "bb", "on": False}])
        self.assertEqual(self.text("fam-multi"), alone)
        self.post("/aliases/set", alias="fam-multi", packs=[{"id": "aa", "on": True}, {"id": "bb", "on": True, "strength": 0}])
        self.assertEqual(self.text("fam-multi"), alone)
        self.assertEqual(self.post("/packs/remove", id="aa")[0], 409)
        self.assertEqual(self.post("/packs/remove", id="bb")[0], 409)       # on at strength 0 is still named by the alias
        self.post("/aliases/set", alias="fam-multi", packs=[])
        self.assertEqual((self.text("fam-multi"), self.post("/packs/remove", id="aa")[0]), ("", 200))
        self.assertNotIn(a["digest"], self.engine.packs)
        self.assertFalse((self.packs.dir / "aa").exists())
        for packs in ([{"id": "bb"}], [{"id": "no", "on": True}], [{"id": "bb", "on": True, "strength": 2.1}], [{"id": "bb", "on": True}] * 2, {}):
            self.assertEqual(self.post("/aliases/set", alias="fam-multi", packs=packs)[0], 400, packs)

    def test_versions_and_a_restart(self):
        a = self.packs.add_file(self.file([1, 2, 3], 1), "aa")
        self.packs.set_alias("fam-multi", [{"id": "aa", "on": True}])
        with self.assertRaisesRegex(ll.Refused, "those of version v1"):
            self.packs.add_file(self.file([1, 2, 3], 1), "aa")
        new = self.packs.add_file(self.file([1, 2, 8], 3), "aa", "v2", activate=False)
        self.assertEqual((new["version"], self.text("fam-multi")), ("v1", f"{a['digest']}:1"))
        second = new["versions"][1]["digest"]
        self.engine.bad.add(f"{second}:1")                                    # the engine cannot make it: the old one stays
        self.assertEqual(self.post("/packs/version", id="aa", version="v2")[0], 503)
        self.assertEqual((self.text("fam-multi"), self.lib.registry()["ple_packs"]["aa"]["version"]), (f"{a['digest']}:1", "v1"))
        self.engine.bad.clear()
        self.engine.sets.clear()
        self.assertEqual(self.post("/packs/version", id="aa", version="v2")[0], 200)
        self.assertEqual(self.text("fam-multi"), f"{second}:1")
        # a request names the set, and an engine that started again gets it first
        svc = SimpleNamespace(lora_library=self.lib, lora_seats=None, request_adapter=lambda: {"packs": self.text("fam-multi")})
        self.engine.sent.clear()
        with ServiceCore.adapter_seats(svc) as kw:
            self.assertEqual((kw["packs"], self.engine.sent), (f"{second}:1", []))
        self.engine.restart()
        with ServiceCore.adapter_seats(svc):
            self.assertEqual([s.split()[1] for s in self.engine.sent], ["ADD", "SET"])
        with self.assertRaises(EngineError):
            self.packs.ready("0" * 16 + ":1")

    def test_a_files_own_words(self):
        """What a new pack's file says of itself is kept, what the caller says wins; its default strength has the same limits."""
        path = self.tmp / "w.plepatch"
        for strength, ok in ((0.4, True), (3, False)):
            path.unlink(missing_ok=True)
            pf.write_pack(path, {"name": "N", "about": "said", "strength": strength}, self.packs.table, np.array([1], np.uint64),
                          pf.q8_0_encode(np.ones((1, WIDTH))))
            if ok:
                e = self.packs.add_file(path, "ww", about="mine")
                self.assertEqual((e["name"], e["about"], e["strength"]), ("N", "mine", 0.4))
            else:
                with self.assertRaisesRegex(ll.Refused, "0 to 2"):
                    self.packs.add_file(path, "vv")

    def test_an_alias_edit_keeps_its_packs(self):
        a = self.packs.add_file(self.file([1], 1), "aa")
        self.packs.set_alias("fam-multi", [{"id": "aa", "on": True}])
        self.lib.update_alias("fam-multi", {"about": "other words"})
        self.assertEqual(self.text("fam-multi"), f"{a['digest']}:1")

    def test_import(self):
        code, body = self.post("/packs/import", link="https://huggingface.co/o/r/blob/main/sub/k.pleo")
        self.assertEqual(code, 202, body)
        self.wait()
        e = self.lib.registry()["ple_packs"]["k"]
        self.assertTrue(self.asked.endswith("/o/r/revision/main"))
        self.assertEqual((e["version"], e["licence"], e["origin"]), ("c" * 8, "mit", {
            "type": "hf", "repo": "o/r", "revision": "c" * 40, "file": "sub/k.pleo", "sha256": "d" * 64}))
        for bad in ({"link": "http://huggingface.co/o/r/blob/main/k.pleo"}, {"link": "https://evil.co/o/r/blob/main/k.pleo"},
                    {"repo": "o/r", "file": "k.py"}, {"repo": "o/r", "file": "../k.pleo"}, {}):
            self.assertEqual(self.post("/packs/import", **bad)[0], 400, bad)
        for name in ("a.plepatch", "x/k.pleo"):
            self.assertEqual(lora_audit.check_fetch_name(name), name)

    def wait(self):
        for _ in range(200):
            if (self.lib.operation or {}).get("state") != "running":
                return
            time.sleep(0.02)

    def test_no_packs(self):
        self.lib.packs = None
        self.assertEqual(ple_api.get(self.svc, "/v1/ple/packs", {})[0], 404)
        self.assertEqual(self.post("/packs/edit", id="aa", about="x")[0], 404)

    def test_wire(self):
        self.assertEqual(lora.packs_word(""), "")
        self.assertEqual(lora.packs_text("a", {"b" * 16: 2, "a" * 16: 0.1}), f"{'a' * 16}:0.100000001,{'b' * 16}:2")
        for bad in ({"a": 1}, {"a" * 16: 0}, {"a" * 16: 2.5}, {"a" * 16: True}, []):
            with self.assertRaises(lora.AdapterError):
                lora.packs_text("a", bad)


if __name__ == "__main__":
    unittest.main()
