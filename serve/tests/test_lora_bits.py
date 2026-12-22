"""16 or 8 bits per adapter (serve/engine/lora_edit.py): the `convert` operation behind `set {bits}`, `add` and `update`
with bits, and what GET /v1/lora says, on the mock engine of test_lora_seats and a fake converter."""
import struct
import threading
import unittest
from pathlib import Path

from serve.engine import lora, lora_library as ll
from serve.tests.test_lora_seats import Base, registry


class Bits(Base):
    def make(self, reg=None, **engine):
        self.made: list[tuple[str, int]] = []
        svc = super().make(reg or registry(3), **engine)
        self.lib._quality = lambda ad, geometry: {"median": 0.01, "max": 0.04, "bytes16": 200, "bytes8": 110}
        return svc

    def convert(self, ad, geometry, cache):
        self.made.append((ad.name, ad.bits))
        return super().convert(ad, geometry, cache)

    def entry(self, ident="a01"):
        return self.lib.registry()["adapters"][ident]

    def row(self, ident="a01"):
        return {r["id"]: r for r in self.lib.describe()["adapters"]}[ident]

    def to(self, bits, ident="a01", **more):
        code, body = self.post(f"/v1/lora/{ident}/set", {"bits": bits, **more})
        self.assertEqual((code, body["operation"]["kind"]), (202, "convert"), body)
        self.lib.wait()
        return self.lib.operation

    def test_convert_and_back(self):
        self.make()
        files = self.entry()["path"]
        self.assertEqual(self.to(8, strength=0.5, about="small")["state"], "done", self.lib.operation)
        e = self.entry()
        self.assertEqual((e["bits"], e["engine_name"], e["path"], e["q8_error"]["median"]), (8, "a01.q8", files, 0.01))
        self.assertEqual((e["strength"], e["about"]), (0.5, "small"))
        self.assertEqual(self.made, [("a01.q8", 8)])
        self.assertEqual(self.asked[0], ("canary-a01-q8", (("a01.q8", 0.5),)))
        self.assertEqual(self.holder.plan.adapters["a01.q8"].bits, 8)
        self.assertEqual(self.holder.plan.aliases["m-a01"].adapters, ("a01.q8",))
        self.assertNotIn("canary-a01-q8", self.holder.plan.aliases)
        self.assertNotIn("a01", self.engine.names())                              # retired
        self.use("m-a01")
        row = self.row()
        self.assertEqual((row["bits"], row["bits_choice"], row["q8_error"]["max"], row["table_bytes_other"]), (8, True, 0.04, 200))
        self.assertEqual(self.row("a00")["table_bytes_other"], None)               # no size known: no estimate
        self.lib._write(lambda r: r["adapters"]["a00"].update(engine_bytes=1000, rank=8))
        self.assertEqual(self.row("a00")["table_bytes_other"], 645)                # before the conversion: by the rank
        self.assertEqual(self.to(16)["state"], "done", self.lib.operation)
        e = self.entry()
        self.assertEqual((e.get("bits"), e["engine_name"]), (None, "a01.2"))      # never a name it held before
        self.assertEqual((self.row()["bits"], self.row()["table_bytes_other"]), (16, 110))   # the same files: still true
        self.assertEqual(self.to(8)["state"], "done", self.lib.operation)
        self.assertEqual(self.entry()["engine_name"], "a01.q8.2")
        self.use("m-a01")

    def test_failure_keeps_the_old_one(self):
        self.make()
        before = self.entry()
        good, self.lib._ask = self.lib._ask, lambda model, prompt, max_tokens=64: ""
        op = self.to(8)
        self.assertEqual(op["state"], "failed")
        self.assertIn("canary failed", op["error"])
        e = self.entry()
        self.assertIn("to 8-bit failed", e["bits_error"])
        self.assertEqual({k: v for k, v in e.items() if k != "bits_error"}, before)
        self.assertEqual(self.holder.plan.aliases["m-a01"].adapters, ("a01",))
        self.assertNotIn("a01.q8", self.engine.names())
        self.assertTrue(Path(e["path"]).is_dir())                                  # the files stay
        self.use("m-a01")
        self.assertIn("canary failed", self.row()["bits_error"])
        self.lib._ask = good
        self.assertEqual(self.to(8)["state"], "done", self.lib.operation)
        self.assertNotIn("bits_error", self.entry())

    def test_refused_add_keeps_the_old_one(self):
        self.make()
        self.engine.fail = "LORA ADD: no room on the card"
        self.assertEqual(self.to(8)["state"], "failed")
        self.assertIsNone(self.entry().get("bits"))
        self.engine.fail = None
        self.use("m-a01")

    def test_running_request_finishes_on_the_old_one(self):
        self.make()
        with self.svc.request("m-a01") as kw:
            self.assertEqual(self.to(8)["state"], "done", self.lib.operation)
            self.engine.run(kw["lora"], ["a01"])                                   # still its own adapter
            self.engine.end(["a01"])
            self.assertNotIn("LORA RETIRE a01", self.engine.calls)
            self.use("m-a01")                                                      # a new one gets the 8-bit one
        self.assertIn("LORA RETIRE a01", self.engine.calls)
        self.assertEqual(sorted(self.engine.names()), ["a00", "a01.q8", "a02"])

    def test_busy_and_nothing_to_do(self):
        self.make()
        gate = threading.Event()
        self.lib.start("update", "a00", lambda step: gate.wait(5))
        code, body = self.post("/v1/lora/a01/set", {"bits": 8, "strength": 0.5})
        self.assertEqual(code, 409)
        self.assertIn("another operation", body["error"]["message"])
        self.assertEqual(self.entry()["strength"], 1.0)                            # nothing was applied
        gate.set()
        self.lib.wait()
        code, body = self.post("/v1/lora/a01/set", {"bits": 16, "about": "x"})      # it has them: an ordinary set
        self.assertEqual((code, body["about"]), (200, "x"))
        self.assertEqual(self.made, [])
        for bad in ({"bits": 4}, {"bits": "8"}, {"bits": True}, {"bits": None}):
            self.assertEqual(self.post("/v1/lora/a01/set", bad)[0], 400, bad)
        self.assertEqual(self.post("/v1/lora/a01/set", {"bits": 8, "strength": 9})[0], 400)
        self.assertEqual(self.lib.operation["kind"], "update")

    def test_ucen_and_routed_experts_refused(self):
        reg = registry(3)
        reg["adapters"]["ucen"] = {"status": "live", "kind": "ucen", "load": "pinned"}
        reg["adapters"]["a02"]["targets"] = "experts.down_proj×40, q_proj×10"
        self.make(reg)
        file = self.tmp / "experts.bsltlora"
        file.write_bytes(b"BSLTLORA" + struct.pack("<II", 2, 1) + struct.pack("<IiIIIfI", lora.EXPERT_KIND["experts.down_proj"], 0, 1, 32, 32, 1.0, 0))
        self.lib.files["a01"] = str(file)                                          # by its file, without `targets`
        for ident, why in (("ucen", "ucen"), ("a01", "8-bit inside"), ("a02", "8-bit inside")):
            code, body = self.post(f"/v1/lora/{ident}/set", {"bits": 8})
            self.assertEqual(code, 409, ident)
            self.assertIn(why, body["error"]["message"])
        rows = {r["id"]: r for r in self.lib.describe()["adapters"]}
        self.assertEqual([(rows[i]["bits"], rows[i]["bits_choice"]) for i in ("ucen", "a00", "a01", "a02")],
                         [(None, False), (16, True), (16, False), (16, False)])
        self.assertIsNone(rows["a01"]["table_bytes_other"])

        def experts(ad, geometry, cache):
            return file, True
        self.lib._convert = experts
        self.lib.add({"id": "new", "repo": "o/r", "bits": 8})
        self.lib.wait()
        self.assertEqual(self.lib.operation["state"], "failed")
        self.assertIn("8-bit inside", self.lib.operation["error"])
        self.assertNotIn("new", self.lib.registry()["adapters"])

    def test_add_at_8_bits(self):
        self.make()
        code, _ = self.post("/v1/lora/add", {"id": "new", "repo": "o/r", "bits": 8})
        self.assertEqual(code, 202)
        self.done()
        e = self.entry("new")
        self.assertEqual((e["bits"], e["engine_name"], e["q8_error"]["max"]), (8, "new.q8", 0.04))
        self.assertEqual(self.made, [("new.q8", 8)])
        self.use("m-new")
        self.assertEqual(self.post("/v1/lora/add", {"id": "other", "repo": "o/r", "bits": 4})[0], 400)

    def test_remove_an_8_bit_one(self):
        self.make()
        self.to(8)
        code, _ = self.post("/v1/lora/a01/remove", {"aliases": ["m-a01"]})
        self.assertEqual(code, 202)
        self.done()
        self.assertNotIn("a01", self.lib.registry()["adapters"])
        self.assertNotIn("a01.q8", self.engine.names())
        self.assertEqual([p.name.rsplit("-", 1)[0] for p in (self.tmp / ".removed").iterdir()], ["a01-aaaaaaaa"])

    def test_update_keeps_8(self):
        reg = registry(3)
        reg["adapters"]["a01"].update(source={"type": "hf", "repo": "o/r", "revision": "a" * 40}, bits=8, q8_error={"median": 0.5, "max": 0.5},
                                      engine_name="a01.q8")
        self.make(reg)
        self.lib.check()
        self.lib.update("a01")
        self.done()
        e = self.entry()
        self.assertEqual((e["bits"], e["engine_name"], e["q8_error"]["max"]), (8, "a01.bbbbbbbb.q8", 0.04))
        self.assertEqual(self.made, [("a01.bbbbbbbb.q8", 8)])
        self.use("m-a01")

    def test_expansion(self):
        reg = registry(2)
        reg["adapters"]["a01"]["bits"] = 8
        adapters, aliases = ll.expand_registry(reg)
        self.assertEqual((adapters["a01"]["bits"], "bits" in adapters["a00"]), (8, False))
        self.assertEqual([a.bits for a in lora.parse_plan(adapters, aliases).loras], [16, 8])


if __name__ == "__main__":
    unittest.main()
