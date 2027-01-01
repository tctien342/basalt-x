"""More adapters than the engine has bits (serve/engine/lora_seats.py), and the library's default strength and removal, on a
mock engine that answers `LORA` like src/models/qwen4exp/serve/lora_pool.cpp: the lowest free bit of 29, "retiring" while a
slot runs the adapter, the packed rank cap, and an INFO lora= that is printed at the start only."""
import collections
import contextlib
import json
import random
import struct
import tempfile
import threading
import time
import types
import unittest
from pathlib import Path

import numpy as np

from serve.api import lora as lora_api
from serve.engine import lora, lora_experts, lora_library as ll, lora_seats
from serve.engine.errors import AdapterNoRoom, EngineError
from serve.service_core import ServiceCore
from serve.tests.test_lora_library import Holder


class PoolEngine:
    def __init__(self, start, pinned=(), cap=10 ** 9, rank=8, hidden=()):
        self.lock, self.rank, self.cap, self.calls, self.fail = threading.RLock(), rank, cap, [], None
        self.busy = collections.Counter()           # adapter -> slots that run it
        self.bits = {i: {"name": n, "pinned": n in pinned, "hidden": n in hidden, "retiring": False}
                     for i, n in enumerate([*start, *hidden])}
        self.info = {}
        self.boot()

    def boot(self):
        self.info["lora"] = ",".join(f"{a['name']}:{'-' if a['hidden'] else 'r'}" for _, a in sorted(self.bits.items()))

    def names(self):
        with self.lock:
            return {a["name"]: b for b, a in self.bits.items()}

    def _tick(self):
        for bit, a in list(self.bits.items()):
            if a["retiring"] and not self.busy[a["name"]]:
                del self.bits[bit]

    def lora_command(self, text, timeout=0):
        with self.lock:
            self._tick()
            self.calls.append(text)
            w = text.split()
            if text == "LORA":
                return [json.dumps({"adapters": [
                    {"name": a["name"], "bit": b, "state": "retiring" if a["retiring"] else "loaded", "pinned": a["pinned"],
                     "hidden": a["hidden"], "runnable": True} for b, a in sorted(self.bits.items())]})]
            if w[1] == "ADD":
                if self.fail:
                    raise ValueError(self.fail)
                if w[2] in self.names():
                    raise ValueError(f"LORA ADD {w[2]}: the name {w[2]} is in use")
                free = next((i for i in range(29) if i not in self.bits), None)
                if free is None:
                    raise ValueError("LORA ADD: all 29 adapter bits are taken (retire one first)")
                packed = self.rank * (len(self.bits) + 1)
                if packed > self.cap:
                    raise ValueError(f"LORA ADD {w[2]}: lora: the packed rank {packed} is over the scratch's {self.cap} (--lora-r-cap)")
                self.bits[free] = {"name": w[2], "pinned": w[-1] == "pin", "hidden": False, "retiring": False}
                return [f"OK added {w[2]} bit {free} bytes 1"]
            bit = self.names().get(w[2])
            if bit is None:
                raise ValueError(f"LORA {w[1]}: no adapter {w[2]}")
            if w[1] == "RETIRE":
                self.bits[bit]["retiring"] = True
                self._tick()
                return [f"OK retiring {w[2]} bit {bit}: it ends when the slots that run it do" if bit in self.bits
                        else f"OK retired {w[2]} bit {bit} free"]
            return ["OK"]

    def run(self, mask, want):
        """A slot takes a request: the adapters at the mask's bits must be exactly `want`, none retiring."""
        with self.lock:
            got = sorted(self.bits[b]["name"] if b in self.bits else "?" for b in range(31) if mask >> b & 1)
            bad = [self.bits[b]["name"] for b in self.bits if mask >> b & 1 and self.bits[b]["retiring"]]
            if got != sorted(want) or bad:
                raise AssertionError(f"mask names {got}, retiring {bad}, the request wants {sorted(want)}")
            self.busy.update(want)

    def end(self, want):
        with self.lock:
            self.busy.subtract(want)


class Svc:
    """The service's alias methods over a library and an engine (ServiceCore's, without the rest of the service)."""
    model, engine_settings = "m", types.SimpleNamespace(loop_passes=lambda depth: depth)
    variants, adapter_seats = ServiceCore.variants, ServiceCore.adapter_seats
    request_adapter, request_loras, lora_seats = ServiceCore.request_adapter, ServiceCore.request_loras, ServiceCore.lora_seats

    def __init__(self, lib, holder, engine):
        self.lora_library, self.holder, self.engine, self.ctx = lib, holder, engine, threading.local()

    lora_plan = property(lambda self: self.holder.plan)
    lora_kv = property(lambda self: self.holder.kv)
    request_model = property(lambda self: self.ctx.model)

    @contextlib.contextmanager
    def request(self, alias):
        self.ctx.model = alias
        with self.adapter_seats() as kw:
            yield kw


def registry(n, pinned=(), **entries):
    ads = {f"a{i:02}": {"status": "live", "kind": "lora", "load": "pinned" if f"a{i:02}" in pinned else "lazy",
                        "path": f"/m/a{i:02}", "strength": 1.0} for i in range(n)}
    for name, extra in entries.items():
        ads[name].update(extra)
    aliases = {f"m-{i}": {"status": "live", "adapters": [i], "hidden": False, "about": ""} for i in ads}
    aliases["m-base"] = {"status": "live", "adapters": [], "hidden": False, "about": ""}
    return {"version": 1, "base": {"repo": "b/b"}, "adapters": ads, "aliases": aliases}


class Base(unittest.TestCase):
    def make(self, reg, start=None, **engine):
        self.tmp = Path(self.enterContext(tempfile.TemporaryDirectory()))
        for name, e in reg["adapters"].items():
            if e.get("path"):
                e["path"] = str(self.tmp / f"{name}-aaaaaaaa")
                Path(e["path"]).mkdir()
        self.path = str(self.tmp / "registry.json")
        ll.save_registry(self.path, reg)
        names = [ll.engine_name(e, i) for i, e in reg["adapters"].items() if e["kind"] == "lora"]
        pinned = [i for i, e in reg["adapters"].items() if e.get("load") == "pinned"]
        self.engine = PoolEngine(names[:29] if start is None else start, pinned=pinned, **engine)
        self.holder = Holder(reg)
        self.asked, self.audited = [], []
        self.lib = ll.LoraLibrary(
            self.path, self.engine, replan=self.holder.replan, plan=lambda: self.holder.plan, kv=lambda: self.holder.kv, ask=self.ask,
            geometry=lambda: None, cache=self.tmp / "cache", fetch=self.fetch, audit=self.audit, convert=self.convert,
            http=lambda url: {"sha": "b" * 40}, engine_args=[], files={n: f"/c/{n}.lora" for n in names})
        self.svc = Svc(self.lib, self.holder, self.engine)
        return self.svc

    def post(self, path, req):
        return lora_api.post(self.svc, path, req)

    def fetch(self, repo, sha, files, dest):
        Path(dest).mkdir()
        out = {}
        for f in files:
            (Path(dest) / Path(f).name).write_bytes(b"x")
            out[f] = {"file": Path(f).name, "size": 1, "sha256": "0" * 64}
        return out

    def audit(self, d, strength=1.0):
        self.audited.append(strength)
        return True

    def ask(self, model, prompt, max_tokens=64):
        self.asked.append((model, self.holder.plan.aliases[model].weights if model != "m-base" else ()))
        return "The sea is wide and blue. Waves roll in slowly. One two three four five." if model == "m-base" \
            else "A wide blue sea. The waves are slow. One, two, three, four, five."

    def convert(self, ad, geometry, cache):
        self.assertEqual(ad.strength, 1.0)                 # the engine file is never scaled
        out = self.tmp / f"{ad.name}.bsltlora"
        out.write_bytes(b"BSLTLORA")
        return out, True

    def use(self, alias):
        with self.svc.request(alias) as kw:
            want = self.holder.plan.aliases[alias].adapters
            self.engine.run(kw.get("lora", 0), want)
            self.engine.end(want)
            return kw

    def done(self):
        self.lib.wait()
        op = self.lib.operation
        self.assertEqual((op["state"], op["error"]), ("done", None), op)


class Seating(Base):
    def test_the_zero_start_file_is_not_counted(self):
        self.make(registry(1), start=["a00", lora_seats.START_ZERO])
        self.assertEqual(self.lib.describe()["seats"], {"total": 29, "used": 1})

    def test_seat_on_demand_and_lru(self):
        svc = self.make(registry(40))
        self.assertEqual(len(svc.variants()), 41)                       # all served, seated or not
        self.assertFalse([v for v in svc.variants().values() if v.refused])
        for i in range(1, 29):
            self.use(f"m-a{i:02}")
        self.assertEqual([c for c in self.engine.calls if c != "LORA"], [])   # seated at the start: no command
        self.use("m-a35")                                               # a00 was never used: it goes first
        self.assertEqual([c for c in self.engine.calls if c != "LORA"], ["LORA RETIRE a00", "LORA ADD a35 /c/a35.lora"])
        self.use("m-a01")                                               # a01 is now the most recent, a02 the least
        self.use("m-a36")
        self.assertEqual([c for c in self.engine.calls if c != "LORA"][-2], "LORA RETIRE a02")
        self.assertEqual(len(self.engine.names()), 29)
        self.assertIn("a36:r", self.engine.info["lora"])                # the engine does not print it: the bridge does
        d = self.lib.describe()
        rows = {r["id"]: r for r in d["adapters"]}
        self.assertEqual(d["seats"], {"total": 29, "used": 29})
        self.assertEqual((rows["a02"]["seated"], rows["a02"]["engine"]["state"]), (False, "no seat"))
        self.assertEqual((rows["a36"]["seated"], rows["a36"]["engine"]["state"]), (True, "loaded"))
        self.assertEqual(self.lib.unload("a02"), ["OK a02 holds no seat"])
        self.lib.load("a02")
        self.assertIn("a02", self.engine.names())

    def test_held_and_pinned_are_never_retired_and_503(self):
        self.make(registry(12, pinned=("a00",)), start=[f"a{i:02}" for i in range(4)])
        self.lib._engine_args += ["--loop-lora"] * 25                              # 4 seats
        self.lib.seats.wait_s = 0.3
        with self.svc.request("m-a01"), self.svc.request("m-a02"), self.svc.request("m-a03"):
            with self.assertRaisesRegex(AdapterNoRoom, "no LoRA seat for a05: all 4 seats are in use"):
                self.use("m-a05")
            self.assertFalse([c for c in self.engine.calls if "RETIRE" in c])
            self.use("m-a02")                                           # a seated one still runs
        self.use("m-a05")
        self.assertIn("a00", self.engine.names())                       # pinned
        self.assertFalse(self.lib.seats.holds)

    def test_waits_for_a_held_seat(self):
        self.make(registry(4), start=["a00"])
        self.lib._engine_args += ["--loop-lora"] * 28
        held, out = threading.Event(), []

        def holder():
            with self.svc.request("m-a00"):
                held.set()
                time.sleep(0.3)
                out.append("a00 done")

        t = threading.Thread(target=holder)
        t.start()
        held.wait()
        self.use("m-a01")
        out.append("a01 done")
        t.join()
        self.assertEqual(out, ["a00 done", "a01 done"])

    def test_retiring_waits_for_the_slot(self):
        self.make(registry(4), start=["a00"])
        self.lib._engine_args += ["--loop-lora"] * 28
        self.engine.busy["a00"] = 1                                     # a slot still runs it
        self.lib.seats.wait_s = 0.4
        with self.assertRaisesRegex(AdapterNoRoom, "no LoRA seat"):
            self.use("m-a01")
        self.assertEqual(self.engine.names(), {"a00": 0})
        self.engine.busy["a00"] = 0
        self.use("m-a01")
        self.assertEqual(self.engine.names(), {"a01": 0})

    def test_rank_cap_evicts_one_more_and_other_refusals(self):
        self.make(registry(6), start=["a00", "a01", "a02"], cap=24)    # 3 adapters of rank 8
        self.use("m-a03")
        self.assertEqual(sorted(self.engine.names()), ["a01", "a02", "a03"])
        with self.svc.request("m-a01"), self.svc.request("m-a02"), self.svc.request("m-a03"):
            self.lib.seats.wait_s = 0.2
            with self.assertRaisesRegex(AdapterNoRoom, "packed rank 32 is over"):
                self.use("m-a04")
        self.engine.fail = "LORA ADD of a layer module: the engine started without layer adapters"
        with self.assertRaisesRegex(EngineError, "without layer adapters"):
            self.use("m-a04")
        self.assertFalse(self.lib.seats.holds)

    def test_concurrent_requests_run_their_own_adapters(self):
        reg = registry(40)
        for i in range(0, 39, 3):                                       # aliases of two adapters
            reg["aliases"][f"pair-{i}"] = {"status": "live", "adapters": [f"a{i:02}", f"a{i + 1:02}"], "hidden": False}
        self.make(reg, start=[f"a{i:02}" for i in range(6)])
        self.lib._engine_args += ["--loop-lora"] * 23                              # 6 seats for 40 adapters
        errors, ran = [], []
        names = [n for n in self.holder.plan.aliases if n != "m-base"]

        def worker(seed):
            rng = random.Random(seed)
            try:
                for _ in range(25):
                    alias = rng.choice(names)
                    want = self.holder.plan.aliases[alias].adapters
                    with self.svc.request(alias) as kw:
                        self.engine.run(kw["lora"], want)               # at submit
                        time.sleep(rng.random() / 2000)
                        lora.check_mask(self.engine, kw["lora"])        # and as long as it runs
                        self.engine.end(want)
                    ran.append(alias)
            except BaseException as e:                                  # noqa: B036 (a thread's failure fails the test)
                errors.append(e)

        threads = [threading.Thread(target=worker, args=(s,)) for s in range(16)]
        for t in threads:
            t.start()
        for t in threads:
            t.join()
        self.assertEqual(errors[:1], [])
        self.assertEqual(len(ran), 400)
        self.assertGreater(sum("ADD" in c for c in self.engine.calls), 50)
        self.assertFalse(self.lib.seats.holds)

    def test_mask_refused_after_the_bits_moved(self):
        self.make(registry(3))
        with self.svc.request("m-a01") as kw:
            lora.check_mask(self.engine, kw["lora"])
            self.engine.info["lora"] = "a00:r,a02:r,a01:r"              # what a restarted engine could say
            with self.assertRaisesRegex(AdapterNoRoom, "send the request again"):
                lora.check_mask(self.engine, kw["lora"])
        lora.check_mask(self.engine, 7)                                  # a plain mask is not checked

    def test_runnable_bits_with_several_free_bits(self):
        from serve.engine.process import ProcessEngine
        engine = object.__new__(ProcessEngine)
        engine.info = {"lora": "a:r,_:x,b:r,_:x,c:r,loop-coda:r,d:x"}
        self.assertEqual(engine.lora_runnable(), 0b10101)

    def test_engine_without_lora_command(self):
        svc = self.make(registry(2))
        self.lib.engine = svc.engine = type("Plain", (), {"info": {}})()
        with svc.request("m-a01") as kw:
            self.assertEqual(kw, {"lora": 2})


class StartSet(unittest.TestCase):
    def test_file_modules(self):
        with tempfile.TemporaryDirectory() as tmp:
            dense = lora.Module("q_proj", 3, 1.0, np.zeros((4, 32), np.float32), np.zeros((16, 4), np.float32))
            body = bytearray(lora.lora_bytes([dense]))
            body[12:16] = struct.pack("<I", 2)                          # and a routed-expert module of 3 experts
            kind = lora.EXPERT_KIND["experts.gate_up_proj"]
            body += struct.pack("<IiIIIfI", kind, 3, 2, 64, 96, 1.0, 3) + bytes(3 * lora_experts.record_bytes(2, 64, 96))
            Path(tmp, "a.lora").write_bytes(body)
            self.assertEqual(lora_seats.file_modules(str(Path(tmp, "a.lora"))),
                             [(lora.LOOP_KIND["q_proj"], 3, 4), (kind, 3, 2)])

    def test_packed_rank(self):
        kv = [[(2, 0, 8)], [(3, 0, 16)], [(2, 1, 8)], [(lora.EXPERT_KIND["experts.gate_up_proj"], 0, 99)]]
        self.assertEqual(lora_seats.packed_rank(kv), 24)                # k and v of one layer share the input

    def test_start_set(self):
        modules = {f"a{i}": [(1, 0, 8)] for i in range(40)}
        modules["a38"] = [(0, -1, 8)]                                   # the only head adapter
        order = list(modules)
        got = lora_seats.start_set(order, {"a39"}, ["a35", "a36"], modules, 10 ** 6)
        self.assertEqual(len(got), 29)
        self.assertEqual(got, [n for n in order if n in got])           # --lora order
        self.assertTrue({"a39", "a35", "a36", "a38", "a0"} <= set(got))
        self.assertNotIn("a30", got)
        few = order[:27]
        self.assertEqual(lora_seats.start_set(few, {"a3"}, ["a9"], modules, 1536), few)     # all fit: unchanged
        self.assertEqual(len(lora_seats.start_set(order[:30], set(), [], modules, 80)), 10)  # the packed rank cap

    def test_trim_start(self):
        with tempfile.TemporaryDirectory() as tmp:
            files = {}
            for i in range(4):
                files[f"a{i}"] = str(Path(tmp, f"a{i}.lora"))
                Path(files[f"a{i}"]).write_bytes(lora.lora_bytes(
                    [lora.Module("q_proj", 0, 1.0, np.zeros((8, 8), np.float32), np.zeros((8, 8), np.float32))]))
            args = ["x", "--lora-r-cap", "16", "--loop-lora", "p"]
            for n, p in files.items():
                args += ["--lora", f"{n}={p}"]
            args += ["--lora-pin", "a3"]
            got = lora_seats.trim_start(args, files, ["a2"])
            self.assertEqual(got, ["x", "--lora-r-cap", "16", "--loop-lora", "p", "--lora", f"a2={files['a2']}",
                                   "--lora", f"a3={files['a3']}", "--lora-pin", "a3"])

    def test_the_start_set_leaves_room_for_three_passes(self):
        """The passes are chosen later, for the start line: with two passes now (two hidden adapters) four bits stay free."""
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp, "a.lora")
            path.write_bytes(lora.lora_bytes([lora.Module("q_proj", 0, 1.0, np.zeros((8, 1), np.float32), np.zeros((1, 8), np.float32))]))
            files = {f"a{i}": str(path) for i in range(28)}
            words = [w for n, p in files.items() for w in ("--lora", f"{n}={p}")]
            got = lora_seats.trim_start([*words, "--loop-lora", "pass1=p", "--loop-lora", "coda=c"], files, [])
            self.assertEqual(got.count("--lora"), lora_seats.SEATS - 4)
            self.assertEqual(lora_seats.trim_start(words, files, []), words)      # no loop: all 28 fit


class StartZero(unittest.TestCase):
    def test_a_start_without_a_head_or_a_layer_module_gets_the_zero_file(self):
        g = lora.Geometry(n_embd=32, n_vocab=40, n_layers=4, attn_every=4, v_heads=4, k_heads=2, head=8, n_expert=8, n_ff_exp=16)
        head = (lora_seats.HEAD_KIND, -1, 1)
        every = [(lora.KIND["shared_expert.down_proj"], layer, 1) for layer in range(g.n_layers)]
        with tempfile.TemporaryDirectory() as tmp:
            zero = lora_seats.start_zero([], g, Path(tmp))              # a registry with only the built-in direction
            self.assertEqual(lora_seats.file_modules(zero), [head, *every])
            self.assertIsNone(lora_seats.start_zero([zero], g, Path(tmp)))       # both kinds there: nothing added
            data = zero.read_bytes()
            self.assertEqual(data[16 + 24:16 + 24 + 2 * (32 + 40)], bytes(2 * (32 + 40)))     # all zero
            for only in (head, every[0]):                                # one kind alone still gets it
                one = Path(tmp, "one.bsltlora")
                kind, layer, rank = only
                shape = (32, 40) if kind == lora_seats.HEAD_KIND else (16, 32)
                one.write_bytes(lora.lora_bytes([lora.Module("lm_head" if kind == lora_seats.HEAD_KIND else "shared_expert.down_proj",
                                                             layer, 1.0, np.ones((1, shape[0]), np.float32),
                                                             np.ones((shape[1], 1), np.float32))]))
                self.assertEqual(lora_seats.start_zero([one], g, Path(tmp)), zero)


class Strength(Base):
    def test_precedence(self):
        reg = registry(3, a01={"strength": 0.5})
        reg["aliases"]["one"] = {"status": "live", "adapters": ["a01"], "weights": {"a01": 1.0}, "hidden": False}
        reg["aliases"]["own"] = {"status": "live", "adapters": ["a01"], "weights": {"a01": 0.8}, "hidden": False}
        self.make(reg)
        self.assertEqual(ll.expand_registry(reg)[0]["a01"]["strength"], 1.0)
        self.assertEqual(self.use("m-a01")["lweights"], ((1, 0.5),))    # the default, as `stem`
        self.assertNotIn("lweights", self.use("one"))                   # an explicit 1.0 wins
        self.assertEqual(self.use("own")["lweights"], ((1, 0.8),))
        rows = {a["name"]: a for a in self.lib.aliases()["aliases"]}
        self.assertEqual((rows["m-a01"]["weights"], rows["m-a01"]["effective"]), ({}, {"a01": 0.5}))
        self.assertEqual(rows["one"]["effective"], {"a01": 1.0})

    def test_alias_keeps_a_weight_that_differs_from_the_default(self):
        self.make(registry(3, a01={"strength": 0.5}))
        for name, w, stored in (("one", 1.0, {"a01": 1.0}), ("same", 0.5, {})):
            self.lib.create_alias({"name": name, "adapters": ["a01"], "weights": {"a01": w}})
            self.assertEqual(self.lib.registry()["aliases"][name].get("weights") or {}, stored, name)

    def test_set(self):
        reg = registry(3)
        reg["aliases"]["own"] = {"status": "live", "adapters": ["a01"], "weights": {"a01": 0.8}, "hidden": False}
        self.make(reg)
        out = self.lib.set("a01", {"strength": 0.25, "about": "quiet"})
        self.assertEqual(out, {"id": "a01", "strength": 0.25, "about": "quiet", "status": "live", "aliases": ["m-a01"]})
        self.assertEqual(self.use("m-a01")["lweights"], ((1, 0.25),))
        self.assertEqual(self.use("own")["lweights"], ((1, 0.8),))
        self.assertEqual(self.lib.set("a01", {"about": "x"})["aliases"], [])
        for bad in ({}, {"strength": 5}, {"strength": True}, {"about": "x" * 501}, {"other": 1}):
            with self.assertRaises(ll.Refused):
                self.lib.set("a01", bad)
        code, body = self.post("/v1/lora/a01/set", {"strength": 0})
        self.assertEqual((code, body["strength"]), (200, 0.0))
        self.assertEqual(self.post("/v1/lora/nope/set", {"strength": 1})[0], 404)
        self.assertEqual(self.post("/v1/lora/a01/set", {"strength": 9})[0], 400)

    def test_add_with_strength_to_a_full_engine(self):
        self.make(registry(29))
        self.lib.add({"id": "new", "repo": "o/r", "strength": 0.7, "about": "hello"})
        self.done()
        e = self.lib.registry()["adapters"]["new"]
        self.assertEqual((e["strength"], e["about"], self.audited), (0.7, "hello", [0.7]))
        self.assertEqual(self.asked[0], ("m-new", (("new", 0.7),)))     # the canary ran at it
        self.assertIn("LORA RETIRE a00", self.engine.calls)
        self.assertIn("new", self.engine.names())
        self.assertFalse(self.lib.seats.holds)

    def test_failed_add_leaves_nothing(self):
        self.make(registry(3))
        before = self.lib.registry()
        self.lib._ask = lambda model, prompt, max_tokens=64: ""
        self.lib.add({"id": "new", "repo": "o/r"})
        self.lib.wait()
        self.assertEqual(self.lib.operation["state"], "failed")
        self.assertEqual(self.lib.registry(), before)
        self.assertNotIn("new", self.engine.names())
        self.assertFalse((self.tmp / "new-bbbbbbbb").exists())
        self.assertNotIn("m-new", self.holder.plan.aliases)


class Remove(Base):
    def test_refused(self):
        reg = registry(3, pinned=("a00",))
        reg["adapters"]["ucen"] = {"status": "live", "kind": "ucen", "load": "pinned"}
        reg["aliases"]["qwen4"] = {"status": "live", "adapters": ["a02"], "hidden": True}
        self.make(reg)
        for ident, names in (("ucen", None), ("a00", ["m-a00"]), ("a02", ["m-a02", "qwen4"])):
            with self.assertRaises(ll.Conflict, msg=ident):
                self.lib.remove(ident, names)
        for names in (None, [], ["m-a01", "m-base"]):
            code, body = self.post("/v1/lora/a01/remove", {"aliases": names})
            self.assertEqual((code, body["aliases"]), (409, ["m-a01"]), names)
            self.assertIn("m-a01", body["error"]["message"])
        self.assertEqual(self.post("/v1/lora/nope/remove", {})[0], 404)

    def test_remove_and_add_again(self):
        self.make(registry(3))
        self.lib.add({"id": "new", "repo": "o/r"})
        self.done()
        code, body = self.post("/v1/lora/new/remove", {"aliases": ["m-new"]})
        self.assertEqual((code, body["operation"]["kind"]), (202, "remove"))
        self.done()
        reg = self.lib.registry()
        self.assertNotIn("new", reg["adapters"])
        self.assertNotIn("m-new", reg["aliases"])
        self.assertNotIn("m-new", self.holder.plan.aliases)
        self.assertNotIn("new", self.engine.names())
        self.assertFalse((self.tmp / "new-bbbbbbbb").exists())
        self.assertEqual([p.name.rsplit("-", 1)[0] for p in (self.tmp / ".removed").iterdir()], ["new-bbbbbbbb"])
        self.lib.add({"id": "new", "repo": "o/r"})
        self.done()
        self.use("m-new")                                               # under a name the engine did not have before
        self.assertEqual(self.lib.registry()["adapters"]["new"]["engine_name"], "new.bbbbbbbb")

    def test_held_adapter_is_retired_after_its_request(self):
        self.make(registry(3))
        with self.svc.request("m-a01") as kw:
            self.lib.remove("a01", ["m-a01"])
            self.done()
            self.engine.run(kw["lora"], ["a01"])                        # still its own adapter
            self.engine.end(["a01"])
            self.assertFalse([c for c in self.engine.calls if "RETIRE" in c])
        self.assertIn("LORA RETIRE a01", self.engine.calls)
        self.assertNotIn("a01", self.engine.names())


if __name__ == "__main__":
    unittest.main()
