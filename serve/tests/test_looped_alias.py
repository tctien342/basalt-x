"""`:looped` aliases in the bridge: the config's loop and loop-depth, the engine words they make, the variants an engine
reporting INFO loop=D loop_min=M serves, the passes of each, the ` loop=<passes>` wire key, and the conversation partition. No GPU,
weights or loop file."""
import argparse
import json
import sys
import tempfile
import unittest
import urllib.error
import urllib.request
from pathlib import Path
from types import ModuleType, SimpleNamespace
from unittest.mock import patch

from serve.config import build_parser, load_config_file
from serve.engine import lora, lora_library
from serve.engine.errors import EngineStartError
from serve.engine.process import ProcessEngine
from serve.frontend import ChatTemplate
from serve.handler import serve
from serve.server import ModelError, loop_most, loop_of, loop_words
from serve.service import Service
from serve.tests.test_parallel import FAKE_BATCH
from serve.util.text import ByteTokenizer

PLAN = lora.parse_plan(
    {"ucen": {"kind": "ucen"}, "multilingual": {"kind": "lora", "path": "m"}},
    {"q-base": [], "q-uncen": ["ucen"], "q-multi": ["multilingual"], "q": {"adapters": [], "hidden": True}})
KV = {"multilingual": False}


class Variants(unittest.TestCase):
    def test_every_listed_alias_has_a_looped_variant_when_the_engine_runs_the_loop(self):
        v = lora.variants(PLAN, {"loop": 3, "ucen": 1, "lora": "multilingual:r"}, KV, True, 3)
        self.assertEqual(set(v), {"q-base", "q-uncen", "q-multi", "q",
                                  "q-base:looped", "q-uncen:looped", "q-multi:looped"})    # hidden: no looped one
        for name in ("q-base", "q-uncen", "q-multi"):
            plain, looped = v[name], v[name + ":looped"]
            self.assertIsNone(looped.refused)
            self.assertEqual((looped.adapters, looped.ucen, looped.lora, looped.kv, looped.hidden),
                             (plain.adapters, plain.ucen, plain.lora, plain.kv, False))
            self.assertEqual((plain.loop, looped.loop), (0, 3))

    def test_refused_without_the_loop(self):
        for info in ({"ucen": 1, "lora": "multilingual:r"}, {"ucen": 1, "lora": "multilingual:r", "loop": 1},
                     {"ucen": 1, "lora": "multilingual:r", "loop": 0}):
            with self.subTest(info=info):
                v = lora.variants(PLAN, info, KV, True, 3)       # the engine's word beats what the server asked for
                self.assertIsNone(v["q-multi"].refused)
                self.assertIn("started without the loop (loop depth 1)", v["q-multi:looped"].refused)
        v = lora.variants(PLAN, {"loop": 2}, KV, True)
        self.assertEqual(v["q-base:looped"].loop, 2)

    def test_before_the_engine_reports(self):
        self.assertIsNone(lora.variants(PLAN, {}, KV, True, 3)["q-multi:looped"].refused)
        self.assertIn("loop depth 1", lora.variants(PLAN, {}, KV, True, 0)["q-multi:looped"].refused)

    def test_an_adapter_the_engine_lacks_refuses_its_looped_variant_too(self):
        v = lora.variants(PLAN, {"loop": 3, "lora": "other:r"}, KV, True, 3)
        self.assertIn("not loaded", v["q-multi:looped"].refused)
        self.assertEqual(lora.loop_info({"loop": 3}), 3)
        self.assertEqual([lora.loop_info(i) for i in ({}, {"loop": 1}, {"loop": "x"}, {"loop": True})], [0, 0, 0, 0])


# Looped FN: the shape of the production entry (adapters "multi" and "cyber", dict aliases with sampling `defaults`), the engine that
# lists its hidden loop adapters after them, and a rope profile engine
CYBER = {"temperature": 0.7, "top_p": 0.8, "top_k": 20, "presence_penalty": 1.5, "reasoning_effort": "none"}
FN_PLAN = lora.parse_plan(
    {"multi": {"kind": "lora", "path": "m"}, "cyber": {"kind": "lora", "path": "c"}},
    {"fn": [], "fn-multi": ["multi"], "fn-cyber": {"adapters": ["cyber"], "defaults": CYBER}, "fn-hidden": {"adapters": [], "hidden": True}})
FN_INFO = {"loop": 2, "lora": "multi:r,cyber:r,loop-pass1:r,loop-coda:r", "lora_kv": 15, "rope_context_profiles": 1}


class FnVariants(unittest.TestCase):
    def test_every_alias_has_a_looped_variant_with_its_defaults_and_hidden_adapters_are_nobody_s(self):
        v = lora.variants(FN_PLAN, FN_INFO, {"multi": True, "cyber": True}, False, 2, True)
        for name in ("fn", "fn-multi", "fn-cyber"):
            plain, looped = v[name], v[name + ":looped"]
            self.assertIsNone(looped.refused)
            self.assertEqual((plain.loop, looped.loop), (0, 2))
            self.assertEqual((looped.adapters, looped.lora, looped.kv, looped.defaults), (plain.adapters, plain.lora, plain.kv, plain.defaults))
            self.assertLess(looped.lora, 1 << 2)                       # bits 0 and 1 are the user's; 2 and 3 are the engine's
        self.assertEqual(dict(v["fn-cyber:looped"].defaults), CYBER)    # cyber keeps its sampling on the looped variant
        self.assertNotIn("fn-hidden:looped", v)

    def test_the_engine_never_offers_its_hidden_adapters_to_a_request(self):
        engine = SimpleNamespace(info=FN_INFO)
        self.assertEqual(ProcessEngine.lora_runnable(engine), 0b11)     # multi, cyber; not loop-pass1 / loop-coda
        self.assertEqual(ProcessEngine.lora_runnable(SimpleNamespace(info={"lora": "multi:r,cyber:-"})), 0b01)
        self.assertEqual(ProcessEngine.lora_runnable(SimpleNamespace(info={})), 0)

    def test_the_512k_aliases_have_a_looped_variant(self):
        v = lora.variants(FN_PLAN, FN_INFO, {"multi": True, "cyber": True}, False, 2, True)
        for name in ("fn", "fn-multi", "fn-cyber"):
            long_loop = v[name + "-512k:looped"]
            self.assertIsNone(long_loop.refused)
            self.assertEqual((long_loop.loop, long_loop.rope), (2, 1))
            self.assertEqual((long_loop.adapters, long_loop.lora, long_loop.defaults),
                             (v[name].adapters, v[name].lora, v[name].defaults))
        self.assertEqual((v["fn-multi-512k"].loop, v["fn-multi-512k"].rope, v["fn-multi:looped"].rope), (0, 1, 0))
        self.assertNotIn("fn-hidden-512k:looped", v)
        v = lora.variants(FN_PLAN, {**FN_INFO, "rope_context_profiles": 0}, {"multi": True, "cyber": True}, False, 2, True)
        self.assertNotIn("fn-multi-512k:looped", v)                     # no rope profiles: no such name
        self.assertIn("fn-multi:looped", v)


class Config(unittest.TestCase):
    def load(self, entry, shared=None):
        tmp = Path(self.enterContext(tempfile.TemporaryDirectory()))
        (tmp / "serve.json").write_text(json.dumps({"version": 2, "engine": shared or {}, "models": [
            {"model": "m.basalt", **entry}]}))
        return tmp, load_config_file(str(tmp / "serve.json"), build_parser()).models[0]

    def test_loop_and_depth_are_the_servers_not_engine_words(self):
        tmp, e = self.load({"loop": "loops"}, {"loop-depth": 2, "spec": 8})
        self.assertEqual((e.loop, e.loop_depth), (str(tmp.resolve() / "loops"), 2))
        self.assertEqual(e.shared_words, ["--spec", "8"])
        self.assertEqual(e.own_words, [])
        _, e = self.load({"loop": "/abs/loops", "loop-depth": 1}, {"loop-depth": 3})
        self.assertEqual((e.loop, e.loop_depth), ("/abs/loops", 1))             # the entry wins
        _, e = self.load({})
        self.assertEqual((e.loop, e.loop_depth), (None, None))

    def test_a_looped_fn_entry_is_a_checkpoint_file_and_the_seats_an_engine_word(self):
        tmp, e = self.load({"loop": "ckpt_final.safetensors", "loop-depth": 2, "loop-seats": 1})
        self.assertEqual((e.loop, e.loop_depth, e.own_words), (str(tmp.resolve() / "ckpt_final.safetensors"), 2, ["--loop-seats", "1"]))
        _, e = self.load({"loop": "ckpt_final.safetensors"}, {"loop-seats": 2})
        self.assertEqual((e.loop_depth, e.shared_words), (None, ["--loop-seats", "2"]))

    def test_refusals(self):
        for entry, shared, why in (({"loop": "l", "loop-depth": 4}, {}, r"models\[0\]\.loop-depth: .*1 \(off\), 2 or 3"),
                                   ({}, {"loop-depth": "3"}, r"engine\.loop-depth"),
                                   ({}, {"loop-depth": True}, r"engine\.loop-depth"),
                                   ({"loop": ""}, {}, r"models\[0\]\.loop: "),
                                   ({}, {"loop": "l"}, r"engine\.loop: set it in a model entry")):
            with self.subTest(why=why), self.assertRaisesRegex(ValueError, why):
                self.load(entry, shared)


def fake_loop_module(calls):
    mod = ModuleType("serve.engine.loop")

    def engine_file(src_dir, depth, cache_dir):
        calls.append((src_dir, depth, cache_dir))
        return f"{cache_dir}/loop-t{depth}.bsltloop"
    mod.engine_file = engine_file
    return mod


class EngineWords(unittest.TestCase):
    """loop_words: the folder of the depth converted by serve.engine.loop (mocked) and the flags the engine gets."""

    def setUp(self):
        self.tmp = Path(self.enterContext(tempfile.TemporaryDirectory()))
        for d in ("default_t2", "default_t3"):
            (self.tmp / "loops" / d).mkdir(parents=True)
        self.calls = []

    def words(self, loop_dir, depth, mock_engine=False, module=None):
        a = argparse.Namespace(loop_dir=loop_dir, loop_depth=depth, mock_engine=mock_engine)
        cfg = {"args": ["--model", "m"], "log": str(self.tmp / "engine.log")}
        with patch("serve.engine.loop", module or fake_loop_module(self.calls), create=True):
            loop_words(a, cfg)
        return cfg

    def test_depth_three_and_two(self):
        loops = str(self.tmp / "loops")
        cache = str(self.tmp / "loop")
        for depth, given in ((3, 3), (3, None), (2, 2)):            # unset: 3, when the entry has a loop
            with self.subTest(depth=depth, given=given):
                self.calls.clear()
                cfg = self.words(loops, given)
                self.assertEqual(cfg["args"], ["--model", "m", "--loop", f"{cache}/loop-t{depth}.bsltloop",
                                               "--loop-depth", str(depth)])
                self.assertEqual(cfg["loop_depth"], depth)
                self.assertEqual(self.calls, [(f"{loops}/default_t{depth}", depth, cache)])

    def test_depth_one_or_no_loop_sends_no_flags(self):
        for loop_dir, depth in ((str(self.tmp / "loops"), 1), (None, None), (None, 1)):
            with self.subTest(loop_dir=loop_dir, depth=depth):
                cfg = self.words(loop_dir, depth)
                self.assertEqual((cfg["args"], cfg["loop_depth"]), (["--model", "m"], 0))
        self.assertEqual(self.calls, [])                                # nothing converted

    def test_named_start_errors(self):
        loops = str(self.tmp / "loops")
        (self.tmp / "loops" / "default_t2").rmdir()
        with self.assertRaisesRegex(ModelError, r"loop: no folder .*default_t2 for loop-depth 2"):
            self.words(loops, 2)
        with self.assertRaisesRegex(ModelError, r'loop-depth 3 needs the model\'s "loop" folder'):
            self.words(None, 3)
        with self.assertRaisesRegex(ModelError, "not the mock engine|needs the engine"):
            self.words(loops, 3, mock_engine=True)
        bad = fake_loop_module([])
        bad.engine_file = lambda *a: (_ for _ in ()).throw(ValueError("bad adapter file"))
        with self.assertRaisesRegex(ModelError, "loop: bad adapter file"):
            self.words(loops, 3, module=bad)


def fake_fn_module(calls):
    mod = fake_loop_module(calls)

    def fn_files(ckpt, passes, geo, cache_dir):
        calls.append((ckpt, passes, geo, cache_dir))
        base = f"{cache_dir}/loop/"
        return base + f"loop-fn-t{passes}.bsltloop", {**{f"pass{p}": base + f"lora-pass{p}.bsltlora" for p in range(1, passes)},
                                                          "coda": base + "lora-coda.bsltlora"}
    mod.fn_files = fn_files
    return mod


class FnEngineWords(unittest.TestCase):
    """loop_words for a Looped FN checkpoint file: the loop file and the hidden adapters' flags, T = 2 unless set."""

    def setUp(self):
        self.tmp = Path(self.enterContext(tempfile.TemporaryDirectory()))
        self.ckpt = self.tmp / "ckpt_final.safetensors"
        self.ckpt.write_bytes(b"x")
        self.calls = []

    def words(self, depth, loop_dir=None, module=None, geometry="geo"):
        a = argparse.Namespace(loop_dir=loop_dir or str(self.ckpt), loop_depth=depth, mock_engine=False, model="m.basalt")
        cfg = {"args": ["--model", "m"], "log": str(self.tmp / "engine.log")}
        with patch("serve.engine.loop", module or fake_fn_module(self.calls), create=True), \
                patch("serve.server.model_geometry", lambda _a: geometry):
            loop_words(a, cfg)
        return cfg

    def test_depth_two_is_the_default_and_the_adapters_are_named(self):
        c = str(self.tmp)
        for depth, passes in ((None, 2), (2, 2), (3, 3)):
            with self.subTest(depth=depth):
                self.calls.clear()
                cfg = self.words(depth)
                want = ["--model", "m", "--loop", f"{c}/loop/loop-fn-t{passes}.bsltloop", "--loop-depth", str(passes)]
                want += [w for p in range(1, passes) for w in ("--loop-lora", f"pass{p}={c}/loop/lora-pass{p}.bsltlora")]
                want += ["--loop-lora", f"coda={c}/loop/lora-coda.bsltlora"]
                self.assertEqual((cfg["args"], cfg["loop_depth"]), (want, passes))
                self.assertEqual(self.calls, [(str(self.ckpt), passes, "geo", c)])

    def test_depth_one_converts_nothing_and_errors_are_named(self):
        self.assertEqual(self.words(1)["args"], ["--model", "m"])
        self.assertEqual(self.calls, [])
        bad = fake_fn_module([])
        bad.fn_files = lambda *a: (_ for _ in ()).throw(ValueError("loop checkpoint ckpt_final.json: gone"))
        with self.assertRaisesRegex(ModelError, "loop: loop checkpoint ckpt_final.json: gone"):
            self.words(2, module=bad)

    def test_a_folder_stays_looped_qwen4(self):
        (self.tmp / "loops" / "default_t3").mkdir(parents=True)
        calls = []
        cfg = self.words(None, loop_dir=str(self.tmp / "loops"), module=fake_loop_module(calls))
        self.assertEqual((cfg["loop_depth"], len(calls)), (3, 1))
        self.assertNotIn("--loop-lora", cfg["args"])


# the stock pipe fixture, a worker that reports INFO loop=3 and the adapters, logs every GEN-family command's keys and
# PMATCH, and keeps a plain and a looped conversation apart as the engine does
WORKER = FAKE_BATCH.replace('print(f"READY {ready} stop", flush=True)', '''
if "--no-loop" not in args:
    said = "--loop-info" if "--loop-info" in args else "--loop-depth" if "--loop-depth" in args else None
    print("INFO loop=" + (args[args.index(said) + 1] if said else "3"), flush=True)
if "--loop-min" in args:
    print("INFO loop_min=" + args[args.index("--loop-min") + 1], flush=True)
print("INFO lora=multilingual:r", flush=True)
print(f"READY {ready} stop", flush=True)
''').replace('held_slot = {}', 'profiles = {}\nheld_slot = {}').replace(
    '        pairs = " ".join(f"{match(b, pids)}:{len(held_slot.get(b, []))}" for b in range(fit))', '''
        looped = [w for w in line.split()[2:] if w.startswith("loop=")]
        matches = [match(b, pids) if profiles.get(b, []) == looped else 0 for b in range(fit)]
        log.write(f"MATCH {line.split(None, 2)[2] if len(line.split()) > 2 else '-'} {max(matches)}\\n"); log.flush()
        pairs = " ".join(f"{m}:{len(held_slot.get(b, []))}" for b, m in enumerate(matches))''').replace(
    '        max_new = int(f[2] if slot is not None else f[1])', '''
        looped = [w for w in f[1:-1] if w.startswith("loop=")]
        max_new = int(f[2] if slot is not None else f[1])''').replace(
    '        toks = reply(ids)', '''
        log.write("CMD " + f[0] + " " + " ".join(f[2:-1] if slot is not None else f[1:-1]) + "\\n"); log.flush()
        if slot is not None:
            profiles[slot] = looped
        toks = reply(ids)''')


PASSES = lora.parse_plan({}, {"q-true": {"adapters": [], "looped": True}, "q-two": {"adapters": [], "looped": 2},
                              "q-three": {"adapters": [], "looped": 3}, "q-all": []})


class Passes(unittest.TestCase):
    def test_an_aliases_passes_are_its_number_else_the_settings_held_inside_the_engines_range(self):
        def passes(info, setting):
            v = lora.variants(PASSES, info, {}, False, setting)
            return [v[f"{n}:looped"].loop for n in ("q-true", "q-two", "q-three", "q-all")]
        self.assertEqual(passes({"loop": 3, "loop_min": 2}, 2), [2, 2, 3, 2])
        self.assertEqual(passes({"loop": 3, "loop_min": 2}, 3), [3, 2, 3, 3])       # true keeps meaning the setting's passes
        self.assertEqual(passes({"loop": 2, "loop_min": 2}, 3), [2, 2, 2, 2])       # an engine at D = 2, an alias of 3
        self.assertEqual(passes({"loop": 3}, 2), [3, 3, 3, 3])                      # no loop_min: M is D
        self.assertEqual(passes({"loop": 3, "loop_min": 2}, 0), [2, 2, 3, 2])       # the setting off, the engine still loops
        self.assertEqual(passes({}, 2), [2, 2, 3, 2])                               # before the engine reports
        self.assertEqual(PASSES.aliases["q-true"].looped, True)

    def test_an_aliases_looped_is_false_true_2_or_3(self):
        self.assertEqual([PASSES.aliases[n].looped for n in ("q-true", "q-two", "q-three", "q-all")], [True, 2, 3, None])
        for bad in (0, 1, 4, 2.0, "2", None):
            with self.subTest(bad=bad), self.assertRaises(lora.AdapterError):
                lora.parse_plan({}, {"a": {"adapters": [], "looped": bad}})

    def test_the_most_passes_a_models_loop_files_offer(self):
        tmp = Path(self.enterContext(tempfile.TemporaryDirectory()))
        most = lambda p: loop_most(argparse.Namespace(loop_dir=None if p is None else str(p)))
        (tmp / "qwen4" / "default_t2").mkdir(parents=True)
        self.assertEqual((most(None), most(tmp / "qwen4")), (3, 2))
        (tmp / "qwen4" / "default_t3").mkdir()
        self.assertEqual(most(tmp / "qwen4"), 3)
        (tmp / "ckpt.safetensors").write_bytes(b"")
        for cfg, want in (({}, 3), ({"max_passes": 2}, 2), ({"max_passes": 8}, 3)):
            (tmp / "ckpt.json").write_text(json.dumps({"loop_config": cfg}))
            self.assertEqual(most(tmp / "ckpt.safetensors"), want, cfg)
        (tmp / "rapid").mkdir()
        (tmp / "rapid" / "loop_sidecar.json").write_text('{"T_max": 2}')
        self.assertEqual(most(tmp / "rapid"), 2)


class Wire(unittest.TestCase):
    def serve(self, *extra, depth=3, plan=PLAN):
        tmp = Path(self.enterContext(tempfile.TemporaryDirectory()))
        script = tmp / "worker.py"
        script.write_text(f"#!{sys.executable}\n" + WORKER, encoding="utf-8")
        script.chmod(0o700)
        self.log = tmp / "wire.log"
        self.engine = ProcessEngine(str(script), ["--max-running", "2", "--log", str(self.log), "--continuous",
                                                  "--share-head", "--multi", "1", *extra])
        self.addCleanup(self.engine.unload)
        template = ChatTemplate.from_file(Path(__file__).resolve().parents[1] / "chat_template.jinja")
        svc = Service(self.engine, ByteTokenizer(), template, model_name="q-base")
        svc.lora_plan, svc.lora_kv, svc.loop_depth = plan, KV, depth
        self.svc = svc
        with patch("serve.router.Router.start_telemetry"):
            httpd = serve(svc, port=0)
        self.addCleanup(httpd.server_close)
        self.addCleanup(httpd.shutdown)
        self.url = f"http://127.0.0.1:{httpd.server_address[1]}/v1"

    def complete(self, name, prompt):
        req = urllib.request.Request(self.url + "/completions", data=json.dumps(
            {"model": name, "max_tokens": 64, "prompt": prompt}).encode(),
            headers={"Content-Type": "application/json", "X-Session-ID": "same"})
        with urllib.request.urlopen(req, timeout=10) as response:
            result = json.load(response)
        self.assertEqual(result["model"], name)
        return result["choices"][0]["text"]

    def models(self):
        with urllib.request.urlopen(self.url + "/models", timeout=10) as response:
            return {row["id"]: row for row in json.load(response)["data"]}

    def events(self):
        return [line.split() for line in self.log.read_text().splitlines()]

    def test_looped_variants_listed_and_the_wire_carries_loop(self):
        self.serve()
        rows = self.models()
        # q-uncen and its looped variant need a --ucen-artifact: refused, not listed; the hidden q has none
        self.assertEqual(set(rows), {"q-base", "q-multi", "q-base:looped", "q-multi:looped"})
        self.assertEqual((rows["q-multi:looped"]["loop"], rows["q-multi:looped"]["adapters"]), (3, ["multilingual"]))
        self.assertNotIn("loop", rows["q-multi"])
        prompt = "same LONGREPLY prompt"
        self.assertTrue(self.complete("q-multi", prompt).startswith("ok,"))
        plain = [e for e in self.events() if e[0] == "CMD"]
        self.assertTrue(plain and not any("loop" in w for e in plain for w in e), plain)   # the wire a plain alias sends
        self.assertTrue(any("lora=1" in e for e in plain))
        self.assertTrue(self.complete("q-multi:looped", prompt).startswith("ok,"))
        both = [e for e in self.events() if e[0] == "CMD"]
        looped = both[len(plain):]
        self.assertEqual(len(looped), len(plain))
        self.assertTrue(all(e[-1] == "loop=3" for e in looped), looped)             # ... after lora=<hex>, nothing else
        self.assertEqual([e[:-1] for e in looped], plain)                           # byte-identical but for the key
        self.assertTrue(any("lora=1" in e and e[-1] == "loop=3" for e in looped))
        self.assertTrue(self.complete("q-base:looped", prompt).startswith("ok,"))
        last = [e for e in self.events() if e[0] == "CMD"][-1]
        self.assertEqual(last[-1], "loop=3")
        self.assertFalse(any(w.startswith("lora=") for w in last))
        match = [e for e in self.events() if e[0] == "MATCH"]
        self.assertEqual([e[1:-1] for e in match], [["lora=1"], ["lora=1", "loop=3"], ["loop=3"]])   # PMATCH: the same keys

    def test_a_looped_conversation_never_shares_a_partition_or_a_slot_with_a_plain_one(self):
        self.serve()
        prefix = "same LONGREPLY prompt"
        self.complete("q-base", prefix)
        self.assertEqual(set(self.engine.slot_owner.values()), {"same"})
        self.complete("q-base:looped", prefix + " plus")              # same session, same prompt head, same adapters
        owners = list(self.engine.slot_owner.values())
        self.assertIn("same", owners)
        self.assertIn((False, 0, 3, "same"), owners)
        self.assertEqual(len(set(owners)), 2)
        self.assertEqual(max(int(e[-1]) for e in self.events() if e[0] == "MATCH"), 0)   # nothing of the plain one reused
        self.complete("q-base:looped", prefix + " plus" + " tail" * 20)
        self.assertEqual(sorted(map(str, set(self.engine.slot_owner.values()))),
                         sorted(map(str, {"same", (False, 0, 3, "same")})))
        self.assertGreater(max(int(e[-1]) for e in self.events() if e[0] == "MATCH"), 0)  # the looped one continued itself

    def test_two_and_three_passes_go_on_the_wire_and_keep_their_own_conversations(self):
        self.serve("--loop-min", "2", depth=2, plan=PASSES)          # an engine that runs 2..3; the setting says 2
        rows = self.models()
        self.assertEqual([rows[f"{n}:looped"]["loop"] for n in ("q-true", "q-two", "q-three")], [2, 2, 3])
        prompt = "same LONGREPLY prompt"
        self.complete("q-two:looped", prompt)
        two = [e for e in self.events() if e[0] == "CMD"]
        self.assertTrue(two and all(e[-1] == "loop=2" for e in two), two)
        self.complete("q-three:looped", prompt + " plus")              # same session, same prompt head
        three = [e for e in self.events() if e[0] == "CMD"][len(two):]
        self.assertTrue(three and all(e[-1] == "loop=3" for e in three), three)
        self.assertEqual({o[2] for o in self.engine.slot_owner.values()}, {2, 3})
        self.assertEqual([(e[1:-1], e[-1]) for e in self.events() if e[0] == "MATCH"], [(["loop=2"], "0"), (["loop=3"], "0")])   # nothing of the other's reused
        self.complete("q-true:looped", prompt + " again")             # true: the setting's passes
        self.assertEqual([e for e in self.events() if e[0] == "CMD"][-1][-1], "loop=2")

    def test_a_stored_true_runs_2_passes_on_an_engine_started_with_3_for_another_alias(self):
        tmp = Path(self.enterContext(tempfile.TemporaryDirectory()))
        path = str(tmp / "registry.json")
        lora_library.save_registry(path, {"version": 1, "base": {"repo": "o/base"}, "adapters": {}, "aliases": {
            name: {"adapters": [], "status": "live", "looped": looped} for name, looped in (("q-base", False), ("q-true", True), ("q-three", 3))}})
        stored = Path(path).read_bytes()
        plan = lora.parse_plan(*lora_library.expand_registry(lora_library.load_registry(path)))

        def fn_files(ckpt, passes, geo, cache_dir):               # what the converter returns: at 3 passes also d2-pass1
            names = ["pass1", "coda"] if passes == 2 else ["pass1", "pass2", "coda", "d2-pass1"]
            return f"{cache_dir}/loop/t{passes}.bsltloop", {n: f"{cache_dir}/loop/t{passes}-{n}.bsltlora" for n in names}
        module = fake_loop_module([])
        module.fn_files = fn_files
        (tmp / "ckpt.safetensors").write_bytes(b"x")
        a = argparse.Namespace(loop_dir=str(tmp / "ckpt.safetensors"), loop_depth=None, mock_engine=False, model="m.basalt")
        for setting in ({}, {"loop-depth": 2}):                   # unset (the config's 2), and set
            with self.subTest(setting=setting), patch("serve.engine.loop", module, create=True), \
                    patch("serve.server.model_geometry", lambda _a: "geo"):
                cfg = {"args": [], "log": str(tmp / "engine.log")}
                loop_words(a, cfg)                                 # the server's start line: 2 passes
                self.serve(*cfg["args"], "--loop-min", "2", depth=cfg["loop_depth"], plan=plan)
                self.svc.engine_settings.stored = setting
                self.engine.loop_of = loop_of(a, cfg)
                self.engine.unload()                               # the next request loads it: the start line is made then
                self.complete("q-true:looped", "first")
                words = self.engine.spawn[1]
                self.assertEqual(words[words.index("--loop-depth") + 1], "3")
                self.assertEqual([words[i + 1] for i, w in enumerate(words) if w == "--loop-lora"],
                                 [f"{n}={tmp}/loop/t3-{n}.bsltlora" for n in ("pass1", "pass2", "coda", "d2-pass1")])
                self.assertEqual((self.engine.info["loop"], self.engine.info["loop_min"]), (3, 2))
                true = [e for e in self.events() if e[0] == "CMD"]
                self.assertTrue(true and all(e[-1] == "loop=2" for e in true), true)
                self.complete("q-three:looped", "second")
                three = [e for e in self.events() if e[0] == "CMD"][len(true):]
                self.assertTrue(three and all(e[-1] == "loop=3" for e in three), three)
                self.assertFalse(any("loop=1" in e for e in self.events()))       # which would mean the engine's 3
        self.assertEqual(Path(path).read_bytes(), stored)

    def test_depth_one_refuses_looped_aliases(self):
        self.serve("--no-loop", depth=0)                              # INFO without loop=
        self.assertEqual(set(self.models()), {"q-base", "q-multi"})
        before = len(self.events()) if self.log.exists() else 0
        for name in ("q-base:looped", "q-multi:looped"):
            with self.subTest(name=name), self.assertRaises(urllib.error.HTTPError) as failure:
                self.complete(name, "hi")
            body = json.load(failure.exception)
            failure.exception.close()
            self.assertEqual(failure.exception.code, 400)
            self.assertEqual(body["error"]["code"], "model_not_available")
            self.assertIn("started without the loop (loop depth 1)", body["error"]["message"])
        self.assertTrue(self.complete("q-multi", "hi").startswith("ok,"))
        self.assertEqual([e for e in self.events()[before:] if e[0] == "CMD" and any(w.startswith("loop=") for w in e)], [])
        self.assertEqual(len(self.models()), 2)


    def test_unlisted_looped_names_are_refused_never_served_plain(self):
        self.serve()
        for name in ("q:looped", "q-nope:looped", "q-uncen:looped"):      # hidden, unknown, refused (no ucen artifact)
            with self.subTest(name=name), self.assertRaises(urllib.error.HTTPError) as failure:
                self.complete(name, "hi")
            body = json.load(failure.exception)
            failure.exception.close()
            self.assertEqual(failure.exception.code, 400)
            self.assertEqual(body["error"]["code"], "model_not_available")
            self.assertIn(name, body["error"]["message"])
        self.assertFalse(self.log.exists() and any(e[0] == "CMD" for e in self.events()))   # nothing reached the engine
        # a plain unknown name keeps its old answer: the one loaded model serves it, named as itself
        req = urllib.request.Request(self.url + "/completions", data=json.dumps(
            {"model": "q-nope", "max_tokens": 8, "prompt": "hi"}).encode(), headers={"Content-Type": "application/json"})
        with urllib.request.urlopen(req, timeout=10) as response:
            self.assertEqual(json.load(response)["model"], "q-base")

    def test_the_start_fails_when_the_engine_lacks_the_loop_it_was_started_with(self):
        for extra, reported in (("--no-loop",), "no loop"), (("--loop-info", "2"), "loop=2"), (("--loop-info", "1"), "loop=1"):
            with self.subTest(extra=extra), self.assertRaisesRegex(
                    EngineStartError, rf"--loop-depth 3 requires INFO loop=3 before READY \(the engine reported {reported}\)"):
                self.serve("--loop-depth", "3", *extra)
        self.serve("--loop-depth", "3")                           # INFO loop=3: starts
        self.assertEqual(self.engine.loop_depth, 3)
        self.serve("--loop-depth", "1", "--no-loop", depth=0)       # depth 1 is no loop: nothing to check
        self.serve("--no-loop", depth=0)


if __name__ == "__main__":
    unittest.main()
