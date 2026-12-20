"""`prefill` aliases in the bridge (`{"adapters": [...], "prefill": "base" | "ucen"}`): the config, `Variant.pfbase` and `kv`,
the refusal by an engine that does not report INFO `pfbase=1`, the ` pfbase=N` wire key on GEN and PMATCH, and the conversation
partition shared with the base one. No GPU, weights or engine: a scripted worker process."""
import json
import sys
import tempfile
import unittest
import urllib.error
import urllib.request
from pathlib import Path
from unittest.mock import patch

from serve.engine import lora
from serve.engine.process import ProcessEngine
from serve.frontend import ChatTemplate
from serve.handler import serve
from serve.service import Service
from serve.tests.test_looped_alias import WORKER as LOOP_WORKER
from serve.util.text import ByteTokenizer

ADAPTERS = {"ucen": {"kind": "ucen"}, "multilingual": {"kind": "lora", "path": "m"}, "cyber": {"kind": "lora", "path": "c"}}
ALIASES = {"q-base": [], "q-multi": ["multilingual"], "q-uncen": ["ucen"], "q-both": ["ucen", "multilingual", "cyber"],
           "q-pf": {"adapters": ["multilingual"], "prefill": "base"},
           "q-pf-both": {"adapters": ["ucen", "multilingual"], "prefill": "base"},
           "q-pf-ucen": {"adapters": ["ucen", "multilingual"], "prefill": "ucen"},
           "q-pf-u": {"adapters": ["ucen"], "prefill": "base"},
           "q-pf-hidden": {"adapters": ["multilingual"], "prefill": "base", "hidden": True}}
PLAN = lora.parse_plan(ADAPTERS, ALIASES)
KV = {"multilingual": True, "cyber": False}
INFO = {"ucen": 1, "lora": "multilingual:r,cyber:r", "pfbase": 1}


class Config(unittest.TestCase):
    def test_prefill_is_parsed_and_absent_means_none(self):
        self.assertEqual([PLAN.aliases[n].prefill for n in ("q-base", "q-multi", "q-pf", "q-pf-ucen")], ["", "", "base", "ucen"])

    def test_refusals(self):
        for aliases, word in (({"a": {"adapters": ["multilingual"], "prefill": "lora"}}, "prefill"),
                              ({"a": {"adapters": ["multilingual"], "prefill": True}}, "prefill"),
                              ({"a": {"adapters": [], "prefill": "base"}}, "no adapter"),
                              ({"a": {"adapters": ["multilingual"], "prefill": "ucen"}}, "no ucen adapter"),
                              ({"a": {"adapters": ["ucen"], "prefill": "ucen"}}, "no lora adapter"),
                              ({"a": {"adapters": ["multilingual"], "prefil": "base"}}, "aliases.a")):
            with self.subTest(aliases=aliases), self.assertRaises(lora.AdapterError) as failure:
                lora.parse_plan(ADAPTERS, aliases)
            self.assertIn(word, str(failure.exception))


class Variants(unittest.TestCase):
    def test_pfbase_bits_and_the_conversation_set(self):
        v = lora.variants(PLAN, INFO, KV, True)
        for name, pfbase, kv in (("q-base", 0, ()), ("q-multi", 0, ("multilingual",)), ("q-uncen", 0, ("ucen",)),
                                 ("q-both", 0, ("multilingual", "ucen")),
                                 ("q-pf", 1, ()), ("q-pf-both", 3, ()), ("q-pf-ucen", 1, ("ucen",)), ("q-pf-u", 2, ())):
            with self.subTest(name=name):
                self.assertIsNone(v[name].refused)
                self.assertEqual((v[name].pfbase, v[name].kv), (pfbase, kv))
        self.assertEqual((v["q-pf"].lora, v["q-pf"].ucen), (v["q-multi"].lora, False))      # it still decodes with them
        self.assertEqual((v["q-pf-ucen"].lora, v["q-pf-ucen"].ucen), (v["q-multi"].lora, True))

    def test_an_engine_without_pfbase_refuses_them_once_it_has_reported(self):
        for info in ({**INFO, "pfbase": 0}, {k: x for k, x in INFO.items() if k != "pfbase"}):
            v = lora.variants(PLAN, info, KV, True)
            for name in ("q-pf", "q-pf-both", "q-pf-ucen", "q-pf-u"):
                self.assertIn("does not read prompts apart from the decode adapters", v[name].refused)
            self.assertIsNone(v["q-multi"].refused)
        v = lora.variants(PLAN, {}, KV, True)                     # before INFO: taken as served
        self.assertIsNone(v["q-pf"].refused)
        self.assertEqual(v["q-pf"].pfbase, 1)
        self.assertTrue(lora.pfbase_info(INFO))
        self.assertFalse(lora.pfbase_info({"pfbase": "1"}))

    def test_no_looped_run_and_long_keeps_pfbase(self):
        v = lora.variants(PLAN, {**INFO, "loop": 3, "rope_context_profiles": 1}, KV, True, 3)
        self.assertIn("no looped run", v["q-pf:looped"].refused)
        self.assertIn("no looped run", v["q-pf-512k:looped"].refused)
        self.assertIsNone(v["q-multi:looped"].refused)
        self.assertIsNone(v["q-pf-512k"].refused)
        self.assertEqual((v["q-pf-512k"].pfbase, v["q-pf-512k"].rope, v["q-pf-512k"].kv), (1, 1, ()))
        self.assertNotIn("q-pf-hidden:looped", v)
        self.assertNotIn("q-pf-hidden-512k", v)


class Request(unittest.TestCase):
    def test_request_adapter_names_pfbase_only_when_it_is_set(self):
        e = ProcessEngine.__new__(ProcessEngine)
        e.info, e.max_context = dict(INFO), 262144
        template = ChatTemplate.from_file(Path(__file__).resolve().parents[1] / "chat_template.jinja")
        svc = Service(e, ByteTokenizer(), template, model_name="q-base")
        svc.lora_plan, svc.lora_kv = PLAN, KV
        for name, words in (("q-multi", {"lora": 1}), ("q-pf", {"lora": 1, "pfbase": 1}),
                            ("q-pf-both", {"ucen": True, "lora": 1, "pfbase": 3}), ("q-pf-ucen", {"ucen": True, "lora": 1, "pfbase": 1}),
                            ("q-pf-u", {"ucen": True, "pfbase": 2}), ("q-base", {})):
            with self.subTest(name=name):
                svc.request_ctx.model = name
                self.assertEqual(svc.request_adapter(), words)

    def test_the_engine_refuses_pfbase_before_it_reports_it(self):
        e = ProcessEngine.__new__(ProcessEngine)
        e.info = {}
        e.alive = lambda: True
        with self.assertRaises(Exception) as failure:
            list(e._generate_once([1], 4, {}, __import__("threading").Event(), None, None, None, False, pfbase=1))
        self.assertIn("does not read prompts apart", str(failure.exception))


# the loop test's worker, which also reports INFO pfbase=1 (unless --no-pfbase), lora_kv and ucen
WORKER = LOOP_WORKER.replace('print("INFO lora=multilingual:r", flush=True)', '''print("INFO lora=multilingual:r", flush=True)
print("INFO lora_kv=1", flush=True)
if "--ucen-artifact" in args:
    print("INFO ucen=1", flush=True)
if "--no-pfbase" not in args:
    print("INFO pfbase=1", flush=True)''')
WPLAN = lora.parse_plan(
    {"ucen": {"kind": "ucen"}, "multilingual": {"kind": "lora", "path": "m"}},
    {"q-base": [], "q-multi": ["multilingual"], "q-pf": {"adapters": ["multilingual"], "prefill": "base"},
     "q-pf-ucen": {"adapters": ["ucen", "multilingual"], "prefill": "ucen"},
     "q-pf-both": {"adapters": ["ucen", "multilingual"], "prefill": "base"}, "q-uncen": ["ucen"]})


class Wire(unittest.TestCase):
    def serve(self, *extra):
        tmp = Path(self.enterContext(tempfile.TemporaryDirectory()))
        script = tmp / "worker.py"
        script.write_text(f"#!{sys.executable}\n" + WORKER, encoding="utf-8")
        script.chmod(0o700)
        self.log = tmp / "wire.log"
        self.engine = ProcessEngine(str(script), ["--max-running", "2", "--log", str(self.log), "--continuous",
                                                  "--share-head", "--multi", "1", "--no-loop", *extra])
        self.addCleanup(self.engine.unload)
        template = ChatTemplate.from_file(Path(__file__).resolve().parents[1] / "chat_template.jinja")
        svc = Service(self.engine, ByteTokenizer(), template, model_name="q-base")
        svc.lora_plan, svc.lora_kv, svc.loop_depth = WPLAN, {"multilingual": True}, 0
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
            return json.load(response)["choices"][0]["text"]

    def models(self):
        with urllib.request.urlopen(self.url + "/models", timeout=10) as response:
            return {row["id"] for row in json.load(response)["data"]}

    def events(self):
        return [line.split() for line in self.log.read_text().splitlines()]

    def test_the_wire_carries_pfbase_after_lora_and_the_partition_is_the_base_one(self):
        self.serve()
        self.assertEqual(self.models(), {"q-base", "q-multi", "q-pf"})        # no loop: no looped names; no ucen artifact: none
        prompt = "same LONGREPLY prompt"
        self.assertTrue(self.complete("q-multi", prompt).startswith("ok,"))
        plain = [e for e in self.events() if e[0] == "CMD"]
        self.assertTrue(plain and not any("pfbase=1" in e for e in plain), plain)          # a plain alias sends nothing new
        self.assertEqual(set(self.engine.slot_owner.values()), {(False, 1, False, "same")})   # its adapters' own conversation
        self.assertTrue(self.complete("q-pf", prompt).startswith("ok,"))
        pf = [e for e in self.events() if e[0] == "CMD"][len(plain):]
        self.assertEqual(len(pf), len(plain))
        self.assertTrue(all(e[-2:] == ["lora=1", "pfbase=1"] for e in pf), pf)             # pfbase right after lora=<hex>
        self.assertEqual([e[:-1] for e in pf], plain)
        match = [e for e in self.events() if e[0] == "MATCH"]
        self.assertEqual([e[1:-1] for e in match], [["lora=1"], ["lora=1", "pfbase=1"]])   # PMATCH: the same keys
        self.assertIn("same", self.engine.slot_owner.values())                            # the plain base partition, not the lora one
        self.assertEqual(len(set(self.engine.slot_owner.values())), 2)

    def test_the_ucen_bit_leaves_the_partition_too(self):
        self.serve("--ucen-artifact", "u.bin")
        self.assertEqual(self.models(), {"q-base", "q-multi", "q-pf", "q-uncen", "q-pf-ucen", "q-pf-both"})
        prompt = "same LONGREPLY prompt"
        for name, owner in (("q-base", (False, 0, False, "same")), ("q-pf", (False, 0, False, "same")),
                            ("q-pf-both", (False, 0, False, "same")), ("q-uncen", (True, 0, False, "same")),
                            ("q-pf-ucen", (True, 0, False, "same")), ("q-multi", (False, 1, False, "same"))):
            with self.subTest(name=name):
                self.engine.slot_owner.clear()
                self.complete(name, prompt)
                self.assertEqual(set(self.engine.slot_owner.values()), {owner})
        cmds = [e for e in self.events() if e[0] == "CMD"]
        self.assertTrue(any(e[-3:] == ["ucen=1", "lora=1", "pfbase=1"] for e in cmds), cmds)    # q-pf-ucen
        self.assertTrue(any(e[-3:] == ["ucen=1", "lora=1", "pfbase=3"] for e in cmds), cmds)    # q-pf-both

    def test_an_engine_without_pfbase_refuses_the_alias(self):
        self.serve("--no-pfbase")
        self.assertEqual(self.models(), {"q-base", "q-multi"})
        with self.assertRaises(urllib.error.HTTPError) as failure:
            self.complete("q-pf", "hi")
        body = json.load(failure.exception)
        failure.exception.close()
        self.assertEqual((failure.exception.code, body["error"]["code"]), (400, "model_not_available"))
        self.assertIn("does not read prompts apart from the decode adapters", body["error"]["message"])
        self.assertFalse([e for e in self.events() if e[0] == "CMD" and "pfbase=1" in e])


if __name__ == "__main__":
    unittest.main()
