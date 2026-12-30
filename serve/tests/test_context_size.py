"""The context size of an alias (`defaults.context`, serve/context_size.py): what is accepted, what an engine can follow, what a request
of the alias may hold, and what goes to the engine. No GPU, weights or engine: a scripted worker speaks the engine's protocol."""
import json
import sys
import tempfile
import unittest
import urllib.error
import urllib.request
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

from serve import context_size as cs
from serve.engine import lora
from serve.engine.mock import MockEngine
from serve.engine.process import ProcessEngine
from serve.engine.process_batch import profile_words
from serve.frontend import ChatTemplate
from serve.handler import serve
from serve.prompt import CTX_SLACK, PromptText
from serve.service import Service
from serve.tests.test_looped_alias import WORKER
from serve.util.text import ByteTokenizer

K64, K128, K256, K512, M1 = cs.SIZES
ALIASES = {"q": None, "small": {"size": K64}, "half": {"size": K512, "rope": 2}, "full": {"size": M1}, "far": {"size": M1, "rope": 4},
           "endless": {"size": "infinity", "base": K256}, "endless-far": {"size": "infinity", "base": K512, "rope": 2}}
PLAN = lora.parse_plan({}, {n: {"adapters": [], "defaults": {"context": c} if c else {}} for n, c in ALIASES.items()})
WIDE = {"rope_context_profiles": 2, "rope_ctx": f"{M1},{K512},{M1}"}
TEMPLATE = Path(__file__).resolve().parents[1] / "chat_template.jinja"


def engine(info=(), ctx=M1, **kw):
    return SimpleNamespace(info=dict(info), max_context=ctx, **kw)


class Setting(unittest.TestCase):
    def test_every_allowed_pair_and_no_other(self):
        allowed = {(s, None, r) for s in (K64, K128, K256) for r in (0,)} | {(K512, None, 0), (K512, None, 2), (M1, None, 0), (M1, None, 4)} \
            | {("infinity", K256, 0), ("infinity", K512, 0), ("infinity", K512, 2)}
        for size in (*cs.SIZES, "infinity", 100000, "1M", True, None):
            for base in (None, K256, K512, K128, M1):
                for rope in (0, 2, 4, 1, True, "2"):
                    spec = {"size": size, "rope": rope, **({"base": base} if base else {})}
                    with self.subTest(spec=spec):
                        if type(rope) is int and type(size) is not bool and (size, base, rope) in allowed:
                            cs.check(spec)
                        else:
                            self.assertRaisesRegex(ValueError, r"^context\.(size|base|rope): ", cs.check, spec)
        cs.check({"size": M1})                                                  # rope may be left out
        for wrong in ({}, {"size": K64, "more": 1}, [K64], K64, None):
            self.assertRaisesRegex(ValueError, "^context", cs.check, wrong)

    def test_an_alias_with_a_wrong_one_is_refused_by_name(self):
        with self.assertRaisesRegex(lora.AdapterError, r"^aliases\.q\.defaults\.context\.rope: only 0 with 65536 tokens$"):
            lora.parse_plan({}, {"q": {"adapters": [], "defaults": {"context": {"size": K64, "rope": 2}}}})

    def test_what_each_engine_can_follow(self):
        for e, cells, choices in (
                (engine(WIDE), (M1, K512, M1), {"max": M1, "rope": [0, 2, 4], "infinity": True}),
                (engine({**WIDE, "rope_ctx": f"{K512},{K512},{K512}"}, K512), (K512,) * 3, {"max": K512, "rope": [0, 2], "infinity": True}),
                (engine({"engine": "1"}, K512), (K512,), {"max": K512, "rope": [0], "infinity": True}),
                (engine({"rope_context_profiles": 1, "rope_ctx": f"{K256},{K512}"}, K512), (K256, K512), {"max": K256, "rope": [0], "infinity": True}),
                (engine({}, K128), (K128,), {"max": K128, "rope": [0], "infinity": False}),
                (engine({}, 0), (0,), {"max": 0, "rope": [0], "infinity": False}),
                (engine({}, 0, configured_ctx=M1, rope_given=2), (M1,) * 3, {"max": M1, "rope": [0, 2, 4], "infinity": True})):
            with self.subTest(cells=cells):
                self.assertEqual(cs.cells(e), cells)
                self.assertEqual(cs.choices(cells, True), choices)
                self.assertFalse(cs.choices(cells, False)["infinity"])            # nothing there that folds

    def test_a_starting_engine_is_taken_by_what_it_is_started_with(self):
        """Its INFO facts come one by one: an alias is not refused in between."""
        e = engine({"engine": "1"}, 0, known_ctx=M1, rope_given=2)
        self.assertEqual(cs.cells(e), (M1,) * 3)
        e.max_context = M1
        self.assertEqual(cs.cells(e), (M1,))                                    # it is up and reported none

    def test_the_reasons(self):
        self.assertIsNone(cs.refusal(ALIASES["far"], (0,)))                     # not known yet
        self.assertIsNone(cs.refusal(None, (K64,)))
        self.assertIn("rope_context_profiles=2", cs.refusal(ALIASES["half"], (K512, K512)))
        self.assertIn(f"{M1} tokens do not fit the engine's context of {K512}", cs.refusal(ALIASES["full"], (K512,)))
        self.assertIn("with this RoPE", cs.refusal(ALIASES["far"], (M1, K512, K512)))


class Aliases(unittest.TestCase):
    def service(self, info, ctx=M1, plan=PLAN):
        e = ProcessEngine.__new__(ProcessEngine)
        e.info, e.max_context = dict(info), ctx
        svc = Service(e, ByteTokenizer(), ChatTemplate.from_file(TEMPLATE), model_name="q")
        svc.lora_plan = plan
        return svc

    def test_what_a_request_may_hold_and_the_engine_word(self):
        svc = self.service(WIDE)
        want = {"q": (K512, 0, K512), "small": (K64, 0, K64), "half": (K512, 1, K512), "full": (M1, 0, M1), "far": (M1, 2, M1),
                "endless": (K256, 0, 10_000_000), "endless-far": (K512, 1, 10_000_000)}
        for name, (cells, profile, length) in want.items():
            with self.subTest(name=name):
                svc.request_ctx.model = name
                self.assertEqual(svc.request_context(), cells)
                self.assertEqual(svc.request_adapter(), {"rope": profile} if profile else {})
                self.assertEqual(svc.context_entry(svc.variants()[name]), {"meta": {"n_ctx": cells}, "context_length": length})
                self.assertNotIn("context", svc.with_defaults({}) or {})

    def test_an_engine_that_cannot_refuses_the_alias_and_no_other(self):
        v = self.service({"engine": "1"}, K512).variants()
        self.assertEqual({n for n in ALIASES if v[n].refused}, {"half", "full", "far", "endless-far"})
        self.assertTrue(v["half"].refused.startswith("defaults.context.rope: "))
        self.assertIsNotNone(v["full:looped"].refused)

    def test_a_smaller_engine_caps_the_default(self):
        svc = self.service({}, K256)
        svc.request_ctx.model = "q"
        self.assertEqual(svc.request_context(), K256)
        self.assertEqual(self.service({}, 0).request_context(), 0)              # nothing known: the prompt waits for the engine

    def test_a_model_without_aliases_keeps_the_engines_context(self):
        self.assertEqual(self.service({}, plan=None).request_context(), M1)

    def test_the_512k_names_keep_their_own_context(self):
        svc = self.service({"rope_context_profiles": 1, "rope_ctx": f"{K256},{K512}"}, K512,
                           lora.parse_plan({}, {"q": [], "small": {"adapters": [], "defaults": {"context": {"size": K64}}}, "full": {"adapters": [], "defaults": {"context": {"size": M1}}}}))
        for name, cells, profile in (("q", K256, 0), ("q-512k", K512, 1), ("small", K64, 0), ("small-512k", K512, 1)):
            with self.subTest(name=name):
                svc.request_ctx.model = name
                self.assertEqual((svc.request_context(), svc.request_adapter().get("rope", 0)), (cells, profile))
        v = svc.variants()
        self.assertIsNotNone(v["full"].refused)
        self.assertIsNone(v["full-512k"].refused)

    def test_a_decision_may_name_an_alias_with_a_stretched_rope(self):
        svc = self.service({"rope_context_profiles": 1, "rope_ctx": f"{K256},{K512}"}, K512, lora.parse_plan({}, {"q": []}))
        served = lambda svc: {n for n, v in svc.decision_aliases().items() if v.refused is None}
        self.assertEqual(served(svc), {"q"})                                    # the `-512k` form is none
        self.assertEqual(served(self.service(WIDE)), set(ALIASES))

    def test_each_profile_has_its_own_words(self):
        self.assertEqual([profile_words(False, 0, (), "", False, r) for r in (0, 1, 2)], ["", " rope_profile=1", " rope_profile=2"])


class Limit(unittest.TestCase):
    def test_a_text_prompt_is_settled_in_the_aliass_context_and_counted_by_the_engine(self):
        tok = ByteTokenizer()
        p = PromptText(tok, "a" * 900, clip=True)
        self.assertEqual(p.limit(5000, 1000), 1000 - CTX_SLACK - 900)
        self.assertIsNone(p.n)
        with patch.object(tok, "encode") as encode:                             # its bytes fit: not even counted
            self.assertEqual(PromptText(tok, "a" * 900).limit(50, 1000), 50)
        encode.assert_not_called()
        with self.assertRaisesRegex(ValueError, r"prompt \(900 tokens\) \+ max tokens \(500\) exceeds the context \(1000\)"):
            PromptText(tok, "a" * 900).limit(500, 1000)
        with self.assertRaisesRegex(ValueError, r"leaves no room to answer in the context \(1000\)"):
            PromptText(tok, "a" * 1000, clip=True).limit(500, 1000)


class Http(unittest.TestCase):
    """Through the server and the engine's protocol: an engine of 1M cells with both stretched profiles."""
    INFO = f"rope_context_profiles=2 rope_ctx={M1},{K512},{M1}"

    def setUp(self):
        tmp = Path(self.enterContext(tempfile.TemporaryDirectory()))
        script = tmp / "worker.py"
        worker = WORKER.replace('print("INFO lora=multilingual:r", flush=True)', f'print("INFO {self.INFO}", flush=True)').replace("prefix else 32", "prefix else 65536")   # it reads fast
        script.write_text(f"#!{sys.executable}\n" + worker, encoding="utf-8")
        script.chmod(0o700)
        self.log = tmp / "wire.log"
        self.engine = ProcessEngine(str(script), ["--max-running", "2", "--log", str(self.log), "--continuous", "--share-head", "--multi", "1",
                                                  "--no-loop", "--ready", str(M1)])
        self.addCleanup(self.engine.unload)
        self.svc = Service(self.engine, ByteTokenizer(), ChatTemplate.from_file(TEMPLATE), model_name="q")
        self.svc.lora_plan = PLAN
        with patch("serve.router.Router.start_telemetry"):
            httpd = serve(self.svc, port=0)
        self.addCleanup(httpd.server_close)
        self.addCleanup(httpd.shutdown)
        self.url = f"http://127.0.0.1:{httpd.server_address[1]}"

    def ask(self, path, body=None):
        req = urllib.request.Request(self.url + path, None if body is None else json.dumps(body).encode(), {"Content-Type": "application/json", "X-Session-ID": "same"})
        try:
            with urllib.request.urlopen(req, timeout=30) as r:
                return r.status, json.load(r)
        except urllib.error.HTTPError as e:
            with e:
                return e.code, json.load(e)

    def chat(self, model, tokens, **more):
        return self.ask("/v1/chat/completions", {"model": model, "messages": [{"role": "user", "content": "x" * tokens}],
                                                 "chat_template_kwargs": {"enable_thinking": False}, **more})

    def commands(self):
        return [line.split()[1:] for line in self.log.read_text().splitlines() if line.startswith("CMD ")]

    def test_the_lists_say_each_aliass_context(self):
        rows = {r["id"]: r for r in self.ask("/v1/models")[1]["data"]}
        self.assertEqual({n: rows[n]["context_length"] for n in ALIASES},
                         {"q": K512, "small": K64, "half": K512, "full": M1, "far": M1, "endless": 10_000_000, "endless-far": 10_000_000})
        self.assertEqual(rows["endless"]["meta"]["n_ctx"], K256)
        for name, cells in (("small", K64), ("q", K512)):
            self.assertEqual(self.ask(f"/props?model={name}")[1]["default_generation_settings"]["n_ctx"], cells)

    def test_a_prompt_over_the_aliass_context_is_the_known_400_and_never_sent(self):
        for more, detail in (({}, "leaves no room to answer"), ({"max_tokens": 16}, "+ max tokens (16)"), ({"max_tokens": 16, "stream": True}, "+ max tokens (16)")):
            code, body = self.chat("small", K64, **more)
            self.assertEqual(code, 400, body)
            self.assertIn("exceeds the context window", body["error"]["message"])
            self.assertIn(detail, body["error"]["message"])
            self.assertIn(f"({K64})", body["error"]["message"])
        code, body = self.ask("/v1/completions", {"model": "small", "prompt": "x" * K64, "max_tokens": 16})
        self.assertEqual(code, 400, body)
        self.assertIn("exceeds the context window", body["error"]["message"])
        self.assertEqual(self.commands(), [])
        self.assertEqual(self.chat("q", K64, max_tokens=16)[0], 200)            # the same prompt where there is room

    def test_the_answer_is_cut_to_the_aliass_room_and_the_slot_says_its_context(self):
        code, body = self.chat("small", K64 - 1000)                             # no max_tokens: the rest of the context
        self.assertEqual(code, 200, body)
        used = body["usage"]["prompt_tokens"]
        sent = [int(w) for c in self.commands() for w in c if w.isdigit()]
        self.assertTrue(sent)
        self.assertLessEqual(max(n for n in sent if n < M1), K64 - CTX_SLACK - used)
        self.assertEqual(self.svc.history[-1]["n_ctx"], K64)

    def test_the_profile_goes_with_every_command_and_keeps_its_slot(self):
        for name, word in (("q", None), ("half", "rope_profile=1"), ("far", "rope_profile=2")):
            before = len(self.commands())
            self.assertEqual(self.chat(name, 200, max_tokens=8)[0], 200)
            new = self.commands()[before:]
            self.assertTrue(new)
            self.assertEqual({next((w for w in c if w.startswith("rope_profile=")), None) for c in new}, {word}, new)

    def test_an_alias_the_engine_cannot_run_is_named_with_the_reason(self):
        self.engine.info = {**self.engine.info, "rope_context_profiles": 0}
        code, body = self.chat("half", 10)
        self.assertEqual(code, 400, body)
        self.assertIn("defaults.context.rope: the engine runs without the stretched RoPE x2", body["error"]["message"])
        self.assertNotIn("half", {r["id"] for r in self.ask("/v1/models")[1]["data"]})


class Decide(unittest.TestCase):
    def test_a_decision_leaves_the_rope_out_and_keeps_the_aliass_size(self):
        svc = Service(MockEngine(ByteTokenizer(), "ok", max_context=M1), ByteTokenizer(), ChatTemplate.from_file(TEMPLATE), model_name="q")
        svc.engine.info, svc.lora_plan = dict(WIDE), PLAN
        seen = {}

        def prepare(*_a, **_k):
            seen["room"] = svc.request_context()
            raise RuntimeError("enough")
        with patch.object(svc, "prepare", prepare), self.assertRaisesRegex(RuntimeError, "enough"):
            svc.decide(SimpleNamespace(system="s", rest="r", ids=[1], mark=False), [], SimpleNamespace(is_set=lambda: False), None, {"rope": 1}, "small", "/v1/systemone")
        self.assertEqual(seen["room"], K64)
        self.assertEqual(svc.request_context(), K512)                           # the thread's own request is as it was


if __name__ == "__main__":
    unittest.main()
