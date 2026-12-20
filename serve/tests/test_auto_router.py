"""The `auto` alias (serve/auto_route.py): the `router` config, the variants it makes, the request view, the in-process decision
that picks the alias a request runs as (its adapters, pfbase, books, metrics), and every way the router falls back to its
default. A scripted engine answers the decisions; no GPU, weights or HTTP hop."""
import json
import tempfile
import time
import unittest
import urllib.error
import urllib.request
from pathlib import Path
from unittest.mock import patch

from serve import auto_route
from serve.api import systemone as s1
from serve.config import build_parser, load_config_file
from serve.engine import lora
from serve.engine.mock import MockEngine
from serve.frontend import ChatTemplate
from serve.handler import serve
from serve.service import Service
from serve.tests.test_systemone import FakeEngine, LabelTok, letter_of

TEMPLATE = Path(__file__).resolve().parents[1] / "chat_template.jinja"
ADAPTERS = {"ucen": {"kind": "ucen"}, "d15": {"kind": "lora", "path": "d"}, "multilingual": {"kind": "lora", "path": "m"},
            "antislop": {"kind": "lora", "path": "a"}, "pi-agent": {"kind": "lora", "path": "p"}}
CHOICES = [["q-base", "general chat; the default"], ["q-auto-agent", "coding and tool work"],
           ["q-auto-writer", "creative writing"], ["q-auto-multi", "Asian languages"]]
UNCEN_CHOICES = [["q-uncen", "general chat; the default"], ["q-auto-uncen-agent", "coding and tool work"],
                 ["q-auto-uncen-writer", "creative writing"]]
ALIASES = {"q-base": [], "q-uncen": ["ucen"],
           "qwen4-decision-system15": {"adapters": ["d15"], "hidden": True},
           "q-auto-agent": {"adapters": ["pi-agent"], "prefill": "base", "hidden": True},
           "q-auto-writer": {"adapters": ["antislop", "multilingual"], "prefill": "base", "hidden": True},
           "q-auto-multi": {"adapters": ["multilingual"], "prefill": "base", "hidden": True},
           "q-auto-uncen-agent": {"adapters": ["ucen", "pi-agent"], "prefill": "ucen", "hidden": True},
           "q-auto-uncen-writer": {"adapters": ["ucen", "antislop", "multilingual"], "prefill": "ucen", "hidden": True},
           "auto": {"router": {"arm": "system-1.5", "choices": CHOICES}},
           "auto-uncen": {"router": {"arm": "system-1.5", "choices": UNCEN_CHOICES, "threshold": 0.5, "timeout_s": 2}}}
PLAN = lora.parse_plan(ADAPTERS, ALIASES)
PLAN_CACHE = lora.parse_plan(ADAPTERS, {**ALIASES, "auto": {"router": {"arm": "system-1.5", "choices": CHOICES, "cache": True}}})
BLOCK = {"default": "system-1.5", "max_slots": 2, "arms": {
    "system-1.5": {"alias": "qwen4-decision-system15", "calibration": {"temperature_choice": 1.0}}}}
INFO = {"text_prompt": 1, "lora": "d15:r,multilingual:r,antislop:r,pi-agent:r", "pfbase": 1, "ucen": 1}
# the lora mask bits: the engine's order is the declared order of the lora adapters
BIT = {n: 1 << i for i, n in enumerate(a.name for a in PLAN.loras)}


class Config(unittest.TestCase):
    def broken(self, router, why):
        with self.assertRaisesRegex(lora.AdapterError, why):
            lora.parse_plan(ADAPTERS, {"q-base": [], "q-x": [], "auto": {"router": router}})

    def test_the_router_form(self):
        r = PLAN.aliases["auto"].route
        self.assertEqual((r.arm, r.threshold, r.timeout_s, r.choices[0]), ("system-1.5", 0.35, 3.0, tuple(CHOICES[0])))
        u = PLAN.aliases["auto-uncen"].route
        self.assertEqual((u.threshold, u.timeout_s), (0.5, 2.0))
        self.assertIsNone(PLAN.aliases["q-base"].route)

    def test_refusals(self):
        two = [["q-base", "a"], ["q-x", "b"]]
        self.broken("x", "router: an object")
        self.broken({"choices": two}, "arm")
        self.broken({"arm": "a", "choices": two[:1]}, "choices: 2 to 26")
        self.broken({"arm": "a", "choices": [["q-base", "a"], ["q-base", "b"]]}, "named twice")
        self.broken({"arm": "a", "choices": [["q-base", "a"], ["q-x"]]}, "each is")
        self.broken({"arm": "a", "choices": [["q-base", "a"], ["q-x", "x" * 401]]}, "each is")
        self.broken({"arm": "a", "choices": two, "threshold": 1.5}, "threshold")
        self.broken({"arm": "a", "choices": two, "timeout_s": 0}, "timeout_s")
        self.broken({"arm": "a", "choices": two, "knob": 1}, "an object of")
        self.broken({"arm": "a", "choices": [["q-base", "a"], ["nope", "b"]]}, "no alias 'nope'")
        self.broken({"arm": "a", "choices": [["q-base", "a"], ["auto", "b"]]}, "router alias or itself")
        with self.assertRaisesRegex(lora.AdapterError, "no adapters, prefill or hidden"):
            lora.parse_plan(ADAPTERS, {"q-base": [], "q-x": [], "auto": {"router": {"arm": "a", "choices": [["q-base", "a"], ["q-x", "b"]]},
                                                                           "adapters": []}})

    def test_the_arm_must_be_one_of_the_entry_s_decisions(self):
        with tempfile.TemporaryDirectory() as tmp:
            cfg = Path(tmp) / "serve.json"
            entry = {"model": "m.basalt", "alias": "q-base", "adapters": ADAPTERS, "aliases": ALIASES, "decisions": BLOCK}
            cfg.write_text(json.dumps({"version": 2, "models": [entry]}))
            self.assertEqual(load_config_file(str(cfg), build_parser()).models[0].lora.aliases["auto"].route.arm, "system-1.5")
            entry["aliases"] = {**ALIASES, "auto": {"router": {"arm": "ghost", "choices": CHOICES}}}
            cfg.write_text(json.dumps({"version": 2, "models": [entry]}))
            with self.assertRaisesRegex(ValueError, r"aliases\.auto\.router\.arm: 'ghost' is not an arm"):
                load_config_file(str(cfg), build_parser())
            del entry["decisions"]
            cfg.write_text(json.dumps({"version": 2, "models": [entry]}))
            with self.assertRaisesRegex(ValueError, r"aliases\.auto\.router\.arm"):
                load_config_file(str(cfg), build_parser())


class Variants(unittest.TestCase):
    def test_an_auto_alias_is_a_plain_base_variant_without_looped_or_long(self):
        v = lora.variants(PLAN, {**INFO, "loop": 3, "rope_context_profiles": 1}, {"multilingual": True}, True, 3)
        auto = v["auto"]
        self.assertIsNone(auto.refused)
        self.assertEqual((auto.adapters, auto.ucen, auto.lora, auto.pfbase, auto.kv, auto.hidden), ((), False, 0, 0, (), False))
        self.assertIs(auto.route, PLAN.aliases["auto"].route)
        self.assertFalse([n for n in v if n.startswith("auto") and n not in ("auto", "auto-uncen")])
        self.assertIsNone(v["auto-uncen"].refused)

    def test_the_uncen_choices_read_with_ucen(self):
        v = lora.variants(PLAN, INFO, {"multilingual": True}, True)
        self.assertEqual((v["q-uncen"].pfbase, v["q-uncen"].ucen), (0, True))
        for name in ("q-auto-uncen-agent", "q-auto-uncen-writer"):
            self.assertEqual((v[name].pfbase, v[name].ucen, v[name].kv), (1, True, ("ucen",)))     # the lora adapters decode only
        for name in ("q-auto-agent", "q-auto-writer", "q-auto-multi"):
            self.assertEqual((v[name].pfbase, v[name].kv), (1, ()))

    def test_refused_while_a_choice_is(self):
        v = lora.variants(PLAN, {**INFO, "pfbase": 0}, {}, True)
        self.assertIn("the choice alias 'q-auto-agent'", v["auto"].refused)
        self.assertIn("does not read prompts apart", v["auto"].refused)
        v = lora.variants(PLAN, INFO, {}, False)                    # no ucen artifact: q-uncen is not served
        self.assertIsNone(v["auto"].refused)
        self.assertIn("'q-uncen'", v["auto-uncen"].refused)


class View(unittest.TestCase):
    def test_the_view_is_short(self):
        tools = [{"name": f"t{i}"} for i in range(5)]
        v = auto_route.view([{"role": "system", "content": "sys"}, {"role": "user", "content": "first"},
                             {"role": "assistant", "content": "ok"}, {"role": "user", "content": "fix the bug in main.py please, it fails on empty input"}], tools)
        self.assertEqual(v, "tools: t0, t1, t2 (+2)\nUser:\n<<<\nfix the bug in main.py please, it fails on empty input\n>>>")
        self.assertEqual(auto_route.view([{"role": "user", "content": "hi there, how are you today?"}], None),
                         "tools: none\nUser:\n<<<\nhi there, how are you today?\n>>>")

    def test_images_tool_results_cut_and_short_messages(self):
        v = auto_route.view([{"role": "user", "content": [{"type": "text", "text": "Xin chào các bạn, hôm nay thế nào?"},
                                                           {"type": "image_url", "image_url": {"url": "x"}}]}], None)
        self.assertIn("images: 1", v)
        self.assertIn("Xin chào các bạn", v)
        v = auto_route.view([{"role": "user", "content": "first"}, {"role": "assistant", "content": "x\ny"},
                             {"role": "user", "content": "run it"}, {"role": "assistant", "content": ""},
                             {"role": "tool", "content": "done"}], [{"name": "bash"}])
        self.assertIn("the latest message is a tool result to answer", v)
        self.assertIn("the assistant's previous answer began: x y", v)
        v = auto_route.view([{"role": "user", "content": "a" * 5000}], None)
        self.assertIn("a" * 400 + "\n[...]\n" + "a" * 200, v)
        self.assertNotIn("a" * 401, v.replace("[...]", " ").split("\n")[3])
        self.assertLess(len(v), 700)

    def test_the_question_lists_the_choices_in_order(self):
        q = auto_route.question(PLAN.aliases["auto"].route)[0]
        self.assertEqual((q.type, q.keys, q.texts, q.compact), ("choice", [c[0] for c in CHOICES], [c[1] for c in CHOICES], False))
        self.assertIn("Options:\nA: general chat; the default", s1.render(q))

    def test_with_cache_the_task_and_options_are_the_system_text(self):
        route = PLAN_CACHE.aliases["auto"].route
        self.assertTrue(route.cache)
        self.assertFalse(PLAN.aliases["auto"].route.cache)
        system = auto_route.system_text(route)
        self.assertTrue(system.startswith(s1.SYSTEM["choice"] + "\n\nTask: " + auto_route.TASK))
        self.assertTrue(system.endswith("\nA: general chat; the default\nB: coding and tool work\nC: creative writing\nD: Asian languages"))
        q = auto_route.question(route)[0]
        self.assertTrue(q.compact)
        self.assertEqual(s1.render(q), "Answer (single letter A-D):")
        self.assertNotIn("Task", s1.render(q))
        with self.assertRaisesRegex(lora.AdapterError, "cache: true or false"):
            lora.parse_plan(ADAPTERS, {"q-base": [], "q-x": [], "auto": {"router": {"arm": "a", "choices": CHOICES[:2], "cache": 1}}})


class RouterEngine(FakeEngine):
    """Answers decisions like FakeEngine (`pick` chooses the letter) and the chat itself with the mock engine's script;
    `chats` records the adapter words of each chat request, `order` what ran first."""

    def __init__(self, *a, **kw):
        super().__init__(*a, **kw)
        self.chats, self.order = [], []
        self.info = {**INFO}

    def generate(self, ids, max_new, sampling, cancel, embeddings=None, session=None, **kw):
        if "_lpids" in sampling:
            self.order.append("decision")
            yield from super().generate(ids, max_new, sampling, cancel, embeddings, session, **kw)
            return
        self.order.append("chat")
        self.chats.append({k: v for k, v in kw.items() if k in ("ucen", "lora", "loop", "rope", "pfbase")})
        yield from MockEngine.generate(self, ids, max_new, sampling, cancel, embeddings, session)


def prefer(letter):
    return lambda ids: {i: -0.1 if letter_of(i) == letter else -4.0 for i in ids}


class Http(unittest.TestCase):
    def start(self, block=BLOCK, delay=0.0, info=None, plan=PLAN):
        self.engine = RouterEngine(LabelTok(), delay=delay)
        if info:
            self.engine.info = {**INFO, **info}
        self.svc = Service(self.engine, LabelTok(), ChatTemplate.from_file(TEMPLATE), model_name="q-base")
        self.svc.lora_plan, self.svc.lora_kv = plan, {}
        self.svc.decisions = s1.parse_decisions("t", block, plan.aliases) if block else None
        with patch("serve.router.Router.start_telemetry"):
            httpd = serve(self.svc, port=0)
        self.addCleanup(httpd.server_close)
        self.addCleanup(httpd.shutdown)
        self.base = f"http://127.0.0.1:{httpd.server_address[1]}"

    def chat(self, model="auto", content="hello there", stream=False, tools=None):
        body = {"model": model, "max_tokens": 8, "stream": stream, "messages": [{"role": "user", "content": content}]}
        if tools:
            body["tools"] = tools
        req = urllib.request.Request(self.base + "/v1/chat/completions", data=json.dumps(body).encode(),
                                     headers={"Content-Type": "application/json"})
        with urllib.request.urlopen(req, timeout=20) as r:
            raw = r.read().decode()
            return json.loads(raw) if not stream else raw

    def get(self, path):
        with urllib.request.urlopen(self.base + path, timeout=10) as r:
            return r.read().decode()

    def test_each_letter_runs_its_choice_and_the_reply_names_auto(self):
        self.start()
        for letter, words in (("A", {}), ("B", {"lora": BIT["pi-agent"], "pfbase": 1}),
                              ("C", {"lora": BIT["antislop"] | BIT["multilingual"], "pfbase": 1}),
                              ("D", {"lora": BIT["multilingual"], "pfbase": 1})):
            with self.subTest(letter=letter):
                self.engine.pick = prefer(letter)
                before = len(self.engine.chats)
                reply = self.chat()
                self.assertEqual(reply["model"], "auto")
                self.assertEqual(self.engine.chats[before:], [words])          # no stale choice from the request before
        self.assertEqual(self.engine.order, ["decision", "chat"] * 4)           # one decision per request, never routed itself
        decision = [c for c in self.engine.calls if c["kw"].get("lora")][0]
        self.assertEqual(decision["kw"]["lora"], BIT["d15"])                    # asked as the arm's alias
        self.assertEqual(decision["sampling"]["_wread"], 0)
        self.assertIn("User:\n<<<\nhello there\n>>>", decision["text"])
        self.assertIn("Task: " + auto_route.TASK, decision["text"].split("<|im_start|>user")[1])    # without cache: in the user turn

    def test_metrics_and_the_status_name(self):
        self.start()
        self.engine.pick = prefer("C")
        self.chat()
        self.chat()
        self.engine.pick = lambda ids: {i: -1.0 for i in ids}                   # nobody ahead: 0.25 < 0.35
        self.chat()
        text = self.get("/metrics?format=prometheus")
        self.assertRegex(text, r'basalt_auto_route_total\{[^}]*alias="auto",choice="q-auto-writer"\} 2')
        self.assertRegex(text, r'basalt_auto_route_total\{[^}]*alias="auto",choice="q-base"\} 1')
        self.assertRegex(text, r'basalt_auto_route_fallback_total\{[^}]*reason="low_confidence"\} 1')
        self.assertRegex(text, r"basalt_auto_route_seconds_count\{[^}]*\} 3")
        self.assertEqual([r["model"] for r in self.svc.history if r.get("path") == auto_route.PATH], ["qwen4-decision-system15"] * 3)
        self.svc.request_ctx.model = "auto"
        self.assertEqual(self.svc.status_model, "auto")
        self.svc.request_ctx.routed = "q-auto-writer"
        self.assertEqual((self.svc.status_model, self.svc.effective_model, self.svc.request_model),
                         ("auto→q-auto-writer", "q-auto-writer", "auto"))
        self.assertEqual(self.svc.request_adapter(), {"lora": BIT["antislop"] | BIT["multilingual"], "pfbase": 1})
        self.assertEqual(self.svc.alias_defaults(), {})

    def test_every_failure_runs_the_default(self):
        self.start(delay=0.0)
        self.engine.pick = lambda ids: {}                                        # no log probabilities at all
        self.assertEqual(self.chat()["model"], "auto")
        self.assertEqual(self.engine.chats[-1], {})

        def boom(ids):
            raise RuntimeError("scripted")
        self.engine.pick = boom
        self.assertEqual(self.chat()["model"], "auto")
        self.assertEqual(self.engine.chats[-1], {})
        # a timeout of 0.1 s against a 0.6 s decision
        self.svc.lora_plan = lora.parse_plan(ADAPTERS, {**ALIASES, "auto": {"router": {"arm": "system-1.5", "choices": CHOICES,
                                                                                          "timeout_s": 0.1}}})
        self.engine.pick, self.engine.delay = prefer("C"), 0.6
        began = time.monotonic()
        self.assertEqual(self.chat()["model"], "auto")
        self.assertEqual(self.engine.chats[-1], {})
        self.assertLess(time.monotonic() - began, 3.0)
        text = self.get("/metrics?format=prometheus")
        self.assertRegex(text, r'basalt_auto_route_fallback_total\{[^}]*reason="error"\} 2')
        self.assertRegex(text, r'basalt_auto_route_fallback_total\{[^}]*reason="timeout"\} 1')

    def test_listing_and_refusal(self):
        self.start()
        rows = {r["id"]: r for r in json.loads(self.get("/v1/models"))["data"]}
        self.assertEqual(rows["auto"]["routes"], [c[0] for c in CHOICES])
        self.assertNotIn("q-auto-writer", rows)                                  # hidden choices are not listed
        self.assertNotIn("routes", rows["q-base"])
        self.assertEqual(self.chat("q-auto-writer")["model"], "q-auto-writer")    # but addressable, as hidden aliases are
        self.assertEqual(self.engine.chats[-1]["pfbase"], 1)
        self.assertEqual(self.engine.order, ["chat"])                             # no decision for a plain alias

    def test_without_the_decision_arm_auto_is_not_served(self):
        self.start(block=None)
        with self.assertRaises(urllib.error.HTTPError) as failure:
            self.chat()
        body = json.load(failure.exception)
        failure.exception.close()
        self.assertEqual((failure.exception.code, body["error"]["code"]), (400, "model_not_available"))
        self.assertIn("no decisions arm 'system-1.5'", body["error"]["message"])
        self.assertEqual(self.engine.order, [])

    def test_an_engine_without_pfbase_refuses_auto(self):
        self.start(info={"pfbase": 0})
        with self.assertRaises(urllib.error.HTTPError) as failure:
            self.chat()
        self.assertIn("the choice alias", json.load(failure.exception)["error"]["message"])
        failure.exception.close()

    def test_a_stream_gets_its_first_byte_after_the_decision(self):
        self.start(delay=0.2)
        self.engine.pick = prefer("B")
        raw = self.chat(stream=True, tools=[{"type": "function", "function": {"name": "bash", "parameters": {"type": "object"}}}])
        self.assertIn("data: [DONE]", raw)
        self.assertEqual(self.engine.order, ["decision", "chat"])
        self.assertEqual(self.engine.chats[-1], {"lora": BIT["pi-agent"], "pfbase": 1})
        self.assertIn("tools: bash\nUser:", self.engine.calls[0]["text"])
        self.assertLess(self.engine.calls[0]["end"], time.monotonic())

    def test_with_cache_two_turns_share_the_prefix_to_the_end_of_the_system_turn(self):
        self.start(plan=PLAN_CACHE)
        turns = ["What is the capital of Australia? One sentence.", "Write a four-line poem about the sea at dawn."]
        for letter, content in zip("AC", turns):
            self.engine.pick = prefer(letter)
            self.chat(content=content)
        self.assertEqual(self.engine.chats, [{}, {"lora": BIT["antislop"] | BIT["multilingual"], "pfbase": 1}])
        first, second = self.engine.calls
        marks = [c["sampling"]["_mark"] for c in (first, second)]
        self.assertEqual(marks[0], marks[1])
        heads = [c["text"].encode()[:m] for c, m in zip((first, second), marks)]
        self.assertEqual(heads[0], heads[1])                                       # byte for byte, so token for token
        self.assertTrue(heads[0].endswith(b"<|im_end|>\n"))
        head = heads[0].decode()
        self.assertIn(auto_route.TASK, head)
        self.assertIn("D: Asian languages", head)
        self.assertEqual(first["sampling"]["_affinity"], second["sampling"]["_affinity"])
        for call, content in zip((first, second), turns):
            rest = call["text"].encode()[marks[0]:].decode()
            self.assertNotIn(auto_route.TASK, rest)
            self.assertIn(content, rest)
            self.assertIn("\n\nAnswer (single letter A-D):", rest)
            self.assertLess(len(rest), 220)

    def test_auto_uncen_reads_with_ucen(self):
        self.start(info={"ucen": 1})
        self.engine.ucen_artifact = "u"
        self.engine.pick = prefer("B")
        reply = self.chat("auto-uncen")
        self.assertEqual(reply["model"], "auto-uncen")
        self.assertEqual(self.engine.chats[-1], {"ucen": True, "lora": BIT["pi-agent"], "pfbase": 1})
        self.engine.pick = prefer("A")                                            # q-uncen: ucen, no lora, nothing apart
        self.chat("auto-uncen")
        self.assertEqual(self.engine.chats[-1], {"ucen": True})


if __name__ == "__main__":
    unittest.main()
