"""The thinking modes of an alias and `auto` (serve/thinking_modes.py): the settings, every way a client asks, the decision, and the model's own changes in whole
replies through Service.run on a scripted engine. No GPU, weights or engine."""
import http.client
import json
import sqlite3
import threading
import unittest
from unittest import mock

from serve import mini_batch, thinking_modes as tm, thinking_pick as tp, thinking_templates as tt
from serve.api.grammar import REQUEST_KEY as GRAMMAR_KEY
from serve.engine.lora import AdapterError, Variant, alias_defaults
from serve.engine.mock import MockEngine
from serve.frontend import anthropic_to_messages, openai_to_messages
from serve.handler import serve
from serve.router import Router
from serve.service_prompt import THINKING_TOLD, conversation_keys, told_level
from serve.tests.test_notes import store
from serve.tests.test_notes_prompt import SYSTEM, assistant, user
from serve.tests.test_thinking_batch import CLIENT, calc, frame, joined
from serve.tests.test_warm import service as flash_next

THREE = {"thinking_modes": ["off", "low", "medium"], "reasoning_effort": "low"}
DECIDED = {"thinking_modes": ["off", "low", "medium", "high"], "reasoning_effort": "auto", "auto_thinking": {"by": "decision", "start": "medium"}}
ITSELF = {**DECIDED, "auto_thinking": {"by": "model", "start": "medium"}}
FROM_OFF = {**DECIDED, "auto_thinking": {"by": "model", "start": "off"}}
OPEN, SHUT = "<|im_start|>assistant\n<think>\n", "<|im_start|>assistant\n<think>\n\n</think>\n\n"
TOOL = {"name": "read_file", "description": "Read a file.", "parameters": {"type": "object", "properties": {"path": {"type": "string"}}}}


def go(level, ident="t"):
    return frame({"id": ident, "tool": tm.TOOL, "level": level})


def service(defaults, scripts=("ok</think>\n\nok",), notes=None, **others):
    """Flash-Next's template and dialect; the alias `m` with `defaults`, and `others`."""
    svc, engine = flash_next(notes or store())
    svc.engine = engine = MockEngine(svc.tok, list(scripts), max_context=65536)
    engine.takes_text = True
    rows = {name: Variant(name, (), False, False, 0, (), None, defaults=alias_defaults(name, d)) for name, d in {"m": defaults, **others}.items()}
    svc.variants = lambda: rows
    svc.request_ctx.model = "m"
    return svc, engine


def prepare(svc, messages, kwargs=None, tools=None, choice=None, **kw):
    kwargs = dict(kwargs or {})
    ids, _, _ = svc.prepare(messages, tools, kwargs, 4096, mini=svc.mini_tools_on(choice, tools, kwargs), prefs=choice in (None, "auto"), **kw)
    return ids, svc.request_ctx.prepared


def mode_of(prepared):
    ran = prepared.get("thinking_mode")
    return prepared["reasoning_effort"], ran and ran.row()


def reply(svc, messages, kwargs=None, tools=None, choice=None, sampling=None):
    ids, prepared = prepare(svc, messages, kwargs, tools, choice)
    svc.request_ctx.prepared = prepared
    out = list(svc.run(ids, prepared["reasoning_effort"] != "off", tools, 4096, dict(sampling or {}), threading.Event()))
    return [x for kind, x in out if kind == "event"], out[-1][1]


def read(engine, svc, i):
    """The prompt of the engine's request `i` as text."""
    ids = engine.requests[i][0]
    return getattr(ids, "body", None) or svc.tok.decode(list(ids))


class Settings(unittest.TestCase):
    def test_what_fits_together_is_kept(self):
        for good in (THREE, DECIDED, ITSELF, FROM_OFF, {"thinking_modes": ["off"], "reasoning_effort": "none"},
                     {**THREE, "auto_thinking": {"by": "model", "start": "low"}}, {**ITSELF, "thinking_switch": "on"}):
            with self.subTest(good=good):
                self.assertEqual(dict(alias_defaults("a", good)), good)

    def test_what_does_not_is_refused_in_plain_words(self):
        for bad, why in (({"thinking_modes": ["low"]}, "the default must be one of"), ({"thinking_modes": ["low", "low"], "reasoning_effort": "low"}, "different ones"),
                         ({"thinking_modes": ["lots"], "reasoning_effort": "low"}, "a list of"), ({"thinking_modes": "low", "reasoning_effort": "low"}, "a list of"),
                         ({"thinking_modes": ["low"], "reasoning_effort": "high"}, "the default must be one of"), ({"reasoning_effort": "auto"}, "needs auto_thinking"),
                         ({**DECIDED, "auto_thinking": "model"}, "by"), ({**DECIDED, "auto_thinking": {"by": "me", "start": "low"}}, "by"),
                         ({**DECIDED, "auto_thinking": {"by": "model", "start": "max"}}, "start must be one of"), ({"auto_thinking": {"by": "model", "start": "low"}}, "at least two"),
                         ({**DECIDED, "thinking_switch": "off"}, "turn on `thinking_switch` first")):
            with self.subTest(bad=bad), self.assertRaisesRegex(AdapterError, why):
                alias_defaults("a", bad)

    def test_they_are_no_sampling(self):
        self.assertEqual(service({**ITSELF, "top_k": 5})[0].with_defaults({}), {"top_k": 5})

    def test_the_models_list_gives_each_alias_its_own(self):
        svc, _ = service(THREE, plain={}, own={"reasoning_effort": "low"}, picks=DECIDED)
        rows = {r["id"]: r["reasoning"] for r in Router([svc]).api_models()}
        self.assertEqual(rows["m"], {"supported_efforts": ["medium", "low", "none"], "default_effort": "low", "levels": ["off", "low", "medium", "xhigh", "max"], "own_modes": True})
        self.assertNotIn("own_modes", rows["plain"])
        self.assertEqual(rows["plain"]["supported_efforts"], ["xhigh", "medium", "low", "none"])
        self.assertEqual((rows["plain"]["default_effort"], rows["own"]["default_effort"]), ("xhigh", "low"))
        self.assertEqual((rows["picks"]["supported_efforts"], rows["picks"]["default_effort"]), (["auto", "xhigh", "medium", "low", "none"], "auto"))


class Asked(unittest.TestCase):
    """Every way a client names a mode."""
    def ran(self, svc, body, path="chat"):
        parse = {"chat": lambda: openai_to_messages(body)[2], "messages": lambda: anthropic_to_messages(body, svc.thinks_unasked())[2]}[path]
        return mode_of(prepare(svc, [user("hi")], parse())[1])

    def test_one_the_alias_has_runs_and_any_other_is_the_default(self):
        svc, _ = service(THREE)
        one = {"messages": [user("hi")]}
        not_there = lambda asked: ("low", {"mode": "low", "asked": asked, "auto": None, "why": "not_a_mode"})
        for body, want in (({}, ("low", None)), ({"reasoning_effort": "medium"}, ("medium", None)), ({"reasoning_effort": "none"}, ("off", None)), ({"enable_thinking": False}, ("off", None)),
                           ({"reasoning": {"effort": "medium"}}, ("medium", None)), ({"chat_template_kwargs": {"reasoning_effort": "off"}}, ("off", None)),
                           ({"reasoning_effort": "max"}, not_there("max")), ({"reasoning_effort": "high"}, not_there("xhigh")), ({"reasoning": {"effort": "xhigh"}}, not_there("xhigh")),
                           ({"chat_template_kwargs": {"reasoning_effort": "high"}}, not_there("xhigh")), ({"reasoning_effort": 40}, not_there("40")), ({"reasoning_budget": -1}, not_there("max")),
                           ({"reasoning_effort": "auto"}, ("low", {"mode": "low", "asked": "auto", "auto": None, "why": "no_auto"}))):
            with self.subTest(body=body):
                self.assertEqual(self.ran(svc, {**one, **body}), want)
        for thinking, want in ((None, ("low", None)), ({"type": "disabled"}, ("off", None)), ({"type": "enabled", "budget_tokens": 4000}, ("medium", None)),
                               ({"type": "enabled", "budget_tokens": 30000}, not_there("xhigh"))):
            with self.subTest(thinking=thinking):
                self.assertEqual(self.ran(svc, {**one, "max_tokens": 9, "thinking": thinking}, "messages"), want)
        svc.anthropic_think_unasked = False                         # nothing said is the default here, not "off"
        self.assertEqual(self.ran(svc, {**one, "max_tokens": 9}, "messages"), ("low", None))
        with self.assertRaises(ValueError):
            openai_to_messages({**one, "reasoning_effort": "ultra"})

    def test_off_that_the_alias_has_not(self):
        svc, _ = service({"thinking_modes": ["low", "medium"], "reasoning_effort": "medium"})
        self.assertEqual(self.ran(svc, {"messages": [user("hi")], "reasoning_effort": "none"})[1]["asked"], "off")
        svc.request_ctx.path = "/v1/systemone"                      # a decision says itself that it does not think
        self.assertEqual(self.ran(svc, {"messages": [user("hi")], "reasoning_effort": "none"}), ("off", None))
        svc.request_ctx.path, svc.request_ctx.keep = "/v1/chat/completions", False      # and so do the notes' calls
        self.assertEqual(self.ran(svc, {"messages": [user("hi")], "reasoning_effort": "none"}), ("off", None))

    def test_an_alias_without_modes_is_as_it_was(self):
        svc, _ = service({"reasoning_effort": "low"})
        self.assertEqual(self.ran(svc, {"messages": [user("hi")], "reasoning_effort": "max"}), ("max", None))
        self.assertEqual(self.ran(svc, {"messages": [user("hi")]}), ("low", None))
        self.assertEqual(self.ran(svc, {"messages": [user("hi")], "reasoning_effort": "auto"}), ("low", {"mode": "low", "asked": "auto", "auto": None, "why": "no_auto"}))


def odds(**p):
    """A decision model that gives these odds; `asked` counts."""
    asked = []
    def ask(self, svc):
        asked.append(self)
        probs = [p.get(level, 0.0) for level in self.levels]
        return {"mode": (probs, list(self.levels), max(range(len(probs)), key=probs.__getitem__))}, "base"
    return mock.patch.object(tp.Choice, "_ask", ask), asked


class Decided(unittest.TestCase):
    TWO = [SYSTEM, user("first"), assistant("one"), user("second")]

    def setUp(self):
        tp._kept.clear()

    def test_the_pick_is_told_behind_a_top_that_is_the_same_for_every_chat(self):
        svc, _ = service(DECIDED)
        patch, asked = odds(low=0.9, medium=0.1)
        with patch:
            one, prepared = prepare(svc, self.TWO[:2])
            row = mode_of(prepared)[1]
        self.assertEqual({k: row[k] for k in ("mode", "asked", "auto", "why", "p", "model")}, {"mode": "low", "asked": None, "auto": "decision", "why": None, "p": 0.9, "model": "base"})
        self.assertIn("first<|im_end|>\n<|im_start|>system\n" + THINKING_TOLD["low"], one.body)
        self.assertNotIn("Reasoning effort is", one.body[:one.body.index("<|im_start|>user")])          # the template says nothing for medium
        patch, _ = odds(off=0.95)
        with patch:
            two, _ = prepare(svc, self.TWO)
        self.assertTrue(two.body.startswith(one.body[:one.body.rindex("<|im_start|>assistant")]))
        self.assertTrue(two.body.endswith(SHUT))
        self.assertEqual(len(asked), 1)

    def test_the_rounds_of_a_task_keep_it(self):
        svc, _ = service(DECIDED)
        patch, asked = odds(xhigh=0.8, medium=0.2)
        call = assistant("", tool_calls=[{"id": "c", "type": "function", "function": {"name": "read_file", "arguments": {"path": "x"}}}])
        with patch:
            got = [mode_of(prepare(svc, m, tools=[TOOL])[1])[0] for m in (self.TWO, [*self.TWO, call, {"role": "tool", "tool_call_id": "c", "content": "text"}])]
        self.assertEqual((got, len(asked)), (["xhigh", "xhigh"], 1))

    def test_not_sure_late_or_away_is_the_fixed_mode_with_its_reason(self):
        svc, _ = service(DECIDED)
        patch, _ = odds(low=0.4, xhigh=0.35, off=0.25)
        with patch:
            self.assertEqual({k: v for k, v in mode_of(prepare(svc, [user("a")])[1])[1].items() if k in ("mode", "why", "p")}, {"mode": "medium", "why": "unsure", "p": 0.4})
        self.assertEqual(mode_of(prepare(svc, [user("no decision model")])[1])[1]["why"], "error")
        with mock.patch.object(tp.Choice, "_ask", lambda self, svc: self.cancel.wait(5)), mock.patch.object(tp, "LEVEL_WAIT_S", 0.05):
            self.assertEqual({k: v for k, v in mode_of(prepare(svc, [user("late")])[1])[1].items() if k in ("mode", "why")}, {"mode": "medium", "why": "timeout"})
        self.assertEqual(mode_of(prepare(svc, [SYSTEM])[1])[1]["why"], "nothing_said")

    def test_a_named_mode_asks_nobody_and_a_program_gets_a_pick_too(self):
        svc, _ = service(DECIDED)
        patch, asked = odds(low=0.9)
        with patch:
            self.assertEqual(mode_of(prepare(svc, [user("a")], {"reasoning_effort": "high"})[1]), ("high", None))
            self.assertEqual(len(asked), 0)
            one, _ = prepare(svc, self.TWO[:2], choice="none")
            two, _ = prepare(svc, self.TWO, choice="none")
        self.assertTrue(two.body.startswith(one.body[:one.body.rindex("<|im_start|>assistant")]))

    def test_the_warm_prompt_is_that_of_every_chat(self):
        svc, _ = service(DECIDED)
        ids, _ = prepare(svc, [SYSTEM, user("Hello")], warm="own")
        patch, asked = odds(low=0.9)
        with patch:
            real, _ = prepare(svc, [SYSTEM, user("x")])
        end = ids.body.index("</tools>")
        self.assertEqual(ids.body[:end], real.body[:end])


class Calls(unittest.TestCase):
    """How many calls of the server's own tools one reply of an alias may have."""
    def test_the_alias_says_how_many(self):
        svc, engine = service({"max_tool_calls": 2, "top_k": 5}, [f"A.\n{frame(calc('a', '6*7'))}"] * 3 + ["The answer is 42."])
        reply(svc, [SYSTEM, user("q")])
        self.assertEqual(len(engine.requests), 4)
        self.assertIn("budget: 1 helper call left", read(engine, svc, 1))
        self.assertIn("batch limit reached", read(engine, svc, 3))
        self.assertEqual(svc.with_defaults({}), {"top_k": 5})                  # no sampling

    def test_a_number_that_makes_no_sense_is_refused(self):
        for bad in (0, 257, 2.5, True, "8"):
            with self.subTest(bad=bad), self.assertRaisesRegex(AdapterError, "max_tool_calls: a whole number from 1 to 256"):
                alias_defaults("a", {"max_tool_calls": bad})


class OffByDefault(unittest.TestCase):
    def test_a_warm_prompt_opens_as_a_chat_that_begins_without_thinking(self):
        svc, _ = service(FROM_OFF)
        ids, prepared = prepare(svc, [user("Hello")], warm="own")
        real, _ = prepare(svc, [user("x")])
        self.assertTrue(prepared.get("block_mark"))
        end = ids.body.index("</tools>")
        self.assertEqual(ids.body[:end], real.body[:end])


class Itself(unittest.TestCase):
    """`auto` by the model: whole replies."""
    ONE = [SYSTEM, user("first")]

    def test_the_tool_and_its_guide_stand_in_the_fixed_part_of_every_request(self):
        svc, _ = service(ITSELF, plain={})
        texts = [prepare(svc, self.ONE, kw)[0].body for kw in ({}, {"reasoning_effort": "auto"}, {"enable_thinking": False}, {"reasoning_effort": "medium"})]
        heads = {t[:t.index("<|im_start|>user")] for t in texts}
        self.assertEqual(len(heads), 1)
        head = heads.pop()
        self.assertEqual(head.count(tm.guide(("off", "low", "medium", "xhigh"), "medium")), 1)
        self.assertIn('"level": {"type": "string", "enum": ["off", "low", "medium", "xhigh"]}', head)
        svc.request_ctx.model = "plain"
        self.assertNotIn(tm.TOOL, prepare(svc, self.ONE)[0].body)

    def test_a_change_in_the_middle_of_the_thinking(self):
        svc, engine = service(ITSELF, ["Hard.\n" + go("xhigh"), "Deep.</think>\n\nDone."])
        evs, done = reply(svc, self.ONE)
        self.assertEqual((joined(evs, "content"), joined(evs, "reasoning")), ("Done.", "Hard.\nDeep."))        # the client sees no trace of it
        second = read(engine, svc, 1)
        self.assertIn(f'\n</tool_response>\n{THINKING_TOLD["xhigh"]}<|im_end|>\n{OPEN}', second)
        self.assertTrue(second.startswith(read(engine, svc, 0)))                                              # nothing is read again
        row = done["thinking_mode"]
        self.assertEqual((row["mode"], row["auto"], [s["mode"] for s in row["steps"]], row["steps"][0]["at"]), ("xhigh", "model", ["medium", "xhigh"], 0))
        self.assertEqual((svc.history[-1]["thinking_mode"], svc.history[-1]["reasoning_effort"]), (row, "xhigh"))

    def test_down_to_off_answers_at_once_and_up_from_off_thinks(self):
        svc, engine = service(ITSELF, ["Easy.\n" + go("off"), "Hi."])
        evs, done = reply(svc, self.ONE)
        self.assertEqual((joined(evs, "content"), done["thinking_mode"]["mode"]), ("Hi.", "off"))
        self.assertTrue(read(engine, svc, 1).endswith(told_level("off", "medium", True) + "<|im_end|>\n" + SHUT))
        svc, engine = service(FROM_OFF, [go("medium"), "Let me see.</think>\n\nSo."])
        evs, done = reply(svc, self.ONE)
        self.assertTrue(read(engine, svc, 0).endswith(told_level("off", "xhigh", True) + "<|im_end|>\n" + SHUT))
        self.assertTrue(read(engine, svc, 1).endswith("Thinking is on again. " + THINKING_TOLD["medium"] + "<|im_end|>\n" + OPEN))
        self.assertEqual((joined(evs, "reasoning"), joined(evs, "content")), ("Let me see.", "So."))
        self.assertGreater(done["reasoning_tokens"], 0)

    def test_max_gets_what_max_has(self):
        svc, engine = service({**ITSELF, "thinking_modes": ["low", "medium", "max"]}, ["A.\n" + go("max"), "B.\n" + go("low"), "C.</think>\n\nD."])
        reply(svc, self.ONE)
        self.assertEqual(["_think_wide" in s for _, s in engine.requests], [False, True, False])

    def test_what_changes_nothing(self):
        for script, said in ((go("medium"), "it is medium already"), (go("max"), "level must be one of off, low, medium, xhigh"), (go(""), "level must be one of")):
            with self.subTest(said=said):
                svc, engine = service(ITSELF, ["A.\n" + script, "B.</think>\n\nC."])
                _, done = reply(svc, self.ONE)
                self.assertIn(said, read(engine, svc, 1))
                self.assertEqual([s["mode"] for s in done["thinking_mode"]["steps"]], ["medium"])

    def test_as_many_changes_as_the_work_needs_tool_rounds_included(self):
        svc, _ = service(ITSELF, ["A.\n" + go("xhigh"), "B.\n" + go("low"), "C.\n" + go("xhigh"), "D.</think>\n\n" + CLIENT, "E.\n" + go("low"), "F.\n" + go("medium"), "G.</think>\n\nH."])
        evs, _ = reply(svc, self.ONE, tools=[TOOL])
        call = next(e.call for e in evs if e.kind == "tool_call")
        asked = [*self.ONE, assistant("", tool_calls=[{"id": "c", "type": "function", "function": {"name": call.name, "arguments": call.arguments}}]), {"role": "tool", "tool_call_id": "c", "content": "text"}]
        _, done = reply(svc, asked, tools=[TOOL])
        self.assertEqual([s["mode"] for s in done["thinking_mode"]["steps"]], ["xhigh", "low", "medium"])            # it went on in xhigh

    def test_a_request_that_names_a_mode_wins_and_the_tool_says_so(self):
        svc, engine = service(ITSELF, ["A.\n" + go("xhigh"), "B.</think>\n\nC."])
        _, done = reply(svc, self.ONE, {"reasoning_effort": "low"})
        self.assertIn("was chosen for you: go on with low", read(engine, svc, 1))
        self.assertNotIn("thinking_mode", done)

    def test_the_mode_stays_for_the_conversation_and_is_found_again(self):
        notes = store()
        svc, _ = service(ITSELF, ["A.\n" + go("xhigh"), "B.</think>\n\nC."], notes)
        reply(svc, self.ONE)
        chat = [*self.ONE, assistant("C."), user("second")]
        again, _ = service(ITSELF, notes=notes)                    # the bridge started anew; the client sends no trace of the private call
        ids, prepared = prepare(again, chat)
        self.assertEqual(prepared["reasoning_effort"], "xhigh")
        self.assertIn("second<|im_end|>\n<|im_start|>system\n" + THINKING_TOLD["xhigh"], ids.body)
        self.assertEqual(prepare(again, [*chat, assistant("x"), user("third")])[1]["reasoning_effort"], "xhigh")
        self.assertEqual(prepare(again, chat, {"reasoning_effort": "low"})[1]["reasoning_effort"], "low")
        self.assertEqual(prepare(again, chat)[1]["reasoning_effort"], "xhigh")                             # a named one was for that request alone
        self.assertEqual(prepare(again, [SYSTEM, user("another chat")])[1]["reasoning_effort"], "medium")
        self.assertEqual(prepare(again, [*self.ONE[:1], user("first, edited")])[1]["reasoning_effort"], "medium")      # a branch from before it
        self.assertEqual(prepare(again, self.ONE)[1]["reasoning_effort"], "medium")                        # the reply that changed it, written anew
        self.assertEqual(prepare(again, chat)[1]["reasoning_effort"], "medium")

    def test_requests_without_private_tools_keep_the_mode_and_cannot_change_it(self):
        svc, _ = service(ITSELF, ["A.\n" + go("xhigh"), "B.</think>\n\nC."])
        reply(svc, self.ONE)
        for choice in ("none", "required", {"type": "function", "function": {"name": "read_file"}}):
            with self.subTest(choice=choice):
                _, prepared = prepare(svc, [*self.ONE, assistant("C."), user("next")], tools=[TOOL], choice=choice)
                self.assertEqual((mode_of(prepared)[0], mode_of(prepared)[1]["why"], prepared["thinking_switcher"]), ("xhigh", "no_tool", None))

    def test_a_broken_store_is_the_fixed_mode(self):
        svc, _ = service(ITSELF)
        with mock.patch.object(tm, "recall", side_effect=sqlite3.OperationalError("locked")):
            self.assertEqual(mode_of(prepare(svc, self.ONE)[1])[1]["why"], "error")

    def test_a_grammar_follows_the_mode(self):
        svc, engine = service(FROM_OFF, [go("medium"), "T.</think>\n\nA."])
        svc.grammar_engine = True
        spec = {"kind": "tools", "tools": []}
        reply(svc, self.ONE, sampling={GRAMMAR_KEY: spec})
        self.assertEqual([s[GRAMMAR_KEY].get("think") for _, s in engine.requests], [False, None])

    def test_a_template_goes_on_through_a_change_and_ends_with_the_thinking(self):
        led = tt.parse("two", {"target_tokens": 20, "phases": [{"text": "Look first.", "share": 0.5}, {"text": "Then decide.", "share": 0.5}]})
        for level, script, want in (("low", "Fine so far, it is.\n\nMore.</think>\n\nEnd.", True), ("off", "End.", False)):
            with self.subTest(level=level):
                svc, _ = service(ITSELF, ["A.\n" + go(level), script, "More.</think>\n\nEnd."])
                ids, prepared = prepare(svc, self.ONE, template=led)
                svc.request_ctx.prepared = prepared
                out = list(svc.run(ids, True, None, 4096, {}, threading.Event()))
                self.assertEqual("Then decide." in joined([x for k, x in out if k == "event"], "reasoning"), want)
                self.assertEqual(out[-1][1]["thinking_template"]["name"], "two")

    def test_other_items_of_the_batch_are_shown_as_ever(self):
        svc, _ = service(ITSELF, ["A.\n" + frame({"id": "t", "tool": tm.TOOL, "level": "low"}, calc("a", "6*7")), "B.</think>\n\nC."])
        said = joined(reply(svc, self.ONE)[0], "reasoning")
        self.assertIn("42", said)
        self.assertNotIn("thinking", said)

    def test_every_api_says_what_ran_and_shows_no_call(self):
        for path, req in (("/v1/chat/completions", {"messages": [user("q")]}), ("/v1/responses", {"input": "q"}), ("/v1/messages", {"max_tokens": 1024, "messages": [user("q")]})):
            for stream in (True, False):
                with self.subTest(path=path, stream=stream):
                    svc, engine = service(ITSELF, ["A.\n" + go("xhigh"), "B.</think>\n\nThe end."])
                    httpd = serve(svc, port=0)
                    self.addCleanup(httpd.server_close)
                    self.addCleanup(httpd.shutdown)
                    conn = http.client.HTTPConnection("127.0.0.1", httpd.server_address[1], timeout=20)
                    conn.request("POST", path, json.dumps({"model": "m", "stream": stream, **req}), {"Content-Type": "application/json"})
                    got = conn.getresponse()
                    body = got.read().decode()
                    self.assertEqual((got.status, len(engine.requests)), (200, 2), body[:300])
                    self.assertTrue(stream or "The end." in body, body[:300])
                    self.assertIn('"steps": [{"mode": "medium", "at": 0}, {"mode": "xhigh"', body)
                    self.assertNotIn(tm.TOOL, body)
                    self.assertNotIn(mini_batch.TOOL_NAME, body)


class Reminder(unittest.TestCase):
    def talk(self, n):
        out = [SYSTEM]
        for i in range(1, n + 1):
            out += [user(f"q{i}"), assistant(f"a{i}")]
        return out[:-1]

    def test_it_comes_after_four_messages_and_again_after_four_more_and_stays_where_it_was(self):
        svc, _ = service(ITSELF)
        texts, counts = [], []
        for n in range(1, 12):
            texts.append(prepare(svc, self.talk(n))[0].body)
            counts.append(texts[-1].count("[Note of the server"))
        self.assertEqual(counts, [0, 0, 0, 0, 1, 1, 1, 1, 1, 2, 2])
        for was, now in zip(texts, texts[1:]):
            self.assertTrue(now.startswith(was[:was.rindex("<|im_start|>assistant")]))
        self.assertIn("q5<|im_end|>\n<|im_start|>system\n[Note of the server, not of the user: thinking has been medium for the last 4 messages.", texts[4])

    def test_a_change_starts_the_count_again_and_tool_rounds_do_not_count(self):
        svc, _ = service(ITSELF, ["A.\n" + go("low"), "B.</think>\n\na3"])
        for n in (1, 2):
            prepare(svc, self.talk(n))
        reply(svc, self.talk(3))
        self.assertEqual([prepare(svc, self.talk(n))[0].body.count("[Note of the server") for n in range(4, 9)], [0, 0, 0, 0, 1])
        rounds = self.talk(3)
        for i in range(6):
            rounds += [assistant("", tool_calls=[{"id": f"c{i}", "type": "function", "function": {"name": "read_file", "arguments": {"path": "x"}}}]), {"role": "tool", "tool_call_id": f"c{i}", "content": "r"}]
        self.assertNotIn("[Note of the server", prepare(svc, rounds, tools=[TOOL])[0].body)

    def test_a_named_mode_gets_none(self):
        svc, _ = service(ITSELF)
        self.assertNotIn("[Note of the server", prepare(svc, self.talk(6), {"reasoning_effort": "low"})[0].body)


if __name__ == "__main__":
    unittest.main()
