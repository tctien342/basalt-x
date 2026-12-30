"""The batch engine's loop causes go through the normal bridge close/stop path."""
import tempfile
import threading
import unittest
from pathlib import Path
from unittest import mock

from serve import mini_batch
from serve.api import responses as responses_api
from serve.api.grammar import REQUEST_KEY as GRAMMAR_KEY
from serve.api.logit_bias import REQUEST_KEY as BIAS_KEY
from serve.api.openai import openai_chunks, openai_collect
from serve.engine.lora import AdapterError, Variant, alias_defaults
from serve.engine.mock import MockEngine
from serve.engine.process import ProcessEngine
from serve.models.qwen import Qwen
from serve.models.qwen4 import Qwen4
from serve.engine_settings import EngineSettings
from serve.service import Service
from serve.tests.test_thinking_batch import calc, frame
from serve.util.text import ByteTokenizer, IM_END


class Tok(ByteTokenizer):
    SPECIALS = ByteTokenizer.SPECIALS + ["<think>", "</think>", "<tool_call>", "</tool_call>"]


class ScriptEngine(MockEngine):
    def __init__(self, tok, cause):
        super().__init__(tok, "x", max_context=4096)
        self.info = {"continuous": 1}
        self.cause = cause
        self.passes = []

    def generate(self, ids, max_new, sampling, cancel, embeddings=None, session=None):
        self.passes.append((self.tok.decode(ids), ProcessEngine.sampling_keys(sampling)))
        cause = self.cause if len(self.passes) == 1 and " loop_mode=2" in self.passes[0][1] else None
        text = "Example again. " if cause else "17" + IM_END
        yield from self.tok.encode(text, parse_special=True)
        self.last = {"finish": "stop", "loop_guard": cause}


class PassEngine(MockEngine):
    """One scripted (text, loop cause) per pass; records each pass's prompt ids and sampling."""
    def __init__(self, tok, script):
        super().__init__(tok, "x", max_context=4096)
        self.info = {"continuous": 1}
        self.script = list(script)
        self.passes = []

    def generate(self, ids, max_new, sampling, cancel, embeddings=None, session=None):
        self.passes.append((list(ids), ProcessEngine.sampling_keys(sampling), dict(sampling or {})))
        text, cause = self.script.pop(0)
        yield from self.tok.encode(text, parse_special=True)
        self.last = {"finish": "stop", "loop_guard": cause}


READ = {"name": "read", "description": "Read a file",
        "parameters": {"type": "object", "properties": {"path": {"type": "string"}}, "required": ["path"]}}
LONG_CALL = ("<tool_call>\n<function=internal_mini_batch>\n<parameter=calls>\n[{\"id\": \"p\", \"code\": \"words = ["
             + ",".join(f"'w{i}'" for i in range(900)))   # no repeat: only its length stops it
MINI_LOOP = "<tool_call>\n<function=internal_mini_batch>\n<parameter=calls>\n[{\"id\": \"p\", \"code\": \"x = [" + "'ai'," * 40


class Qwen4LoopGuard(unittest.TestCase):
    def run_passes(self, script, *, thinking=True, request=None, tools=(), mini=False, grammar_engine=False, max_new=1200):
        tok, dialect = Tok(), Qwen4()
        engine = PassEngine(tok, script)
        svc = Service(engine, tok, dialect.template(""), dialect=dialect)
        svc.grammar_engine = grammar_engine
        if mini:
            svc.request_ctx.prepared = {"mini": ""}
        ids = tok.encode("Prompt", parse_special=False)
        body = openai_collect(openai_chunks(svc, dict(request or {}), ids, thinking, list(tools), max_new, threading.Event()))
        return body, engine.passes, tok

    def test_tool_grammar_keeps_the_guard_and_an_answer_grammar_exempts_the_reply(self):
        tools_spec = {"kind": "tools", "tools": [{"type": "function", "function": READ}], "tool_choice": "auto"}
        for spec, guarded in ((tools_spec, True), ({"kind": "json_schema", "schema": {"type": "object"}}, False),
                              ({"kind": "gbnf", "gbnf": "root ::= \"x\""}, False)):
            with self.subTest(kind=spec["kind"]):
                _, passes, _ = self.run_passes([("Plan.</think>17" + IM_END, None)], request={GRAMMAR_KEY: spec},
                                               tools=[READ])
                self.assertEqual(" loop_mode=2 loop_phase=1" in passes[0][1], guarded)

    def test_a_responses_request_with_tools_builds_the_guard_wire(self):
        # pig's body shape: function tools, reasoning max with a summary, under the server's --grammar on
        req = {"model": "qwen4-35b-multi", "stream": True, "store": False, "max_output_tokens": 131072,
               "reasoning": {"effort": "max", "summary": "auto"}, "include": ["reasoning.encrypted_content"],
               "input": [{"role": "user", "content": [{"type": "input_text", "text": "hi"}]}],
               "tools": [{"type": "function", "strict": False, **READ}]}
        tools, names, _ = responses_api.request_tools(req)
        tools, choice = responses_api.allowed_tool_choice(req.get("tool_choice"), tools, names)
        tok, dialect = Tok(), Qwen4()
        svc = Service(PassEngine(tok, []), tok, dialect.template(""), dialect=dialect)
        svc.grammar_engine, svc.grammar = True, True
        spec = svc.grammar_for(tools, choice, req["tools"], responses_api.text_format(req))
        self.assertEqual(spec["kind"], "tools")
        _, passes, _ = self.run_passes([("Plan.</think>17" + IM_END, None)], request={GRAMMAR_KEY: spec}, tools=tools,
                                       grammar_engine=True)
        self.assertIn(" loop_mode=2 loop_phase=1 loop_close=", passes[0][1])

    def test_a_loop_close_without_client_tools_answers_with_no_private_call(self):
        for tools, banned in (((), True), ((READ,), False)):
            with self.subTest(tools=bool(tools)):
                body, passes, tok = self.run_passes([("Again again. ", "loop_close"), ("17" + IM_END, None)],
                                                    tools=tools, mini=True)
                (call,) = tok.encode("<tool_call>", parse_special=True)
                self.assertEqual(len(passes), 2)
                self.assertNotIn(call, passes[0][2].get(BIAS_KEY) or {})
                self.assertEqual((passes[1][2].get(BIAS_KEY) or {}).get(call), -100.0 if banned else None)
                self.assertEqual(body["choices"][0]["message"]["content"], "17")

    def test_a_second_private_call_the_guard_stops_is_dropped_and_the_reply_goes_on_without_calls(self):
        # the first is written again: test_call_again.py
        for lead, thinking_after in (("Plan.</think>\n\n", False), ("Plan.\n", True)):
            with self.subTest(in_thinking=thinking_after):
                rest = ("Answer: 17" + IM_END) if not thinking_after else ("Done.</think>\n\n17" + IM_END)
                body, passes, tok = self.run_passes([(lead + MINI_LOOP, "loop_stop"), (lead + MINI_LOOP, "loop_stop"), (rest, None)], mini=True)
                (call,) = tok.encode("<tool_call>", parse_special=True)
                self.assertEqual(len(passes), 3)
                self.assertNotIn(BIAS_KEY, passes[1][2])
                first = passes[1][0] + tok.encode(lead, parse_special=True)
                self.assertEqual(passes[2][0], first)             # resumes from before the call's opener
                self.assertEqual(passes[2][2][BIAS_KEY][call], -100.0)
                self.assertEqual(passes[2][1].count(" loop_phase=1"), int(thinking_after))
                msg = body["choices"][0]["message"]
                self.assertEqual(msg["content"].strip(), "Answer: 17" if not thinking_after else "17")
                self.assertNotIn("internal_mini_batch", (msg.get("reasoning_content") or "") + msg["content"])
                self.assertEqual(body["choices"][0]["finish_reason"], "stop")
                self.assertNotIn("loop_guard", body["usage"])

    def test_a_third_stopped_private_call_ends_the_reply(self):
        body, passes, _ = self.run_passes([("Plan.</think>\n\n" + MINI_LOOP, "loop_stop")] * 2 + [(MINI_LOOP, "loop_stop")],
                                          mini=True, max_new=2400)
        self.assertEqual(len(passes), 3)
        self.assertEqual(body["choices"][0]["finish_reason"], "stop")
        self.assertEqual(body["usage"]["loop_guard"], "terminated")


    def run_chat(self, cause, *, thinking=False, request=None, mode="full", dialect=None, library=None):
        tok, dialect = Tok(), dialect or Qwen4()
        engine = ScriptEngine(tok, cause)
        svc = Service(engine, tok, dialect.template(""), dialect=dialect)
        svc.loop_guard_mode, svc.lora_library = mode, library
        ids = tok.encode("Prompt", parse_special=False)
        body = openai_collect(openai_chunks(svc, request or {}, ids, thinking, [], 24, threading.Event()))
        return body, engine.passes

    def test_thinking_close_continues_into_answer(self):
        body, passes = self.run_chat("loop_close", thinking=True)
        self.assertEqual(len(passes), 2)
        self.assertIn("loop_phase=1", passes[0][1])
        self.assertIn("loop_phase=0", passes[1][1])
        self.assertTrue(passes[1][0].endswith("Example again. </think>"))
        choice = body["choices"][0]
        self.assertEqual(choice["message"]["content"], "17")
        self.assertEqual(choice["finish_reason"], "stop")
        self.assertNotIn("loop_guard", body["usage"])

    def test_flash_next_is_watched_too(self):
        class Plain(Qwen):
            def template(self, source):
                return Qwen4().template(source)
        for cause, thinking in (("loop_close", True), ("loop_stop", False)):
            with self.subTest(cause=cause):
                said = mock.MagicMock()
                body, passes = self.run_chat(cause, thinking=thinking, dialect=Plain(), library=said)
                self.assertIn(" loop_mode=2", passes[0][1])
                self.assertEqual(len(passes), 1 + thinking)
                self.assertEqual(body["usage"].get("loop_guard"), None if thinking else "terminated")
                if thinking:
                    self.assertEqual(body["choices"][0]["message"]["content"].strip(), "17")
                self.assertEqual([c.args[1] for c in said.replied.call_args_list], [True])

    def test_answer_termination_is_normal_stop_with_usage(self):
        body, passes = self.run_chat("loop_stop")
        self.assertEqual(len(passes), 1)
        self.assertEqual(body["choices"][0]["finish_reason"], "stop")
        self.assertEqual(body["usage"]["loop_guard"], "terminated")

    def test_request_can_lower_but_never_raise_mode_or_spoof_wire(self):
        for mode, request, expected in (
            ("full", {"loop_guard": "observe"}, "loop_mode=1"),
            ("observe", {"loop_guard": "full"}, "loop_mode=1"),
            ("off", {"loop_guard": "full", "_loop_guard_wire": [2, 0, 1, 2]}, None),
            ("full", {"repeat_ok": True}, None),
        ):
            with self.subTest(mode=mode, request=request):
                body, passes = self.run_chat("loop_stop", mode=mode, request=request)
                self.assertNotIn("loop_guard", body["usage"])
                if expected:
                    self.assertIn(expected, passes[0][1])
                else:
                    self.assertNotIn("loop_mode=", passes[0][1])

    def test_any_server_close_without_client_tools_bans_the_private_call(self):
        # a turn that ended in its thinking is closed by the server too (as a budget wrap is)
        body, passes, tok = self.run_passes([("Plan." + IM_END, None), ("17" + IM_END, None)], mini=True)
        (call,) = tok.encode("<tool_call>", parse_special=True)
        self.assertEqual(len(passes), 2)
        self.assertEqual(passes[1][2][BIAS_KEY][call], -100.0)
        self.assertEqual(body["choices"][0]["message"]["content"].strip(), "17")

    def test_helper_results_after_a_server_close_open_the_answer(self):
        # with client tools the private call stays allowed after a close; its results must not open a new thinking turn
        # (it would think again with no budget left and run to the cap)
        body, passes, tok = self.run_passes([("Again again. ", "loop_close"), (frame(calc("a", "6*7")), None),
                                             ("The answer is 42." + IM_END, None)], tools=(READ,), mini=True)
        self.assertEqual(len(passes), 3)
        turns = mini_batch.QWEN4_TURNS
        self.assertTrue(tok.decode(passes[2][0]).endswith(turns.close + turns.answer))
        self.assertIn(" loop_phase=0", passes[2][1])
        self.assertEqual(body["choices"][0]["message"]["content"].strip(), "The answer is 42.")
        self.assertEqual(body["choices"][0]["finish_reason"], "stop")

    def test_a_further_helper_call_after_a_server_close_runs(self):
        # with client tools: the answer turn after the results may call the helper again; it runs (a dropped call
        # could end the reply with no answer) and its results open the answer again
        body, passes, tok = self.run_passes([("Again again. ", "loop_close"), (frame(calc("a", "6*7")), None),
                                             (frame(calc("b", "6*7+1")), None), ("The answer is 43." + IM_END, None)],
                                            tools=(READ,), mini=True)
        self.assertEqual(len(passes), 4)
        turns = mini_batch.QWEN4_TURNS
        self.assertIn('"value":"43"', tok.decode(passes[3][0]))
        self.assertTrue(tok.decode(passes[3][0]).endswith(turns.close + turns.answer))
        self.assertEqual(body["choices"][0]["message"]["content"].strip(), "The answer is 43.")

    def test_a_private_call_past_its_token_limit_is_dropped(self):
        for tools in ((), (READ,)):
            with self.subTest(tools=bool(tools)):
                body, passes, tok = self.run_passes([("Plan.</think>Answer: " + LONG_CALL, None), ("17" + IM_END, None)],
                                                    tools=tools, mini=True, max_new=20000)
                (call,) = tok.encode("<tool_call>", parse_special=True)
                self.assertEqual(len(passes), 2)
                self.assertTrue(tok.decode(passes[1][0]).endswith("</think>Answer: "))
                self.assertEqual(passes[1][2][BIAS_KEY][call], -100.0)
                self.assertEqual(body["choices"][0]["message"]["content"].strip(), "Answer: 17")
                self.assertEqual(body["choices"][0]["finish_reason"], "stop")

    def test_a_private_call_into_the_answer_reserve_is_dropped(self):
        # cap 1200: the reserve is 512, so a call still open at 688 tokens is dropped (well before 2048 tokens)
        body, passes, tok = self.run_passes([("Plan.</think>Answer: " + LONG_CALL, None), ("17" + IM_END, None)],
                                            tools=(READ,), mini=True)
        self.assertEqual(len(passes), 2)
        self.assertTrue(tok.decode(passes[1][0]).endswith("</think>Answer: "))
        self.assertLess(len(passes[1][0]) - len(passes[0][0]), 1200 - 512)
        self.assertEqual(body["choices"][0]["message"]["content"].strip(), "Answer: 17")

    def test_helper_results_without_a_server_close_think_again(self):
        body, passes, tok = self.run_passes([("Plan.\n" + frame(calc("a", "6*7")), None),
                                             ("So 42.</think>The answer is 42." + IM_END, None)], tools=(READ,), mini=True)
        self.assertEqual(len(passes), 2)
        self.assertTrue(tok.decode(passes[1][0]).endswith(mini_batch.QWEN4_TURNS.close))
        self.assertIn(" loop_phase=1", passes[1][1])
        self.assertEqual(body["choices"][0]["message"]["content"].strip(), "The answer is 42.")


class WhoSetsTheMode(unittest.TestCase):
    """The engine's mode (the config's, or the Engine page's), an alias's and a request's: the last two can only lower it."""
    def service(self, script, engine="full", alias=None, settings=None):
        tok, dialect = Tok(), Qwen4()
        svc = Service(PassEngine(tok, script), tok, dialect.template(""), dialect=dialect)
        svc.loop_guard_mode, svc.engine_settings = engine, settings or EngineSettings()
        rows = {"m": Variant("m", (), False, False, 0, (), None, defaults=alias_defaults("m", {} if alias is None else {"loop_guard": alias}))}
        svc.variants = lambda: rows
        svc.request_ctx.model = "m"
        return svc

    def chunks(self, svc, request=None, thinking=False):
        ids = svc.tok.encode("Prompt", parse_special=False)
        return list(openai_chunks(svc, dict(request or {}), ids, thinking, [], 1200, threading.Event()))

    def sent(self, engine, alias, request):
        svc = self.service([("17" + IM_END, None)], engine, alias)
        self.chunks(svc, request)
        keys = svc.engine.passes[0][1]
        return next((m for n, m in ((1, "observe"), (2, "full")) if f" loop_mode={n} " in keys), "off"), svc.engine.passes[0]

    def test_request_then_alias_then_engine_and_never_above_the_engine(self):
        ranks = ("off", "observe", "full")
        for engine in ranks:
            for alias in (None, "observe", "off"):
                for request in (None, *ranks):
                    with self.subTest(engine=engine, alias=alias, request=request):
                        asked = request or alias or engine
                        mode, _ = self.sent(engine, alias, {"loop_guard": request} if request else {})
                        self.assertEqual(mode, min(asked, engine, key=ranks.index))

    def test_a_request_without_any_of_it_is_what_it_was(self):
        prompt, line, sampling = self.sent("full", None, {"temperature": 0.5})[1]
        close, tool = (Tok().encode(x, parse_special=True)[0] for x in ("</think>", "<tool_call>"))
        self.assertEqual(line, f" temperature=0.5 loop_mode=2 loop_phase=0 loop_close={close} loop_tool={tool}")      # as release 30h sent it
        self.assertEqual(set(sampling), {"temperature", "_loop_guard_wire"})
        self.assertNotIn("loop_guard", self.sent("full", "off", {"temperature": 0.5})[1][2])       # an alias's own field goes no further

    def test_the_page_changes_it_for_the_next_reply_and_a_broken_file_does_not(self):
        with tempfile.TemporaryDirectory() as d:
            path = str(Path(d) / "x.settings.json")
            for text, mode in (('{"loop-guard-mode": "off"}', 0), ('{"loop-guard-mode": "loud"}', 2), ('{"loop-guard-mode": 1}', 2),
                               ('{"loop-guard-mode": ["off"]}', 2), ("{broken", 2), ("[]", 2)):
                with self.subTest(text=text):
                    Path(path).write_text(text)
                    svc = self.service([("17" + IM_END, None)], settings=EngineSettings(path))
                    self.chunks(svc)
                    self.assertEqual(" loop_mode=2" in svc.engine.passes[0][1], mode == 2)
        svc = self.service([("1" + IM_END, None), ("2" + IM_END, None)])
        self.chunks(svc)
        svc.engine_settings.stored["loop-guard-mode"] = "observe"
        self.chunks(svc)
        self.assertEqual([" loop_mode=2" in p[1] for p in svc.engine.passes], [True, False])
        self.assertIn(" loop_mode=1", svc.engine.passes[1][1])

    def test_an_alias_can_only_say_observe_or_off(self):
        for bad in ("full", "", None, 1, True, ["off"], {"mode": "off"}):
            with self.subTest(bad=bad), self.assertRaisesRegex(AdapterError, "defaults.loop_guard: observe or off"):
                alias_defaults("m", {"loop_guard": bad})

    def test_what_it_did_is_counted_and_told_to_the_console_alone(self):
        closed = [("Again again. ", "loop_close"), ("17" + IM_END, None)]
        ended = [("Again again. ", "loop_stop")]
        dropped = [("Plan.</think>\n\n" + MINI_LOOP, "loop_stop"), ("Hm.</think>\n\n17" + IM_END, None)]
        for script, thinking, counts, told in ((closed, True, (1, 0, 0), ["thinking"]), (ended, False, (0, 1, 0), ["answer"]), (dropped, True, (0, 0, 1), []),
                                               ([("17" + IM_END, None)], False, (0, 0, 0), [])):
            for console in (True, False):
                with self.subTest(counts=counts, console=console):
                    svc = self.service(script)
                    svc.request_ctx.prepared = {"mini": ""}
                    out = self.chunks(svc, {"console": console}, thinking)
                    self.assertEqual(tuple(svc.engine_settings.guarded.values()), counts)
                    self.assertEqual([c["loop_guard"] for c in out if "loop_guard" in c], told if console else [])
        svc = self.service(closed)                                  # it stands between the thinking and the answer
        out = self.chunks(svc, {"console": True}, True)
        at = next(i for i, c in enumerate(out) if "loop_guard" in c)
        said = lambda rows, key: "".join((c["choices"][0]["delta"].get(key) or "") for c in rows if c["choices"])
        self.assertIn("Again again.", said(out[:at], "reasoning_content"))
        self.assertEqual((said(out[:at], "content"), said(out[at:], "content").strip()), ("", "17"))

    def test_a_call_that_is_only_too_long_is_not_the_guards(self):
        svc = self.service([("Plan.</think>Answer: " + LONG_CALL, None), ("17" + IM_END, None)])
        svc.request_ctx.prepared = {"mini": ""}
        self.chunks(svc, {}, True)
        self.assertEqual(len(svc.engine.passes), 2)
        self.assertEqual(svc.engine_settings.guarded, {"thinking": 0, "answers": 0, "calls": 0})


if __name__ == "__main__":
    unittest.main()
