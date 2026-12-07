"""The private engine_mini_batch helper on a thinking Qwen4 reply (--mini-tools-helper, serve/mini_batch.py).

The model calls the tool in its ordinary format; the server runs the batch, appends the results as a tool turn and a
new assistant turn that thinks, to exactly the ids the engine holds, and the reply goes on. The call and its results
never reach the client, which sees a reasoning notice instead; client calls pass through as before.
"""
from __future__ import annotations

import http.client
import json
import tempfile
import threading
import unittest
from pathlib import Path

from serve import mini_batch
from serve.api.openai import openai_chunks, openai_collect
from serve.config import build_parser, model_settings
from serve.engine.mock import MockEngine
from serve.frontend import openai_to_messages
from serve.handler import serve
from serve.models.qwen4 import MARK, Qwen4, Qwen4Parser
from serve.prompt import REPLY_KEY
from serve.service import Service
from serve.util.text import ByteTokenizer

WIDTHS = (1, 2, 3, 7, 100_000)


class Tok(ByteTokenizer):
    SPECIALS = ByteTokenizer.SPECIALS + ["<think>", "</think>", "<tool_call>", "</tool_call>"]


def calc(name, expr):
    return {"id": name, "tool": "calculate", "expr": expr}


def frame(*calls):
    return ("<tool_call>\n<function=engine_mini_batch>\n<parameter=calls>\n" + json.dumps(list(calls))
            + "\n</parameter>\n</function>\n</tool_call>")


CLIENT = "<tool_call>\n<function=read_file>\n<parameter=path>\nfixture.txt\n</parameter>\n</function>\n</tool_call>"


def marked(text):
    """The reply as the Detokenizer hands it to Qwen4Parser: its think and call tags are the control tokens' marks."""
    for tag in ("</think>", "<tool_call>", "</tool_call>"):
        text = text.replace(tag, MARK[tag])
    return text


def parse(text, width, *, mini=True, thinking=True):
    p = Qwen4Parser(thinking=thinking, tools=[{"name": "read_file"}], stream_tools=True)
    p.mini = mini
    evs, text = [], marked(text)
    for i in range(0, len(text), width):
        evs += p.feed(text[i:i + width])
    return p, evs + p.finish()


def joined(evs, kind):
    return "".join(e.text or "" for e in evs if e.kind == kind)


def service(scripts, enabled=True, **kw):
    tok, dialect = Tok(), Qwen4()
    engine = MockEngine(tok, scripts, max_context=16384)
    svc = Service(engine, tok, dialect.template(""), dialect=dialect, **kw)
    svc.mini_tools_helper = enabled
    svc.answer_room = 0
    return svc, engine


def run(svc, messages, kwargs, tools=None, cap=2048, sampling=None):
    mini = svc.mini_tools_on(None, tools, kwargs)
    ids, thinking, cap = svc.prepare(messages, tools, kwargs, cap, mini=mini)
    out = list(svc.run(ids, thinking, tools, cap, dict(sampling or {}), threading.Event()))
    return ids, [x for kind, x in out if kind == "event"], out[-1][1]


class Parser(unittest.TestCase):
    def test_a_call_in_the_thinking_is_private_at_every_split(self):
        text = "Checking.\n" + frame(calc("a", "6*7"))
        for width in WIDTHS:
            with self.subTest(width=width):
                p, evs = parse(text, width)
                self.assertEqual([e.kind for e in evs if e.kind not in ("reasoning",)], ["mini_batch"])
                self.assertEqual(json.loads(next(e.text for e in evs if e.kind == "mini_batch")),
                                 {"calls": [calc("a", "6*7")]})
                self.assertEqual(joined(evs, "reasoning"), "Checking.\n")
                self.assertEqual(p.mini_from, "reasoning")

    def test_two_way_split_sweep_after_the_thinking_and_after_a_preamble(self):
        for text, executes in (("Thinking.\n" + frame(calc("a", "6*7")), True),
                               ("Done.</think>\n\n" + frame(calc("a", "6*7")), True),
                               ("Done.</think>\nRedoing it properly:\n" + frame(calc("a", "6*7")), True),
                               ("Done.</think>\n" + frame(calc("a", "6*7")).removesuffix("</tool_call>"), False)):
            wire = marked(text)
            for split in range(len(wire) + 1):
                p = Qwen4Parser(thinking=True, tools=[], stream_tools=True)
                p.mini = True
                evs = p.feed(wire[:split]) + p.feed(wire[split:]) + p.finish()
                self.assertEqual(sum(e.kind == "mini_batch" for e in evs), int(executes), (text, split))
                self.assertFalse(any(e.kind.startswith("tool_") for e in evs), split)
                visible = joined(evs, "reasoning") + joined(evs, "content")
                self.assertNotIn(mini_batch.TOOL_NAME, visible, (text, split))

    def test_a_private_call_after_a_client_call_is_dropped_unrun(self):
        text = "Plan.</think>\nVisible answer\n" + CLIENT + "\n" + frame(calc("x", "777")) + "\nOK"
        wire = marked(text)
        for split in range(len(wire) + 1):
            p = Qwen4Parser(thinking=True, tools=[{"name": "read_file"}], stream_tools=True)
            p.mini = True
            evs = p.feed(wire[:split]) + p.feed(wire[split:]) + p.finish()
            self.assertFalse(any(e.kind == "mini_batch" for e in evs), split)
            self.assertEqual([e.call.name for e in evs if e.kind == "tool_call"], ["read_file"])
            self.assertNotIn(mini_batch.TOOL_NAME, joined(evs, "content"))
            self.assertEqual(joined(evs, "content").replace("\n", ""), "Visible answerOK")

    def test_an_unfinished_call_never_leaks_and_a_long_one_is_answered(self):
        p, evs = parse("Thinking.\n" + frame(calc("a", "1")).removesuffix("</tool_call>"), 5)
        self.assertEqual(joined(evs, "reasoning"), "Thinking.\n")
        self.assertFalse(any(e.kind in ("content", "mini_batch") for e in evs))
        p, evs = parse("Thinking.\n" + frame(calc("a", "1+" * 9000 + "1")), 50)
        self.assertEqual([e.text for e in evs if e.kind == "mini_batch"], [None])
        self.assertIn("split it", mini_batch.execute(None, "", 1)[0]["error"])

    def test_a_mention_in_the_thinking_stays_thinking(self):
        text = "a call opens with <tool_call> mid-line\n</think>\n\nanswer"
        for width in WIDTHS:
            with self.subTest(width=width):
                _, evs = parse(text, width)
                self.assertEqual(joined(evs, "content").strip(), "answer")
                self.assertFalse(any(e.kind in ("mini_batch", "tool_call") for e in evs))
                self.assertEqual(joined(evs, "reasoning"), text.split("</think>")[0])

    def test_another_call_in_the_thinking_is_a_client_call_that_ends_it(self):
        # upstream (#1391): a call Qwen4 opens inside its thinking ends the thinking; only the private head is ours
        for text, name in (("plan\n" + CLIENT + "\n</think>\n\nanswer", "read_file"),
                           ("plan\n<tool_call>\n<function=engine_mini_batchx>\n</function>\n</tool_call>\n</think>\n\nanswer",
                            "engine_mini_batchx")):
            for width in WIDTHS:
                with self.subTest(name=name, width=width):
                    _, evs = parse(text, width)
                    self.assertFalse(any(e.kind == "mini_batch" for e in evs))
                    self.assertEqual([e.call.name for e in evs if e.kind == "tool_call"], [name])
                    self.assertTrue(joined(evs, "reasoning").startswith("plan\n"))

    def test_off_the_call_in_the_thinking_is_the_upstream_one(self):
        text = "Thinking.\n" + frame(calc("a", "6*7")) + "\n</think>\n\nanswer"
        for width in WIDTHS:
            _, on = parse(text, width, mini=False)
            self.assertFalse(any(e.kind == "mini_batch" for e in on))
            self.assertEqual([e.call.name for e in on if e.kind == "tool_call"], [mini_batch.TOOL_NAME])
            self.assertEqual(joined(on, "reasoning"), "Thinking.\n")


class Notice(unittest.TestCase):
    def test_the_notice_shows_what_the_model_got(self):
        text = mini_batch.notice(mini_batch.execute(json.dumps({"calls": [
            calc("a", "1000/7"), {"id": "h", "tool": "calculate", "expr": "0xDEADBEEF*3", "base": 16},
            {"id": "r", "tool": "regex", "operation": "count", "pattern": "r", "text": "strawberry"},
            calc("bad", "1/0")]}), "", 1))
        self.assertIn("3/4 succeeded", text)
        self.assertIn("`a · 1000/7` → `1000/7 ≈ 142.857", text)
        self.assertIn("`h · 0xDEADBEEF*3` → `11207785677 (digits 29c093ccd)`", text)
        self.assertIn("`r` → `3`", text)
        self.assertIn("division by zero", text)


class Continuation(unittest.TestCase):
    def test_results_extend_the_exact_ids_and_the_reply_thinks_again(self):
        first = "Checking.\n" + frame(calc("a", "2+3"), calc("b", "a*2"))
        for effort in ("xhigh", "max"):
            with self.subTest(effort=effort):
                svc, engine = service([first, "Verified.</think>10"])
                ids, evs, done = run(svc, [{"role": "user", "content": "compute"}], {"reasoning_effort": effort})
                self.assertEqual(joined(evs, "content"), "10")
                reasoning = joined(evs, "reasoning")
                self.assertIn("🧮 Tool batch** · 2/2 succeeded", reasoning)
                self.assertTrue(reasoning.endswith("Verified."))
                self.assertNotIn(mini_batch.TOOL_NAME, reasoning)
                self.assertEqual(len(engine.requests), 2)
                (a, _), (b, sampling) = engine.requests
                expected = a + svc.tok.encode(first, parse_special=True)
                self.assertEqual(b[:len(expected)], expected)
                suffix = svc.tok.decode(b[len(expected):])
                self.assertTrue(suffix.startswith("</think><|im_end|>\n<|im_start|>tool\n[{"), suffix)
                self.assertIn('"value":"10"', suffix)
                self.assertTrue(suffix.endswith("\n<|im_end|>\n<|im_start|>assistant\n<think>"), suffix)
                self.assertEqual(sampling[REPLY_KEY], len(a))
                self.assertEqual("_think_wide" in sampling, effort == "max")
                # the reply's tokens are the model's own: the results take room, not completion tokens
                self.assertEqual(done["completion_tokens"],
                                 len(svc.tok.encode(first + "Verified.</think>10", parse_special=True)) + 1)

    def test_a_call_after_the_thinking_resumes_thinking_without_a_second_close(self):
        first = "Plan.</think>\n\n" + frame(calc("a", "6*7"))
        svc, engine = service([first, "Now I know.</think>42"])
        _, evs, _ = run(svc, [{"role": "user", "content": "Compute."}], {"reasoning_effort": "high"})
        (a, _), (b, _) = engine.requests
        suffix = svc.tok.decode(b[len(a) + len(svc.tok.encode(first, parse_special=True)):])
        self.assertTrue(suffix.startswith("<|im_end|>\n<|im_start|>tool\n"), suffix)
        self.assertEqual(joined(evs, "content").strip(), "42")
        self.assertTrue(joined(evs, "reasoning").endswith("Now I know."))

    def test_two_batches_in_a_row(self):
        svc, engine = service(["Plan.</think>\n\n" + frame(calc("a", "6*7")),
                               "Now double it.\n" + frame(calc("b", "42*2")),
                               "Both verified.</think>84"])
        _, evs, _ = run(svc, [{"role": "user", "content": "Compute."}], {"reasoning_effort": "max"})
        reasoning = joined(evs, "reasoning")
        self.assertEqual(reasoning.count("1/1 succeeded"), 2)
        self.assertIn("Now double it.", reasoning)
        self.assertEqual(joined(evs, "content").strip(), "84")
        self.assertEqual(len(engine.requests), 3)
        self.assertTrue(all("_think_wide" in s for _, s in engine.requests))

    def test_batches_past_the_limit_are_answered_then_stopped(self):
        call = "More.\n" + frame(calc("a", "1"))
        svc, engine = service([call] * 8)
        _, evs, done = run(svc, [{"role": "user", "content": "Loop."}], {"reasoning_effort": "high"})
        self.assertEqual(len(engine.requests), mini_batch.MAX_BATCHES + 2)
        self.assertIn("batch limit", joined(evs, "reasoning"))
        self.assertEqual(done["finish"], "stop")

    def test_off_the_engine_sees_the_call_and_nothing_runs(self):
        text = "Checking.\n" + frame(calc("a", "6*7"))
        svc, engine = service([text + "</think>\n\nOK"], enabled=False)
        ids, evs, _ = run(svc, [{"role": "user", "content": "compute"}], {"reasoning_effort": "xhigh"})
        self.assertNotIn(mini_batch.TOOL_NAME, svc.tok.decode(ids))
        self.assertEqual(len(engine.requests), 1)
        self.assertNotIn("Tool batch", joined(evs, "reasoning"))


class Policy(unittest.TestCase):
    def test_prompt_is_stable_and_unchanged_without_thinking(self):
        svc, _ = service(["OK"])
        off, _ = service(["OK"], enabled=False)
        one = [{"role": "system", "content": "Fixed prefix."}, {"role": "user", "content": "First."}]
        two = one + [{"role": "assistant", "content": "One."}, {"role": "user", "content": "Second."}]
        render = lambda s, msgs, kw: s.tok.decode(s.prepare(msgs, None, kw, 512, mini=s.mini_tools_on(None, None, kw))[0])
        a, b = render(svc, one, {"reasoning_effort": "xhigh"}), render(svc, two, {"reasoning_effort": "xhigh"})
        self.assertEqual(a.split("First.")[0], b.split("First.")[0])
        self.assertEqual(a.count(mini_batch.INSTRUCTIONS), 1)
        self.assertLess(a.index(mini_batch.INSTRUCTIONS), a.index("Fixed prefix."))
        self.assertIn(mini_batch.TOOL_NAME, a)
        none = openai_to_messages({"messages": one, "reasoning_effort": "none"})[2]
        for kw in ({"enable_thinking": False}, {"reasoning_effort": "minimal"}, none):
            with self.subTest(kw=kw):
                self.assertEqual(render(svc, one, kw), render(off, one, kw))
                self.assertNotIn(mini_batch.TOOL_NAME, render(svc, one, kw))

    def test_explicit_choices_formats_and_grammars_keep_their_behaviour(self):
        svc, _ = service(["OK"])
        tools = [{"name": "bash", "parameters": {"type": "object", "properties": {"cmd": {"type": "string"}}}}]
        for choice in ("none", "required", {"type": "function", "function": {"name": "bash"}}):
            self.assertFalse(svc.mini_tools_on(choice, tools, {}))
        self.assertTrue(svc.mini_tools_on("auto", tools, {}))
        self.assertFalse(svc.mini_tools_on(None, tools, {}, {"type": "json_object"}))
        self.assertFalse(svc.mini_tools_on(None, tools, {}, {"type": "json_schema", "json_schema": {"schema": {}}}))
        self.assertFalse(svc.mini_tools_on(None, tools, {}, None, True))
        with self.assertRaisesRegex(ValueError, "reserved"):
            svc.mini_tools_on(None, [mini_batch.TOOL], {})
        off, _ = service(["OK"], enabled=False)
        self.assertFalse(off.mini_tools_on(None, [mini_batch.TOOL], {}))

    def test_grammar_lets_the_private_call_through_only_beside_client_calls(self):
        svc, _ = service(["OK"], grammar=True, grammar_engine=True)
        tools = [{"name": "bash", "parameters": {"type": "object", "properties": {"cmd": {"type": "string"}}}}]
        spec = svc.grammar_for(tools, None, tools, None, True)
        self.assertEqual([t["function"]["name"] for t in spec["tools"]], ["bash", mini_batch.TOOL_NAME])
        self.assertEqual(svc.grammar_for(tools, None, tools, None, False)["tools"][-1]["function"]["name"], "bash")
        self.assertIsNone(svc.grammar_for(None, None, None, None, True))

    def test_flag_is_off_by_default_and_the_config_can_set_it(self):
        self.assertFalse(build_parser().parse_args([]).mini_tools_helper)
        self.assertTrue(build_parser().parse_args(["--mini-tools-helper"]).mini_tools_helper)
        with tempfile.TemporaryDirectory() as directory:
            cfg = Path(directory) / "basalt.json"
            cfg.write_text(json.dumps({"version": 2, "models": [{"model": "mock.basalt"}],
                                       "server": {"mini-tools-helper": True}}))
            opts = model_settings(build_parser(), ["--config", str(cfg)])[0][0]
            self.assertTrue(opts.mini_tools_helper)


class Http(unittest.TestCase):
    def post(self, svc, path, req):
        httpd = serve(svc, port=0)
        conn = http.client.HTTPConnection("127.0.0.1", httpd.server_address[1], timeout=15)
        try:
            conn.request("POST", path, json.dumps(req), {"Content-Type": "application/json"})
            response = conn.getresponse()
            return response.status, response.read().decode()
        finally:
            conn.close()
            httpd.shutdown()
            httpd.server_close()

    def test_responses_stream_keeps_only_client_tool_events(self):
        for effort in ("xhigh", "max"):
            for before in ("Checking.\n", "Plan.</think>\n\n", "Plan.</think>\n\nRedoing it properly:\n\n"):
                with self.subTest(effort=effort, before=before):
                    self.check_responses(effort, before)

    def check_responses(self, effort, before):
        first = before + frame(calc("verified", "3**2*12312/12"))
        second = ("The calculator confirmed the value.</think>\n\n9234\n" + CLIENT
                  + "\n<tool_call>\n<function=client_custom>\n<parameter=input>\nopaque input\n"
                  "</parameter>\n</function>\n</tool_call>")
        svc, engine = service([first, second], grammar=True, grammar_engine=True)
        status, payload = self.post(svc, "/v1/responses", {
            "model": svc.model, "input": "Check and then call the client tools.", "reasoning": {"effort": effort},
            "stream": True, "max_output_tokens": 2048,
            "tools": [{"type": "function", "name": "read_file", "strict": True, "parameters":
                       {"type": "object", "properties": {"path": {"type": "string"}}, "required": ["path"],
                        "additionalProperties": False}},
                      {"type": "custom", "name": "client_custom", "description": "Accept opaque input."}]})
        self.assertEqual(status, 200, payload)
        events = [json.loads(line[6:]) for line in payload.splitlines() if line.startswith("data: {")]
        done = next(e["response"] for e in events if e["type"] == "response.completed")
        calls = [item for item in done["output"] if item["type"] in ("function_call", "custom_tool_call")]
        self.assertEqual([(item["type"], item["name"]) for item in calls],
                         [("function_call", "read_file"), ("custom_tool_call", "client_custom")])
        self.assertEqual(json.loads(calls[0]["arguments"]), {"path": "fixture.txt"})
        self.assertEqual(calls[1]["input"], "opaque input")
        self.assertNotIn(mini_batch.TOOL_NAME, payload)
        self.assertNotIn("<tool_call>", payload)
        self.assertEqual(len(engine.requests), 2)
        self.assertIn(mini_batch.INSTRUCTIONS, svc.tok.decode(engine.requests[0][0]))
        names = [t["function"]["name"] for t in engine.requests[0][1]["_grammar"]["tools"]]
        self.assertEqual(names[-1], mini_batch.TOOL_NAME)
        reasoning = "".join(c["text"] for part in done["output"] if part["type"] == "reasoning"
                            for c in part["content"])
        self.assertIn("🧮 Tool batch** · 1/1 succeeded", reasoning)
        self.assertIn("9234", reasoning)
        self.assertIn("The calculator confirmed the value.", reasoning)
        answer = "".join(c["text"] for part in done["output"] if part["type"] == "message"
                         for c in part["content"] if c["type"] == "output_text")
        self.assertEqual(" ".join(answer.split()),
                         ("Redoing it properly: " if "Redoing" in before else "") + "9234")

    def test_chat_stream_shows_the_notice_as_reasoning_only(self):
        svc, engine = service(["Checking.\n" + frame(calc("p", "1234*5678")), "Confirmed.</think>7006652"])
        status, payload = self.post(svc, "/v1/chat/completions", {
            "model": svc.model, "messages": [{"role": "user", "content": "1234*5678?"}], "stream": True,
            "reasoning_effort": "high"})
        self.assertEqual(status, 200, payload)
        chunks = [json.loads(line[6:]) for line in payload.splitlines() if line.startswith("data: {")]
        deltas = [c["choices"][0]["delta"] for c in chunks if c.get("choices")]
        content = "".join(d.get("content") or "" for d in deltas)
        reasoning = "".join(d.get("reasoning_content") or d.get("reasoning") or "" for d in deltas)
        self.assertEqual(content, "7006652")
        self.assertIn("`p · 1234*5678` → `7006652`", reasoning)
        self.assertNotIn(mini_batch.TOOL_NAME, payload)
        self.assertFalse(any(d.get("tool_calls") for d in deltas))

    def test_collected_chat_reply(self):
        svc, engine = service(["Checking.\n" + frame(calc("p", "17*23")), "</think>391"])
        request = {"messages": [{"role": "user", "content": "17*23?"}]}
        messages, tools, kwargs = openai_to_messages(request)
        mini = svc.mini_tools_on(None, tools, kwargs)
        ids, thinking, total = svc.prepare(messages, tools, kwargs, 1024, mini=mini)
        body = openai_collect(openai_chunks(svc, request, ids, thinking, tools, total, threading.Event()))
        message = body["choices"][0]["message"]
        self.assertEqual(message["content"], "391")
        self.assertIn("1/1 succeeded", message["reasoning_content"])
        self.assertNotIn("tool_calls", message)


if __name__ == "__main__":
    unittest.main()
