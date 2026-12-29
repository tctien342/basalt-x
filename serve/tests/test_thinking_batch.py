"""The private internal_mini_batch helper on a thinking Qwen4 reply (--mini-tools-helper, serve/mini_batch.py).

The model calls the tool in its ordinary format; the server runs the batch, appends the results as a tool turn and a
new assistant turn that thinks, to exactly the ids the engine holds, and the reply goes on. The call and its results
never reach the client, which sees a reasoning notice instead; client calls pass through as before.
"""
from __future__ import annotations

import re
import contextlib
import http.client
import io
import json
import sys
import tempfile
import threading
import types
import unittest
from pathlib import Path
from unittest import mock

from serve import mini_batch, server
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

IDS = re.compile(r" · [0-9a-f]{12}(?=\s*\n)")          # of a kept call (serve/private_calls.py)


class Tok(ByteTokenizer):
    SPECIALS = ByteTokenizer.SPECIALS + ["<think>", "</think>", "<tool_call>", "</tool_call>"]


def calc(name, expr):
    return {"id": name, "tool": "internal_calculate", "expr": expr}


def frame(*calls):
    return ("<tool_call>\n<function=internal_mini_batch>\n<parameter=calls>\n" + json.dumps(list(calls))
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


def run(svc, messages, kwargs, tools=None, cap=2048, sampling=None, session=None):
    mini = svc.mini_tools_on(None, tools, kwargs)
    svc.request_ctx.session = session                       # as the handler sets it before prepare
    ids, thinking, cap = svc.prepare(messages, tools, kwargs, cap, mini=mini)
    out = list(svc.run(ids, thinking, tools, cap, dict(sampling or {}), threading.Event(), session=session))
    return ids, [x for kind, x in out if kind == "event"], out[-1][1]


class SlotWaits(unittest.TestCase):
    def test_the_slot_says_which_tool_runs(self):
        """While the private calls run and not after them: what the page shows of a slot that waits."""
        svc, _ = service(["Hm.\n" + frame(calc("a", "6*7")), "So 42.</think>42"])
        seen, step = [], svc.monitor.step
        def looked(calls):
            seen.append(svc.slot_table()[0][0]["tool"])
            return step(calls)
        svc.monitor.step = looked
        _, evs, _ = run(svc, [{"role": "user", "content": "6*7?"}], {"reasoning_effort": "high"})
        self.assertEqual([(t["name"], t["calls"], t["s"] < 5) for t in seen], [("calculate", 1, True)])
        self.assertEqual(joined(evs, "content"), "42")
        self.assertIsNone(svc.slot_table()[0][0]["tool"])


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
        p, evs = parse("Thinking.\n" + frame(calc("a", "1+" * (mini_batch.MAX_BODY // 2 + 500) + "1")), 50)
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
            calc("a", "1000/7"), {"id": "h", "tool": "internal_calculate", "expr": "0xDEADBEEF*3", "base": 16},
            {"id": "r", "tool": "internal_regex", "operation": "count", "pattern": "r", "text": "strawberry"},
            calc("bad", "1/0")]}), "", 1))
        self.assertIn("**🧮 Tools** · 3/4 ok", text)
        self.assertIn("1000/7       → 1000/7 ≈ 142.857", text)
        self.assertIn("0xDEADBEEF*3 → 11207785677 (digits 29c093ccd)", text)
        self.assertIn("count /r/    → 3", text)
        self.assertIn("1/0          → ✗ division by zero", text)


class Continuation(unittest.TestCase):
    def test_results_extend_the_exact_ids_and_the_reply_thinks_again(self):
        first = "Checking.\n" + frame(calc("a", "2+3"), calc("b", "a*2"))
        for effort in ("xhigh", "max"):
            with self.subTest(effort=effort):
                svc, engine = service([first, "Verified.</think>10"])
                ids, evs, done = run(svc, [{"role": "user", "content": "compute"}], {"reasoning_effort": effort})
                self.assertEqual(joined(evs, "content"), "10")
                reasoning = joined(evs, "reasoning")
                self.assertIn("🧮 Tools** · 2/2 ok", reasoning)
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

    def test_legacy_function_and_item_names_are_still_accepted(self):
        old = ("<tool_call>\n<function=engine_mini_batch>\n<parameter=calls>\n"
               + json.dumps([{"id": "a", "tool": "calculate", "expr": "6*7"}])
               + "\n</parameter>\n</function>\n</tool_call>")
        svc, engine = service(["Checking.\n" + old, "Verified.</think>42"])
        _, evs, done = run(svc, [{"role": "user", "content": "compute"}], {"reasoning_effort": "high"})
        self.assertEqual(len(engine.requests), 2)
        self.assertIn("1/1 ok", joined(evs, "reasoning"))
        self.assertEqual(joined(evs, "content").strip(), "42")
        self.assertFalse([e for e in evs if e.kind in ("tool_call", "tool_start")])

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
        self.assertEqual(reasoning.count("1/1 ok"), 2)
        self.assertIn("Now double it.", reasoning)
        self.assertEqual(joined(evs, "content").strip(), "84")
        self.assertEqual(len(engine.requests), 3)
        self.assertTrue(all("_think_wide" in s for _, s in engine.requests))

    def test_batches_past_the_limit_are_answered_then_stopped(self):
        call = "More.\n" + frame(calc("a", "1"))
        svc, engine = service([call] * (mini_batch.MAX_BATCHES + 2))
        _, evs, done = run(svc, [{"role": "user", "content": "Loop."}], {"reasoning_effort": "high"}, cap=8192)
        self.assertEqual(len(engine.requests), mini_batch.MAX_BATCHES + 2)
        self.assertIn("batch limit", joined(evs, "reasoning"))
        self.assertEqual(done["finish"], "stop")

    def test_the_call_past_the_limit_is_answered_and_the_reply_writes_its_answer(self):
        call = "More.\n" + frame(calc("a", "1"))
        svc, engine = service([call] * (mini_batch.MAX_BATCHES + 1) + ["The answer is 1."])
        _, evs, done = run(svc, [{"role": "user", "content": "Loop."}], {"reasoning_effort": "high"}, cap=8192)
        self.assertEqual(len(engine.requests), mini_batch.MAX_BATCHES + 2)
        (a, _), (b, _) = engine.requests[-2], engine.requests[-1]
        self.assertTrue(svc.tok.decode(b[len(a):]).endswith("<|im_start|>assistant\n<think>\n\n</think>\n\n"))
        self.assertIn("write the final answer", joined(evs, "reasoning"))
        self.assertEqual(joined(evs, "content"), "The answer is 1.")
        self.assertEqual(done["finish"], "stop")

    def test_a_call_after_the_limit_answer_opening_is_dropped_unrun(self):
        call = "More.\n" + frame(calc("a", "1"))
        svc, engine = service([call] * (mini_batch.MAX_BATCHES + 1) + ["Answer: 1\n" + frame(calc("b", "2"))])
        _, evs, _ = run(svc, [{"role": "user", "content": "Loop."}], {"reasoning_effort": "high"}, cap=8192)
        self.assertEqual(len(engine.requests), mini_batch.MAX_BATCHES + 2)
        self.assertEqual(joined(evs, "content").strip(), "Answer: 1")
        self.assertNotIn("<function=", joined(evs, "content") + joined(evs, "reasoning"))
        self.assertEqual(joined(evs, "reasoning").count("Tools**"), mini_batch.MAX_BATCHES + 1)   # the last call never ran

    def test_off_the_engine_sees_the_call_and_nothing_runs(self):
        text = "Checking.\n" + frame(calc("a", "6*7"))
        svc, engine = service([text + "</think>\n\nOK"], enabled=False)
        ids, evs, _ = run(svc, [{"role": "user", "content": "compute"}], {"reasoning_effort": "xhigh"})
        self.assertNotIn(mini_batch.TOOL_NAME, svc.tok.decode(ids))
        self.assertEqual(len(engine.requests), 1)
        self.assertNotIn("Tools**", joined(evs, "reasoning"))


class ResumedAnswer(unittest.TestCase):
    """A private batch after answer text: the answer that resumes after it is set apart (a Markdown paragraph) from the
    text before it in the client's stream, never glued to it; the model's own ids are unchanged."""

    def content(self, scripts, effort="high", sampling=None, cap=2048):
        svc, engine = service(scripts)
        _, evs, done = run(svc, [{"role": "user", "content": "Solve."}], {"reasoning_effort": effort},
                           sampling=sampling, tools=[{"name": "read_file"}], cap=cap)
        return joined(evs, "content"), evs, engine, svc

    def test_the_gap_tops_up_the_newlines_already_there(self):
        gap = mini_batch.resume_gap
        self.assertEqual(gap("Here is the result:", "It is 4."), "\n\n")
        self.assertEqual(gap("and the result is", "4."), "\n\n")
        self.assertEqual(gap("Result:\n", "4"), "\n")
        self.assertEqual(gap("Result:", "\n4"), "\n")
        self.assertEqual(gap("Result:\n\n", "4"), "")
        self.assertEqual(gap("Result:\n", "\n\n4"), "")

    def test_text_ending_in_a_colon_or_mid_sentence_is_a_paragraph_apart(self):
        for before, after in (("Để tôi thuật toán hóa việc bẻ khóa:", "Vigenère không ra kết quả."),
                              ("Plan done, and the product is", "391.")):
            with self.subTest(before=before):
                first = "Plan.</think>" + before + frame(calc("a", "17*23"))
                text, evs, engine, svc = self.content([first, "Checked.</think>" + after])
                self.assertEqual(text, before + "\n\n" + after)
                self.assertEqual(len(engine.requests), 2)
                # the model's own ids are what it wrote: the gap is only in the client's stream
                (a, _), (b, _) = engine.requests
                self.assertEqual(b[:len(a)], a)
                self.assertIn(before + "<tool_call>", svc.tok.decode(b[len(a):]))
                self.assertTrue(svc.tok.decode(b[len(a):]).endswith("<|im_start|>assistant\n<think>"))
                # reasoning -> content -> batch -> reasoning -> content, in that order
                kinds = [e.kind for e in evs if e.text]
                first_content = kinds.index("content")
                self.assertIn("reasoning", kinds[first_content:])
                self.assertEqual(kinds[-1], "content")

    def test_every_batch_after_answer_text_sets_the_next_piece_apart(self):
        text, evs, engine, _ = self.content([
            "Plan.</think>First try:" + frame(calc("a", "1+1")),
            "Next.</think>Not yet. Second try:\n" + frame(calc("b", "2+2")),
            "Third, quietly.\n" + frame(calc("c", "3+3")),
            "Done.</think>\n\nFound it."], effort="max")
        # the model's own newlines count toward the gap: "\n" + "\n\n" needs nothing more
        self.assertEqual(text, "First try:\n\nNot yet. Second try:\n\n\nFound it.")
        self.assertEqual(len(engine.requests), 4)
        self.assertEqual(joined(evs, "reasoning").count("1/1 ok"), 3)

    def test_a_client_call_after_the_batch_still_passes_and_takes_no_gap(self):
        text, evs, _, _ = self.content(["Plan.</think>Let me look:" + frame(calc("a", "1+1")),
                                        "Need the file.</think>" + CLIENT])
        self.assertEqual(text, "Let me look:")
        calls = [e.call for e in evs if e.kind == "tool_call"]
        self.assertEqual([c.name for c in calls], ["read_file"])
        text, evs, _, _ = self.content(["Plan.</think>Let me look:" + frame(calc("a", "1+1")),
                                        "Need the file.</think>Reading it now.\n" + CLIENT])
        self.assertEqual(text, "Let me look:\n\nReading it now.\n")
        self.assertEqual([e.call.name for e in evs if e.kind == "tool_call"], ["read_file"])

    def test_no_gap_without_answer_text_before_the_batch(self):
        for first in ("Checking.\n" + frame(calc("a", "6*7")), "Plan.</think>" + frame(calc("a", "6*7"))):
            with self.subTest(first=first[:10]):
                text, _, _, _ = self.content([first, "Now I know.</think>42"])
                self.assertEqual(text, "42")

    def test_the_answer_past_the_limit_is_set_apart_too(self):
        call = "Plan.</think>Trying:" + frame(calc("a", "1"))
        later = "More.\n" + frame(calc("a", "1"))
        text, _, engine, _ = self.content([call] + [later] * mini_batch.MAX_BATCHES + ["The answer is 1."], cap=8192)
        self.assertEqual(len(engine.requests), mini_batch.MAX_BATCHES + 2)
        self.assertEqual(text, "Trying:\n\nThe answer is 1.")

    def test_a_stop_string_never_matches_the_gap(self):
        first = "Plan.</think>Result:" + frame(calc("a", "17*23"))
        text, _, _, _ = self.content([first, "Ok.</think>391 it is.\n\nIgnored tail"], sampling={"stop": ["\n\n"]})
        self.assertEqual(text, "Result:\n\n391 it is.")

    def test_thinking_off_is_unchanged(self):
        svc, engine = service(["Result:" + frame(calc("a", "17*23")) + "391"])
        _, evs, _ = run(svc, [{"role": "user", "content": "Solve."}], {"enable_thinking": False})
        self.assertEqual(len(engine.requests), 1)       # no private helper and no client tools: the call is text as written
        self.assertEqual(joined(evs, "content"), "Result:" + frame(calc("a", "17*23")) + "391")

    def test_every_api_stream_shows_the_gap(self):
        scripts = ["Plan.</think>Để tôi thử:" + frame(calc("a", "17*23")), "Ok.</think>391."]
        want = "Để tôi thử:\n\n391."
        post = Http.post.__get__(self)
        for path, req, text_of in (
                ("/v1/chat/completions", {"messages": [{"role": "user", "content": "17*23?"}]},
                 lambda d: d.get("choices", [{}])[0].get("delta", {}).get("content") if d.get("choices") else None),
                ("/v1/responses", {"input": "17*23?"},
                 lambda d: d.get("delta") if d.get("type") == "response.output_text.delta" else None),
                ("/v1/messages", {"max_tokens": 1024, "messages": [{"role": "user", "content": "17*23?"}]},
                 lambda d: d["delta"].get("text") if d.get("type") == "content_block_delta"
                 and d["delta"].get("type") == "text_delta" else None)):
            with self.subTest(path=path):
                svc, engine = service(list(scripts))
                status, payload = post(svc, path, {"model": svc.model, "stream": True, "reasoning_effort": "high", **req})
                self.assertEqual(status, 200, payload)
                rows = [json.loads(line[6:]) for line in payload.splitlines() if line.startswith("data: {")]
                self.assertEqual("".join(t for t in map(text_of, rows) if t), want)
                self.assertEqual(len(engine.requests), 2)
                self.assertNotIn(mini_batch.TOOL_NAME, payload)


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
        self.assertIn("Tools whose names start with `internal_` are run by the engine inside your thinking", a)
        self.assertIn("Client tools never start with `internal_`.", a)
        self.assertIn("Use `internal_load_skill` for the alias skills listed below, not any client skill tool.", a)
        self.assertNotIn("engine_mini_batch", a)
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
        out = io.StringIO()
        with contextlib.redirect_stdout(out):
            self.assertFalse(svc.mini_tools_on(None, [mini_batch.TOOL], {}))
            self.assertTrue(svc.mini_tools_on(None, [{"name": "internal_custom"}], {}))
        self.assertIn("start with internal_", out.getvalue())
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
        self.assertIn("🧮 Tools** · 1/1 ok", reasoning)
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
        self.assertIn("1234*5678 → 7006652", reasoning)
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
        self.assertIn("1/1 ok", message["reasoning_content"])
        self.assertNotIn("tool_calls", message)


class FakeSandbox:
    """serve.sandbox.Sandbox's run(): one scripted result, the runs recorded."""

    def __init__(self, **result):
        self.result = {"ok": True, "exit": 0, "stdout": "", "stderr": "", "error": None, "ms": 420, "timed_out": False,
                       "killed": False, "truncated": False, **result}
        self.calls = []

    def syntax(self, code):
        return {"code": code, "repaired": []}

    def run(self, code, timeout):
        self.calls.append((code, timeout))
        return self.result


def python_service(scripts, box=None, **kw):
    svc, engine = service(scripts, **kw)
    svc.mini_sandbox = box if box is not None else FakeSandbox(stdout="391\n")
    return svc, engine


def python_call(code="print(17*23)"):
    return frame({"id": "p", "tool": "internal_python", "code": code})


class PythonItems(unittest.TestCase):
    def test_the_variant_follows_the_server_the_client_tools_and_the_helper_flag(self):
        svc, _ = python_service(["OK"])
        weather = [{"name": "get_weather", "parameters": {"type": "object", "properties": {}}}]
        self.assertEqual(svc.mini_tools_on(None, weather, {}), "python")
        self.assertEqual(svc.mini_tools_on(None, None, {}), "python")
        for code_tool in ("Bash", "shell", "exec_command", "terminal", "code_interpreter"):
            with self.subTest(tool=code_tool):
                tools = [*weather, {"name": code_tool, "parameters": {"type": "object", "properties": {}}}]
                self.assertIs(svc.mini_tools_on(None, tools, {}), True)
        # the raw list wins over the normalized one: a hosted tool has no normalized form
        self.assertIs(svc.mini_tools_on(None, weather, {}, raw_tools=[{"type": "local_shell"}]), True)
        self.assertEqual(svc.mini_tools_on(None, weather, {}, raw_tools=[{"type": "web_search"}]), "python")
        self.assertFalse(svc.mini_tools_on("none", weather, {}))
        self.assertFalse(svc.mini_tools_on(None, weather, {}, None, True))
        svc.mini_sandbox = None
        self.assertIs(svc.mini_tools_on(None, weather, {}), True)
        off, _ = python_service(["OK"], enabled=False)
        self.assertFalse(off.mini_tools_on(None, weather, {}))

    def test_each_variant_is_a_fixed_prefix_and_thinking_off_is_unchanged(self):
        svc, _ = python_service(["OK"])
        render = lambda msgs, kw, raw=None: svc.tok.decode(svc.prepare(
            msgs, None, kw, 512, mini=svc.mini_tools_on(None, None, kw, raw_tools=raw))[0])
        one = [{"role": "system", "content": "Fixed prefix."}, {"role": "user", "content": "First."}]
        two = one + [{"role": "assistant", "content": "One."}, {"role": "user", "content": "Second."}]
        high = {"reasoning_effort": "high"}
        a, b = render(one, high), render(two, high)
        self.assertEqual(a.split("First.")[0], b.split("First.")[0])
        self.assertEqual(a.count(mini_batch.INSTRUCTIONS_PYTHON), 1)
        self.assertIn('"internal_python"', a)
        self.assertLess(a.index(mini_batch.INSTRUCTIONS_PYTHON), a.index("Fixed prefix."))
        shell = render(one, high, [{"type": "function", "function": {"name": "bash"}}])
        self.assertEqual(shell.count(mini_batch.INSTRUCTIONS), 1)
        self.assertNotIn(mini_batch.INSTRUCTIONS_PYTHON, shell)
        self.assertNotIn('"internal_python"', shell)
        self.assertNotIn(mini_batch.TOOL_NAME, render(one, {"enable_thinking": False}))
        self.assertEqual(render(one, {"enable_thinking": False}), render(one, {"enable_thinking": False}, [{"type": "local_shell"}]))

    def test_the_grammar_lists_the_variants_own_tool(self):
        svc, _ = python_service(["OK"], grammar=True, grammar_engine=True)
        tools = [{"name": "get_weather", "parameters": {"type": "object", "properties": {}}}]
        text = json.dumps(svc.grammar_for(tools, None, tools, None, "python"))
        self.assertIn('"internal_python"', text)
        self.assertNotIn('"internal_python"', json.dumps(svc.grammar_for(tools, None, tools, None, True)))

    def test_a_python_item_runs_in_the_sandbox_and_the_model_reads_its_output(self):
        box = FakeSandbox(stdout="391\n")
        first = "Checking.\n" + python_call()
        svc, engine = python_service([first, "Matches.</think>391"], box)
        _, evs, _ = run(svc, [{"role": "user", "content": "17*23?"}], {"reasoning_effort": "high"})
        self.assertEqual(joined(evs, "content"), "391")
        self.assertEqual([code for code, _ in box.calls], ["print(17*23)"])
        self.assertLessEqual(box.calls[0][1], mini_batch.PYTHON_BUDGET_S)
        (a, _), (b, _) = engine.requests
        suffix = svc.tok.decode(b[len(a) + len(svc.tok.encode(first, parse_special=True)):])
        self.assertIn('[{"id":"p","stdout":"391\\n","exit":0,"ms":420}]', suffix)
        self.assertNotIn("print(17*23)", suffix)                      # the model's own code is not echoed back
        reasoning = joined(evs, "reasoning")
        reasoning = IDS.sub("", reasoning)
        self.assertIn("**🐍 Python** · ok · 0.42 s · 15/16 left\n```python\nprint(17*23)\n```\n```text\n391\n```", reasoning)
        self.assertNotIn(mini_batch.TOOL_NAME, reasoning)
        self.assertTrue(reasoning.endswith("Matches."))

    def test_a_python_error_reaches_the_model_and_the_notice(self):
        box = FakeSandbox(ok=False, exit=1, stderr='Traceback (most recent call last):\n  File "/opt/main.py", line 1, in <module>\n'
                                                   "NameError: name 'x' is not defined\n")
        svc, engine = python_service([python_call("print(x)"), "Fixed.</think>done"], box)
        _, evs, _ = run(svc, [{"role": "user", "content": "go"}], {"reasoning_effort": "high"})
        (a, _), (b, _) = engine.requests
        self.assertIn("NameError: name 'x' is not defined (line 1)", svc.tok.decode(b[len(a):]))
        self.assertIn("**🐍 Python** · error · NameError (line 1)", joined(evs, "reasoning"))

    def test_a_client_with_its_own_shell_gets_no_python_item(self):
        box = FakeSandbox(stdout="never\n")
        svc, engine = python_service([python_call(), "OK.</think>fine"], box)
        tools = [{"name": "bash", "parameters": {"type": "object", "properties": {"cmd": {"type": "string"}}}}]
        _, evs, _ = run(svc, [{"role": "user", "content": "go"}], {"reasoning_effort": "high"}, tools=tools)
        self.assertEqual(box.calls, [])
        (a, _), (b, _) = engine.requests
        self.assertIn("tool must be internal_calculate, internal_datetime or internal_regex", svc.tok.decode(b[len(a):]))
        self.assertNotIn("Python", joined(evs, "reasoning"))

    def test_eight_batches_are_allowed_and_a_ninth_is_answered_then_stopped(self):
        svc, engine = python_service([python_call()] * (mini_batch.MAX_BATCHES + 2))
        _, evs, done = run(svc, [{"role": "user", "content": "loop"}], {"reasoning_effort": "high"}, cap=8192)
        self.assertEqual(len(engine.requests), mini_batch.MAX_BATCHES + 2)
        self.assertEqual(joined(evs, "reasoning").count("**🐍 Python** · ok"), mini_batch.MAX_BATCHES)
        self.assertIn("batch limit", joined(evs, "reasoning"))
        self.assertEqual(len(svc.mini_sandbox.calls), mini_batch.MAX_BATCHES)

    def test_each_result_tells_the_calls_left_in_this_reply_and_the_notice_shows_the_count(self):
        call = "More.\n" + frame(calc("a", "1"))
        svc, engine = service([call] * (mini_batch.MAX_BATCHES + 1) + ["Done."])
        _, evs, _ = run(svc, [{"role": "user", "content": "Loop."}], {"reasoning_effort": "high"}, cap=8192)
        text = svc.tok.decode(engine.requests[-1][0])
        lines = [x for x in text.splitlines() if x.startswith("budget:")]
        self.assertEqual(lines, [f"budget: {n} of 16 helper calls left in this reply" for n in range(15, 1, -1)]
                         + ["budget: 1 helper call left in this reply — the last one: put everything you still need into it",
                            "budget: no helper calls left; write the final answer now"])
        self.assertEqual(text.count("batch limit reached"), 1)           # the 9th result is the limit message alone
        reasoning = joined(evs, "reasoning")
        self.assertEqual([x.rsplit(" · ", 1)[1] for x in IDS.sub("", reasoning).splitlines() if x.startswith("**🧮 Tools**")],
                         [f"{n}/16 left" for n in range(15, -1, -1)] + ["0/16 left"])

    def test_the_count_restarts_with_every_reply(self):
        svc, engine = service(["Once.\n" + frame(calc("a", "1")), "Done.</think>1", "Again.\n" + frame(calc("a", "2")), "Done.</think>2"])
        for _ in range(2):
            run(svc, [{"role": "user", "content": "Go."}], {"reasoning_effort": "high"})
        tails = [svc.tok.decode(p).split("budget:")[-1] for p, _ in engine.requests if "budget:" in svc.tok.decode(p)]
        self.assertEqual(tails, [" 15 of 16 helper calls left in this reply\n<|im_end|>\n<|im_start|>assistant\n<think>"] * 2)


class PythonHttp(unittest.TestCase):
    """The client's raw tool list reaches the choice of variant through each API's handler."""
    post = Http.post

    def variant(self, path, req):
        svc, engine = python_service(["OK.</think>fine"])
        status, payload = self.post(svc, path, {"model": svc.model, "reasoning_effort": "high", "stream": False, **req})
        self.assertEqual(status, 200, payload)
        prompt = svc.tok.decode(engine.requests[0][0])
        self.assertEqual(prompt.count(mini_batch.INSTRUCTIONS_PYTHON) + prompt.count(mini_batch.INSTRUCTIONS), 1, prompt[:300])
        return mini_batch.INSTRUCTIONS_PYTHON in prompt

    def test_chat_responses_and_anthropic_tool_lists(self):
        weather = {"type": "function", "function": {"name": "get_weather", "parameters": {"type": "object", "properties": {}}}}
        bash = {"type": "function", "function": {"name": "Bash", "parameters": {"type": "object", "properties": {}}}}
        chat = lambda tools: self.variant("/v1/chat/completions", {"messages": [{"role": "user", "content": "hi"}], "tools": tools})
        self.assertTrue(chat([weather]))
        self.assertFalse(chat([weather, bash]))
        flat = lambda name: {"type": "function", "name": name, "parameters": {"type": "object", "properties": {}}}
        respond = lambda tools: self.variant("/v1/responses", {"input": "hi", "tools": tools})
        self.assertTrue(respond([flat("get_weather")]))
        self.assertFalse(respond([flat("exec_command")]))
        self.assertFalse(respond([flat("get_weather"), {"type": "local_shell"}]))
        self.assertFalse(respond([{"type": "code_interpreter", "container": {"type": "auto"}}]))
        message = lambda tools: self.variant("/v1/messages", {"max_tokens": 256, "messages": [{"role": "user", "content": "hi"}], "tools": tools})
        schema = {"type": "object", "properties": {}}
        self.assertTrue(message([{"name": "get_weather", "input_schema": schema}]))
        self.assertFalse(message([{"name": "bash", "type": "bash_20250124"}]))
        self.assertFalse(message([{"name": "run_command", "input_schema": schema}]))


class PythonConfig(unittest.TestCase):
    def parse(self, *argv):
        return build_parser().parse_args(list(argv)).mini_tools_python

    def test_off_by_default_and_defaults_filled_in(self):
        self.assertIsNone(self.parse())
        self.assertEqual(self.parse("--mini-tools-python", '{"venv": "/opt/v"}'),
                         {"venv": "/opt/v", "cpu_s": 10, "wall_s": 15, "mem_mib": 1024, "concurrency": 4})
        self.assertEqual(self.parse("--mini-tools-python", '{"venv": "/v", "cpu-s": 5, "wall_s": 9, "mem-mib": 512, "concurrency": 1}'),
                         {"venv": "/v", "cpu_s": 5, "wall_s": 9, "mem_mib": 512, "concurrency": 1})

    def test_bad_values_are_refused_with_the_key_named(self):
        for text, hint in (("{}", "venv"), ('{"venv": ""}', "venv"), ('{"venv": 5}', "venv"), ("[]", "object"), ("nope", "JSON"),
                           ('{"venv": "/v", "cpu-s": 0}', "cpu-s"), ('{"venv": "/v", "mem-mib": 1.5}', "mem-mib"),
                           ('{"venv": "/v", "concurrency": true}', "concurrency"), ('{"venv": "/v", "network": true}', "network")):
            with self.subTest(text=text), self.assertRaises(SystemExit):
                with contextlib.redirect_stderr(io.StringIO()) as err:
                    self.parse("--mini-tools-python", text)
            self.assertIn(hint, err.getvalue())

    def test_the_config_file_takes_the_block_under_server(self):
        with tempfile.TemporaryDirectory() as directory:
            cfg = Path(directory) / "basalt.json"
            for server, expected in (({"mini-tools-helper": True, "mini-tools-python": {"venv": "/opt/v", "cpu-s": 7}},
                                      {"venv": "/opt/v", "cpu_s": 7, "wall_s": 15, "mem_mib": 1024, "concurrency": 4}),
                                     ({"mini-tools-helper": True}, None)):
                cfg.write_text(json.dumps({"version": 2, "models": [{"model": "mock.basalt"}], "server": server}))
                opts = model_settings(build_parser(), ["--config", str(cfg)])[0][0]
                self.assertEqual(opts.mini_tools_python, expected)
            cfg.write_text(json.dumps({"version": 2, "models": [{"model": "mock.basalt"}], "server": {"mini-tools-python": "/opt/v"}}))
            with self.assertRaisesRegex(ValueError, "mini-tools-python: an object"):
                model_settings(build_parser(), ["--config", str(cfg)])

    def test_the_server_builds_one_sandbox_and_logs_an_unusable_one_once(self):
        built = []

        class Fake:
            def __init__(self, **kw):
                built.append(kw)

            def problem(self):
                return "bwrap not found" if fail else None

        module = types.ModuleType("serve.sandbox")
        module.Sandbox = Fake
        opts = build_parser().parse_args(["--mini-tools-helper", "--mini-tools-python", '{"venv": "/v"}'])
        for fail, expect_sandbox in ((False, True), (True, False)):
            built.clear()
            with mock.patch.dict(sys.modules, {"serve.sandbox": module}), contextlib.redirect_stdout(io.StringIO()) as out:
                sandbox = server.mini_sandbox_of(opts)
                for t in threading.enumerate():
                    if t.name == "sandbox-check":
                        t.join(5)
            self.assertEqual(not getattr(sandbox, "unusable", False), expect_sandbox)
            self.assertEqual(built, [{"venv": "/v", "cpu_s": 10, "wall_s": 15, "mem_mib": 1024, "concurrency": 4}])
            self.assertEqual(("python items are off: bwrap not found" in out.getvalue()), not expect_sandbox)
        for argv in ([], ["--mini-tools-helper"], ["--mini-tools-python", '{"venv": "/v"}']):
            self.assertIsNone(server.mini_sandbox_of(build_parser().parse_args(argv)))


if __name__ == "__main__":
    unittest.main()
