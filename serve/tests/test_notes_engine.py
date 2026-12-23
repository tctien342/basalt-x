"""The notes' pieces that face the engine and the parser (serve/service_prompt.py `_block_mark`, serve/output_parser.py `_private`): the
engine's mark at the start of the global notes block, so a changed block still reads from there, and a call the model
writes under a helper item's own name (`<function=internal_get_note>`) read as the private call. The Flash-Next chat template, a
mock engine; no GPU."""
from __future__ import annotations

import json
import threading
import unittest
from pathlib import Path
from unittest import mock

from serve import notes
from serve.engine.mock import MockEngine
from serve.frontend import OutputParser
from serve.models.qwen import Qwen
from serve.prompt import PromptText
from serve.service import Service
from serve.tests.test_notes import store
from serve.util.text import ByteTokenizer

HIGH = {"reasoning_effort": "high"}
TEMPLATE = Path(__file__).resolve().parents[1] / "chat_template.jinja"
REPLY = "I think so.\n</think>\n\nAnswer one."
TOPICS = {"apple": [1.0, 0.0, 0.0, 0.0], "fruit": [0.9, 0.1, 0.0, 0.0], "bridge": [0.0, 1.0, 0.0, 0.0]}


class Tok(ByteTokenizer):
    """Bytes and the think/call tags as specials."""
    SPECIALS = ByteTokenizer.SPECIALS + ["<think>", "</think>", "<tool_call>", "</tool_call>"]


def vec_of(text: str) -> list[float]:
    for word, vec in TOPICS.items():
        if word in text.lower():
            return vec
    return [0.0, 0.0, 0.0, 1.0]


class Embed:
    """notes.Notes's `embed`: a vector per text by the topic word in it."""

    def __call__(self, texts):
        return [vec_of(t) for t in texts], "m1"


def setup(scripts=None, **kw):
    """(service, engine, store): the Flash-Next dialect with notes on."""
    tok, dialect = Tok(), Qwen()
    engine = MockEngine(tok, scripts or [REPLY], max_context=16384)
    svc = Service(engine, tok, dialect.template(TEMPLATE.read_text()), dialect=dialect)
    svc.mini_tools_helper, svc.answer_room = True, 0
    s = store(Embed(), fusion="sum", weight=0.7, count_tokens=lambda t: len(t) // 3 + 1, **kw)
    svc.notes = s
    return svc, engine, s


def user(text):
    return {"role": "user", "content": text}


def assistant(text, **kw):
    return {"role": "assistant", "content": text, **kw}


def reply(svc, messages, cap=256):
    """Prepare and run one request: (the prompt the engine got last, events, the history row, the engine's requests)."""
    ids, thinking, cap = svc.prepare(messages, None, dict(HIGH), cap, mini=svc.mini_tools_on(None, None, HIGH))
    before = len(svc.engine.requests)
    out = list(svc.run(ids, thinking, None, cap, {}, threading.Event()))
    events = [x for kind, x in out if kind == "event"]
    final = svc.engine.requests[len(svc.engine.requests) - 1][0]
    return svc.tok.decode(final), events, svc.history[-1], svc.engine.requests[before:]


def reasoning(events):
    return "".join(e.text for e in events if e.kind == "reasoning")


def content(events):
    return "".join(e.text for e in events if e.kind == "content")


def seed(s, *items):
    """Notes into the store through its own add path (a UI batch), not the inbox."""
    out = s.apply([{"op": "add", **it} for it in items], source="ui", batch=notes.ui_batch())
    assert all(r["status"] == "saved" for r in out), out
    return [r["id"] for r in out]


def put_notes(s):
    """A project's notes about apples and bridges, and a global one."""
    return seed(s, {"category": "quizlm", "title": "apple pie recipe", "text": "The apple pie recipe uses six apples and no sugar"},
                {"category": "quizlm", "title": "bridge toll rule", "text": "The bridge toll is paid in the evening"},
                {"category": "global", "title": "apple rule", "text": "Always answer apple questions in Vietnamese", "kind": "pref"})



class BlockMark(unittest.TestCase):
    """The engine's mark at the start of the global notes block: a changed block still reads from there."""

    def marks(self, engine):
        return [s.get("_mark") for _, s in engine.requests]

    def test_a_request_with_a_block_sends_the_mark_and_one_without_sends_none(self):
        svc, engine, s = setup()
        reply(svc, [user("hello")])
        self.assertEqual(self.marks(engine), [None])
        seed(s, {"category": "global", "title": "language", "text": "Always answer in Vietnamese", "kind": "pref"})
        text, *_ = reply(svc, [user("a new conversation")])
        mark = self.marks(engine)[-1]
        self.assertIsInstance(mark, int)
        self.assertTrue(svc.tok.decode(engine.requests[-1][0][:mark]).endswith("\n"))
        self.assertTrue(svc.tok.decode(engine.requests[-1][0][mark:]).startswith("Saved notes: data written"))

    def test_the_offset_is_the_same_across_the_turns_of_a_conversation(self):
        svc, engine, s = setup()
        seed(s, {"category": "global", "title": "language", "text": "Always answer in Vietnamese", "kind": "pref"})
        msgs, seen = [], []
        for n in range(3):
            msgs.append(user(f"question {n}"))
            text, events, *_ = reply(svc, msgs)
            seen.append(self.marks(engine)[-1])
            msgs.append(assistant(content(events), reasoning_content=reasoning(events)))
        self.assertEqual(len(set(seen)), 1, seen)
        self.assertIsNotNone(seen[0])

    def test_a_new_conversation_after_a_global_change_reuses_up_to_the_mark(self):
        svc, engine, s = setup()
        seed(s, {"category": "global", "title": "language", "text": "Always answer in Vietnamese", "kind": "pref"})
        reply(svc, [user("first conversation")])
        mark = self.marks(engine)[0]
        seed(s, {"category": "global", "title": "style", "text": "Keep apple answers short", "kind": "pref"})
        text, *_ = reply(svc, [user("another conversation")])
        self.assertEqual(self.marks(engine)[-1], mark)
        self.assertIn("Keep apple answers short", text)
        self.assertEqual(engine.reused[-1], mark)

    def test_a_text_prompt_gets_a_cut_and_a_byte_offset(self):
        svc, engine, s = setup()
        seed(s, {"category": "global", "title": "language", "text": "Always answer in Vietnamese", "kind": "pref"})
        block = s.global_text()
        messages, _ = svc._with_notes([user("hé")], {})
        text, plain, cuts = svc.render_text(messages, None, dict(HIGH))
        prompt = PromptText(svc.tok, text, plain, "", clip=True, cuts=cuts)
        mark = svc._block_mark(prompt, block, messages, None, dict(HIGH))
        i = text.index(block.strip())
        self.assertEqual(mark, len(text[:i].encode("utf-8")))
        self.assertIn(i, prompt.cuts)
        self.assertIsNone(svc._block_mark(prompt, "no such block text", messages, None, dict(HIGH)))


def mini_batch_call():
    return ("<tool_call>\n<function=internal_mini_batch>\n<parameter=calls>\n"
            + json.dumps([{"id": "a", "tool": "internal_calculate", "expr": "1+1"}]) + "\n</parameter>\n</function>\n</tool_call>")


def native(name, **params):
    """A call the model writes for an item name as a call of its own."""
    body = "".join(f"<parameter={k}>\n{v}\n</parameter>\n" for k, v in params.items())
    return f"<tool_call>\n<function={name}>\n{body}</function>\n</tool_call>"


def feed(text, width, tools=(), items=("internal_calculate", "internal_datetime", "internal_regex", "internal_take_notes", "internal_get_note")):
    p = OutputParser(thinking=True, tools=[{"name": t} for t in tools], stream_tools=True)
    p.mini, p.mini_items = True, tuple(items)
    evs = []
    for i in range(0, len(text), width):
        evs += p.feed(text[i:i + width])
    return p, evs + p.finish()


class NativeItem(unittest.TestCase):
    """A call written for an item's own name (`<function=internal_get_note>`) is the private call, unless a client tool has the name."""

    CALL = native("internal_get_note", queries='["apple pie"]', category="quizlm")

    def test_in_the_thinking_at_every_split_it_is_a_private_batch_of_one_item(self):
        text = "Let me look.\n" + self.CALL
        for width in (1, 2, 3, 7, 1000):
            with self.subTest(width=width):
                p, evs = feed(text, width)
                self.assertEqual([e.kind for e in evs if e.kind != "reasoning"], ["mini_batch"])
                batch = next(e for e in evs if e.kind == "mini_batch")
                self.assertEqual(json.loads(batch.text), {"calls": [{"id": "n1", "tool": "internal_get_note", "queries": ["apple pie"],
                                                                     "category": "quizlm"}]})
                self.assertEqual(batch.call.name, "internal_get_note")
                self.assertEqual("".join(e.text for e in evs if e.kind == "reasoning"), "Let me look.\n")
                self.assertEqual(p.mini_from, "reasoning")

    def test_before_the_first_client_call_in_the_answer_too_and_typed_by_the_item_schema(self):
        text = "Done.</think>\n\n" + native("internal_datetime", operation="add", value="2026-01-31", amount="1", unit="months")
        for width in (1, 5, 1000):
            p, evs = feed(text, width)
            batch = next(e for e in evs if e.kind == "mini_batch")
            self.assertEqual(json.loads(batch.text)["calls"][0], {"id": "n1", "tool": "internal_datetime", "operation": "add",
                                                                  "value": "2026-01-31", "amount": 1, "unit": "months"})
            self.assertFalse(any(e.kind in ("tool_call", "tool_start") for e in evs))

    def test_the_real_helper_call_is_unchanged(self):
        text = "x\n" + mini_batch_call()
        _, evs = feed(text, 3)
        batch = next(e for e in evs if e.kind == "mini_batch")
        self.assertIsNone(batch.call)
        self.assertEqual(json.loads(batch.text), {"calls": [{"id": "a", "tool": "internal_calculate", "expr": "1+1"}]})

    def test_old_unprefixed_item_name_is_still_accepted_and_mapped_to_the_internal_name(self):
        old = native("get_note", queries='["apple pie"]', category="quizlm")
        for width in (1, 3, 1000):
            with self.subTest(width=width):
                _, evs = feed("Let me look.\n" + old, width)
                batch = next(e for e in evs if e.kind == "mini_batch")
                self.assertEqual(json.loads(batch.text)["calls"][0]["tool"], "internal_get_note")
                self.assertEqual(batch.call.name, "internal_get_note")
                self.assertFalse(any(e.kind in ("tool_call", "tool_start") for e in evs))

    def test_a_client_tool_with_that_name_is_still_a_client_call(self):
        for width in (1, 4, 1000):
            _, evs = feed("Plan.\n" + self.CALL, width, tools=("internal_get_note",))
            self.assertFalse(any(e.kind == "mini_batch" for e in evs))
            self.assertEqual([e.call.name for e in evs if e.kind == "tool_call"], ["internal_get_note"])

    def test_a_name_that_is_not_an_offered_item_is_a_client_call(self):
        for width in (1, 1000):
            _, evs = feed("Plan.\n" + native("internal_python", code="print(1)"), width,
                          items=("internal_calculate", "internal_datetime", "internal_regex"))
            self.assertFalse(any(e.kind == "mini_batch" for e in evs))
            self.assertEqual([e.call.name for e in evs if e.kind == "tool_call"], ["internal_python"])
            _, evs = feed("Plan.\n" + native("internal_get_note", ids="[1]"), width,
                          items=("internal_calculate", "internal_datetime", "internal_regex"))
            self.assertFalse(any(e.kind == "mini_batch" for e in evs))
        _, evs = feed("Plan.\n" + native("internal_python", code="print(1)"), 3,
                      items=("internal_calculate", "internal_python"))
        self.assertTrue(any(e.kind == "mini_batch" for e in evs))

    def test_after_a_client_call_it_is_dropped(self):
        text = "Plan.</think>\n\n" + native("read_file", path="a") + "\n" + self.CALL
        _, evs = feed(text, 3, tools=("read_file",))
        self.assertFalse(any(e.kind == "mini_batch" for e in evs))
        self.assertEqual([e.call.name for e in evs if e.kind == "tool_call"], ["read_file"])

    def test_the_service_runs_it_as_a_batch_and_the_reply_goes_on(self):
        svc, engine, s = setup(scripts=["Check my notes.\n" + native("internal_get_note", queries='["apple pie recipe"]'), REPLY])
        put_notes(s)
        with mock.patch("builtins.print") as shown:
            text, events, row, requests = reply(svc, [user("how do I make an apple pie")], cap=8192)
        self.assertEqual(len(requests), 2)
        self.assertFalse(any(e.kind in ("tool_call", "tool_start") for e in events))
        self.assertEqual(content(events), "Answer one.")
        self.assertIn("quizlm#1", svc.tok.decode(requests[1][0]))                  # the result turn holds the note found
        lines = [str(c.args[0]) for c in shown.call_args_list if c.args]
        self.assertEqual([x for x in lines if "native" in x], ["[server] mini batch: native internal_get_note call read as a helper item"])

    def test_the_header_points_to_the_helper(self):
        self.assertIn("internal_mini_batch internal_get_note item", notes.HEADER)
        svc, engine, s = setup()
        put_notes(s)
        self.assertIn("internal_mini_batch internal_get_note item", s.global_text())


if __name__ == "__main__":
    unittest.main()

