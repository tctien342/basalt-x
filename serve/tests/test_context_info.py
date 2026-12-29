"""The context item and the context milestones (serve/mini_batch.py `context` item, `helper(ctx=)`, `milestone`;
serve/notes.py `ctxs`; serve/service_prompt.py `_context_line`, `_context_echo`, `_context_anchor`): the model gets the real
number of tokens its context holds instead of guessing it."""
from __future__ import annotations

import contextlib
import hashlib
import io
import json
import re
import sqlite3
import threading
import unittest
from pathlib import Path
from unittest import mock

from serve import mini_batch
from serve.engine.mock import MockEngine
from serve.frontend import ChatTemplate, Event
from serve.models.qwen import Qwen
from serve.models.qwen4 import Qwen4
from serve.prompt import PromptText
from serve.service import GEN_PROMPT, Service, conversation_keys
from serve.tests import test_qwen_mini_tools as flash
from serve.tests.test_notes import rows, store
from serve.tests.test_thinking_batch import Tok, calc, frame

TEMPLATE = Path(__file__).resolve().parents[1] / "chat_template.jinja"
HIGH = {"reasoning_effort": "high"}
CTX = 40000
LINE = re.compile(r"\[context: [\d,]+ / [\d,]+ tokens used[^\]]*\]")


def user(text):
    return {"role": "user", "content": text}


def assistant(text="a", **kw):
    return {"role": "assistant", "content": text, **kw}


def batch(*items):
    return json.dumps({"calls": list(items)})


def ctx_item(name="c", **kw):
    return {"id": name, "tool": "internal_context", **kw}


class TextEngine(MockEngine):
    """Counts the text like an engine would (one token per byte here, a special token one) and answers with the script."""
    takes_text = True

    def generate(self, ids, max_new, sampling, cancel, embeddings=None, session=None):
        if isinstance(ids, PromptText):
            n = len(Tok().encode(ids.text, parse_special=True))
            ids.set_counted(n, max_new)
            yield None
            ids = ids.ids()
        yield from super().generate(ids, max_new, sampling, cancel, embeddings)


def make(text=True, ctx=CTX, scripts=("ok",), qwen4=False):
    """A Flash-Next (or, with `qwen4`, a Qwen4) service with a note store whose request context is `ctx`."""
    tok = Tok()
    engine = (TextEngine if text else MockEngine)(tok, list(scripts), max_context=ctx)
    dialect = Qwen4() if qwen4 else Qwen()
    svc = Service(engine, tok, dialect.template("") if qwen4 else ChatTemplate.from_file(TEMPLATE), dialect=dialect)
    svc.mini_tools_helper = True
    svc.answer_room = 0
    svc.notes = store()
    svc.request_context = lambda: ctx
    return svc, engine


def prep(svc, messages):
    return svc.prepare(messages, None, dict(HIGH), 64, mini=svc.mini_tools_on(None, None, HIGH))[0]


def text_of(prompt):
    return prompt.text if isinstance(prompt, PromptText) else Tok().decode(list(prompt))


def lines_of(prompt):
    return LINE.findall(text_of(prompt))


def size(messages, text=True, qwen4=False):
    """The tokens the prompt of `messages` has before any milestone line (a fresh service and store measure it)."""
    body = text_of(prep(make(text, qwen4=qwen4)[0], messages))
    return len(Tok().encode(re.sub(LINE.pattern + "\n", "", body), parse_special=True))


def grow(messages, pct, text=True, qwen4=False):
    """`messages` plus a turn that makes the prompt exactly `pct` percent of CTX."""
    more = [*messages, assistant(), user("")]
    return [*messages, assistant(), user("x" * (CTX * pct // 100 - size(more, text, qwen4)))]


class ContextItem(unittest.TestCase):
    def one(self, item, context=(341000, 524288)):
        return mini_batch.execute(batch(item), "", 1, context=context)[0]

    def test_the_row_has_used_max_left_percent_and_a_summary(self):
        row = self.one(ctx_item())
        self.assertEqual({k: row[k] for k in ("id", "used", "max", "left", "percent")},
                         {"id": "c", "used": 341000, "max": 524288, "left": 183288, "percent": 65.0})
        self.assertEqual(row["summary"], "341K / 524K (65%)")
        self.assertNotIn("error", row)
        self.assertEqual(self.one(ctx_item(), (340000, 524288))["percent"], 64.8)
        self.assertEqual(self.one(ctx_item(), (340000, 524288))["summary"], "340K / 524K (64%)")   # the percent is floored

    def test_the_model_reads_the_numbers_only(self):
        rows_ = mini_batch.execute(batch(ctx_item()), "", 1, context=(341000, 524288))
        self.assertEqual(json.loads(mini_batch.packed(rows_)),
                         [{"id": "c", "used": 341000, "max": 524288, "left": 183288, "percent": 65.0}])

    def test_it_takes_no_field(self):
        row = self.one(ctx_item(expr="1"))
        self.assertEqual(row["error"], "internal_context has no field expr; its fields are none")

    def test_without_a_context_it_is_unavailable(self):
        self.assertEqual(self.one(ctx_item(), None)["error"], "internal_context is not available here")

    def test_it_is_offered_in_all_four_variants(self):
        for python in (False, True):
            for notes in (False, True):
                _, tool = mini_batch.helper(python, notes)
                enum = tool["parameters"]["properties"]["calls"]["items"]["properties"]["tool"]["enum"]
                self.assertIn("internal_context", enum, (python, notes))

    def test_it_runs_without_a_sandbox_or_a_store_and_next_to_other_items(self):
        rows_ = mini_batch.execute(batch(calc("a", "2+2"), ctx_item()), "", 1, context=(10, 100))
        self.assertEqual([r["id"] for r in rows_], ["a", "c"])
        self.assertEqual(rows_[1]["left"], 90)

    def test_the_notice_line_shows_the_summary(self):
        rows_ = mini_batch.execute(batch(ctx_item()), "", 1, context=(341000, 524288))
        self.assertIn("internal_context → 341K / 524K (65%)", mini_batch.notice(rows_))
        self.assertIn("✗ internal_context is not available here", mini_batch.notice(mini_batch.execute(batch(ctx_item()), "", 1)))


class Sentence(unittest.TestCase):
    def test_each_variant_is_its_constant_then_one_fixed_sentence(self):
        constants = {(False, False): mini_batch.INSTRUCTIONS, (True, False): mini_batch.INSTRUCTIONS_PYTHON,
                     (False, True): mini_batch.INSTRUCTIONS_NOTES, (True, True): mini_batch.INSTRUCTIONS_PYTHON_NOTES}
        for (python, notes), constant in constants.items():
            with self.subTest(python=python, notes=notes):
                text, tool = mini_batch.helper(python, notes, 524288)
                self.assertEqual(mini_batch.helper(python, notes, 524288)[0], text)
                self.assertTrue(text.startswith(constant))
                self.assertEqual(text, constant + " " + mini_batch.context_sentence(524288))
                self.assertIn("524,288", text)
                self.assertIs(tool, mini_batch.helper(python, notes)[1])
                self.assertEqual(mini_batch.helper(python, notes), (constant, tool))     # without ctx: unchanged

    def test_the_sentence_says_what_the_model_can_use(self):
        text = mini_batch.context_sentence(524288)
        self.assertEqual(text, "Your context window is 524,288 tokens. An internal_context item (no other fields) gives the exact "
                               "tokens used and left, and a [context: ...] line reports a "
                               "milestone; use these and never guess or estimate your context usage.")

    def test_prepare_puts_it_at_the_end_of_the_helper_text(self):
        svc, _ = make(False)
        text = text_of(prep(svc, [user("hi")]))
        self.assertIn(mini_batch.INSTRUCTIONS_NOTES + " Your context window is 40,000 tokens.", text)


class Milestones(unittest.TestCase):
    def test_none_below_the_first(self):
        self.assertIsNone(mini_batch.milestone(5999, 20000, 0))
        self.assertIsNone(mini_batch.milestone(0, 20000, 0))

    def test_exactly_at_a_threshold_counts(self):
        self.assertEqual(mini_batch.milestone(6000, 20000, 0), (30, "[context: 6,000 / 20,000 tokens used (30%), 14,000 left]"))
        self.assertEqual(mini_batch.milestone(9000, 20000, 30)[0], 45)

    def test_a_jump_gives_one_line_with_the_highest_threshold(self):
        level, line = mini_batch.milestone(14000, 20000, 0)
        self.assertEqual(level, 65)
        self.assertEqual(line, "[context: 14,000 / 20,000 tokens used (70%), 6,000 left]")
        self.assertEqual(mini_batch.milestone(19000, 20000, 65)[0], 90)

    def test_an_announced_level_is_not_repeated(self):
        self.assertIsNone(mini_batch.milestone(7000, 20000, 30))
        self.assertIsNone(mini_batch.milestone(13000, 20000, 65))
        self.assertEqual(mini_batch.milestone(14000, 20000, 45)[0], 65)

    def test_past_the_last_there_is_none(self):
        self.assertIsNone(mini_batch.milestone(19900, 20000, 90))
        self.assertEqual(mini_batch.milestone(341000, 524288, 0)[1],
                         "[context: 341,000 / 524,288 tokens used (65%), 183,288 left]")


class Store(unittest.TestCase):
    def test_get_returns_the_last_existing_key_and_every_line(self):
        s = store()
        self.assertEqual(s.ctx_get(["a", "b"]), (None, {}))
        s.ctx_put("a", 30, "line a")
        s.ctx_put("c", 45, None)
        row, lines = s.ctx_get(["a", "b", "c", "d"])
        self.assertEqual((row["key"], row["level"], row["line"]), ("c", 45, None))
        self.assertEqual(lines, {"a": "line a"})
        self.assertEqual(s.ctx_get(["a", "b"])[0]["key"], "a")
        self.assertEqual(s.ctx_get([]), (None, {}))

    def test_put_and_anchor_keep_each_others_columns(self):
        s = store()
        s.ctx_put("a", 30, "line a")
        s.ctx_anchor("a", 100, "hash", 55)
        s.ctx_put("a", 45, "line b")
        row = s.ctx_get(["a"])[0]
        self.assertEqual({k: row[k] for k in ("level", "line", "k", "h", "n")}, {"level": 45, "line": "line b", "k": 100, "h": "hash", "n": 55})
        s.ctx_anchor("a", 200, "h2", 99)
        row = s.ctx_get(["a"])[0]
        self.assertEqual({k: row[k] for k in ("level", "line", "k", "h", "n")}, {"level": 45, "line": "line b", "k": 200, "h": "h2", "n": 99})
        s.ctx_anchor("z", 1, "h", 1)                    # an anchor first: the level starts at 0
        self.assertEqual((s.ctx_get(["z"])[0]["level"], s.ctx_get(["z"])[0]["line"]), (0, None))

    def test_the_convs_table_is_unchanged(self):
        s = store()
        self.assertEqual([r[1] for r in rows(s, "PRAGMA table_info(convs)")], ["key", "rev", "at"])

    def test_prune_deletes_old_rows_of_both_tables(self):
        s = store()
        s.conv_put("old", 0)
        s.ctx_put("old", 30, "x")
        s.ctx_put("new", 30, "y")
        with sqlite3.connect(s.path) as db:
            db.execute("UPDATE convs SET at = 1")
            db.execute("UPDATE ctxs SET at = 1 WHERE key = 'old'")
        self.assertEqual(s.prune(), 1)
        self.assertEqual([r[0] for r in rows(s, "SELECT key FROM ctxs")], ["new"])


class Line(unittest.TestCase):
    def test_a_line_follows_the_generation_prompt_once_per_threshold(self):
        for text in (True, False):
            with self.subTest(text=text):
                svc, _ = make(text)
                first = [user("x" * 10)]
                self.assertEqual(lines_of(prep(svc, first)), [])               # far under 30%
                t1 = grow(first, 35, text)
                p1 = prep(svc, t1)
                self.assertEqual(lines_of(p1), ["[context: 14,000 / 40,000 tokens used (35%), 26,000 left]"])
                self.assertTrue(text_of(p1).endswith(GEN_PROMPT + lines_of(p1)[0] + "\n"))
                t2 = grow(t1, 40, text)                                        # same level: no line
                self.assertEqual(lines_of(prep(svc, t2)), [])
                p3 = prep(svc, grow(t2, 50, text))                             # the next threshold
                self.assertEqual(lines_of(p3), ["[context: 20,000 / 40,000 tokens used (50%), 20,000 left]"])
                self.assertEqual(lines_of(prep(svc, grow(grow(t2, 50, text), 55, text))), [])

    def test_a_fixed_cap_that_fills_the_context_gets_no_line(self):
        svc, _ = make(True)
        messages = grow([user("q")], 35)
        p = svc.prepare(messages, None, dict(HIGH), CTX - 14000 - 8 - 10, mini=svc.mini_tools_on(None, None, HIGH))[0]
        self.assertEqual(lines_of(p), [])                                      # the line would not fit: none, level kept
        self.assertEqual(lines_of(prep(svc, messages)), ["[context: 14,000 / 40,000 tokens used (35%), 26,000 left]"])

    def test_the_line_is_plain_text_and_the_prompt_keeps_its_kind(self):
        svc, _ = make(True)
        p = prep(svc, grow([user("q")], 35))
        self.assertIsInstance(p, PromptText)
        self.assertEqual(p.plain[-1], (len(p.body) - len(lines_of(p)[0]) - 1, len(p.body)))
        ids = prep(make(False)[0], grow([user("q")], 35, False))
        self.assertIsInstance(ids, list)
        self.assertEqual(Tok().decode(ids[-len(Tok().encode(lines_of(ids)[0] + "\n")):]), lines_of(ids)[0] + "\n")

    def test_a_jump_gives_one_line_with_the_highest_threshold_then_only_later_ones(self):
        svc, _ = make(True)
        first = [user("x" * 10)]
        prep(svc, first)
        jump = grow(first, 70)
        self.assertEqual(lines_of(prep(svc, jump)), ["[context: 28,000 / 40,000 tokens used (70%), 12,000 left]"])
        self.assertEqual(lines_of(prep(svc, grow(jump, 75))), [])
        self.assertEqual(len(lines_of(prep(svc, grow(grow(jump, 75), 85)))), 1)      # 80
        self.assertEqual(len(lines_of(prep(svc, grow(grow(grow(jump, 75), 85), 95)))), 1)   # 90

    def test_regenerate_of_the_same_messages_gets_the_identical_line(self):
        svc, _ = make(True)
        messages = grow([user("q")], 35)
        a, b = prep(svc, messages), prep(svc, messages)
        self.assertEqual(lines_of(a), lines_of(b))
        self.assertEqual(len(lines_of(b)), 1)
        self.assertEqual(text_of(a), text_of(b))
        longer = grow(messages, 40)
        self.assertEqual(lines_of(prep(svc, longer)), [])                             # the level moved on with it

    def test_a_conversation_is_told_nothing_when_it_starts_above_the_next_level_it_already_had(self):
        svc, _ = make(True)
        messages = grow([user("q")], 50)
        self.assertEqual(len(lines_of(prep(svc, messages))), 1)
        self.assertEqual(lines_of(prep(svc, grow(messages, 52))), [])

    def test_an_unrelated_conversation_starts_at_level_zero(self):
        svc, _ = make(True)
        prep(svc, grow([user("one")], 50))
        self.assertEqual(len(lines_of(prep(svc, grow([user("two")], 35)))), 1)

    def test_other_templates_and_thinking_off_get_nothing(self):
        svc, _ = make(True)
        off = {"enable_thinking": False}
        p = svc.prepare(grow([user("q")], 50), None, off, 64, mini=svc.mini_tools_on(None, None, off))[0]
        self.assertEqual(lines_of(p), [])

    def test_without_the_store_nothing_is_added(self):
        svc, _ = make(True)
        svc.notes = None
        self.assertEqual(lines_of(prep(svc, [user("x" * 9000)])), [])


class Qwen4Line(unittest.TestCase):
    """Qwen4's prompt with thinking on ends `<think>` (no newline): the line opens the thinking right after it."""
    OPEN = Qwen4.gen_prompt

    def test_the_dialects_own_opening_is_what_the_prompt_ends_with(self):
        self.assertEqual(Qwen4.gen_prompt, "<|im_start|>assistant\n<think>")
        self.assertEqual(Qwen.gen_prompt, GEN_PROMPT)
        for text in (True, False):
            with self.subTest(text=text):
                svc, _ = make(text, qwen4=True)
                self.assertTrue(text_of(prep(svc, [user("q")])).endswith(self.OPEN))

    def test_a_line_follows_the_think_open_once_per_threshold(self):
        for text in (True, False):
            with self.subTest(text=text):
                svc, _ = make(text, qwen4=True)
                first = [user("x" * 10)]
                self.assertEqual(lines_of(prep(svc, first)), [])
                t1 = grow(first, 35, text, True)
                p1 = prep(svc, t1)
                self.assertEqual(lines_of(p1), ["[context: 14,000 / 40,000 tokens used (35%), 26,000 left]"])
                self.assertTrue(text_of(p1).endswith(self.OPEN + lines_of(p1)[0] + "\n"))
                self.assertEqual(lines_of(prep(svc, grow(t1, 40, text, True))), [])          # same level: none
                p3 = prep(svc, grow(grow(t1, 40, text, True), 50, text, True))
                self.assertEqual(lines_of(p3), ["[context: 20,000 / 40,000 tokens used (50%), 20,000 left]"])

    def test_the_text_prompt_keeps_the_line_plain_and_the_count_exact(self):
        svc, _ = make(True, qwen4=True)
        p = prep(svc, grow([user("q")], 35, True, True))
        self.assertIsInstance(p, PromptText)
        self.assertEqual(p.plain[-1], (len(p.body) - len(lines_of(p)[0]) - 1, len(p.body)))
        line = lines_of(p)[0]
        out = list(svc.run(p, True, None, 64, {}, threading.Event()))
        self.assertEqual((out[0][1].kind, out[0][1].text), ("reasoning", line + "\n"))
        row = svc.notes.ctx_get(conversation_keys(grow([user("q")], 35, True, True)))[0]
        self.assertEqual(row["k"], len(p.body) - len(self.OPEN) - len(line) - 1)        # the anchor stops before the open
        self.assertEqual(row["n"] + len(Tok().encode(p.body[row["k"]:], parse_special=True, plain=[(len(self.OPEN), len(p.body) - row["k"])]
                                                     )), p.n)

    def test_the_line_comes_back_into_the_reasoning_the_client_echoes(self):
        svc, _ = make(True, qwen4=True)
        first = grow([user("q")], 35, True, True)
        line = lines_of(prep(svc, first))[0]
        call = {"id": "c1", "type": "function", "function": {"name": "f", "arguments": {}}}
        messages = [*first, assistant("", tool_calls=[call], reasoning_content="I will check the file."),
                    {"role": "tool", "tool_call_id": "c1", "content": "res"}]
        self.assertIn("<think>" + line + "\nI will check the file.</think>", text_of(prep(svc, messages)))

    def test_thinking_off_gets_nothing(self):
        svc, _ = make(True, qwen4=True)
        off = {"enable_thinking": False}
        p = svc.prepare(grow([user("q")], 50, True, True), None, off, 64, mini=svc.mini_tools_on(None, None, off))[0]
        self.assertEqual(lines_of(p), [])

    def test_a_dialect_without_an_opening_gets_nothing(self):
        svc, _ = make(True)
        svc.dialect.gen_prompt, saved = "", svc.dialect.gen_prompt
        try:
            self.assertEqual(lines_of(prep(svc, grow([user("q")], 35, True, True))), [])
        finally:
            svc.dialect.gen_prompt = saved


class Counting(unittest.TestCase):
    def test_a_prompt_far_below_the_next_threshold_is_not_tokenized(self):
        svc, _ = make(True)
        out = io.StringIO()
        with mock.patch.object(PromptText, "ids", side_effect=AssertionError("tokenized")), contextlib.redirect_stdout(out):
            p = prep(svc, [user("x" * 100)])
        self.assertNotIn("context:", out.getvalue())
        self.assertIsNone(p._ids)
        self.assertEqual(lines_of(p), [])

    def test_the_first_long_request_is_counted_in_full_and_logged(self):
        svc, _ = make(True)
        out = io.StringIO()
        with contextlib.redirect_stdout(out):
            p = prep(svc, grow([user("q")], 35))
        self.assertRegex(out.getvalue(), r"\[server\] context milestone 30%: 14,000 / 40,000 tokens \(count \d+ ms\)")
        self.assertEqual(len(p.ids()), 14000 + len(Tok().encode(lines_of(p)[0] + "\n")))

    def test_the_anchor_count_equals_the_full_count(self):
        svc, engine = make(True)
        first = grow([user("q")], 32)
        p1 = prep(svc, first)
        self.assertEqual(len(lines_of(p1)), 1)
        done = list(svc.run(p1, True, None, 64, {}, threading.Event()))
        self.assertEqual(done[-1][0], "done")
        keys = conversation_keys(first)
        row = svc.notes.ctx_get(keys)[0]
        self.assertEqual(row["k"], len(p1.body) - len(GEN_PROMPT) - len(lines_of(p1)[0]) - 1)
        self.assertEqual(row["h"], hashlib.sha256(p1.body[:row["k"]].encode()).hexdigest())
        self.assertEqual(row["n"], len(Tok().encode(p1.body[:row["k"]], parse_special=True)))
        second = grow(first, 47)
        with mock.patch.object(PromptText, "ids", side_effect=AssertionError("tokenized")):
            p2 = prep(svc, second)                       # the delta path: only the added text is tokenized
        self.assertEqual(lines_of(p2), ["[context: 18,800 / 40,000 tokens used (47%), 21,200 left]"])
        self.assertEqual(18800, size(second))

    def test_an_anchor_that_no_longer_matches_falls_back_to_the_full_count(self):
        svc, _ = make(True)
        first = grow([user("q")], 32)
        keys = conversation_keys(first)
        prep(svc, first)
        svc.notes.ctx_anchor(keys[-1], 50, "not the hash", 12)
        second = grow(first, 47)
        self.assertEqual(lines_of(prep(svc, second)), ["[context: 18,800 / 40,000 tokens used (47%), 21,200 left]"])

    def test_the_bound_path_skips_counting_when_the_bytes_cannot_reach_the_threshold(self):
        svc, _ = make(True)
        small = [user("x" * 100)]
        with mock.patch.object(PromptText, "ids", side_effect=AssertionError("tokenized")):
            self.assertIsNone(svc._context_used(prep(svc, small), None, CTX, 30))
        self.assertEqual(svc.notes.ctx_get(conversation_keys(small))[0]["level"], 0)


class Echo(unittest.TestCase):
    CALL = {"id": "c1", "type": "function", "function": {"name": "f", "arguments": {}}}

    def conversation(self, svc, reasoning="I will check the file."):
        first = grow([user("q")], 35)
        line = lines_of(prep(svc, first))[0]
        reply = assistant("", tool_calls=[self.CALL], **({"reasoning_content": reasoning} if reasoning is not None else {}))
        return line, [*first, reply, {"role": "tool", "tool_call_id": "c1", "content": "res"}]

    def test_the_line_comes_back_into_the_reasoning_the_client_echoes(self):
        for text in (True, False):
            with self.subTest(text=text):
                svc, _ = make(text)
                line, messages = self.conversation(svc)
                self.assertIn(line + "\nI will check the file.", text_of(prep(svc, messages)))

    def test_it_is_not_duplicated_when_the_reasoning_has_it(self):
        svc, _ = make(True)
        line, messages = self.conversation(svc, reasoning="[context: 14,000 / 40,000 tokens used (35%), 26,000 left]\nI will check.")
        got = text_of(prep(svc, messages))
        self.assertEqual(got.count("[context: 14,000"), 1)
        self.assertEqual(got.count(line), 1)

    def test_no_echoed_reasoning_nothing_is_inserted(self):
        svc, _ = make(True)
        line, messages = self.conversation(svc, reasoning=None)
        self.assertEqual(text_of(prep(svc, messages)).count(line), 0)
        line, messages = self.conversation(svc, reasoning="  \n")
        self.assertEqual(text_of(prep(svc, messages)).count(line), 0)

    def test_a_turn_without_a_line_is_not_touched(self):
        svc, _ = make(True)
        first = [user("q")]
        prep(svc, first)
        messages = [*first, assistant("", tool_calls=[self.CALL], reasoning_content="plain thought"),
                    {"role": "tool", "tool_call_id": "c1", "content": "res"}]
        got = text_of(prep(svc, messages))
        self.assertIn("plain thought", got)
        self.assertEqual(LINE.findall(got), [])


class SystemTurn(unittest.TestCase):
    """The template as the server loads it takes a system turn inside a conversation: the line has one, before the thinking opens and not in it."""

    def make(self, text, scripts=("ok",)):
        svc, engine = make(text, scripts=scripts)
        svc.template = svc.dialect.template(TEMPLATE.read_text(encoding="utf-8"))
        self.assertTrue(svc.dialect.late_system)
        return svc, engine

    def test_the_line_stands_before_the_thinking_and_the_next_prompt_starts_with_what_was_read(self):
        for text in (True, False):
            with self.subTest(text=text):
                svc, _ = self.make(text)
                first = grow([user("q")], 35, text)
                p = prep(svc, first)
                (line,), read = lines_of(p), text_of(p)
                self.assertTrue(read.endswith("<|im_end|>\n<|im_start|>system\n" + line + "<|im_end|>\n" + GEN_PROMPT), read[-200:])
                self.assertEqual(text_of(prep(svc, first)), read)                    # the same messages again
                out = [x for kind, x in svc.run(p, True, None, 64, {}, threading.Event()) if kind == "event"]
                self.assertFalse(any("[context:" in (e.text or "") for e in out))
                for thought in ("I will check.", None):                             # a client that sends no thinking back has the turn too
                    reply = assistant("Fine.", **({"reasoning_content": thought} if thought else {}))
                    got = text_of(prep(svc, [*first, reply, user("And now?")]))
                    self.assertEqual(got.count(line), 1)
                    self.assertTrue(got.startswith(read[:-len(GEN_PROMPT)]))
                self.assertTrue(text_of(prep(svc, [*first, assistant("Fine.", reasoning_content="I will check."), user("And now?")])).startswith(read + "I will check.\n</think>\n\nFine."))

    def test_it_follows_what_else_the_server_says_there(self):
        svc, _ = self.make(True)
        first = grow([user("q")], 35)
        said = [*first[:-1], svc._told(first[-1], "[Note]")]
        line = lines_of(prep(svc, first))[0]
        got = svc.render_text([*said[:-1], {**said[-1], "_context": line}], None, dict(HIGH))[0]
        self.assertIn("<|im_start|>system\n[Note]<|im_end|>\n<|im_start|>system\n" + line + "<|im_end|>\n", got)

    def test_an_older_reply_that_starts_with_the_line_stays(self):
        svc, _ = self.make(True)
        first = grow([user("q")], 35)
        line = lines_of(prep(svc, first))[0]
        got = text_of(prep(svc, [*first, assistant("Fine.", reasoning_content=line + "\nI will check."), user("And now?")]))
        self.assertEqual((got.count(line), "<think>\n" + line in got), (1, True))

    def test_the_anchor_count_equals_the_full_count(self):
        svc, _ = self.make(True)
        first = grow([user("q")], 32)
        p = prep(svc, first)
        list(svc.run(p, True, None, 64, {}, threading.Event()))
        row = svc.notes.ctx_get(conversation_keys(first))[0]
        self.assertTrue(p.body[row["k"]:].startswith("<|im_start|>system\n[context:"))
        self.assertEqual(row["n"], len(Tok().encode(p.body[:row["k"]], parse_special=True)))


class Failures(unittest.TestCase):
    def test_a_store_error_leaves_the_prompt_unchanged(self):
        messages = grow([user("q")], 35)
        for name in ("ctx_put", "ctx_get"):
            with self.subTest(name=name):
                svc, _ = make(True)
                out = io.StringIO()
                with mock.patch.object(svc.notes, name, side_effect=sqlite3.OperationalError("disk")), contextlib.redirect_stdout(out):
                    p = prep(svc, messages)
                self.assertEqual(lines_of(p), [])
                self.assertTrue(text_of(p).endswith(GEN_PROMPT))
                self.assertIn("[server] context: OperationalError: disk", out.getvalue())
                self.assertEqual(len(lines_of(prep(svc, messages))), 1)        # the store works again: announced now

    def test_a_failed_put_does_not_leave_a_line_behind_in_the_run(self):
        svc, _ = make(True)
        with mock.patch.object(svc.notes, "ctx_put", side_effect=sqlite3.OperationalError("disk")), \
                contextlib.redirect_stdout(io.StringIO()):
            p = prep(svc, grow([user("q")], 35))
            events = [x for kind, x in svc.run(p, True, None, 64, {}, threading.Event()) if kind == "event"]
        self.assertNotIn("[context:", "".join(e.text or "" for e in events if e.kind == "reasoning"))


class Reply(unittest.TestCase):
    def test_the_line_is_the_first_event_as_reasoning(self):
        for text in (True, False):
            with self.subTest(text=text):
                svc, _ = make(text)
                p = prep(svc, grow([user("q")], 35, text))
                out = list(svc.run(p, True, None, 64, {}, threading.Event()))
                first = out[0]
                self.assertEqual(first[0], "event")
                self.assertEqual((first[1].kind, first[1].text), ("reasoning", lines_of(p)[0] + "\n"))

    def test_no_line_no_extra_event(self):
        svc, _ = make(True)
        p = prep(svc, [user("q")])
        out = list(svc.run(p, True, None, 64, {}, threading.Event()))
        self.assertFalse(any(kind == "event" and e.kind == "reasoning" and "[context:" in (e.text or "") for kind, e in out))

    def test_a_context_item_reads_the_tokens_the_engine_holds(self):
        first = "Checking.\n" + frame(ctx_item())
        svc, engine = flash.service([first, "Fine.\n</think>\n\nok"])
        prompt, events, _ = flash.run(svc, [user("How full are you?")], HIGH)
        (a, _), (b, _) = engine.requests
        held = len(a) + len(svc.tok.encode(first, parse_special=True))
        self.assertIn(f'"used":{held},"max":16384,"left":{16384 - held},"percent":{round(100 * held / 16384, 1)}',
                      svc.tok.decode(b))
        self.assertIn(f"internal_context → {round(held / 1000)}K / 16K ({100 * held // 16384}%)", "".join(
            e.text or "" for e in events if e.kind == "reasoning"))

    def test_a_context_item_in_a_text_prompt_counts_the_engines_prompt_and_the_reply(self):
        first = "Checking.\n" + frame(ctx_item())
        svc, engine = make(True, scripts=[first, "Fine.\n</think>\n\nok"])
        p = prep(svc, [user("q")])
        list(svc.run(p, True, None, 4096, {}, threading.Event()))
        (a, _), (b, _) = engine.requests
        held = len(a) + len(Tok().encode(first, parse_special=True))
        self.assertIn(f'"used":{held},"max":{CTX},', Tok().decode(b))


if __name__ == "__main__":
    unittest.main()
