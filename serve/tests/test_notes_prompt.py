"""Saved notes in the prompt (serve/service.py `_with_notes`, `conversation_keys`): the global block after the client's
system messages, the block a conversation keeps, the conversation row the next request finds, and its bookkeeping."""
from __future__ import annotations

import sqlite3
import unittest
from pathlib import Path

from serve import mini_batch
from serve.frontend import ChatTemplate
from serve.service import conversation_keys
from serve.tests.test_notes import note, store
from serve.tests.test_thinking_batch import frame, run, service

HIGH = {"reasoning_effort": "high"}
SYSTEM = {"role": "system", "content": "Be brief and polite."}


def user(text):
    return {"role": "user", "content": text}


def assistant(text, **kw):
    return {"role": "assistant", "content": text, **kw}


def setup(**kw):
    s = store()
    svc, engine = service(["ok"], **kw)
    svc.notes = s
    return svc, s


def prompt(svc, messages):
    ids, _, _ = svc.prepare(messages, None, dict(HIGH), 64, mini=svc.mini_tools_on(None, None, HIGH))
    return svc.tok.decode(ids)


def add_global(s, text, **kw):
    out = s.take([note(text, "global", kind="pref", **kw)])["results"][0]
    assert out["status"] == "saved", out


class Keys(unittest.TestCase):
    def test_a_rolling_fingerprint_per_message_without_the_reasoning(self):
        msgs = [SYSTEM, user("hi"), assistant("hello", reasoning_content="thinking one"), user("more")]
        keys = conversation_keys(msgs)
        self.assertEqual(len(keys), 4)
        self.assertTrue(all(len(k) == 32 for k in keys))
        self.assertEqual(conversation_keys(msgs[:2]), keys[:2])
        self.assertEqual(conversation_keys([*msgs[:2], assistant("hello", reasoning_content="other")]), keys[:3])
        self.assertNotEqual(conversation_keys([*msgs[:2], assistant("hello!")])[2], keys[2])
        self.assertNotEqual(conversation_keys([SYSTEM, user("hi!")])[1], keys[1])
        self.assertEqual(conversation_keys([]), [])

    def test_tool_calls_and_ids_are_part_of_a_message(self):
        call = assistant("", tool_calls=[{"id": "c1", "type": "function", "function": {"name": "f", "arguments": "{}"}}])
        a = conversation_keys([user("x"), call, {"role": "tool", "tool_call_id": "c1", "content": "r"}])
        b = conversation_keys([user("x"), call, {"role": "tool", "tool_call_id": "c2", "content": "r"}])
        self.assertEqual(a[:2], b[:2])
        self.assertNotEqual(a[2], b[2])


class Placement(unittest.TestCase):
    def test_the_global_block_ends_the_system_messages_before_the_first_turn(self):
        svc, s = setup()
        add_global(s, "Always answer in Vietnamese")
        text = prompt(svc, [SYSTEM, {"role": "system", "content": "Second rule."}, user("hello there")])
        order = [text.index(x) for x in (mini_batch.INSTRUCTIONS_NOTES[:40], "Be brief and polite.", "Second rule.",
                                         "Saved notes: data written", "global#1 (pref) Always answer in Vietnamese", "hello there")]
        self.assertEqual(order, sorted(order))
        self.assertEqual(len(set(order)), 6)

    def test_without_a_client_system_message_it_follows_the_helper_text(self):
        svc, s = setup()
        add_global(s, "Always answer in Vietnamese")
        text = prompt(svc, [user("hello there")])
        self.assertLess(text.index(mini_batch.INSTRUCTIONS_NOTES[:40]), text.index("Saved notes: data written"))
        self.assertLess(text.index("Saved notes: data written"), text.index("hello there"))

    def test_the_flash_next_template_merges_the_block_into_the_one_system_turn_after_the_client_text(self):
        svc, s = setup()
        add_global(s, "Always answer in Vietnamese")
        template = ChatTemplate.from_file(Path(__file__).resolve().parents[1] / "chat_template.jinja")
        messages = svc._with_notes([SYSTEM, user("hello there")], {})
        text = template.render([{"role": "system", "content": "Helper text."}, *messages])
        self.assertEqual(text.count("<|im_start|>system"), 1)
        order = [text.index(x) for x in ("Helper text.", "Be brief and polite.", "Saved notes: data written", "global#1 (pref)", "hello there")]
        self.assertEqual(order, sorted(order))

    def test_an_empty_store_adds_nothing_and_no_store_adds_no_row(self):
        svc, s = setup()
        self.assertNotIn("Saved notes", prompt(svc, [SYSTEM, user("hi")]))
        self.assertEqual(s.conv_get(conversation_keys([SYSTEM, user("hi")]))["rev"], 0)
        svc.notes = None
        text = prompt(svc, [SYSTEM, user("no store")])
        self.assertNotIn("take_notes", text)
        self.assertNotIn("Saved notes", text)
        self.assertIsNone(s.conv_get(conversation_keys([SYSTEM, user("no store")])))

    def test_a_thinking_off_request_is_unchanged(self):
        svc, s = setup()
        add_global(s, "Always answer in Vietnamese")
        kw = {"enable_thinking": False}
        ids, _, _ = svc.prepare([SYSTEM, user("hi")], None, kw, 64, mini=svc.mini_tools_on(None, None, kw))
        self.assertNotIn("Saved notes", svc.tok.decode(ids))
        self.assertIsNone(s.conv_get(conversation_keys([SYSTEM, user("hi")])))


class Freezing(unittest.TestCase):
    def test_a_global_note_added_mid_conversation_waits_for_the_next_conversation(self):
        svc, s = setup()
        add_global(s, "Rule one is kept")
        turn1 = [SYSTEM, user("first question")]
        p1 = prompt(svc, turn1)
        self.assertIn("Rule one is kept", p1)
        add_global(s, "Rule two is new")
        turn2 = [*turn1, assistant("an answer"), user("second question")]
        p2 = prompt(svc, turn2)
        self.assertIn("Rule one is kept", p2)
        self.assertNotIn("Rule two is new", p2)
        p3 = prompt(svc, [*turn2, assistant("again"), user("third")])
        self.assertNotIn("Rule two is new", p3)
        fresh = prompt(svc, [SYSTEM, user("another conversation")])
        self.assertIn("Rule one is kept", fresh)
        self.assertIn("Rule two is new", fresh)

    def test_a_conversation_that_started_without_notes_stays_without_the_block(self):
        svc, s = setup()
        turn1 = [SYSTEM, user("first question")]
        self.assertNotIn("Saved notes", prompt(svc, turn1))
        add_global(s, "Rule one is new")
        self.assertNotIn("Saved notes", prompt(svc, [*turn1, assistant("a"), user("second")]))
        self.assertIn("Rule one is new", prompt(svc, [SYSTEM, user("another")]))

    def test_a_changed_block_changes_only_the_text_after_the_client_system_messages(self):
        svc, s = setup()
        add_global(s, "Rule one is kept")
        before = prompt(svc, [SYSTEM, user("q one")])
        add_global(s, "Rule two is new")
        after = prompt(svc, [SYSTEM, user("q two")])
        cut = before.index("Saved notes: data written")
        self.assertEqual(before[:cut], after[:cut])
        self.assertNotEqual(before[cut:], after[cut:])

    def test_regenerate_is_the_same_prompt_even_after_a_global_change(self):
        svc, s = setup()
        add_global(s, "Rule one is kept")
        msgs = [SYSTEM, user("first question")]
        first = prompt(svc, msgs)
        add_global(s, "Rule two is new")
        self.assertEqual(prompt(svc, msgs), first)
        self.assertEqual(prompt(svc, [SYSTEM, user("first question")]), first)

    def test_the_next_turn_starts_with_the_previous_prompt(self):
        svc, s = setup()
        add_global(s, "Rule one is kept")
        turn1 = [SYSTEM, user("first question")]
        p1 = prompt(svc, turn1)
        add_global(s, "Rule two is new")
        p2 = prompt(svc, [*turn1, assistant("an answer", reasoning_content="thought"), user("second question")])
        head = p1.rsplit("<|im_start|>assistant", 1)[0]
        self.assertTrue(p2.startswith(head))
        self.assertGreater(len(head), 200)

    def test_the_row_is_written_for_the_next_request(self):
        svc, s = setup()
        add_global(s, "Rule one is kept")
        msgs = [SYSTEM, user("first question")]
        prompt(svc, msgs)
        row = s.conv_get(conversation_keys(msgs))
        self.assertEqual((row["rev"], row["seen"], row["cat"]), (1, set(), None))
        longer = [*msgs, assistant("a"), user("b")]
        prompt(svc, longer)
        self.assertEqual(s.conv_get(conversation_keys(longer))["rev"], 1)
        self.assertEqual(s.conv_get(conversation_keys(longer))["key"], conversation_keys(longer)[-1])


class Bookkeeping(unittest.TestCase):
    def test_take_and_get_add_the_seen_ids_and_the_category(self):
        s = store()
        msgs = [SYSTEM, user("remember my cat")]
        svc, engine = service(["Saving.\n" + frame({"id": "t", "tool": "take_notes", "notes": [
            note("The cat is called Miso", "pets"), note("Answer briefly", "global", kind="pref")]}),
            "Reading.\n" + frame({"id": "g", "tool": "get_note", "queries": ["cat name"], "category": "pets"}),
            "Done.</think>Miso"])
        svc.notes = s
        run(svc, msgs, HIGH)
        row = s.conv_get(conversation_keys(msgs))
        self.assertEqual(row["seen"], {1, 2})
        self.assertEqual(row["cat"], "pets")
        self.assertEqual(row["rev"], 0)

    def test_a_global_or_mistakes_take_does_not_set_the_category(self):
        s = store()
        msgs = [user("hi")]
        svc, engine = service(["Saving.\n" + frame({"id": "t", "tool": "take_notes", "notes": [note("Short answers", "global")]}),
                               "Done.</think>ok"])
        svc.notes = s
        run(svc, msgs, HIGH)
        row = s.conv_get(conversation_keys(msgs))
        self.assertEqual((row["seen"], row["cat"]), ({1}, None))

    def test_a_refused_item_adds_nothing_and_the_rev_is_kept(self):
        s = store()
        add_global(s, "Rule one is kept")
        msgs = [user("hi")]
        svc, engine = service(["Saving.\n" + frame({"id": "t", "tool": "take_notes", "notes": [{"category": "Bad Slug!", "text": "x"}]}),
                               "Done.</think>ok"])
        svc.notes = s
        run(svc, msgs, HIGH)
        row = s.conv_get(conversation_keys(msgs))
        self.assertEqual((row["rev"], row["seen"], row["cat"]), (1, set(), None))

    def test_the_conversation_row_survives_a_store_that_fails(self):
        s = store()
        svc, engine = service(["Saving.\n" + frame({"id": "t", "tool": "take_notes", "notes": [note("A fact", "pets")]}),
                               "Done.</think>ok"])
        svc.notes = s
        real = s.conv_put

        def broken(*a, **k):
            if broken.armed:
                raise sqlite3.OperationalError("database is locked")
            return real(*a, **k)
        broken.armed = False
        s.conv_put = broken
        orig = s.take

        def take(*a, **k):
            broken.armed = True      # the bookkeeping after the take fails; the reply still finishes
            return orig(*a, **k)
        s.take = take
        _, evs, _ = run(svc, [user("hi")], HIGH)
        self.assertTrue(any(e.kind == "content" for e in evs))


if __name__ == "__main__":
    unittest.main()
