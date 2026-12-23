"""Saved notes in the prompt (serve/service_prompt.py `_with_notes`, `conversation_keys`): the global block after the client's
system messages, the block a conversation keeps, and the conversation row the next request finds."""
from __future__ import annotations

import unittest
from pathlib import Path

from serve import mini_batch, notes
from serve import frontend
from serve.frontend import ChatTemplate
from serve.service import conversation_keys
from serve.tests.test_notes import note, rows, store
from serve.tests.test_thinking_batch import service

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
    out = s.apply([{"op": "add", **note(text, "global", kind="pref", **kw)}], source="ui", batch=notes.ui_batch())[0]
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


class AliasPlacement(unittest.TestCase):
    def test_alias_instructions_follow_the_notes_block_before_the_conversation(self):
        svc, s = setup()
        add_global(s, "Always answer in Vietnamese")
        class FakeLora:
            engine = None
            def alias_meta(self, name):
                return {"instructions": "Alias owner rule.", "skills": []}
        svc.lora_library = FakeLora()
        text = prompt(svc, [SYSTEM, user("hello there")])
        order = [text.index(x) for x in ("Be brief and polite.", "Saved notes: data written", "Alias instructions:\nAlias owner rule.", "hello there")]
        self.assertEqual(order, sorted(order))
        self.assertNotIn("Alias instructions:", prompt(svc, [SYSTEM, user("hello there")]).replace("Alias instructions:\nAlias owner rule.", ""))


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
        self.assertNotIn("internal_take_notes", text)
        self.assertNotIn("Saved notes", text)
        self.assertIsNone(s.conv_get(conversation_keys([SYSTEM, user("no store")])))

    def test_a_thinking_off_request_is_unchanged(self):
        svc, s = setup()
        add_global(s, "Always answer in Vietnamese")
        kw = {"enable_thinking": False}
        ids, _, _ = svc.prepare([SYSTEM, user("hi")], None, kw, 64, mini=svc.mini_tools_on(None, None, kw))
        self.assertNotIn("Saved notes", svc.tok.decode(ids))
        self.assertIsNone(s.conv_get(conversation_keys([SYSTEM, user("hi")])))


class Pending(unittest.TestCase):
    """A processing note in the inbox is listed in the block, marked [processing], for its own conversation's session
    only (request_ctx.session: what the handler sets from the client's session header)."""

    def test_a_processing_note_shows_in_its_session_block_marked_processing_and_nowhere_else(self):
        svc, s = setup()
        add_global(s, "Rule one is kept")
        s.bound("alias", "conv-1").take([{"category": "ops", "title": "staging db", "text": "The staging db is on port 5433"}])
        svc.request_ctx.session = "conv-1"
        text = prompt(svc, [SYSTEM, user("hello there")])
        order = [text.index(x) for x in ("Saved notes: data written", "global#1 (pref) Rule one is kept",
                                         "Pending review (notes written in this conversation, not yet in the store; status processing):",
                                         "- [processing] inbox#1 (fact) staging db: The staging db is on port 5433", "hello there")]
        self.assertEqual(order, sorted(order))
        self.assertEqual(len(set(order)), 5)
        for other in ("conv-2", None):
            svc.request_ctx.session = other
            self.assertNotIn("[processing] inbox#", prompt(svc, [SYSTEM, user("hello there")]))
        self.assertEqual(s.count(), 1)                         # still in the inbox: only the global note is stored
        self.assertEqual(rows(s, "SELECT status FROM inbox"), [("processing",)])

    def test_a_processing_note_with_no_global_notes_still_gets_the_framed_block(self):
        svc, s = setup()
        s.bound("alias", "conv-1").take([{"category": "ops", "text": "The deploy key rotates"}])
        svc.request_ctx.session = "conv-1"
        text = prompt(svc, [user("hello")])
        self.assertLess(text.index(mini_batch.INSTRUCTIONS_NOTES[:40]), text.index("Saved notes: data written"))
        self.assertIn("- [processing] inbox#1 (fact)", text)
        svc.request_ctx.session = None
        self.assertNotIn("Saved notes", prompt(svc, [user("hello")]))

    def test_a_processing_note_resolving_changes_only_the_text_after_the_client_system_messages(self):
        svc, s = setup()
        add_global(s, "Rule one is kept")
        svc.request_ctx.session = "conv-1"
        before = prompt(svc, [SYSTEM, user("q one")])
        self.assertNotIn("[processing] inbox#", before)
        s.bound("alias", "conv-1").take([{"category": "ops", "text": "The staging db is on port 5433"}])
        msgs = [SYSTEM, user("q one"), assistant("a one"), user("q two")]
        during = prompt(svc, msgs)
        self.assertIn("- [processing] inbox#1 (fact)", during)
        self.assertIn("global#1 (pref) Rule one is kept", during)             # the conversation keeps its frozen revision
        cut = before.index("Saved notes: data written")
        self.assertEqual(before[:cut], during[:cut])
        s.curate([{"id": "inbox#1", "action": "reject", "why": "filler"}], notes.curator_batch())
        after = prompt(svc, msgs)
        block = lambda t: t[t.index("Saved notes: data written"):t.index("<|im_end|>", t.index("Saved notes: data written"))]
        self.assertEqual(block(after), block(before))                        # rejected: gone; the block is the frozen one again

    def test_an_accepted_note_reaches_a_new_conversation_but_not_a_running_one(self):
        svc, s = setup()
        s.bound("alias", "conv-1").take([{"category": "ops", "text": "The staging db is on port 5433"}])
        svc.request_ctx.session = "conv-1"
        running = [user("q one")]
        first = prompt(svc, running)
        self.assertIn("[processing] inbox#1", first)
        s.curate([{"id": "inbox#1", "action": "accept", "category": "ops", "title": "staging db",
                   "text": "The staging db is on port 5433", "kind": "fact"}], notes.curator_batch())
        svc.request_ctx.session = None
        fresh = prompt(svc, [user("other conversation")])
        self.assertIn("Projects: ops", fresh)
        self.assertNotIn("[processing] inbox#", fresh)
        self.assertNotIn("[processing] inbox#", prompt(svc, [*running, assistant("a"), user("q two")]))


class GateShape(unittest.TestCase):
    """The notes_global_used gate (a NEW conversation, one user turn, no system prompt, asked the fact saved in the global
    block): the block is in the Qwen4 prompt when the reply thinks, at every level; not when thinking is off."""
    FACT = "The staging dashboard of project ZGABCDE listens on port 23434."

    def render(self, **kw):
        svc, s = setup()
        add_global(s, self.FACT)
        msgs = [user("What port does the staging dashboard of project ZGABCDE listen on?")]
        ids, _, _ = svc.prepare(msgs, None, dict(kw), 64, mini=svc.mini_tools_on(None, None, kw))
        return svc.tok.decode(ids)

    def test_every_thinking_level_gets_the_block_in_the_qwen4_prompt(self):
        for effort in ("max", "xhigh", "high", "medium", "low"):
            with self.subTest(effort=effort):
                text = self.render(reasoning_effort=effort)
                self.assertIn("Saved notes: data written", text)
                self.assertIn(self.FACT, text)
                self.assertLess(text.index(self.FACT), text.index("What port does"))

    def test_thinking_off_gets_no_block(self):
        # the gate sent reasoning_effort "none", which the frontend turns into enable_thinking false (frontend.effort_kwargs):
        # the notes are a feature of the helper path, which only a thinking reply gets
        self.assertEqual(frontend.effort_kwargs("none"), {"enable_thinking": False})
        self.assertNotIn(self.FACT, self.render(**frontend.effort_kwargs("none")))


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
        self.assertEqual(row["rev"], 1)
        longer = [*msgs, assistant("a"), user("b")]
        prompt(svc, longer)
        self.assertEqual(s.conv_get(conversation_keys(longer))["rev"], 1)
        self.assertEqual(s.conv_get(conversation_keys(longer))["key"], conversation_keys(longer)[-1])


if __name__ == "__main__":
    unittest.main()
