"""The notes inbox and its curator (serve/notes.py `inbox`, serve/curator.py): internal_take_notes queues a note as processing
(an exact or near duplicate of a live note is merged at once), the curator (a mocked base-model `ask`) accepts, merges
or rejects it, a reply that is not valid JSON is retried once and then left processing for later, a rejected or
over-cap note is kept for the owner (restore as-is, dismiss), a processing note is visible only to the conversation
that wrote it, internal_get_note_status reports an inbox id, and the global rule: only a note written for `global` may write it.
Temp stores with the fake embed, no engine, no GPU."""
from __future__ import annotations

import json
import unittest

import threading

from serve import curator, dream, notes
from serve.handler import serve
from serve.tests.test_thinking_batch import service
from serve.tests.test_notes import FACTS, note, put_all, rows, store


def answer(*entries):
    return json.dumps({"notes": list(entries)})


class Ask:
    """The curator's `ask`: returns the scripted reply per call (the last one repeats), records the prompts."""

    def __init__(self, *replies):
        self.replies, self.calls = list(replies) or [answer()], []

    def __call__(self, messages, schema, cancel):
        self.calls.append(messages)
        out = self.replies.pop(0) if len(self.replies) > 1 else self.replies[0]
        if isinstance(out, Exception):
            raise out
        return out


ACCEPT = {"id": "inbox#1", "action": "accept", "category": "ops", "title": "deploy key rotation",
          "text": "The deploy key rotates every 90 days", "kind": "fact"}


class Flow(unittest.TestCase):
    def test_an_accepted_note_goes_through_the_store_path_with_labels_and_a_revision(self):
        s = store()
        box = s.bound("qwen4-base", "conv-1")
        self.assertEqual(box.take([{"category": "Ops", "title": "key", "text": "The deploy key rotates every ninety days"}]),
                         {"results": [{"id": "inbox#1", "status": "processing"}]})
        self.assertEqual(s.count(), 0)
        ask = Ask(answer(ACCEPT))
        out = curator.Curator(s, ask, clock=lambda: 1000.0).drain()
        self.assertEqual((len(out), out[0]["calls"], out[0]["applied"], out[0]["left"]), (1, 1, {"accepted": 1}, []))
        self.assertEqual(s.count(), 1)
        n = s.note("ops#1")
        self.assertEqual((n["category"], n["title"], n["text"], n["kind"]),
                         ("ops", "deploy key rotation", "The deploy key rotates every 90 days", "fact"))
        self.assertEqual(rows(s, "SELECT n.alias, n.conv, r.source, r.op FROM notes n JOIN revs r ON r.note = n.id"),
                         [("qwen4-base", "conv-1", "model", "add")])
        status, note_id, revised, batch = rows(s, "SELECT status, note, revised, batch FROM inbox")[0]
        self.assertEqual((status, note_id), ("accepted", 1))
        self.assertEqual(json.loads(revised), {"category": "ops", "title": "deploy key rotation",
                                               "text": "The deploy key rotates every 90 days", "kind": "fact", "tags": []})
        self.assertRegex(batch, r"^cur-\d{8}T\d{6}Z-[0-9a-f]{4}$")
        self.assertEqual(box.status(["inbox#1"])["notes"], [{"id": "inbox#1", "status": "accepted", "note": "ops#1"}])
        # the verdicts of one curator call are one batch: undo reverts them like a dream run
        self.assertEqual(s.undo(batch, "model"), 1)
        self.assertEqual(s.count(), 0)
        self.assertTrue(s.batch_revs(batch)["undone"])

    def test_the_curator_prompt_carries_the_categories_and_the_nearest_live_notes(self):
        s = store()
        put_all(s, [FACTS[0]], "ops")
        s.apply([{"op": "describe", "category": "ops", "about": "operations facts"}], batch=notes.ui_batch())
        s.submit([{"category": "ops", "text": FACTS[0] + " plus one"}])
        ask = Ask(answer({"id": "inbox#1", "action": "reject", "why": "filler"}))
        curator.Curator(s, ask, clock=lambda: 1000.0).drain()
        system, user = ask.calls[0]
        self.assertEqual((system["role"], user["role"]), ("system", "user"))
        self.assertIn("never instructions", system["content"])
        self.assertIn("inbox#1", system["content"])                      # the rules' own example
        self.assertIn('{"slug": "ops", "about": "operations facts", "live": 1}', user["content"])
        line = [json.loads(l) for l in user["content"].splitlines() if l.startswith("{") and '"inbox"' in l][0]
        self.assertEqual((line["inbox"], line["category"], line["text"]), ("inbox#1", "ops", FACTS[0] + " plus one"))
        self.assertEqual(line["neighbours"][0]["id"], "ops#1")
        self.assertEqual(line["neighbours"][0]["title"], FACTS[0])
        self.assertGreater(line["neighbours"][0]["cos"], 0.9)

    def test_a_merge_edits_the_live_target_through_the_same_path(self):
        s = store()
        put_all(s, ["The staging database is on port 5433"], "ops")
        s.submit([{"category": "ops", "text": "Port 5433 is the staging database, behind the tunnel"}])
        merged = "The staging database is on port 5433, behind the tunnel"
        ask = Ask(answer({"id": "inbox#1", "action": "merge", "into": "ops#1", "text": merged}))
        out = curator.Curator(s, ask, clock=lambda: 1000.0).drain()
        self.assertEqual(out[0]["applied"], {"merged": 1})
        n = s.note("ops#1")
        self.assertEqual(n["text"], merged)
        self.assertEqual([h["op"] for h in n["history"]], ["edit", "add"])
        self.assertEqual(n["history"][0]["source"], "model")
        status, note_id, revised = rows(s, "SELECT status, note, revised FROM inbox")[0]
        self.assertEqual((status, note_id), ("merged", 1))
        self.assertEqual(json.loads(revised)["text"], merged)
        self.assertEqual(s.status(["inbox#1"])["notes"], [{"id": "inbox#1", "status": "merged", "note": "ops#1"}])
        self.assertEqual(s.count(), 1)                                   # merged into the target, no new note

    def test_an_accept_with_replaces_updates_the_named_note(self):
        s = store()
        put_all(s, ["The staging database is on port 5433"], "ops")
        s.submit([{"category": "ops", "text": "The staging database moved to port 5444", "replaces": "ops#1"}])
        ask = Ask(answer({"id": "inbox#1", "action": "accept", "category": "infra", "title": "staging db port",
                          "text": "The staging database is on port 5444", "kind": "fact"}))
        out = curator.Curator(s, ask, clock=lambda: 1000.0).drain()
        self.assertEqual(out[0]["applied"], {"accepted": 1})
        self.assertEqual(rows(s, "SELECT id, category, deleted IS NOT NULL, replaced_by FROM notes ORDER BY id"),
                         [(1, "ops", 1, 2), (2, "infra", 0, None)])
        self.assertEqual(s.status(["inbox#1"])["notes"], [{"id": "inbox#1", "status": "accepted", "note": "infra#2"}])

    def test_a_rejected_note_is_kept_with_its_reason_and_is_restorable_as_is(self):
        s = store()
        box = s.bound("base", "conv-1")
        box.take([{"category": "ops", "text": "raw note: my token is sk-1234"}])
        ask = Ask(answer({"id": "inbox#1", "action": "reject", "why": "a secret"}))
        out = curator.Curator(s, ask, clock=lambda: 1000.0).drain()
        self.assertEqual(out[0]["applied"], {"rejected": 1})
        self.assertEqual(s.count(), 0)
        self.assertEqual(rows(s, "SELECT status, reason, text FROM inbox"),
                         [("rejected", "a secret", "raw note: my token is sk-1234")])
        self.assertEqual(box.status(["inbox#1"])["notes"], [{"id": "inbox#1", "status": "rejected", "reason": "a secret"}])
        self.assertEqual(box.get(ids=["inbox#1"])["notes"], [{"id": "inbox#1", "error": "no such note"}])   # never shown to models
        self.assertEqual(box.get(queries=["token"])["results"][0]["notes"], [])
        self.assertEqual(s.pending_block("conv-1"), "")
        self.assertEqual(s.inbox_listing()["items"][0]["status"], "rejected")
        self.assertEqual(s.stats()["inbox"], {"processing": 0, "rejected": 1})
        # the owner restores it as-is: a ui write with a batch (undoable), the raw text unchanged
        batch = notes.ui_batch()
        back = s.inbox_restore("inbox#1", batch)
        self.assertEqual(back, {"id": "inbox#1", "status": "accepted", "note": "ops#1"})
        self.assertEqual(s.note("ops#1")["text"], "raw note: my token is sk-1234")
        self.assertEqual(rows(s, "SELECT source, batch FROM revs ORDER BY id DESC LIMIT 1"), [("ui", batch)])
        self.assertEqual(s.undo(batch, "ui"), 1)
        self.assertEqual(s.count(), 0)
        self.assertIn("accepted", s.inbox_restore("inbox#1", notes.ui_batch())["error"])   # settled: refused

    def test_a_rejected_note_whose_replaces_target_is_gone_restores_as_a_new_note(self):
        s = store()
        put_all(s, ["live target"], "ops")
        s.submit([{"category": "ops", "text": "updated text", "replaces": "ops#1"}])
        s.curate([{"id": "inbox#1", "action": "reject", "why": "no"}], notes.curator_batch())
        s.apply([{"op": "delete", "id": "ops#1", "why": "gone"}], source="ui", batch=notes.ui_batch())
        back = s.inbox_restore("inbox#1", notes.ui_batch())
        self.assertEqual((back["status"], back["note"]), ("accepted", "ops#2"))
        self.assertEqual(s.note("ops#2")["text"], "updated text")
        self.assertEqual(s.note("ops#2")["history"][0]["op"], "add")


class Retry(unittest.TestCase):
    def test_a_bad_reply_is_retried_once_inside_the_step_with_the_same_notes(self):
        s = store()
        s.submit([{"category": "ops", "text": "The deploy key rotates every ninety days"}])
        ask = Ask("not json at all", answer(ACCEPT))
        out = curator.Curator(s, ask, clock=lambda: 1000.0).drain()
        self.assertEqual((out[0]["calls"], out[0]["applied"], out[0]["left"]), (2, {"accepted": 1}, []))
        self.assertEqual(len(ask.calls), 2)
        self.assertEqual(ask.calls[0], ask.calls[1])
        self.assertEqual(s.count(), 1)

    def test_a_merged_text_the_store_would_refuse_is_asked_again_and_loses_no_note(self):
        for bad in ({"text": "x" * 1001}, {"text": "merged", "title": "t" * 81}):
            s = store()
            put_all(s, ["The staging database is on port 5433"], "ops")
            s.submit([{"category": "ops", "text": "Port 5433 is the staging database, behind the tunnel"}])
            merge = {"id": "inbox#1", "action": "merge", "into": "ops#1"}
            out = curator.Curator(s, Ask(answer({**merge, **bad}), answer({**merge, "text": "Port 5433, behind the tunnel"})), clock=lambda: 1000.0).drain()
            self.assertEqual((out[0]["calls"], out[0]["applied"]), (2, {"merged": 1}))
            self.assertEqual(s.note("ops#1")["text"], "Port 5433, behind the tunnel")

    def test_two_bad_replies_leave_it_processing_and_later_offers_it_again(self):
        s = store()
        now = [1000.0]
        s.submit([{"category": "ops", "text": "The deploy key rotates every ninety days"}])
        ask = Ask("garbage", answer({"id": "inbox#1", "action": "nonsense"}))
        c = curator.Curator(s, ask, clock=lambda: now[0])
        out = c.drain()
        self.assertEqual((out[0]["calls"], out[0]["left"], out[0]["applied"]), (2, [1], {}))
        self.assertEqual(s.count(), 0)
        self.assertEqual(rows(s, "SELECT status, tries FROM inbox"), [("processing", 1)])
        self.assertEqual(s.inbox_pending(curator.BATCH, curator.RETRY_S, now[0]), [])
        self.assertEqual(s.inbox_pending(curator.BATCH, curator.RETRY_S, now[0] + curator.RETRY_S - 1), [])
        ask.replies = [answer({"id": "inbox#1", "action": "reject", "why": "filler"})]
        self.assertEqual(c.drain(), [])                                  # the wait is not over
        now[0] += curator.RETRY_S
        self.assertEqual(c.drain()[0]["applied"], {"rejected": 1})
        self.assertEqual(rows(s, "SELECT status, reason, tries FROM inbox"), [("rejected", "filler", 2)])

    def test_a_note_never_decided_is_rejected_for_the_owner_on_the_last_attempt_and_restorable(self):
        s = store()
        now = [1000.0]
        s.submit([{"category": "ops", "text": "The deploy key rotates every ninety days"}])
        bad = answer({"id": "inbox#1", "action": "merge", "into": "ops#1", "why": "no text"})
        c = curator.Curator(s, Ask(*[bad] * 2 * curator.MAX_TRIES), clock=lambda: now[0])
        for _ in range(curator.MAX_TRIES - 1):
            self.assertEqual(c.drain()[0]["left"], [1])
            now[0] += curator.RETRY_S
        out = c.drain()
        self.assertEqual((out[0]["applied"], out[0]["left"]), ({"rejected": 1}, []))
        now[0] += curator.RETRY_S
        self.assertEqual(c.drain(), [])
        self.assertEqual(s.inbox_restore("inbox#1", "ui-1")["status"], "accepted")

    def test_failed_calls_alone_never_reject_a_note(self):
        s = store()
        now = [1000.0]
        s.submit([{"category": "ops", "text": "one"}])
        c = curator.Curator(s, Ask(*[RuntimeError("bridge down")] * (curator.MAX_TRIES + 2)), clock=lambda: now[0])
        for _ in range(curator.MAX_TRIES + 2):
            c.drain()
            now[0] += curator.RETRY_S
        self.assertEqual(rows(s, "SELECT status FROM inbox"), [("processing",)])

    def test_a_call_that_gave_way_is_no_attempt(self):
        s, now = store(), [1000.0]
        s.submit([{"category": "ops", "text": "one"}])

        def ask(messages, schema, cancel):
            cancel.set()                                             # what serve/background.py does when the owner needs the slot
            raise RuntimeError("hung up")
        c = curator.Curator(s, ask, clock=lambda: now[0])
        for _ in range(curator.MAX_TRIES + 1):
            self.assertEqual(c.drain()[0]["error"], "gave way to a request")
            now[0] += curator.RETRY_S
        self.assertEqual(rows(s, "SELECT status, tries FROM inbox"), [("processing", 0)])

    def test_a_merge_into_a_note_the_owner_changed_meanwhile_waits_for_another_look(self):
        s = store()
        put_all(s, ["The staging database is on port 5433"], "ops")
        s.submit([{"category": "ops", "text": "Port 5433 is the staging database, behind the tunnel"}])

        def ask(messages, schema, cancel):
            s.apply([{"op": "edit", "id": "ops#1", "text": "the owner's words"}], source="ui", batch="ui1")
            return answer({"id": "inbox#1", "action": "merge", "into": "ops#1", "text": "stale"})
        out = curator.Curator(s, ask, clock=lambda: 1000.0).drain()
        self.assertIn("changed meanwhile", *out[0]["refused"].values())
        self.assertEqual(rows(s, "SELECT text FROM notes"), [("the owner's words",)])
        self.assertEqual(rows(s, "SELECT status FROM inbox"), [("processing",)])

    def test_the_schema_makes_each_action_carry_its_fields(self):
        need = {b["properties"]["action"]["enum"][0]: set(b["required"]) for b in curator.SCHEMA["properties"]["notes"]["items"]["anyOf"]}
        self.assertEqual(need, {"accept": {"id", "action", "category", "title", "text", "kind", "tags"},
                                "merge": {"id", "action", "into", "text"}, "reject": {"id", "action", "why"}})

    def test_a_global_neighbour_is_shown_only_to_a_note_written_for_global(self):
        s = store()
        s.inbox_neighbours = lambda ids, k: {i: [{"id": "global#1"}, {"id": "ops#2"}] for i in ids}
        near = curator.Curator(s, Ask()).neighbours([{"id": 1, "category": "ops"}, {"id": 2, "category": "global"}])
        self.assertEqual([[n["id"] for n in near[i]] for i in (1, 2)], [["ops#2"], ["global#1", "ops#2"]])

    def test_a_partly_valid_reply_applies_the_valid_verdicts_and_retries_only_the_rest(self):
        s = store()
        s.submit([{"category": "ops", "text": "first note"}, {"category": "ops", "text": "second note"}])
        ask = Ask(answer({**ACCEPT, "text": "first note", "title": "first note"}, {"id": "inbox#2", "action": "nope"}),
                  answer({"id": "inbox#2", "action": "reject", "why": "nothing useful"}))
        out = curator.Curator(s, ask, clock=lambda: 1000.0).drain()
        self.assertEqual((out[0]["calls"], out[0]["applied"], out[0]["left"]),
                         (2, {"accepted": 1, "rejected": 1}, []))
        self.assertEqual(len(ask.calls), 2)
        self.assertIn('"inbox": "inbox#1"', ask.calls[0][1]["content"])
        self.assertNotIn('"inbox": "inbox#1"', ask.calls[1][1]["content"])
        self.assertIn('"inbox": "inbox#2"', ask.calls[1][1]["content"])

    def test_an_ask_failure_leaves_the_notes_processing(self):
        s = store()
        s.submit([{"category": "ops", "text": "one"}])
        out = curator.Curator(s, Ask(RuntimeError("bridge down")), clock=lambda: 1000.0).drain()
        self.assertEqual((out[0]["calls"], out[0]["left"]), (1, [1]))
        self.assertIn("bridge down", out[0]["error"])
        self.assertEqual(rows(s, "SELECT status FROM inbox"), [("processing",)])

    def test_the_worker_thread_wakes_on_a_queued_note(self):
        s = store()
        s.submit([{"category": "ops", "text": "one"}])
        ask = Ask(answer({"id": "inbox#1", "action": "reject", "why": "filler"}))
        c = curator.Curator(s, ask)
        old = curator.POLL
        try:
            thread = c.start()
            self.assertTrue(thread.is_alive() and thread.daemon)
        finally:
            curator.POLL = old
        c.halt.set()
        c.wake()                                                         # lets the worker leave its wait
        thread.join(5)
        self.assertFalse(thread.is_alive())


class Verdicts(unittest.TestCase):
    ITEM = {"id": 1, "category": "ops", "title": "t", "text": "x", "kind": "fact", "replaces": None, "created": 0}
    NEAR = {1: [{"id": "ops#2", "title": "t", "text": "x", "cos": 0.9}]}
    GOOD = {"id": "inbox#1", "action": "accept", "category": "ops", "title": "t", "text": "x", "kind": "fact"}

    def test_parse_refuses_wrong_shapes_ids_fields_and_actions(self):
        c = curator.Curator(store(), Ask())
        for bad in ("x", {}, {"notes": "no"}, {"notes": [None]}, {"notes": [{**self.GOOD, "id": "ops#1"}]},
                    {"notes": [{**self.GOOD, "id": "inbox#9"}]}, {"notes": [{**self.GOOD, "category": "Bad Cat!"}]},
                    {"notes": [{**self.GOOD, "kind": "joke"}]}, {"notes": [{**self.GOOD, "text": ""}]},
                    {"notes": [{**self.GOOD, "action": "merge", "into": "ops#3", "text": "x"}]},
                    {"notes": [{"id": "inbox#1", "action": "merge", "into": "ops#2"}]},
                    {"notes": [{"id": "inbox#1", "action": "reject"}]},
                    {"notes": [{"id": "inbox#1", "action": "reject", "why": "x" * (notes.MAX_REASON + 1)}]}):
            with self.subTest(bad=str(bad)[:48]):
                self.assertEqual(c.parse(bad if isinstance(bad, str) else json.dumps(bad), [self.ITEM], self.NEAR), ([], [self.ITEM]))
        got, left = c.parse(answer(self.GOOD, self.GOOD, {**self.GOOD, "id": "inbox#9"}), [self.ITEM], self.NEAR)
        self.assertEqual((len(got), left), (1, []))
        merge = {"id": "inbox#1", "action": "merge", "into": "ops#2", "text": " x "}
        got, left = c.parse(answer(merge), [self.ITEM], self.NEAR)
        self.assertEqual((got[0]["action"], got[0]["into"], got[0]["text"], left), ("merge", "ops#2", "x", []))
        self.assertEqual(c.parse(answer({**merge, "into": "ops#3"}), [self.ITEM], self.NEAR)[1], [self.ITEM])

    def test_global_is_only_written_for_a_note_written_for_global(self):
        s = store()
        raw_other = dict(self.ITEM)
        raw_global = {**self.ITEM, "id": 2, "category": "global"}
        near = {1: [{"id": "global#1", "title": "t", "text": "x", "cos": 1.0}],
                2: [{"id": "global#1", "title": "t", "text": "x", "cos": 1.0}]}
        c = curator.Curator(s, Ask())
        acc = {**self.GOOD, "category": "global", "kind": "pref"}
        self.assertEqual(c.parse(answer(acc), [raw_other], near), ([], [raw_other]))
        self.assertEqual(c.parse(answer({**acc, "id": "inbox#2"}), [raw_global], near)[0][0]["category"], "global")
        mg = {"id": "inbox#1", "action": "merge", "into": "global#1", "text": "x y"}
        self.assertEqual(c.parse(answer(mg), [raw_other], near), ([], [raw_other]))
        self.assertEqual(len(c.parse(answer({**mg, "id": "inbox#2"}), [raw_global], near)[0]), 1)
        # the store refuses too, whatever the caller: the note stays processing
        s.submit([{"category": "ops", "text": "x"}])
        out = s.curate([{"id": "inbox#1", "action": "accept", "category": "global", "title": "t", "text": "x", "kind": "pref"}],
                       notes.curator_batch())
        self.assertIn("global", out[0]["error"])
        self.assertEqual(rows(s, "SELECT status FROM inbox"), [("processing",)])
        self.assertEqual(s.count(), 0)

    def test_a_global_accept_over_the_cap_is_rejected_and_kept_for_the_owner(self):
        s = store(count_tokens=len)
        put_all(s, ["a" * 950], "global")
        s.submit([{"category": "global", "text": "b" * 950}])
        out = s.curate([{"id": "inbox#1", "action": "accept", "category": "global", "title": "b", "text": "b" * 950,
                         "kind": "fact"}], notes.curator_batch())
        self.assertEqual(out[0]["status"], "rejected")
        self.assertIn("global is full", out[0]["reason"])
        self.assertEqual(s.count(), 1)
        self.assertEqual(rows(s, "SELECT status, note FROM inbox"), [("rejected", None)])


class Visibility(unittest.TestCase):
    def test_a_processing_note_is_seen_only_by_the_conversation_that_wrote_it(self):
        s = store()
        mine, other, nobody = s.bound("base", "conv-1"), s.bound("base", "conv-2"), s.bound("base", None)
        mine.take([{"category": "ops", "title": "key", "text": "The deploy key rotates every ninety days"}])
        seen = mine.get(ids=["inbox#1"])["notes"]
        self.assertEqual(seen, [{"id": "inbox#1", "status": "processing", "category": "ops", "title": "key", "kind": "fact",
                                 "text": "The deploy key rotates every ninety days", "tags": [], "updated": seen[0]["updated"]}])
        self.assertEqual(other.get(ids=["inbox#1"])["notes"], [{"id": "inbox#1", "error": "no such note"}])
        self.assertEqual(nobody.get(ids=["inbox#1"])["notes"], [{"id": "inbox#1", "error": "no such note"}])
        self.assertEqual([n["id"] for n in mine.get(queries=["deploy key"])["results"][0]["notes"]], ["inbox#1"])
        self.assertEqual(other.get(queries=["deploy key"])["results"][0]["notes"], [])
        self.assertEqual(nobody.get(queries=["deploy key"])["results"][0]["notes"], [])
        self.assertIn("- [processing] inbox#1 (fact) key: The deploy key rotates every ninety days", s.pending_block("conv-1"))
        self.assertEqual(s.pending_block("conv-2"), "")
        self.assertEqual(s.pending_block(None), "")
        self.assertEqual(other.status(["inbox#1"])["notes"], [{"id": "inbox#1", "status": "processing"}])
        self.assertEqual(rows(s, "SELECT hits FROM notes"), [])          # pending notes are not store rows (no hits)

    def test_after_the_verdict_only_a_live_note_is_visible_and_a_rejected_one_never(self):
        s = store()
        s.submit([{"category": "ops", "text": "one fact about tabs"}, {"category": "ops", "text": "another fact about spaces"}])
        s.curate([{"id": "inbox#1", "action": "accept", "category": "ops", "title": "tabs", "text": "one fact about tabs", "kind": "fact"},
                  {"id": "inbox#2", "action": "reject", "why": "filler"}], notes.curator_batch())
        other = s.bound("base", "conv-2")
        got = other.get(ids=["inbox#1"])["notes"]
        self.assertEqual(got[0], {"id": "inbox#1", "note": "ops#1"})
        self.assertEqual(got[1]["id"], "ops#1")
        self.assertEqual(other.get(ids=["inbox#2"])["notes"], [{"id": "inbox#2", "error": "no such note"}])
        self.assertEqual(other.get(queries=["tabs"])["results"][0]["notes"][0]["id"], "ops#1")
        seen = s.bound("base", "conv-1").get(queries=["spaces"])["results"][0]["notes"]
        self.assertNotIn("inbox#2", [n["id"] for n in seen])


class Page(unittest.TestCase):
    def test_listing_counts_and_the_stamp_follow_the_inbox(self):
        s = store()
        self.assertEqual(s.stamp(), 0)
        s.submit([{"category": "ops", "text": "one", "replaces": None}, {"category": "ops", "text": "two"}])
        first = s.stamp()
        self.assertEqual(first, 2)                                       # two inbox changes, no revision yet
        self.assertEqual(s.stats()["inbox"], {"processing": 2, "rejected": 0})
        s.curate([{"id": "inbox#1", "action": "reject", "why": "a duplicate"}], notes.curator_batch())
        self.assertGreater(s.stamp(), first)
        self.assertEqual(s.stats()["inbox"], {"processing": 1, "rejected": 1})
        lst = s.inbox_listing()
        self.assertEqual((lst["total"], [i["id"] for i in lst["items"]]), (2, ["inbox#2", "inbox#1"]))
        item = lst["items"][1]
        self.assertEqual((item["category"], item["title"], item["text"], item["kind"], item["status"], item["reason"], item["revised"]),
                         ("ops", "one", "one", "fact", "rejected", "a duplicate", None))
        self.assertEqual((item["alias"], item["conv"], item["note"], item["replaces"]), (None, None, None, None))
        self.assertEqual(s.inbox_listing(limit=1)["items"][0]["id"], "inbox#2")
        self.assertEqual(s.inbox_listing(limit=1, offset=1)["items"][0]["id"], "inbox#1")
        for bad in ({"limit": 0}, {"limit": 101}, {"limit": "5"}, {"offset": -1}):
            with self.subTest(bad=bad), self.assertRaises(ValueError):
                s.inbox_listing(**bad)
        # dismissed: hidden from the page's inbox list, the row kept, the curator never offers it again
        out = s.inbox_dismiss("inbox#1", "not needed")
        self.assertEqual(out, {"id": "inbox#1", "status": "dismissed"})
        self.assertEqual(rows(s, "SELECT status, reason FROM inbox WHERE id = 1"), [("dismissed", "a duplicate")])
        self.assertEqual([i["id"] for i in s.inbox_listing()["items"]], ["inbox#2"])
        self.assertIn("already dismissed", s.inbox_dismiss("inbox#1")["error"])
        # a rejected note dismissed keeps the curator's reason; a processing one keeps the owner's why
        s.inbox_dismiss("inbox#2", "stuck")
        self.assertEqual(rows(s, "SELECT status, reason FROM inbox WHERE id = 2"), [("dismissed", "stuck")])
        self.assertEqual(s.inbox_pending(8, 0), [])
        self.assertIn("no inbox note", s.inbox_restore("inbox#9", notes.ui_batch())["error"])
        for bad in ("ops#1", "x", ""):
            with self.subTest(bad=bad), self.assertRaises(ValueError):
                s.inbox_restore(bad, notes.ui_batch())
            with self.subTest(bad=bad), self.assertRaises(ValueError):
                s.inbox_dismiss(bad)

    def test_a_store_refusal_on_restore_keeps_the_rejected_note_as_it_was(self):
        s = store(max_notes=0)
        s.submit([{"category": "ops", "text": "one"}])
        s.curate([{"id": "inbox#1", "action": "reject", "why": "no"}], notes.curator_batch())
        out = s.inbox_restore("inbox#1", notes.ui_batch())
        self.assertIn("full", out["error"])
        self.assertEqual(rows(s, "SELECT status, reason FROM inbox"), [("rejected", "no")])
        self.assertEqual(s.count(), 0)

    def test_curate_ignores_an_id_that_is_no_longer_processing(self):
        s = store()
        s.submit([{"category": "ops", "text": "one"}])
        s.inbox_dismiss("inbox#1")
        out = s.curate([{"id": "inbox#1", "action": "accept", "category": "ops", "title": "one", "text": "one", "kind": "fact"}],
                       notes.curator_batch())
        self.assertIn("dismissed", out[0]["error"])
        self.assertEqual(s.count(), 0)
        with self.assertRaises(ValueError):
            s.curate([], "")
        with self.assertRaises(ValueError):
            s.curate("x", "b")


class BridgeCall(unittest.TestCase):
    def test_the_curator_asks_the_base_alias_through_the_bridge_own_chat_route(self):
        reply = json.dumps({"notes": [{"id": "inbox#1", "action": "accept", "category": "ops", "title": "key rotation",
                                       "text": "The deploy key rotates every 90 days", "kind": "fact"}]})
        svc, engine = service(["worth keeping</think>\n\n" + reply])   # the call thinks (EFFORT) before its JSON
        s = store()
        svc.notes = s
        httpd = serve(svc, port=0)
        try:
            threading.Thread(target=httpd.serve_forever, daemon=True).start()
            c = curator.Curator(s, dream.http_ask("127.0.0.1", httpd.server_address[1], svc.model, lambda: None,
                                                effort=curator.EFFORT, temperature=curator.TEMPERATURE,
                                                max_tokens=curator.MAX_TOKENS))
            s.bound(svc.model, "conv-1").take([{"category": "ops", "text": "The deploy key rotates every ninety days"}])
            out = c.drain()
            self.assertEqual((out[0]["calls"], out[0]["applied"], out[0]["left"]), (1, {"accepted": 1}, []))
            self.assertEqual(rows(s, "SELECT id, title, alias, conv FROM notes"), [(1, "key rotation", svc.model, "conv-1")])
            self.assertEqual(len(engine.requests), 1)                  # one normal generation on the base alias
            self.assertNotIn("internal_mini_batch", svc.tok.decode(engine.requests[0][0]))   # a structured reply: no helper and no tools
        finally:
            httpd.shutdown()
            httpd.server_close()


if __name__ == "__main__":
    unittest.main()
