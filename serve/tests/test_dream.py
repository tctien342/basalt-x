"""The nightly dream (serve/dream.py): window/tz/once-per-night, busy, ops applied under one batch, invalid or refused
answers, cancel by an arriving request, the tags and global steps, the undo and reembed CLIs. A temp store with a fake embed and a
fake `ask`; no engine, no HTTP."""
from __future__ import annotations

import argparse
import contextlib
import hashlib
import http.client
import http.server
import io
import json
import os
import re
import sqlite3
import tempfile
import threading
import time
import unittest
from collections import Counter
from unittest import mock
from datetime import datetime, timezone

from serve import dream, notes
from serve.background import Background
from serve.config import mini_notes
from serve.handler import serve
from serve.tests.test_thinking_batch import service

DIM = 64
HCM = "Asia/Ho_Chi_Minh"


def bag(text: str) -> list[float]:
    vec = [0.0] * DIM
    for word in re.findall(r"\w+", text.lower()):
        vec[int(hashlib.md5(word.encode()).hexdigest(), 16) % DIM] += 1.0
    return vec or [1.0] + [0.0] * (DIM - 1)


def embed(texts):
    return [bag(t) for t in texts], "m1"


def utc(*args) -> float:
    return datetime(*args, tzinfo=timezone.utc).timestamp()


NIGHT = utc(2026, 12, 15, 20, 0)      # 03:00 on 2026-12-16 in Ho Chi Minh City: inside 01:00-06:00
DAY = utc(2026, 12, 15, 9, 0)         # 16:00 local: outside


def item(category, text, title=None, kind="fact"):
    return {"category": category, "text": text, "title": title or " ".join(text.split()[:3]), "kind": kind}


def seeded(*items):
    s = notes.Notes(os.path.join(tempfile.mkdtemp(), "notes.sqlite"), embed)
    assert s.problem() is None
    for it in items:                                        # into the store through the normal add path, not the inbox
        r = s.apply([{"op": "add", **it}], source="ui", batch=notes.ui_batch())[0]
        assert r.get("status") == "saved", r
    return s


def goal_of(messages) -> str:
    return messages[1]["content"].split("\n", 1)[0]


def ids_of(messages) -> list[str]:
    rows = [json.loads(line) for line in messages[1]["content"].split("\n")[1:]]
    return [r["id"] for r in rows if "id" in r]



class StartThread(unittest.TestCase):
    def test_start_runs_the_scheduler_thread(self):
        """The window's times must not shadow the start() method (window 1 crashed on 'datetime.time' not callable)."""
        import tempfile, os
        from serve import notes as notes_mod
        st = notes_mod.Notes(os.path.join(tempfile.mkdtemp(), "n.sqlite"), lambda texts: ([[1.0, 0.0]] * len(texts), "m"))
        self.assertIsNone(st.problem())
        d = dream.Dream(st, lambda *a: "{}", window="01:00-02:00", tz="UTC", idle_min=1, busy=lambda force=False: "busy")
        thread = d.start()
        self.assertTrue(thread.is_alive() and thread.daemon)

class Fake:
    """`ask`: answers by `reply(goal, messages)` (a dict of ops, a str, or an exception to raise)."""

    def __init__(self, reply=None):
        self.reply, self.calls = reply or (lambda goal, messages: {"ops": []}), []

    def __call__(self, messages, schema, cancel):
        self.calls.append(messages)
        out = self.reply(goal_of(messages), messages)
        if isinstance(out, Exception):
            raise out
        if isinstance(out, tuple):                                   # (reply, usage): the dict `http_ask` returns
            return {"content": out[0] if isinstance(out[0], str) else json.dumps(out[0]), "usage": out[1]}
        return out if isinstance(out, str) else json.dumps(out)


def make(store, ask=None, clock=None, busy=None, idle_min=0, window="01:00-06:00", tz=HCM, hub=None):
    ask = ask or Fake()
    d = dream.Dream(store, ask, window=window, tz=tz, idle_min=idle_min, busy=busy or (lambda force=False: None),
                    clock=clock or (lambda: NIGHT), hub=hub)
    return d


def quiet(fn, *args, **kw):
    out = io.StringIO()
    with contextlib.redirect_stdout(out):
        res = fn(*args, **kw)
    return res, out.getvalue()


class Decided(unittest.TestCase):
    def test_a_preference_the_owner_answered_is_left_as_it_is(self):
        for follow in (True, False):
            s = seeded(item("global", "Answer in short sentences", kind="pref"), item("global", "Prefer tabs in Makefiles", kind="pref"),
                       item("global", "Makefile recipes want tabulators", kind="pref"), item("a", "alpha one"))
            s.decide("global#1", follow, notes.ui_batch())
            said = "follow" if follow else "data"

            def reply(goal, messages):
                if "tidy the category `global`" not in goal:
                    return {"ops": []}
                return {"ops": [{"op": "edit", "id": "global#1", "text": "Short sentences"},
                                {"op": "move", "id": "global#1", "category": "general"},
                                {"op": "delete", "id": "global#1", "why": "duplicate"},
                                {"op": "merge", "ids": ["global#1", "global#2"], "category": "global", "title": "x", "text": "both", "kind": "pref"},
                                {"op": "edit", "id": "global#2", "text": "Tabs in Makefiles"},
                                {"op": "delete", "id": "global#3", "why": "duplicate"}]}
            ask = Fake(reply)
            res, _ = quiet(make(s, ask).run)
            self.assertEqual((res["applied"], sum(res["refused"].values())), ({"edit": 1, "delete": 1}, 4))
            self.assertEqual([(n["text"], n["fixed"]) for n in s.dump("global")],
                             [("Answer in short sentences", True), ("Tabs in Makefiles", False)])
            self.assertEqual({n["id"]: n["preference"] for n in s.listing("global")["notes"]}, {"global#1": said, "global#2": "ask"})
            shown = next(m[1]["content"] for m in ask.calls if "tidy the category `global`" in m[1]["content"])
            self.assertEqual(shown.count('"fixed": true'), 1)
            edit = {"op": "edit", "id": "global#1", "text": "Short sentences, please"}
            self.assertEqual(s.apply([edit], source="ui", batch=notes.ui_batch())[0]["status"], "edited")     # the owner still can
            self.assertEqual(s.listing("global")["notes"][0]["preference"], "ask")


class Schedule(unittest.TestCase):
    def test_night_in_window_and_across_midnight(self):
        s = seeded()
        d = make(s)
        self.assertEqual(d.night(NIGHT), "2026-12-16")              # 03:00 local on the 16th
        self.assertIsNone(d.night(DAY))
        wrap = make(s, window="22:00-04:00", tz="UTC")
        self.assertEqual(wrap.night(utc(2026, 12, 15, 23, 0)), "2026-12-15")
        self.assertEqual(wrap.night(utc(2026, 12, 16, 3, 59)), "2026-12-15")     # after midnight: still the night that began
        self.assertIsNone(wrap.night(utc(2026, 12, 16, 4, 0)))
        self.assertIsNone(wrap.night(utc(2026, 12, 16, 12, 0)))

    def test_once_per_night_force_and_window(self):
        s = seeded(item("a", "alpha one"), item("a", "beta two"))
        now = [DAY]
        d = make(s, clock=lambda: now[0])
        self.assertEqual(d.run()["skipped"], "outside the window")
        now[0] = NIGHT
        first, _ = quiet(d.run)
        self.assertIsNotNone(first["run"])
        self.assertEqual(d.meta("dream_last"), "2026-12-16")
        self.assertEqual(d.run()["skipped"], "done tonight")
        now[0] += 5
        forced, _ = quiet(d.run, force=True)                         # force ignores once-per-night
        self.assertNotEqual(forced["run"], first["run"])
        now[0] = DAY
        d.meta("dream_last", "")
        outside, _ = quiet(d.run, force=True)                        # and the window, but a forced run marks nothing
        self.assertIsNotNone(outside["run"])
        self.assertEqual(d.meta("dream_last"), "")
        now[0] = NIGHT + 86400
        again, _ = quiet(d.run)                                      # next night runs again
        self.assertIsNotNone(again["run"])
        self.assertEqual(d.meta("dream_last"), "2026-12-17")

    def test_busy_blocks_even_a_forced_run(self):
        s = seeded(item("a", "alpha one"), item("a", "beta two"))
        ask = Fake()
        d = make(s, ask, busy=lambda force=False: "a request is in flight" if force else "GPU lock held")
        self.assertEqual(d.run()["skipped"], "GPU lock held")
        self.assertEqual(d.run(force=True)["skipped"], "a request is in flight")      # busy decides what a probe still honours
        self.assertEqual(ask.calls, [])

    def test_idle_wait_counts_only_requests_that_are_not_the_dreams(self):
        s = seeded(item("a", "alpha one"), item("a", "beta two"))
        now = [NIGHT]
        d = make(s, clock=lambda: now[0], idle_min=20)
        self.assertIn("idle 20 min", d.run()["skipped"])             # the bridge just started
        now[0] += 21 * 60
        ran, _ = quiet(d.run)
        self.assertIsNotNone(ran["run"])
        self.assertEqual(d.last, NIGHT)
        d.arrived()
        self.assertEqual(d.last, now[0])
        self.assertIn("idle 20 min", d.run(force=True)["skipped"])


class Steps(unittest.TestCase):
    def test_ops_apply_under_one_batch_log_and_undo(self):
        s = seeded(item("proj", "deploy key rotates every ninety days", "deploy key"),
                   item("proj", "the deploy key rotation is ninety days", "key rotation"),
                   item("proj", "staging database port is 5433", "staging db"))

        def reply(goal, messages):
            if "tidy the category `proj`" not in goal:
                return {"ops": []}
            ids = ids_of(messages)
            return {"ops": [{"op": "merge", "ids": ids[:2], "category": "proj", "title": "deploy key rotation",
                             "text": "the deploy key rotates every ninety days", "kind": "fact"},
                            {"op": "describe", "category": "proj", "about": "project facts"}]}

        d = make(s, Fake(reply))
        summary, out = quiet(d.run)
        self.assertEqual(summary["applied"], {"merge": 1, "describe": 1})
        self.assertEqual((summary["notes_before"], summary["notes_after"]), (3, 2))
        self.assertEqual(summary["done"], ["taxonomy", "category proj", "tags"])
        self.assertIn(f"[server] notes dream {summary['run']}:", out)
        with open(os.path.join(os.path.dirname(s.path), "dream.jsonl")) as f:
            line = json.loads(f.read().splitlines()[-1])
        self.assertEqual(line["run"], summary["run"])
        with contextlib.closing(sqlite3.connect(s.path)) as db:
            self.assertEqual({b for (b,) in db.execute("SELECT batch FROM revs WHERE source = 'dream'")}, {summary["run"]})
        made = s_count(s, summary["run"])
        res, out = quiet(dream.main, ["dream", "undo", s.path, summary["run"]])
        self.assertEqual((res, out.strip()), (0, str(made)))
        self.assertEqual(len(s.dump("proj")), 3)

    def test_invalid_json_is_skipped_and_refused_ops_counted(self):
        s = seeded(item("a", "alpha one"), item("a", "beta two"), item("b", "gamma three"), item("b", "delta four"))

        def reply(goal, messages):
            if "fix the category structure" in goal or "tidy the tags" in goal:
                return {"ops": []}
            if "`a`" in goal:
                return "not json at all"
            ids = ids_of(messages)
            return {"ops": [{"op": "delete", "id": ids[0]},                       # the store refuses: no why
                            {"op": "delete", "id": "a#1", "why": "junk"},         # not offered in this step
                            {"op": "add", "category": "b", "title": "x", "text": "y"},   # not allowed in a category step
                            {"op": "describe", "category": "b", "about": "bee"}]}

        summary, _ = quiet(make(s, Fake(reply)).run)
        self.assertEqual(summary["skipped"], ["category a: answer is not the expected JSON"])
        self.assertEqual(summary["done"], ["taxonomy", "category b", "tags"])
        self.assertEqual(summary["applied"], {"describe": 1})
        self.assertEqual(summary["refused"], {"delete": 2, "add": 1})
        self.assertEqual(len(s.dump()), 4)

    def test_small_categories_are_asked_only_without_an_about(self):
        s = seeded(item("solo", "lonely note"))
        ask = Fake(lambda goal, messages: {"ops": [{"op": "describe", "category": "solo", "about": "one thing"}]})
        d = make(s, ask, clock=lambda: NIGHT)
        quiet(d.run)
        self.assertEqual(len(ask.calls), 1)
        quiet(d.run, force=True)
        self.assertEqual(len(ask.calls), 1)                          # described now: skipped

    def test_tags_step_merges_synonyms_tags_bare_notes_and_undoes(self):
        s = seeded({**item("proj", "run the tests before pushing", "tests"), "tags": ["tests"]},
                   {**item("web", "the css grid layout needs a gap", "grid"), "tags": ["testing"]},
                   item("general", "rebase before opening a pull request", "rebase"),
                   item("global", "answer in Vietnamese", "language", "pref"))
        seen = []

        def reply(goal, messages):
            if "tidy the tags" not in goal:
                return {"ops": []}
            seen.extend(json.loads(line) for line in messages[1]["content"].split("\n")[1:])
            return {"ops": [{"op": "retag", "from": "tests", "to": "testing"},
                            {"op": "edit", "id": "general#3", "tags": ["git"]},
                            {"op": "edit", "id": "general#3", "text": "changed"},           # never a text here
                            {"op": "edit", "id": "proj#1", "tags": ["x"]}]}                 # has tags: not offered

        summary, _ = quiet(make(s, Fake(reply)).run)
        self.assertEqual([r for r in seen if "tag" in r], [{"tag": "testing", "notes": 1}, {"tag": "tests", "notes": 1}])
        self.assertEqual([r["id"] for r in seen if "id" in r], ["general#3"])              # not the tagged, not global
        e = step_of(summary, "tags")
        self.assertEqual((e["applied"], e["refused"]), ({"retag": 1, "edit": 1}, {"edit": 2}))
        self.assertEqual({n["id"]: n["tags"] for n in s.dump() if n["tags"]},
                         {"proj#1": ["testing"], "web#2": ["testing"], "general#3": ["git"]})
        quiet(dream.main, ["dream", "undo", s.path, summary["run"]])
        self.assertEqual({n["id"]: n["tags"] for n in s.dump() if n["tags"]}, {"proj#1": ["tests"], "web#2": ["testing"]})

    def test_global_step_brings_an_oversized_global_under_target(self):
        words = lambda i: " ".join(f"r{i}w{j}" for j in range(130))
        s = seeded(*[item("global", words(i), f"rule {i}", "pref") for i in range(6)])
        before = s.count_tokens(s.global_text())
        self.assertGreater(before, notes.GLOBAL_TARGET)
        self.assertLessEqual(before, notes.GLOBAL_CAP)

        def reply(goal, messages):
            if "`global` holds" not in goal:
                return {"ops": []}
            return {"ops": [{"op": "merge", "ids": ids_of(messages), "category": "global", "title": "user rules",
                             "text": "keep it short", "kind": "pref"}]}

        ask = Fake(reply)
        summary, _ = quiet(make(s, ask).run)
        self.assertEqual((summary["global_before"], summary["applied"]), (before, {"merge": 1}))
        self.assertLessEqual(summary["global_after"], notes.GLOBAL_TARGET)
        self.assertEqual(compactions(ask), 1)                        # under target: no second pass
        self.assertEqual(summary["skipped"], [])

    def test_global_still_over_is_logged_after_one_recheck(self):
        words = lambda i: " ".join(f"r{i}w{j}" for j in range(130))
        s = seeded(*[item("global", words(i), f"rule {i}", "pref") for i in range(6)])
        ask = Fake()
        summary, _ = quiet(make(s, ask).run)
        self.assertEqual(compactions(ask), 2)
        self.assertEqual(summary["skipped"], [f"global is still over {notes.GLOBAL_TARGET} tokens"])


def compactions(ask) -> int:
    return sum("`global` holds" in goal_of(m) for m in ask.calls)


def s_count(store, run) -> int:
    with contextlib.closing(sqlite3.connect(store.path)) as db:
        return db.execute("SELECT COUNT(*) FROM revs WHERE batch = ? AND op != 'undo'", (run,)).fetchone()[0]


def described(store, *cats):
    store.apply([{"op": "describe", "category": c, "about": f"about {c}"} for c in cats if c != "global"], batch="seed")


def step_of(summary, name):
    return next(e for e in summary["steps"] if e["name"] == name)


class Selection(unittest.TestCase):
    def test_a_store_of_only_general_notes_gets_a_category_step(self):
        s = seeded(item("general", "run the build before testing", "build first", "mistake"),
                   item("general", "always run the build before you test", "build first again", "mistake"))
        described(s, "general")

        def reply(goal, messages):
            if "tidy the category `general`" not in goal:
                return {"ops": []}
            return {"ops": [{"op": "merge", "ids": ids_of(messages), "category": "general", "title": "build first",
                             "text": "run the build before testing", "kind": "mistake"}]}

        ask = Fake(reply)
        summary, _ = quiet(make(s, ask).run)
        self.assertEqual(summary["applied"], {"merge": 1})
        self.assertEqual([(e["name"], e["status"]) for e in summary["steps"]],
                         [("taxonomy", "done"), ("duplicates", "skipped"), ("category general", "done"),
                          ("tags", "skipped"), ("global", "skipped")])
        self.assertEqual(len(ask.calls), 2)
        self.assertEqual(len(s.dump("general")), 1)
        self.assertNotIn("nothing", summary)

    def test_a_store_of_only_global_gets_a_tidy_step_that_cannot_describe(self):
        s = seeded(item("global", "answer in Vietnamese", "language", "pref"),
                   item("global", "reply in Vietnamese always", "language again", "pref"),
                   item("global", "tabs not spaces", "tabs", "pref"))

        def reply(goal, messages):
            if "tidy the category `global`" not in goal:
                return {"ops": []}
            ids = ids_of(messages)
            return {"ops": [{"op": "describe", "category": "global", "about": "no"},            # global has no description
                            {"op": "merge", "ids": ids[:2], "category": "global", "title": "language", "text": "answer in Vietnamese", "kind": "pref"},
                            {"op": "merge", "ids": ids[2:] + ids[:1], "category": "elsewhere", "title": "x", "text": "y"},   # out of global
                            {"op": "delete", "id": ids[2], "why": "junk"},                       # only as a duplicate
                            {"op": "move", "id": ids[2], "category": "global"}]}

        summary, _ = quiet(make(s, Fake(reply)).run)
        self.assertEqual(step_of(summary, "category global")["applied"], {"merge": 1})
        self.assertEqual(step_of(summary, "category global")["refused"], {"describe": 1, "merge": 1, "delete": 1, "move": 1})
        self.assertEqual(len(s.dump("global")), 2)

    def test_one_note_stores_run_no_step_and_say_why(self):
        s = seeded(item("a", "alpha one"))
        described(s, "a")
        ask = Fake()
        summary, _ = quiet(make(s, ask).run)
        self.assertEqual(ask.calls, [])
        self.assertEqual(summary["nothing"], "1 category with 1 note")
        self.assertEqual([(e["name"], e["status"], e["why"]) for e in summary["steps"]],
                         [("taxonomy", "skipped", "nothing to organise"), ("duplicates", "skipped", "found no similar notes in different categories"),
                          ("category a", "skipped", "1 note, described"), ("tags", "skipped", "no untagged note and fewer than 2 tags"),
                          ("global", "skipped", "global under target")])
        self.assertEqual((summary["calls"], summary["tokens_in"], summary["tokens_out"], summary["done"]), (0, 0, 0, []))
        g = seeded(item("global", "one rule", "rule", "pref"))
        summary, _ = quiet(make(g, ask).run)
        self.assertEqual(step_of(summary, "category global")["why"], "1 note")
        self.assertEqual(ask.calls, [])
        self.assertEqual(quiet(make(seeded(), ask).run)[0]["nothing"], "0 categories with 0 notes")

    def test_a_near_pair_across_categories_is_offered_alone_and_foreign_ids_are_refused(self):
        s = seeded(item("a", "the deploy key rotates every ninety days", "deploy key"),
                   item("b", "the deploy key rotates every ninety days now", "key rotation"),
                   item("b", "staging database port is 5433", "staging db"),
                   item("a", "alice prefers tabs over spaces", "tabs"))
        described(s, "a", "b")
        offered = []

        def reply(goal, messages):
            if "PAIR of notes" not in goal:
                return {"ops": []}
            offered.extend(json.loads(line) for line in messages[1]["content"].split("\n")[1:])
            return {"ops": [{"op": "merge", "ids": ["a#1", "b#2"], "category": "a", "title": "deploy key",
                             "text": "the deploy key rotates every ninety days", "kind": "fact"},
                            {"op": "delete", "id": "b#3", "why": "duplicate"},                    # not in a shown pair
                            {"op": "merge", "ids": ["a#1", "a#4"], "category": "a", "text": "x"},   # a#4 not shown
                            {"op": "describe", "category": "a", "about": "no"}]}                 # not this step's op

        summary, _ = quiet(make(s, Fake(reply)).run)
        self.assertEqual(len(offered), 1)
        self.assertEqual((offered[0]["a"]["id"], offered[0]["b"]["id"]), ("a#1", "b#2"))
        self.assertEqual({"title", "text", "kind", "category", "hits", "updated", "id"}, set(offered[0]["a"]))
        self.assertGreaterEqual(offered[0]["cos"], notes.NEAR_HINT)
        e = step_of(summary, "duplicates")
        self.assertEqual((e["status"], e["applied"], e["refused"]), ("done", {"merge": 1}, {"delete": 1, "merge": 1, "describe": 1}))
        self.assertEqual(len(s.dump()), 4 - 2 + 1)

    def test_every_category_of_two_or_more_is_stepped_largest_first(self):
        s = seeded(item("small", "one note here"), item("small", "another note there"), item("big", "first"),
                   item("big", "second"), item("big", "third"), item("lone", "single"))
        described(s, "lone")
        summary, _ = quiet(make(s).run)
        self.assertEqual([e["name"] for e in summary["steps"]],
                         ["taxonomy", "duplicates", "category big", "category small", "category lone", "tags", "global"])
        self.assertEqual(step_of(summary, "category lone")["status"], "skipped")

    def test_the_taxonomy_step_sees_no_note_text_and_may_only_rename_move_describe(self):
        s = seeded(item("misc", "secret body text one", "first"), item("misc", "secret body text two", "second"),
                   item("stuff", "third body", "third"))
        seen = []

        def reply(goal, messages):
            if "fix the category structure" not in goal:
                return {"ops": []}
            seen.append(messages[1]["content"])
            return {"ops": [{"op": "rename", "category": "misc", "to": "ops-notes"},
                            {"op": "move", "id": "stuff#3", "category": "global"},               # never to global here
                            {"op": "edit", "id": "stuff#3", "text": "changed"},                  # never a text
                            {"op": "describe", "category": "stuff", "about": "stuff"}]}

        summary, _ = quiet(make(s, Fake(reply)).run)
        self.assertNotIn("secret body", seen[0])
        self.assertIn('"category": "misc", "about": "", "live": 2', seen[0])
        self.assertEqual(step_of(summary, "taxonomy")["applied"], {"rename": 1, "describe": 1})
        self.assertEqual(step_of(summary, "taxonomy")["refused"], {"move": 1, "edit": 1})
        self.assertEqual(sorted({n["category"] for n in s.dump()}), ["ops-notes", "stuff"])
        quiet(dream.main, ["dream", "undo", s.path, summary["run"]])
        self.assertEqual(sorted({n["category"] for n in s.dump()}), ["misc", "stuff"])


class LeftAlone(unittest.TestCase):
    """By night only the categories that changed since their last tidy."""

    def setUp(self):
        self.s = seeded(item("big", "first"), item("big", "second"), item("big", "third"), item("small", "one note here"), item("small", "another note there"))
        described(self.s, "big", "small")
        self.now = NIGHT

    def night(self, reply=None, **kw):
        """The categories tidied in the next night, and the summary."""
        self.now += 86400
        summary, _ = quiet(make(self.s, Fake(reply), clock=lambda: self.now).run, **kw)
        return [e["name"][9:] for e in summary["steps"] if e["name"].startswith("category ") and e["status"] == "done"], summary

    def edit(self, **op):
        self.assertNotIn("error", self.s.apply([op], source="ui", batch=notes.ui_batch())[0])

    def test_a_second_night_leaves_them_alone_and_says_how_many(self):
        self.assertEqual(self.night()[0], ["big", "small"])
        got, summary = self.night()
        self.assertEqual((got, summary["left_alone"]), ([], 2))
        self.assertEqual(step_of(summary, "category big")["why"], "nothing changed since its last tidy")
        self.assertEqual(self.night(now=True)[0], ["big", "small"])
        self.assertEqual(self.night(force=True)[0], ["big", "small"])
        self.assertEqual(self.night()[0], [])

    def test_a_changed_new_or_deleted_note_brings_its_category_back(self):
        self.night()
        first = self.s.dump("big")[0]["id"]
        for op in ({"op": "edit", "id": first, "text": "first, corrected"}, {"op": "add", **item("big", "a fourth one")}, {"op": "delete", "id": first, "why": "stale"}):
            self.edit(**op)
            self.assertEqual(self.night()[0], ["big"], op["op"])
            self.assertEqual(self.night()[0], [])
        self.edit(op="edit", id=self.s.dump("big")[0]["id"], tags=["git"])
        self.edit(op="describe", category="big", about="another line")
        self.s.get(["second"])                              # a hit
        self.assertEqual(self.night()[0], [])

    def test_its_own_changes_do_not_count_but_a_note_put_in_later_does(self):
        note = self.s.dump("big")[0]["id"], self.s.dump("small")[0]["id"]
        def reply(goal, messages):
            if "category `big`" in goal:
                return {"ops": [{"op": "edit", "id": note[0], "text": "shorter"}]}
            return {"ops": []}
        self.assertEqual(self.night(reply)[0], ["big", "small"])
        self.assertEqual(self.night(reply)[0], [])
        self.edit(op="move", id=note[1], category="big")
        self.assertEqual(self.night()[0], ["big"])

    def test_other_rules_or_another_category_bring_all_back(self):
        self.night()
        with mock.patch.object(dream, "RULES", dream.RULES + " Be brief."):
            self.assertEqual(self.night()[0], ["big", "small"])
            self.assertEqual(self.night()[0], [])
        self.night()
        self.edit(op="add", **item("new", "the first of a project"))
        self.assertEqual(self.night()[0], ["big", "small", "new"])

    def test_a_failed_tidy_or_one_beside_the_owners_change_is_done_again(self):
        self.assertEqual(self.night(lambda goal, m: "no json" if "category `big`" in goal else {"ops": []})[0], ["small"])
        def reply(goal, messages):
            if "category `big`" in goal:
                self.edit(op="edit", id=self.s.dump("big")[0]["id"], text="changed by the owner meanwhile")
            return {"ops": []}
        self.assertEqual(self.night(reply)[0], ["big"])
        self.assertEqual(self.night()[0], ["big"])
        self.assertEqual(self.night()[0], [])


class StepLog(unittest.TestCase):
    def test_entries_carry_calls_tokens_ms_and_op_counts(self):
        s = seeded(item("a", "alpha one"), item("a", "beta two"), item("b", "gamma three"), item("b", "delta four"))
        ask = Fake(lambda goal, messages: ({"ops": [{"op": "describe", "category": "a", "about": "letters"}]}, {"prompt_tokens": 100, "completion_tokens": 7})
                   if "`a`" in goal else ("not json", {"prompt_tokens": 50, "completion_tokens": 2}) if "`b`" in goal
                   else ({"ops": []}, {"prompt_tokens": 10}))
        summary, _ = quiet(make(s, ask).run)
        keys = {"name", "status", "why", "calls", "tokens_in", "tokens_out", "ms", "applied", "refused"}
        self.assertTrue(all(set(e) == keys and e["ms"] >= 0 for e in summary["steps"]))
        self.assertEqual([(e["name"], e["status"]) for e in summary["steps"]],
                         [("taxonomy", "done"), ("duplicates", "skipped"), ("category a", "done"), ("category b", "failed"),
                          ("tags", "done"), ("global", "skipped")])
        a, b, tax = step_of(summary, "category a"), step_of(summary, "category b"), step_of(summary, "taxonomy")
        self.assertEqual((a["calls"], a["tokens_in"], a["tokens_out"], a["applied"], a["why"]), (1, 100, 7, {"describe": 1}, None))
        self.assertEqual((b["tokens_in"], b["tokens_out"], b["why"]), (50, 2, "answer is not the expected JSON"))
        self.assertEqual((tax["tokens_in"], tax["tokens_out"]), (10, 0))             # a missing usage counts 0
        self.assertEqual((summary["calls"], summary["tokens_in"], summary["tokens_out"]), (4, 170, 9))
        self.assertEqual(summary["done"], ["taxonomy", "category a", "tags"])
        self.assertEqual(summary["applied"], {"describe": 1})                         # the old keys stay
        self.assertEqual(summary["skipped"], ["category b: answer is not the expected JSON"])
        with open(os.path.join(os.path.dirname(s.path), "dream.jsonl")) as f:
            self.assertEqual(json.loads(f.read().splitlines()[-1])["steps"], summary["steps"])
        self.assertEqual(make(s).history(1)[0]["steps"], summary["steps"])

    def test_a_category_cut_into_several_calls_is_one_entry(self):
        s = seeded(*[item("a", " ".join(f"w{i}x{j}" for j in range(20)), f"n{i}") for i in range(4)])
        ask = Fake(lambda goal, messages: ({"ops": []}, {"prompt_tokens": 5, "completion_tokens": 1}))
        with mock.patch.object(dream, "DUMP_TOKENS", 70):
            summary, _ = quiet(make(s, ask).run)
        a = step_of(summary, "category a")
        self.assertGreater(a["calls"], 1)
        self.assertEqual((a["tokens_in"], a["tokens_out"]), (5 * a["calls"], a["calls"]))
        self.assertEqual(len([e for e in summary["steps"] if e["name"] == "category a"]), 1)

    def test_the_cancelled_step_is_logged_and_later_steps_are_not(self):
        s = seeded(item("a", "alpha one"), item("a", "beta two"))
        d = make(s)

        def ask(messages, schema, cancel):
            d.cancel_now()
            return '{"ops": []}'

        d.ask = ask
        summary, _ = quiet(d.run)
        self.assertTrue(summary["cancelled"])
        self.assertEqual([(e["name"], e["status"], e["calls"]) for e in summary["steps"]], [("taxonomy", "cancelled", 1)])
        self.assertNotIn("nothing", summary)


class Cancel(unittest.TestCase):
    def test_a_cancel_mid_step_drops_the_step_and_returns_at_once(self):
        s = seeded(item("a", "alpha one"), item("a", "beta two"), item("b", "gamma three"), item("b", "delta four"))
        stuck = threading.Event()

        def ask(messages, schema, cancel):
            if "fix the category structure" in goal_of(messages):
                return '{"ops": []}'
            if "`a`" in goal_of(messages):
                return json.dumps({"ops": [{"op": "describe", "category": "a", "about": "kept"}]})
            stuck.set()
            cancel.wait(5)                                           # the handler hung up: the generation ends
            return json.dumps({"ops": [{"op": "describe", "category": "b", "about": "must not apply"}]})

        d = make(s, ask)
        threading.Thread(target=lambda: (stuck.wait(5), time.sleep(0.1), d.cancel_now())).start()
        t0 = time.monotonic()
        summary, _ = quiet(d.run)
        self.assertLess(time.monotonic() - t0, 1.0)
        self.assertTrue(summary["cancelled"])
        self.assertLess(summary["cancel_s"], 1.0)
        self.assertEqual(summary["applied"], {"describe": 1})        # step a stays, step b is dropped
        self.assertEqual(summary["done"], ["taxonomy", "category a"])
        self.assertEqual([(e["name"], e["status"]) for e in summary["steps"]],
                         [("taxonomy", "done"), ("duplicates", "skipped"), ("category a", "done"), ("category b", "cancelled")])
        self.assertIsNone(d.meta("dream_last"))                      # a cancelled run does not use up the night
        with contextlib.closing(sqlite3.connect(s.path)) as db:
            self.assertEqual(db.execute("SELECT about FROM categories WHERE slug = 'b'").fetchone()[0], "")

    def test_a_cancel_between_steps_and_an_arrival_is_none(self):
        d = make(seeded())
        self.assertFalse(d.cancel_now()["cancelled"])                # no run in progress
        d.active = True
        d.arrived()
        self.assertFalse(d.cancel.is_set())                          # the run goes on after it
        self.assertTrue(d.cancel_now()["cancelled"])
        ask = Fake()
        d.ask = ask
        with self.assertRaises(dream.Cancelled):
            d.step({"done": [], "skipped": [], "applied": {}, "refused": {}}, d.entry("n"), "r", "n", "category", [], set(), "a")
        self.assertEqual(ask.calls, [])

    def test_ask_error_skips_the_step_only(self):
        s = seeded(item("a", "alpha one"), item("a", "beta two"), item("b", "gamma three"), item("b", "delta four"))
        ask = Fake(lambda goal, messages: RuntimeError("HTTP 500") if "`a`" in goal else {"ops": []})
        summary, _ = quiet(make(s, ask).run)
        self.assertEqual(summary["skipped"], ["category a: ask failed: HTTP 500"])
        self.assertEqual(summary["done"], ["taxonomy", "category b", "tags"])
        a = next(e for e in summary["steps"] if e["name"] == "category a")
        self.assertEqual((a["status"], a["why"], a["calls"]), ("failed", "ask failed: HTTP 500", 1))
        self.assertFalse(summary["cancelled"])


class Allowed(unittest.TestCase):
    def test_ids_must_have_been_offered_and_ops_belong_to_the_step(self):
        ok = dream.Dream.allowed
        self.assertTrue(ok({"op": "edit", "id": "a#4"}, "category", {"4"}))
        self.assertTrue(ok({"op": "merge", "ids": ["a#4", "7"]}, "global", {"4", "7"}))
        self.assertFalse(ok({"op": "edit", "id": "a#5"}, "category", {"4"}))
        self.assertFalse(ok({"op": "merge", "ids": ["a#4", "a#5"]}, "global", {"4"}))
        self.assertFalse(ok({"op": "add", "category": "a"}, "category", set()))
        self.assertFalse(ok({"op": "delete", "id": "a#4"}, "global", {"4"}))
        self.assertTrue(ok({"op": "retag", "from": "tests", "to": "testing"}, "tags", set()))
        self.assertTrue(ok({"op": "edit", "id": "a#4", "tags": ["git"]}, "tags", {"4"}))
        self.assertFalse(ok({"op": "edit", "id": "a#4", "tags": ["git"], "text": "x"}, "tags", {"4"}))
        self.assertFalse(ok({"op": "edit", "id": "a#5", "tags": ["git"]}, "tags", {"4"}))
        self.assertFalse(ok({"op": "retag", "from": "tests", "to": "testing"}, "category", set()))
        self.assertFalse(ok({"op": "edit", "id": 4}, "category", {"4"}))


class Config(unittest.TestCase):
    def test_dream_is_off_unless_given_and_defaults_fill_in(self):
        self.assertIsNone(mini_notes("{}")["dream"])
        self.assertEqual(mini_notes('{"dream": {}}')["dream"], {"window": "01:00-06:00", "tz": HCM, "idle_min": 20})
        got = mini_notes('{"dream": {"window": "22:30-04:00", "tz": "UTC", "idle-min": 0.5}}')["dream"]
        self.assertEqual(got, {"window": "22:30-04:00", "tz": "UTC", "idle_min": 0.5})

    def test_bad_dream_settings_are_refused(self):
        for bad in ('{"dream": 3}', '{"dream": null}', '{"dream": {"when": "now"}}', '{"dream": {"window": "1:00-6:00"}}',
                    '{"dream": {"window": "01:00-25:00"}}', '{"dream": {"window": "03:00-03:00"}}', '{"dream": {"window": 4}}',
                    '{"dream": {"tz": "Mars/Base"}}', '{"dream": {"tz": 1}}', '{"dream": {"idle-min": -1}}',
                    '{"dream": {"idle-min": true}}', '{"dream": {"idle-min": "5"}}'):
            with self.subTest(bad=bad), self.assertRaises(argparse.ArgumentTypeError):
                mini_notes(bad)


class Server(http.server.ThreadingHTTPServer):
    """A bridge that records the dream's request and answers or hangs."""
    daemon_threads = True

    def __init__(self, hang=False):
        self.seen, self.hang, self.released, self.hung = [], hang, threading.Event(), threading.Event()
        outer = self

        class H(http.server.BaseHTTPRequestHandler):
            def do_POST(self):
                body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
                outer.seen.append((self.path, self.headers.get("Authorization"), body))
                if outer.hang:
                    outer.hung.set()
                    outer.released.wait(5)
                    return
                out = json.dumps({"choices": [{"message": {"content": '{"ops": []}'}}],
                                   "usage": {"prompt_tokens": 7, "completion_tokens": 3}} if body["model"] != "bad" else {}).encode()
                self.send_response(200 if body["model"] != "bad" else 500)
                self.send_header("Content-Length", str(len(out)))
                self.end_headers()
                self.wfile.write(out)

            def log_message(self, *args):
                pass
        super().__init__(("127.0.0.1", 0), H)
        threading.Thread(target=self.serve_forever, daemon=True).start()

    def close(self):
        self.released.set()
        self.shutdown()
        self.server_close()


class HttpAsk(unittest.TestCase):
    def test_the_schema_has_one_shape_per_op_with_its_required_fields(self):
        need = {b["properties"]["op"]["enum"][0]: set(b["required"]) - {"op"} for b in dream.SCHEMA["properties"]["ops"]["items"]["anyOf"]}
        self.assertEqual(set(need), set(dream.OPS))
        self.assertEqual(need["merge"], {"ids", "category", "title", "text", "kind"})
        self.assertEqual((need["edit"], need["retag"]), ({"id"}, {"from", "to"}))

    def test_the_request_thinks_at_the_dream_level_and_is_schema_constrained(self):
        srv = Server()
        self.addCleanup(srv.close)
        ask = dream.http_ask("127.0.0.1", srv.server_address[1], "base", lambda: "k3y")
        self.assertEqual(ask([{"role": "user", "content": "hi"}], dream.SCHEMA, threading.Event()),
                         {"content": '{"ops": []}', "usage": {"prompt_tokens": 7, "completion_tokens": 3}})
        path, auth, body = srv.seen[0]
        self.assertEqual((path, auth, body["model"], body["temperature"], body["reasoning_effort"], body["max_tokens"]),
                         ("/v1/chat/completions", "Bearer k3y", "base", 0.6, "high", 32768))
        self.assertEqual(body["response_format"]["json_schema"]["schema"], dream.SCHEMA)
        dream.http_ask("127.0.0.1", srv.server_address[1], "base")([], dream.SCHEMA, threading.Event())
        self.assertIsNone(srv.seen[1][1])                            # no key: no header

    def test_an_error_status_raises(self):
        srv = Server()
        self.addCleanup(srv.close)
        with self.assertRaisesRegex(RuntimeError, "HTTP 500"):
            dream.http_ask("127.0.0.1", srv.server_address[1], "bad")([], dream.SCHEMA, threading.Event())

    def test_cancel_hangs_up_a_call_in_progress_at_once(self):
        srv = Server(hang=True)
        self.addCleanup(srv.close)
        cancel = threading.Event()
        threading.Thread(target=lambda: (srv.hung.wait(5), cancel.set())).start()
        t0 = time.monotonic()
        with self.assertRaises(OSError):
            dream.http_ask("127.0.0.1", srv.server_address[1], "base")([], dream.SCHEMA, cancel)
        self.assertLess(time.monotonic() - t0, 1.0)


class Hookups(unittest.TestCase):
    def test_busy_of_reads_the_scheduler_the_lock_and_the_flag(self):
        folder = tempfile.mkdtemp()
        lock, flag = os.path.join(folder, "gpu.lock"), os.path.join(folder, "quiet")
        svc = type("Svc", (), {"waiting": {}, "scheduler": lambda self: {"running": 0, "queued": 0, "preempted": 0}})()
        busy = dream.busy_of(svc, lock, flag)
        self.assertIsNone(busy())                                    # no lock file, nothing running
        open(lock, "w").close()
        self.assertIsNone(busy())
        import fcntl
        with open(lock) as held:
            fcntl.flock(held, fcntl.LOCK_EX)
            self.assertEqual(busy(), "the GPU lock is held")
        self.assertIsNone(busy())                                    # the probe released its own shared lock
        with open(lock) as held:                                     # a GPU window: lock held and quiet flag set
            fcntl.flock(held, fcntl.LOCK_EX)
            open(flag, "w").close()
            self.assertIsNone(busy(force=True))                      # the gates' probe runs inside it
            self.assertIn("exists", busy())
            os.remove(flag)
        svc.waiting = {1: {}}
        self.assertEqual(busy(), "a request is in flight")
        svc.waiting = {}
        svc.scheduler = lambda: {"running": 1, "queued": 0, "preempted": 0}
        self.assertEqual(busy(), "a request is in flight")
        self.assertEqual(busy(force=True), "a request is in flight")     # a probe still waits for requests
        svc.scheduler = lambda: 1 / 0                                # an engine that is down has nothing in flight
        self.assertIsNone(busy())
        open(flag, "w").close()
        self.assertIn("exists", busy())

    def test_every_load_is_an_arrival_but_those_of_the_servers_own_calls(self):
        svc, _ = service(["ok"])
        svc.dream = mock.Mock()
        svc.request_ctx.background = object()
        svc.load()
        svc.dream.arrived.assert_not_called()
        svc.request_ctx.background = None
        svc.load()
        svc.dream.arrived.assert_called_once()


class Held(unittest.TestCase):
    """A request of the owner while the dream asks: the run stands still and goes on."""

    def test_what_it_says_of_a_note_that_was_changed_meanwhile_is_refused(self):
        s = seeded(item("a", "alpha one"), item("a", "beta two"), item("a", "gamma three"))
        one, two, three = (n["id"] for n in s.dump())

        def ask(messages, schema, cancel):
            if "`a`" not in goal_of(messages):
                return '{"ops": []}'
            s.apply([{"op": "edit", "id": one, "text": "the owner's words"}], source="ui", batch="ui1")
            return json.dumps({"ops": [{"op": "edit", "id": one, "text": "stale"}, {"op": "merge", "ids": [one, two], "category": "a", "title": "t", "text": "stale", "kind": "fact"},
                                       {"op": "edit", "id": three, "text": "gamma, shorter"}]})
        summary, _ = quiet(make(s, ask).run)
        self.assertEqual({n["id"]: n["text"] for n in s.dump()}, {one: "the owner's words", two: "beta two", three: "gamma, shorter"})
        self.assertEqual((summary["applied"], summary["refused"]), ({"edit": 1}, {"edit": 1, "merge": 1}))

    def test_its_own_change_of_a_note_does_not_stop_the_next(self):
        s = seeded(item("a", "alpha one"), item("a", "beta two"))
        first, calls = s.dump()[0]["id"], []

        def ask(messages, schema, cancel):
            calls.append(1)
            return json.dumps({"ops": [{"op": "edit", "id": first, "text": f"text {len(calls)}"}] if "`a`" in goal_of(messages) else []})
        d = make(s, ask)
        d.since = s.mark()
        for _ in range(2):
            d.step({"done": [], "skipped": [], "applied": Counter(), "refused": Counter()}, d.entry("n"), "r", "n", "category", [], {dream.number(first)}, "a")
        self.assertIn("text 2", [n["text"] for n in s.dump()])

    def test_the_page_says_that_it_is_paused(self):
        hub = Background()
        d = make(seeded(), hub=hub)
        d.active, d.current = True, ("r", "category a", 0.0)
        svc = mock.Mock()
        with hub.call(d.cancel) as call:
            self.assertEqual(d.state()["step"], "category a")
            hub.begin(svc)
            call.waits()
            self.assertEqual(d.state()["step"], "category a (paused, a request is running)")

    def test_the_probe_route_runs_one_dream_or_is_404(self):
        svc, _ = service(["ok"])

        def post():
            httpd = serve(svc, port=0)
            conn = http.client.HTTPConnection("127.0.0.1", httpd.server_address[1], timeout=15)
            try:
                conn.request("POST", "/notes/dream", "{}", {"Content-Type": "application/json"})
                r = conn.getresponse()
                return r.status, json.loads(r.read().decode())
            finally:
                conn.close()
                httpd.shutdown()
                httpd.server_close()
        self.assertEqual(post()[0], 404)
        s = seeded(item("a", "alpha one"), item("a", "beta two"))
        svc.dream = make(s, Fake(lambda goal, messages: {"ops": [{"op": "describe", "category": "a", "about": "letters"}]}), clock=lambda: DAY)
        (status, body), _ = quiet(post)                              # force: outside the window is fine
        self.assertEqual((status, body["applied"], body["cancelled"]), (200, {"describe": 2}, False))
        svc.dream.busy = lambda force=False: "a request is in flight"
        self.assertEqual(post()[1], {"run": None, "skipped": "a request is in flight"})


if __name__ == "__main__":
    unittest.main()


class Reembed(unittest.TestCase):
    """`python3 -m serve.dream reembed <store> --url <server>`: every live note gets a vector of the server's embed model."""

    def setUp(self):
        self.calls, self.model = [], "m2"
        calls, me = self.calls, self

        class H(http.server.BaseHTTPRequestHandler):
            def do_POST(self):
                req = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
                calls.append((self.path, req, self.headers.get("Authorization")))
                body = json.dumps({"model": me.model, "vectors": [bag(t) for t in req["texts"]]}).encode()
                self.send_response(200 if self.path == "/notes/embed" else 404)
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)

            def log_message(self, *a):
                pass
        self.httpd = http.server.ThreadingHTTPServer(("127.0.0.1", 0), H)
        threading.Thread(target=self.httpd.serve_forever, daemon=True).start()
        self.url = f"http://127.0.0.1:{self.httpd.server_address[1]}"
        self.addCleanup(self.httpd.server_close)
        self.addCleanup(self.httpd.shutdown)

    def models(self, s):
        with contextlib.closing(sqlite3.connect(s.path)) as db:
            return {t: (m, v is not None) for t, m, v in db.execute("SELECT title, model, vec FROM notes")}

    def test_every_live_note_is_embedded_with_the_servers_model_and_a_second_run_does_nothing(self):
        s = seeded(*[item("a", f"word{i} text", title=f"n{i}") for i in range(20)], item("b", "gone", title="dead"))
        with contextlib.closing(sqlite3.connect(s.path)) as db, db:
            db.execute("UPDATE notes SET deleted = 1 WHERE title = 'dead'")       # a deleted note is left alone
            db.execute("UPDATE notes SET vec = NULL, model = NULL WHERE title IN ('n0', 'n1')")   # no vector at all
        res, out = quiet(dream.main, ["dream", "reembed", s.path, "--url", self.url, "--key", "k1"])
        self.assertEqual((res, out.strip()), (0, "embedded 20 notes, 0 without a vector"))
        got = self.models(s)
        self.assertEqual({got[f"n{i}"] for i in range(20)}, {("m2", True)})
        self.assertEqual(got["dead"], ("m1", True))
        self.assertTrue(all(c[0] == "/notes/embed" and c[2] == "Bearer k1" for c in self.calls))
        self.assertEqual([len(c[1]["texts"]) for c in self.calls], [1, 16, 4])             # the probe, then batches of 16
        self.assertTrue(all("layer" not in c[1] and "pool" not in c[1] for c in self.calls))   # the server's own layer and pool
        self.calls.clear()
        res, out = quiet(dream.main, ["dream", "reembed", s.path, "--url", self.url])
        self.assertEqual((res, out.strip()), (0, "embedded 0 notes, 0 without a vector"))
        self.assertEqual(len(self.calls), 1)                                                # only the probe

    def test_a_processing_inbox_note_is_embedded_too_and_a_closed_one_is_not(self):
        s = seeded(item("a", "one two"))
        row = ("INSERT INTO inbox (category, title, text, kind, created, status, vec, model) "
               "VALUES ('a', ?, 'three four', 'fact', 0, ?, x'00', 'm1')")
        with contextlib.closing(sqlite3.connect(s.path)) as db, db:
            db.execute(row, ("waiting", "processing"))
            db.execute(row, ("closed", "accepted"))
        res, out = quiet(dream.main, ["dream", "reembed", s.path, "--url", self.url])
        self.assertEqual((res, out.strip()), (0, "embedded 2 notes, 0 without a vector"))
        with contextlib.closing(sqlite3.connect(s.path)) as db:
            self.assertEqual(dict(db.execute("SELECT title, model FROM inbox")), {"waiting": "m2", "closed": "m1"})

    def test_layer_and_pool_go_to_the_server(self):
        s = seeded(item("a", "one two"))
        quiet(dream.main, ["dream", "reembed", s.path, "--url", self.url, "--layer", "32", "--pool", "mean"])
        self.assertEqual(self.calls[0][1]["layer"], 32)
        self.assertEqual(self.calls[0][1]["pool"], "mean")

    def test_a_server_that_cannot_embed_leaves_the_store_and_fails(self):
        s = seeded(item("a", "one two"), item("a", "three four"))
        before = self.models(s)
        self.httpd.shutdown()
        self.httpd.server_close()                      # nothing listens: the connection is refused
        res, out = quiet(dream.main, ["dream", "reembed", s.path, "--url", self.url])
        self.assertEqual((res, out.strip().splitlines()[-1]), (1, "embedded 0 notes, 2 without a vector"))
        self.assertIn("embed failed", out)
        self.assertEqual(self.models(s), before)
