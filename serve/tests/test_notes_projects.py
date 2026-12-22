"""The note organisation (serve/notes.py, 2026-12-22): projects with aliases, `general`, tags, the retired categories,
internal_find_project, a store from before the new columns, and serve/notes_migrate.py with a fake ask. No engine."""
from __future__ import annotations

import contextlib
import io
import json
import os
import sqlite3
import tempfile
import unittest

from serve import curator, mini_batch, notes, notes_api, notes_migrate
from serve.tests.test_notes import Embed, one, put_all, rows, store


def add(s, category, text, **kw) -> str:
    out = one(s, category, text, **kw)
    assert out.get("status") == "saved", out
    return out["id"]


def apply(s, op, batch="b"):
    return s.apply([op], source="ui", batch=batch)[0]


def ids(found) -> list:
    return [n["id"] for n in found]


class Tags(unittest.TestCase):
    def test_round_trip_validation_and_undo(self):
        s = store()
        add(s, "quizlm", "the schema lives in prisma", tags=["Prisma", "database", "prisma", "quizlm"])
        self.assertEqual(s.note(1)["tags"], ["prisma", "database"])                # slugs, once, never the project
        self.assertEqual(s.note(1)["history"][0]["after"]["tags"], ["prisma", "database"])
        for bad, why in ((["mistake"], "kind"), (["prefs"], "kind"), (["a", "b", "c", "d"], "at most 3"),
                         (["no/slash"], "slug"), ("git", "list")):
            self.assertIn(why, one(s, "quizlm", "other", tags=bad)["error"], bad)
        self.assertEqual(apply(s, {"op": "edit", "id": "quizlm#1", "tags": []}, "t1")["status"], "edited")
        self.assertEqual(s.note(1)["tags"], [])
        self.assertEqual(s.undo("t1", "ui"), 1)
        self.assertEqual(s.note(1)["tags"], ["prisma", "database"])
        apply(s, {"op": "edit", "id": "quizlm#1", "tags": ["git"]}, "t2")
        rev = s.note(1)["history"][0]["rev"]
        self.assertEqual(s.revert(rev, batch="t3")["status"], "reverted")
        self.assertEqual(s.note(1)["tags"], ["prisma", "database"])

    def test_retag_and_merge_keep_tags(self):
        s = store()
        add(s, "a", "one thing", tags=["tests"])
        add(s, "a", "another thing", tags=["testing", "tests"])
        self.assertEqual(apply(s, {"op": "retag", "from": "tests", "to": "testing"}, "r"),
                         {"id": "testing", "status": "retagged", "notes": 2})
        self.assertEqual([n["tags"] for n in s.dump()], [["testing"], ["testing"]])
        self.assertIn("no note", apply(s, {"op": "retag", "from": "tests", "to": "testing"})["error"])
        self.assertEqual(s.tags(), [{"tag": "testing", "notes": 2}])
        apply(s, {"op": "merge", "ids": ["a#1", "a#2"], "category": "a", "text": "both things"})
        self.assertEqual(s.dump()[0]["tags"], ["testing"])
        s.undo("r", "ui")

    def test_a_revision_from_before_tags_reverts_without_them(self):
        s = store()
        add(s, "a", "first text")
        apply(s, {"op": "edit", "id": "a#1", "text": "second text"}, "e")
        with sqlite3.connect(s.path) as db:                                        # what an older bridge wrote
            db.execute("UPDATE revs SET before = json_remove(before, '$.tags'), after = json_remove(after, '$.tags')")
        apply(s, {"op": "edit", "id": "a#1", "tags": ["git"]})
        self.assertEqual(s.note(1)["history"][1]["before"]["tags"], [])
        self.assertEqual(s.undo("e", "ui"), 1)
        self.assertEqual((s.note(1)["text"], s.note(1)["tags"]), ("first text", ["git"]))


class Aliases(unittest.TestCase):
    def setUp(self):
        self.s = store()
        add(self.s, "quizlm", "the quiz app deploys from main")
        out = apply(self.s, {"op": "project", "category": "quizlm", "about": "quiz app", "aliases": ["Mai Tools"]}, "p")
        self.assertEqual(out, {"id": "quizlm", "status": "saved", "aliases": ["mai-tools"]})

    def test_resolved_wherever_a_category_is_read_or_written(self):
        s = self.s
        self.assertEqual(add(s, "mai-tools", "added under the alias"), "quizlm#2")
        self.assertEqual(s.submit([{"category": "mai-tools", "text": "taken under the alias"}])["results"][0]["status"], "processing")
        self.assertEqual(s.inbox_listing()["items"][0]["category"], "quizlm")
        add(s, "other", "a note elsewhere")
        self.assertEqual(apply(s, {"op": "move", "id": "other#3", "category": "mai-tools"}), {"id": "quizlm#3", "status": "moved"})
        self.assertEqual(len(s.listing("mai-tools")["notes"]), 3)
        self.assertEqual(len(s.dump("mai-tools")), 3)
        self.assertEqual(s.get(["deploys"], category="mai-tools")["results"][0]["notes"][0]["id"], "quizlm#1")
        apply(s, {"op": "describe", "category": "mai-tools", "about": "the quiz product"})
        self.assertEqual(rows(s, "SELECT slug, about, aliases FROM categories WHERE slug IN ('quizlm', 'mai-tools')"),
                         [("quizlm", "the quiz product", "mai-tools")])
        self.assertEqual(s.global_text().splitlines()[-1], "Projects: quizlm (also mai-tools): the quiz product")

    def test_an_alias_or_retired_row_with_only_deleted_notes_is_not_listed(self):
        s = self.s
        for category in ("old", "mistakes"):                                       # mistakes: as a store from before
            with sqlite3.connect(s.path) as db:
                db.execute("INSERT INTO categories (slug, about, created) VALUES (?, 'gone', 1)", (category,))
                db.execute("INSERT INTO notes (category, title, text, kind, created, updated, deleted) "
                           "VALUES (?, 't', 'x', 'fact', 1, 1, 1)", (category,))
        apply(s, {"op": "project", "category": "quizlm", "aliases": ["mai-tools", "old"]})
        stats = s.stats()
        self.assertEqual(([c["slug"] for c in stats["categories"]], stats["deleted"]), (["quizlm"], 2))
        self.assertEqual([p["project"] for p in s.find_project("old")["projects"]], ["quizlm"])
        self.assertEqual(s.restore(2, batch="u")["id"], "quizlm#2")                # a restored note joins the project

    def test_one_owner_never_a_reserved_name_or_a_live_project(self):
        s = self.s
        add(s, "live", "a note")
        for category, names, why in (("live", ["mai-tools"], "already an alias of quizlm"), ("quizlm", ["live"], "with notes"),
                                     ("quizlm", ["general"], "reserved"), ("quizlm", ["mistakes"], "reserved"),
                                     ("quizlm", ["quizlm"], "itself"), ("general", ["x"], "no aliases"),
                                     ("global", ["x"], "not a project")):
            self.assertIn(why, apply(s, {"op": "project", "category": category, "aliases": names})["error"], (category, names))
        self.assertEqual(apply(s, {"op": "project", "category": "mai-tools", "aliases": []}, "c")["id"], "quizlm")
        self.assertEqual(s.resolve("mai-tools"), "mai-tools")
        s.undo("c", "ui")
        self.assertEqual(s.resolve("mai-tools"), "quizlm")
        s.undo("p", "ui")
        self.assertEqual(s.resolve("mai-tools"), "mai-tools")

    def test_a_merge_of_projects_keeps_the_old_names_and_undoes(self):
        s = self.s
        add(s, "platform", "the platform note")
        apply(s, {"op": "rename", "category": "quizlm", "to": "platform"}, "m")
        self.assertEqual((s.resolve("quizlm"), s.resolve("mai-tools")), ("platform", "platform"))
        self.assertEqual(add(s, "quizlm", "written under the old name"), "platform#3")
        s.undo("m", "ui")
        self.assertEqual((s.resolve("quizlm"), s.resolve("mai-tools")), ("quizlm", "quizlm"))
        self.assertEqual([n["category"] for n in s.dump()], ["quizlm", "platform", "platform"])


class Retired(unittest.TestCase):
    def test_taken_into_the_inbox_but_never_a_final_category(self):
        s = store()
        add(s, "a", "one")
        add(s, "a", "two")
        for old in notes.RETIRED:
            self.assertEqual(s.submit([{"category": old, "text": f"taken for {old}"}])["results"][0]["status"], "processing")
            for op in ({"op": "add", "category": old, "text": "x"}, {"op": "move", "id": "a#1", "category": old},
                       {"op": "merge", "ids": ["a#1", "a#2"], "category": old, "text": "x"},
                       {"op": "rename", "category": "a", "to": old}):
                self.assertIn("not a category", apply(s, op)["error"], op)
        entry = {"id": "inbox#1", "action": "accept", "category": "mistakes", "title": "t", "text": "x", "kind": "mistake"}
        self.assertIsNone(curator.Curator.verdict(entry, {1: {"category": "mistakes"}}, {}))
        good = curator.Curator.verdict({**entry, "category": "general", "tags": ["git", "mistake", "a b"]},
                                       {1: {"category": "mistakes"}}, {})
        self.assertEqual((good[1]["category"], good[1]["tags"]), ("general", ["git", "a-b"]))
        self.assertEqual(s.curate([good[1]], "cur-1")[0]["status"], "accepted")
        self.assertEqual(s.inbox_restore("inbox#2", "ui-1")["note"], "general#4")          # the owner's Restore
        self.assertEqual({n["category"] for n in s.dump()}, {"a", "general"})

    def test_an_old_conversations_search_finds_them_by_kind(self):
        s = store()
        add(s, "quizlm", "never retry the deploy blindly", kind="mistake")
        add(s, "quizlm", "the deploy takes a minute")
        self.assertEqual(ids(s.get(["deploy"], category="mistakes")["results"][0]["notes"]), ["quizlm#1"])


class Filters(unittest.TestCase):
    def test_project_search_reaches_general_and_kind_and_tag_narrow(self):
        s = store()
        add(s, "quizlm", "deploy the quiz with compose", kind="fact", tags=["docker"])
        add(s, "general", "deploy only after the tests pass", kind="mistake", tags=["testing"])
        add(s, "other", "deploy the other thing", kind="mistake", tags=["docker"])

        def search(**kw):
            return sorted(ids(s.get(["deploy"], **kw)["results"][0]["notes"]))
        self.assertEqual(search(category="quizlm"), ["general#2", "quizlm#1"])
        self.assertEqual(search(category="general"), ["general#2"])
        self.assertEqual(search(kind="mistake"), ["general#2", "other#3"])
        self.assertEqual(search(tag="docker"), ["other#3", "quizlm#1"])
        self.assertEqual(search(category="quizlm", kind="mistake", tag="testing"), ["general#2"])
        self.assertEqual(ids(s.listing(kind="mistake", tag="docker")["notes"]), ["other#3"])
        self.assertEqual(ids(s.listing("quizlm")["notes"]), ["quizlm#1"])                 # a list is that category only
        for bad in ({"kind": "rule"}, {"tag": "a/b"}):
            with self.assertRaises(ValueError):
                s.listing(**bad)

    def test_the_api(self):
        s = store()
        add(s, "quizlm", "deploy the quiz with compose", tags=["docker"])
        svc = type("S", (), {"notes": s, "dream": None})()
        self.assertEqual(notes_api.post(svc, "/notes/create", {"category": "quizlm", "text": "n2", "tags": ["git"]})[0], 200)
        status, got = notes_api.get(svc, "/notes/list", {"q": ["deploy"], "tag": ["git"]})
        self.assertEqual((status, ids(got["notes"])), (200, ["quizlm#2"]))               # the tag filters the search
        self.assertEqual(notes_api.get(svc, "/notes/list", {"q": ["deploy"], "kind": ["pref"]})[1]["notes"], [])
        status, got = notes_api.get(svc, "/notes/list", {"tag": ["docker"], "kind": ["fact"]})
        self.assertEqual((status, ids(got["notes"])), (200, ["quizlm#1"]))
        status, got = notes_api.post(svc, "/notes/edit", {"id": "quizlm#1", "tags": [], "category": "quizlm"})
        self.assertEqual((status, s.note(1)["tags"]), (200, []))
        status, got = notes_api.post(svc, "/notes/project", {"category": "quizlm", "aliases": ["mai-tools"]})
        self.assertEqual((status, got["result"]["aliases"], got["batch"][:3]), (200, ["mai-tools"], "ui-"))
        status, got = notes_api.post(svc, "/notes/project", {"category": "quizlm", "aliases": ["general"]})
        self.assertEqual(status, 400)
        self.assertIn("reserved", got["error"]["message"])
        status, got = notes_api.post(svc, "/notes/create", {"category": "mistakes", "text": "x"})
        self.assertEqual(status, 409)
        self.assertIn("not a category", got["error"]["message"])
        overview = notes_api.get(svc, "/notes/overview", {})[1]
        self.assertEqual(overview["tags"], [{"tag": "git", "notes": 1}])
        self.assertEqual(overview["kinds"], {"pref": 0, "fact": 2, "decision": 0, "mistake": 0})
        self.assertEqual([(c["slug"], c["aliases"], c["reserved"]) for c in overview["stats"]["categories"]],
                         [("quizlm", ["mai-tools"], False)])


class FindProject(unittest.TestCase):
    def test_names_aliases_words_and_general(self):
        s = store()
        add(s, "quizlm", "prisma migrations run before deploy", tags=["prisma"])
        add(s, "proxmox", "the host pins the network card")
        add(s, "general", "a lesson")
        apply(s, {"op": "project", "category": "quizlm", "about": "online exam platform", "aliases": ["mai-tools"]})

        def first(query):
            return s.find_project(query)["projects"][0]["project"]
        for query in ("quizlm", "Mai Tools", "quiz", "quizlm-db", "the exam platform"):
            found = s.find_project(query)["projects"]
            self.assertEqual(found[0]["project"], "quizlm", query)
            self.assertNotIn("general", [p["project"] for p in found], query)
        self.assertEqual(first("network card pins"), "proxmox")                            # by its notes' vectors
        self.assertEqual(s.find_project("quizlm")["projects"][0],
                         {"project": "quizlm", "about": "online exam platform", "aliases": ["mai-tools"], "notes": 1, "tags": ["prisma"]})
        before = rows(s, "SELECT * FROM categories")
        self.assertEqual(s.find_project("nothing alike")["projects"][-1]["project"], "general")
        self.assertEqual(rows(s, "SELECT * FROM categories"), before)                      # creates nothing
        with self.assertRaises(ValueError):
            s.find_project("")

    def test_the_helper_items(self):
        s = store()
        add(s, "quizlm", "the deploy runs compose", tags=["docker"])
        out = mini_batch.execute(json.dumps({"calls": [
            {"id": "f", "tool": "internal_find_project", "query": "quizlm"},
            {"id": "g", "tool": "internal_get_note", "queries": ["deploy"], "kind": "fact", "tag": "docker"},
            {"id": "t", "tool": "internal_take_notes", "notes": [{"category": "quizlm", "text": "n", "tags": ["git"]}]}]}),
            "", 1, None, s.bound("alias", "conv"))
        self.assertEqual(out[0]["summary"], "projects: quizlm")
        self.assertEqual(out[1]["summary"], "1 notes: quizlm#1")
        self.assertEqual(s.inbox_listing()["items"][0]["tags"], ["git"])


def old_store(path: str) -> None:
    """A store as the bridge before this change left it: no new column, `mistakes`, `prefs` and component categories."""
    with contextlib.closing(sqlite3.connect(path)) as db, db:
        db.executescript(notes._SCHEMA)                                 # the tables without the added columns
        for i, (category, title, text, kind) in enumerate((
                ("mai-tools", "quiz deploy", "The quiz app deploys from main", "fact"),
                ("packages-db", "migrations", "Run prisma migrate before the seed", "fact"),
                ("mistakes", "retry", "Never retry a failed deploy blindly", "mistake"),
                ("prefs", "language", "Answer in Vietnamese", "pref"),
                ("old-name", "host", "The host pins the network card", "fact")), 1):
            db.execute("INSERT INTO categories (slug, about, created) VALUES (?, '', 1)", (category,))
            db.execute("INSERT INTO notes (id, category, title, text, kind, created, updated) VALUES (?, ?, ?, ?, ?, 1, 1)",
                       (i, category, title, text, kind))
            db.execute("INSERT INTO notes_fts (rowid, title, text) VALUES (?, ?, ?)", (i, title, text))


def answers(messages, schema, cancel) -> str:
    where = {"mai-tools": ("mai-tools", []), "packages-db": ("packages-db", ["prisma"]), "mistakes": ("general", ["deploy"]),
             "prefs": ("global", []), "old-name": ("proxmox", [])}
    out = []
    for line in messages[1]["content"].split("Notes:\n")[1].split("\n"):
        n = json.loads(line)
        category, tags = where[n["category"]]
        out.append({"id": n["id"], "category": category, "kind": n["kind"], "tags": tags, "why": "because"})
    return json.dumps({"notes": out})


class Migrate(unittest.TestCase):
    def setUp(self):
        self.path = os.path.join(tempfile.mkdtemp(), "notes.sqlite")
        old_store(self.path)

    def open(self):
        s = notes.Notes(self.path, Embed())
        self.assertIsNone(s.problem())
        return s

    def run_main(self, *argv):
        out = io.StringIO()
        with contextlib.redirect_stdout(out):
            code = notes_migrate.main(["notes_migrate", *argv])
        return code, out.getvalue()

    def test_an_old_store_gets_the_columns_and_old_statements_still_work(self):
        s = self.open()
        self.assertEqual(s.note(1)["tags"], [])
        self.assertIsNone(self.open().problem())                                   # opening twice adds nothing twice
        with contextlib.closing(sqlite3.connect(self.path)) as db, db:             # the statements of the old notes.py
            db.execute("INSERT OR IGNORE INTO categories (slug, about, created) VALUES ('later', '', 1)")
            db.execute("INSERT INTO notes (category, title, text, kind, alias, conv, created, updated, vec, model) "
                       "VALUES ('later', 't', 'x', 'fact', NULL, NULL, 1, 1, NULL, NULL)")
            db.execute("INSERT INTO inbox (category, title, text, kind, replaces, alias, conv, created, status, note, reason, "
                       "at, vec, model) VALUES ('later', 't', 'y', 'fact', NULL, NULL, NULL, 1, 'processing', NULL, NULL, "
                       "NULL, NULL, NULL)")
        self.assertEqual((s.note(6)["tags"], s.inbox_listing()["items"][0]["tags"]), ([], []))

    def test_propose_show_apply_and_undo(self):
        s = self.open()
        plan = notes_migrate.propose(s, answers)
        self.assertEqual([(n["id"], n["category"], n["tags"]) for n in plan["notes"]], [
            ("mai-tools#1", "quizlm", []), ("packages-db#2", "quizlm", ["database", "prisma"]),
            ("mistakes#3", "general", ["deploy"]), ("prefs#4", "global", []), ("old-name#5", "proxmox", [])])
        self.assertEqual(plan["aliases"], {"proxmox": ["old-name"], "quizlm": ["mai-tools", "packages-db"]})
        table = notes_migrate.show(plan)
        self.assertIn("mistakes -> general", table)
        self.assertIn("alias: mai-tools, packages-db -> quizlm", table)
        before = rows(s, "SELECT id, category, title, text, kind, tags FROM notes ORDER BY id")
        plan_file = self.path + ".plan.json"
        with open(plan_file, "w") as f:
            json.dump(plan, f)
        apply(s, {"op": "edit", "id": "old-name#5", "text": "The host pins two network cards"}, "meanwhile")
        add(s, "fresh", "written after the proposal")
        code, out = self.run_main("apply", self.path, plan_file)
        self.assertEqual(code, 1)
        self.assertIn("skipped old-name#5: the note changed since it was read", out)
        self.assertIn("skipped alias old-name: old-name is a project with notes", out)
        self.assertIn("not in the proposal (written since): fresh#6", out)
        batch = out.split("(batch ")[1].split(")")[0]
        self.assertIn(f"undo: python3 -m serve.dream undo {self.path} {batch}", out)
        self.assertEqual(ids(s.dump()), ["quizlm#1", "quizlm#2", "general#3", "global#4", "old-name#5", "fresh#6"])
        self.assertEqual((s.resolve("mai-tools"), s.resolve("packages-db")), ("quizlm", "quizlm"))
        self.assertNotIn("mistakes", [c["slug"] for c in s.stats()["categories"]])
        self.assertEqual({r["op"] for r in s.batch_revs(batch)["revs"]}, {"assign", "project"})
        s.undo(batch)
        after = rows(s, "SELECT id, category, title, text, kind, tags FROM notes WHERE id <= 4 ORDER BY id")
        self.assertEqual(after, before[:4])
        self.assertEqual((s.resolve("mai-tools"), s.resolve("packages-db")), ("mai-tools", "packages-db"))

    def test_an_unanswered_note_keeps_its_place_or_goes_to_general(self):
        calls = []

        def ask(messages, schema, cancel):
            calls.append(messages)
            return "not json"

        with contextlib.redirect_stdout(io.StringIO()), contextlib.redirect_stderr(io.StringIO()):
            plan = notes_migrate.propose(self.open(), ask)
        self.assertEqual(len(calls), 2)
        self.assertEqual([n["category"] for n in plan["notes"]], ["quizlm", "quizlm", "general", "general", "old-name"])
        self.assertTrue(all(n["why"].startswith("NO ANSWER") for n in plan["notes"]))


if __name__ == "__main__":
    unittest.main()
