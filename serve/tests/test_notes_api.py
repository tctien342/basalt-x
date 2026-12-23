"""The notes page's backend: the store's reads and UI writes (stats, listing, note, restore, revert, batch_revs, stamp, search
without hits), the dream's manual run (run now, start_now, cancel_now, state, history) and every /notes/* route through the
real handler. A temp store with a fake embed, like test_notes.py and test_dream.py."""
from __future__ import annotations

import http.client
import json
import os
import threading
import time
import types
import unittest
from unittest import mock
from urllib.parse import quote

from serve import ROOT, background, dream, notes, notes_api
from serve.background import Background
from serve.handler import serve
from serve.tests.test_dream import DAY, NIGHT, Fake, item, make, quiet, seeded
from serve.tests.test_notes import FACTS, Embed, one, put_all, rows, store
from serve.tests.test_thinking_batch import service

def ui(s, ops):
    return s.apply(ops, source="ui", batch=notes.ui_batch())


class Reads(unittest.TestCase):
    def test_stats_count_categories_in_order_and_the_global_block(self):
        s = store()
        self.assertEqual(s.stats()["categories"], [])
        put_all(s, ["a one", "a two"], "zeta")
        put_all(s, ["rule"], "global")
        put_all(s, ["lesson"], "general")
        put_all(s, ["b one"], "alpha")
        ui(s, [{"op": "delete", "id": "zeta#1", "why": "x"}, {"op": "describe", "category": "alpha", "about": "letters"}])
        st = s.stats()
        self.assertEqual([c["slug"] for c in st["categories"]], ["global", "general", "alpha", "zeta"])
        self.assertEqual(st["categories"][2], {"slug": "alpha", "about": "letters", "live": 1, "deleted": 0,
                                                 "aliases": [], "reserved": False})
        self.assertEqual(st["categories"][3], {"slug": "zeta", "about": "", "live": 1, "deleted": 1,
                                                 "aliases": [], "reserved": False})
        self.assertEqual((st["live"], st["deleted"]), (4, 1))
        self.assertEqual((st["global_cap"], st["global_target"], st["global_tokens"]),
                         (notes.GLOBAL_CAP, notes.GLOBAL_TARGET, s.count_tokens(s.global_text())))
        self.assertGreater(st["bytes"], 0)

    def test_listing_is_newest_first_pages_and_shows_deleted_apart(self):
        s = store()
        put_all(s, ["one", "two", "three"], "ops")
        put_all(s, ["other"], "misc")
        ui(s, [{"op": "delete", "id": "ops#1", "why": "old"}])
        everything = s.listing()
        self.assertEqual((everything["total"], [n["id"] for n in everything["notes"]]), (3, ["misc#4", "ops#3", "ops#2"]))
        self.assertEqual([n["id"] for n in s.listing("ops", limit=1, offset=1)["notes"]], ["ops#2"])
        gone = s.listing(deleted=True)
        self.assertEqual((gone["total"], gone["notes"][0]["id"], gone["notes"][0]["revs"]), (1, "ops#1", 2))
        self.assertIsNotNone(gone["notes"][0]["deleted"])
        row = s.listing("misc")["notes"][0]
        self.assertEqual(set(row), {"id", "note", "category", "title", "kind", "text", "created", "updated", "hits", "deleted",
                                    "replaced_by", "revs", "near", "tags", "preference"})
        self.assertEqual((row["note"], row["text"], row["deleted"], row["replaced_by"], row["revs"]), (4, "other", None, None, 1))
        self.assertEqual(s.listing("nothing-here"), {"total": 0, "notes": []})
        for bad in ({"limit": 0}, {"limit": 101}, {"limit": "5"}, {"limit": True}, {"offset": -1}, {"category": "Bad Cat!"}):
            with self.subTest(bad=bad), self.assertRaises(ValueError):
                s.listing(**bad)

    def test_a_replaced_note_names_its_replacement(self):
        s = store()
        put_all(s, ["old text", "other text"], "ops")
        out = ui(s, [{"op": "merge", "ids": ["ops#1", "ops#2"], "category": "keep", "text": "merged text"}])
        self.assertEqual(out[0]["id"], "keep#3")
        self.assertEqual(s.note("ops#1")["replaced_by"], "keep#3")
        self.assertEqual({n["replaced_by"] for n in s.listing(deleted=True)["notes"]}, {"keep#3"})

    def test_note_has_its_history_newest_first_and_unknown_is_a_value_error(self):
        s = store()
        put_all(s, ["first text"], "ops")
        ui(s, [{"op": "edit", "id": "ops#1", "text": "second text"}])
        ui(s, [{"op": "delete", "id": "ops#1", "why": "stale"}])
        n = s.note("ops#1")
        self.assertEqual([h["op"] for h in n["history"]], ["delete", "edit", "add"])
        self.assertEqual(n["revs"], 3)
        h = n["history"][1]
        self.assertEqual((h["before"]["text"], h["after"]["text"], h["source"]), ("first text", "second text", "ui"))
        self.assertEqual(set(h), {"rev", "op", "before", "after", "at", "source", "batch"})
        self.assertIsNone(n["history"][2]["before"])
        self.assertEqual(n["history"][0]["after"]["why"], "stale")
        self.assertEqual(s.note("#1")["id"], "ops#1")
        for bad in ("ops#9", "x", None, ""):
            with self.subTest(bad=bad), self.assertRaises(ValueError):
                s.note(bad)

    def test_the_ui_search_does_not_bump_hits_and_allows_twenty(self):
        s = store()
        for i in range(0, 25, 8):
            put_all(s, [f"deploy keys " + " ".join(f"w{j}x{k}" for k in range(6)) for j in range(i, min(i + 8, 25))], "ops")
        found = s.get(queries=["deploy keys"], k=20, count_hits=False)["results"][0]["notes"]
        self.assertEqual(len(found), 20)
        self.assertEqual(rows(s, "SELECT SUM(hits) FROM notes"), [(0,)])
        s.get(queries=["deploy keys"])
        self.assertEqual(rows(s, "SELECT SUM(hits) FROM notes"), [(5,)])
        for k in (0, 21, "5", True):
            with self.subTest(k=k), self.assertRaises(ValueError):
                s.get(queries=["deploy"], k=k)

    def test_stamp_follows_every_write(self):
        s = store()
        self.assertEqual(s.stamp(), 0)
        put_all(s, ["x text"], "ops")
        first = s.stamp()
        self.assertEqual(first, 1)
        s.get(queries=["x"])
        self.assertEqual(s.stamp(), first)                       # a read, a hit: not a revision
        ui(s, [{"op": "edit", "id": "ops#1", "text": "y text"}])
        self.assertGreater(s.stamp(), first)


WORDS = [f"w{n:02d}" for n in range(1, 13)]
TWELVE = " ".join(WORDS)


def twin(tag):
    """TWELVE with its last 3 words changed: cosine 0.925 to it and to any other twin, over NEAR_HINT and under SIMILAR."""
    return " ".join(WORDS[:9] + [f"{tag}{n}" for n in range(3)])


NEAR = twin("x")


class SortAndNear(unittest.TestCase):
    def test_sort_orders_with_an_id_tiebreak_and_a_bad_sort(self):
        s = store()
        put_all(s, ["one", "two", "three", "four"], "ops")                  # ops#1..4
        s.get(ids=["ops#1", "ops#1"])
        s.get(ids=["ops#2", "ops#1"])
        s.get(ids=["ops#3"])                                                  # hits: #1 2, #2 1, #3 1, #4 0
        ui(s, [{"op": "edit", "id": "ops#1", "text": "one again"}])           # updated: #1 newest
        ids = lambda **kw: [n["id"] for n in s.listing(**kw)["notes"]]
        self.assertEqual(ids(), ["ops#1", "ops#4", "ops#3", "ops#2"])
        self.assertEqual(ids(sort="updated"), ids())
        self.assertEqual(ids(sort="created"), ["ops#4", "ops#3", "ops#2", "ops#1"])
        self.assertEqual(ids(sort="hits"), ["ops#1", "ops#3", "ops#2", "ops#4"])      # #3 then #2: equal hits, newer first
        with s._txn() as db:                                                  # equal everything: the id decides
            db.execute("UPDATE notes SET created = 5, updated = 5, hits = 1")
        for sort in notes.SORTS:
            self.assertEqual(ids(sort=sort), ["ops#4", "ops#3", "ops#2", "ops#1"], sort)
        for bad in ("", "id", "UPDATED", None, 3):
            with self.subTest(bad=bad), self.assertRaises(ValueError):
                s.listing(sort=bad)

    def test_near_pairs_a_close_twin_and_leaves_the_rest_null(self):
        s = store()
        a, b, far = put_all(s, [TWELVE, NEAR, FACTS[1]], "ops")
        other, = put_all(s, [TWELVE], "misc")                             # same words, other category
        gone, = put_all(s, [twin("y")], "ops")
        ui(s, [{"op": "delete", "id": gone, "why": "x"}])
        by = {n["id"]: n for n in s.listing()["notes"]}
        self.assertEqual(set(by["ops#1"]["near"]), {"id", "title", "score"})
        self.assertEqual((by["ops#1"]["near"]["id"], by["ops#1"]["near"]["title"]), ("ops#2", s.note("ops#2")["title"]))
        self.assertEqual(by["ops#2"]["near"]["id"], "ops#1")
        self.assertTrue(notes.NEAR_HINT <= by["ops#1"]["near"]["score"] < notes.SIMILAR)
        self.assertEqual(by["ops#1"]["near"]["score"], by["ops#2"]["near"]["score"])
        self.assertEqual(by["ops#1"]["near"]["score"], round(by["ops#1"]["near"]["score"], 3))
        self.assertIsNone(by["ops#3"]["near"])                                 # distant
        self.assertIsNone(by["misc#4"]["near"])                                # its twin is in another category
        deleted = s.listing(deleted=True)["notes"][0]
        self.assertEqual((deleted["id"], deleted["near"]), ("ops#5", None))
        self.assertEqual(s.note("ops#1")["near"], by["ops#1"]["near"])
        self.assertIsNone(s.note("ops#5")["near"])
        self.assertIsNone(s.note("ops#3")["near"])
        self.assertEqual([n["hits"] for n in s.listing()["notes"]], [0, 0, 0, 0])      # reading counts no hit

    def test_near_needs_a_vector_of_the_same_model_and_skips_a_category_over_the_budget(self):
        emb = Embed()
        s = store(emb)
        put_all(s, [TWELVE, NEAR], "ops")
        emb.fail = True
        put_all(s, [twin("z")], "ops")                       # saved without a vector
        self.assertEqual([n["near"] is None for n in s.listing()["notes"]], [True, False, False])
        with s._txn() as db:
            db.execute("UPDATE notes SET model = 'old' WHERE id = 2")
        self.assertEqual([n["near"] for n in s.listing()["notes"]], [None, None, None])   # the pair no longer shares a model
        with s._txn() as db:
            db.execute("UPDATE notes SET model = 'm1' WHERE id = 2")
        self.assertIsNotNone(s.note("ops#1")["near"])
        old = notes.NEAR_DOTS
        try:
            notes.NEAR_DOTS = 0
            s._near_cache = (None, {})
            self.assertEqual([n["near"] for n in s.listing()["notes"]], [None, None, None])
        finally:
            notes.NEAR_DOTS = old

    def test_around_is_the_closest_live_notes_of_any_category_and_nothing_without_a_vector(self):
        emb = Embed()
        s = store(emb)
        put_all(s, [TWELVE, FACTS[1]], "ops")
        put_all(s, [NEAR], "misc")
        gone, = put_all(s, [twin("y")], "ops")
        ui(s, [{"op": "delete", "id": gone, "why": "x"}])
        got = s.around("ops#1")
        self.assertEqual([n["id"] for n in got], ["misc#3", "ops#2"])                    # closest first, the deleted one never
        self.assertEqual({k: got[0][k] for k in ("category", "title", "kind")},
                         {k: s.note("misc#3")[k] for k in ("category", "title", "kind")})
        self.assertGreater(got[0]["score"], got[1]["score"])
        self.assertEqual((s.around(gone), s.around("ops#99")), ([], []))
        put_all(s, [f"subject{n} thing{n} place{n}" for n in range(notes.AROUND + 2)], "misc")
        self.assertEqual(len(s.around("ops#1")), notes.AROUND)
        with s._txn() as db:
            db.execute("UPDATE notes SET model = 'old' WHERE id = 2")
        self.assertEqual(s.around("ops#2"), [])                                       # alone in its embed model
        emb.fail = True
        bare, = put_all(s, ["w01 w02 without a vector"], "ops")
        self.assertEqual(s.around(bare), [])
        self.assertNotIn(bare, [n["id"] for n in s.around("ops#1")])

    def test_around_reads_the_vectors_once_per_change_and_calls_no_model(self):
        emb = Embed()
        s = store(emb)
        put_all(s, [TWELVE, NEAR], "ops")
        calls, stamp = len(emb.calls), s.stamp()
        s.around("ops#1")
        read = s._vec_cache[1]
        s.around("ops#2")
        self.assertIs(s._vec_cache[1], read)
        self.assertEqual((len(emb.calls), s.stamp(), rows(s, "SELECT SUM(hits) FROM notes")), (calls, stamp, [(0,)]))
        ui(s, [{"op": "edit", "id": "ops#2", "title": "Renamed"}])
        self.assertEqual(s.around("ops#1")[0]["title"], "Renamed")

    def test_around_is_in_the_pages_answer_alone(self):
        svc, _ = service(["ok"])
        svc.notes = s = store()
        put_all(s, [TWELVE, NEAR], "ops")
        with s._txn() as db:
            db.execute("UPDATE notes SET alias = 'coder' WHERE id = 1")
        plain, tool = s.note("ops#1"), json.dumps(s.get(ids=["ops#1"], queries=["w01"], count_hits=False))
        status, page = notes_api.get(svc, "/notes/note", {"id": ["ops#1"]})
        self.assertEqual((status, page), (200, {**plain, "around": s.around("ops#1"), "alias": "coder"}))
        self.assertEqual({"around", "alias"} & set(plain), set())
        self.assertIsNone(s.writer("ops#2"))
        self.assertEqual(json.dumps(s.get(ids=["ops#1"], queries=["w01"], count_hits=False)), tool)  # what get_note reads
        self.assertNotIn("around", tool)
        self.assertNotIn("around", json.dumps(notes_api.get(svc, "/notes/list", {"q": ["w01"]})))

    def test_near_is_cached_by_the_stamp_and_follows_a_write(self):
        s = store()
        put_all(s, [TWELVE, NEAR], "ops")
        first = s._near()
        self.assertIs(s._near(), first)                                         # nothing changed: the same object
        self.assertIs(s._near(), first)
        s.get(queries=["w01"])                                                  # a hit is no write to the stamp
        self.assertIs(s._near(), first)
        ui(s, [{"op": "edit", "id": "ops#2", "title": "staging port", "text": FACTS[2]}])      # a write: stamp changes
        self.assertIsNot(s._near(), first)
        self.assertEqual(s._near(), {})
        ui(s, [{"op": "edit", "id": "ops#2", "title": " ".join(WORDS[:8]), "text": NEAR}])
        self.assertEqual(set(s._near()), {1, 2})
        put_all(s, [twin("q")], "ops")                       # a new note joins
        self.assertEqual(set(s._near()), {1, 2, 3})
        ui(s, [{"op": "delete", "id": "ops#3", "why": "x"}, {"op": "delete", "id": "ops#2", "why": "x"}])
        self.assertEqual(s._near(), {})

    def test_near_through_the_search_and_the_http_routes(self):
        svc, _ = service(["ok"])
        svc.notes = s = store()
        put_all(s, [TWELVE, NEAR, FACTS[2]], "ops")
        httpd = serve(svc, port=0)
        try:
            def get(path):
                conn = http.client.HTTPConnection("127.0.0.1", httpd.server_address[1], timeout=15)
                try:
                    conn.request("GET", path)
                    r = conn.getresponse()
                    return r.status, json.loads(r.read().decode())
                finally:
                    conn.close()
            status, lst = get("/notes/list?sort=created")
            self.assertEqual((status, [n["id"] for n in lst["notes"]]), (200, ["ops#3", "ops#2", "ops#1"]))
            self.assertEqual([n["near"] and n["near"]["id"] for n in lst["notes"]], [None, "ops#1", "ops#2"])
            self.assertEqual([n["id"] for n in get("/notes/list?sort=updated")[1]["notes"]], ["ops#3", "ops#2", "ops#1"])
            self.assertEqual([n["id"] for n in get("/notes/list?sort=hits")[1]["notes"]], ["ops#3", "ops#2", "ops#1"])
            self.assertEqual(get("/notes/list?sort=")[0], 200)
            status, found = get("/notes/list?q=" + quote("w01 w02 w03"))
            self.assertEqual(status, 200)
            self.assertEqual({n["id"]: n["near"]["id"] for n in found["notes"] if n["near"]}, {"ops#1": "ops#2", "ops#2": "ops#1"})
            self.assertEqual(get("/notes/note?id=ops%231")[1]["near"]["id"], "ops#2")
            for bad in ("sort=id", "sort=hits%20", "sort=UPDATED", "sort=updated&sort=x&q=&deleted=0&limit=0"):
                self.assertEqual(get("/notes/list?" + bad)[0], 400, bad)
            self.assertEqual(get("/notes/list?q=w01&sort=nonsense")[0], 200)         # a search ignores sort
        finally:
            httpd.shutdown()
            httpd.server_close()


class Writes(unittest.TestCase):
    def test_ui_source_batches_and_undo_with_a_source(self):
        s = store()
        b = notes.ui_batch()
        self.assertRegex(b, r"^ui-\d{8}T\d{6}Z-[0-9a-f]{4}$")
        self.assertNotEqual(b, notes.ui_batch() + "x")
        out = s.apply([{"op": "add", "category": "ops", "text": "made in the page"}], source="ui", batch=b)
        self.assertEqual(out[0]["status"], "saved")
        self.assertEqual(rows(s, "SELECT source, batch FROM revs"), [("ui", b)])
        self.assertEqual(s.undo(b, "ui"), 1)
        self.assertEqual(rows(s, "SELECT source FROM revs WHERE op = 'undo'"), [("ui",)])
        self.assertEqual(s.count(), 0)
        with self.assertRaises(ValueError):
            s.undo(b, "somebody")
        with self.assertRaises(ValueError):
            s.apply([], source="somebody", batch="b")

    def test_restore_brings_a_deleted_note_back_and_refuses_the_rest(self):
        s = store(max_notes=2)
        put_all(s, ["keep me", "second"], "ops")
        ui(s, [{"op": "delete", "id": "ops#1", "why": "oops"}])
        self.assertNotIn("ops#1", [n["id"] for n in s.get(queries=["keep"])["results"][0]["notes"]])
        self.assertEqual(s.restore("ops#1", "ui", "ui-r1"), {"id": "ops#1", "status": "restored"})
        n = s.note("ops#1")
        self.assertEqual((n["deleted"], n["replaced_by"], n["history"][0]["op"], n["history"][0]["batch"]), (None, None, "restore", "ui-r1"))
        self.assertEqual(s.get(queries=["keep"])["results"][0]["notes"][0]["id"], "ops#1")      # FTS is back
        self.assertEqual(rows(s, "SELECT model FROM notes WHERE id = 1"), [("m1",)])
        self.assertIn("not deleted", s.restore("ops#1", "ui", "ui-r2")["error"])
        ui(s, [{"op": "delete", "id": "ops#2", "why": "x"}])
        put_all(s, ["third note about databases and kernels"], "ops")
        self.assertEqual(s.count(), 2)
        ui(s, [{"op": "delete", "id": "ops#1", "why": "again"}])
        put_all(s, ["fourth entry on networks and storage"], "ops")                               # the store is full again
        self.assertIn("store is full", s.restore("ops#1", "ui", "ui-r3")["error"])
        self.assertEqual(s.note("ops#1")["deleted"] is not None, True)
        for bad in ("x", None, "ops#99"):
            with self.subTest(bad=bad), self.assertRaises(ValueError):
                s.restore(bad, "ui", "b")
        with self.assertRaises(ValueError):
            s.restore("ops#1", "ui", "")

    def test_restore_of_a_replaced_note_clears_replaced_by_and_global_cap_is_checked(self):
        s = store()
        put_all(s, ["old", "older"], "ops")
        ui(s, [{"op": "merge", "ids": ["ops#1", "ops#2"], "category": "ops", "text": "both"}])
        s.restore("ops#1", "ui", "b")
        self.assertIsNone(s.note("ops#1")["replaced_by"])
        g = store(count_tokens=len)
        big = lambda c: c * 990
        put_all(g, [big("a")], "global")
        ui(g, [{"op": "delete", "id": "global#1", "why": "x"}])
        put_all(g, [big("b")], "global")
        self.assertIn("global is full", g.restore("global#1", "ui", "b")["error"])
        self.assertIsNotNone(g.note("global#1")["deleted"])

    def test_revert_each_kind_of_revision(self):
        s = store()
        put_all(s, ["original text"], "ops")
        ui(s, [{"op": "edit", "id": "ops#1", "text": "changed text", "title": "New title"}])
        edit = s.note("ops#1")["history"][0]
        ui(s, [{"op": "move", "id": "ops#1", "category": "infra"}])
        move = s.note("ops#1")["history"][0]
        ui(s, [{"op": "describe", "category": "infra", "about": "servers"}])
        describe = rows(s, "SELECT MAX(id) FROM revs")[0][0]
        ui(s, [{"op": "delete", "id": "infra#1", "why": "x"}])
        delete = s.note("infra#1")["history"][0]
        add = s.note("infra#1")["history"][-1]
        # delete -> back to live (the vector is made again)
        self.assertEqual(s.revert(delete["rev"], "ui", "ui-b1"), {"id": "infra#1", "status": "reverted"})
        self.assertIsNone(s.note("infra#1")["deleted"])
        self.assertEqual(s.note("infra#1")["history"][0]["op"], "revert")
        self.assertEqual(s.get(queries=["changed"])["results"][0]["notes"][0]["id"], "infra#1")
        # describe -> the old (empty) about
        self.assertEqual(s.revert(describe, "ui", "ui-b2"), {"id": "infra", "status": "reverted"})
        self.assertEqual(rows(s, "SELECT about FROM categories WHERE slug = 'infra'"), [("",)])
        self.assertIn("already", s.revert(describe, "ui", "ui-b3")["error"])
        # move -> back to ops
        self.assertEqual(s.revert(move["rev"], "ui", "ui-b4"), {"id": "ops#1", "status": "reverted"})
        # edit -> the original text, FTS and vector follow
        self.assertEqual(s.revert(edit["rev"], "ui", "ui-b5")["status"], "reverted")
        n = s.note("ops#1")
        self.assertEqual((n["text"], n["title"]), ("original text", "original text"))
        self.assertEqual(s.get(queries=["original"])["results"][0]["notes"][0]["id"], "ops#1")
        self.assertEqual(rows(s, "SELECT rowid FROM notes_fts WHERE notes_fts MATCH 'changed'"), [])
        # add -> soft-deleted; twice is refused
        self.assertEqual(s.revert(add["rev"], "ui", "ui-b6"), {"id": "ops#1", "status": "reverted"})
        self.assertIsNotNone(s.note("ops#1")["deleted"])
        self.assertIn("already", s.revert(add["rev"], "ui", "ui-b7")["error"])
        self.assertIn("no revision", s.revert(99999, "ui", "ui-b8")["error"])

    def test_revert_is_one_revision_and_its_batch_can_be_undone(self):
        s = store()
        put_all(s, ["v1"], "ops")
        ui(s, [{"op": "edit", "id": "ops#1", "text": "v2"}])
        ui(s, [{"op": "edit", "id": "ops#1", "text": "v3"}])
        first = s.note("ops#1")["history"][1]
        self.assertEqual(s.revert(first["rev"], "ui", "ui-rv")["status"], "reverted")
        self.assertEqual(s.note("ops#1")["text"], "v1")
        self.assertEqual(s.undo("ui-rv", "ui"), 1)
        self.assertEqual(s.note("ops#1")["text"], "v3")
        for bad in ("1", True, None):
            with self.subTest(bad=bad), self.assertRaises(ValueError):
                s.revert(bad, "ui", "b")
        with self.assertRaises(ValueError):
            s.revert(1, "ui", "")

    def test_revert_into_global_checks_the_cap(self):
        s = store(count_tokens=len)
        big = lambda c: c * 990
        put_all(s, [big("a")], "global")
        ui(s, [{"op": "edit", "id": "global#1", "text": "tiny"}])
        shrink = s.note("global#1")["history"][0]["rev"]
        put_all(s, [big("b")], "global")
        self.assertIn("global is full", s.revert(shrink, "ui", "b")["error"])
        self.assertEqual(s.note("global#1")["text"], "tiny")
        ui(s, [{"op": "delete", "id": "global#2", "why": "x"}])
        self.assertEqual(s.revert(shrink, "ui", "b2")["status"], "reverted")

    def test_batch_revs_lists_a_batch_oldest_first_and_whether_it_was_undone(self):
        s = store()
        put_all(s, ["one"], "ops")
        out = s.apply([{"op": "edit", "id": "ops#1", "text": "uno"}, {"op": "describe", "category": "ops", "about": "x"}],
                      source="dream", batch="run1")
        self.assertEqual([r["status"] for r in out], ["edited", "described"])
        b = s.batch_revs("run1")
        self.assertFalse(b["undone"])
        self.assertEqual([(r["op"], r["note_id"]) for r in b["revs"]], [("edit", "ops#1"), ("describe", None)])
        self.assertEqual(set(b["revs"][0]), {"rev", "op", "before", "after", "at", "source", "batch", "note_id"})
        self.assertLess(b["revs"][0]["rev"], b["revs"][1]["rev"])
        s.undo("run1")
        b = s.batch_revs("run1")
        self.assertTrue(b["undone"])
        self.assertEqual([r["op"] for r in b["revs"]].count("undo"), 2)
        self.assertEqual(s.batch_revs("nothing"), {"revs": [], "undone": False})
        with self.assertRaises(ValueError):
            s.batch_revs("")


class Manual(unittest.TestCase):
    def two(self):
        return seeded(item("a", "alpha one"), item("a", "beta two"))

    def test_run_now_ignores_window_night_and_idle_but_not_busy(self):
        s = self.two()
        describe = Fake(lambda goal, messages: {"ops": [{"op": "describe", "category": "a", "about": "letters"}]})
        d = make(s, describe, clock=lambda: DAY, idle_min=30)         # outside the window, a request just arrived
        d.last = DAY
        self.assertEqual(d.run()["skipped"], "outside the window")
        self.assertIn("a request arrived", d.run(force=True)["skipped"])
        summary, _ = quiet(d.run, now=True)
        self.assertEqual((summary["applied"], summary["cancelled"]), ({"describe": 2}, False))      # taxonomy + category a
        self.assertIsNone(d.meta("dream_last"))                        # a manual run does not use the night up
        d.busy = lambda force=False: "the GPU lock is held" if not force else None
        self.assertEqual(d.run(now=True), {"run": None, "skipped": "the GPU lock is held"})
        d.busy = lambda force=False: "a request is in flight"
        self.assertEqual(d.run(now=True), {"run": None, "skipped": "a request is in flight"})
        d.busy = lambda force=False: f"/root/Strata/fn-quiet exists"
        self.assertIn("exists", d.run(now=True)["skipped"])

    def test_run_now_is_refused_while_a_run_is_in_progress(self):
        s = self.two()
        entered, release = threading.Event(), threading.Event()

        def ask(messages, schema, cancel):
            entered.set()
            release.wait(5)
            return '{"ops": []}'
        d = make(s, ask, clock=lambda: NIGHT)
        t = threading.Thread(target=lambda: quiet(d.run, now=True))
        t.start()
        self.assertTrue(entered.wait(5))
        self.assertEqual(d.run(now=True), {"run": None, "skipped": "a dream is already running"})
        self.assertEqual(d.start_now(), {"started": False, "skipped": "a dream is already running"})
        release.set()
        t.join(5)

    def test_start_now_runs_in_a_thread_and_state_and_cancel_follow_it(self):
        s = self.two()
        steps, release = threading.Event(), threading.Event()

        def ask(messages, schema, cancel):
            steps.set()
            cancel.wait(5)
            release.set()
            return '{"ops": [{"op": "describe", "category": "a", "about": "no"}]}'
        d = make(s, ask, clock=lambda: NIGHT)
        idle = d.state()
        self.assertEqual((idle["active"], idle["run"], idle["step"], idle["started"]), (False, None, None, None))
        self.assertEqual((idle["window"], idle["tz"], idle["idle_min"], idle["last_night"]), ("01:00-06:00", "Asia/Ho_Chi_Minh", 0, None))
        self.assertEqual(d.cancel_now(), {"cancelled": False})
        out, _ = quiet(d.start_now)
        self.assertEqual(out, {"started": True})
        self.assertTrue(steps.wait(5))
        st = d.state()
        self.assertEqual((st["active"], st["step"], st["run"], st["started"]), (True, "taxonomy", "20261215T200000Z", NIGHT))
        self.assertEqual(d.cancel_now(), {"cancelled": True})
        self.assertEqual(d.cancel_now(), {"cancelled": False})          # already cancelling
        self.assertTrue(release.wait(5))
        deadline = time.time() + 5
        while d.state()["active"] and time.time() < deadline:
            time.sleep(0.01)
        self.assertEqual(d.state()["run"], None)
        log = d.history()
        self.assertEqual((len(log), log[0]["cancelled"], log[0]["applied"]), (1, True, {}))

    def test_start_now_says_why_not(self):
        d = make(self.two(), clock=lambda: NIGHT)
        d.busy = lambda force=False: "a request is in flight"
        self.assertEqual(d.start_now(), {"started": False, "skipped": "a request is in flight"})
        self.assertEqual(d.history(), [])

    def test_a_request_arriving_holds_a_manual_run(self):
        """A run that the owner started by hand is work of the server's own like any other: it stands still and ends by itself."""
        s, hub, seen = self.two(), Background(), []
        svc = types.SimpleNamespace(engine=types.SimpleNamespace(can_hold=True))

        def ask(messages, schema, cancel):
            with hub.turn(cancel) as call:
                call.svc = svc
                if not seen:
                    d.arrived()                                         # a user's request
                    hub.begin(svc)
                    call.waits()
                    seen.append(d.state()["step"])
                    hub.end()
            return '{"ops": [{"op": "describe", "category": "a", "about": "kept"}]}'
        d = make(s, ask, clock=lambda: NIGHT, hub=hub)
        with mock.patch.object(background, "GO_ON_S", 0.05):
            summary, _ = quiet(d.run, now=True)
        self.assertEqual(seen, ["taxonomy (paused, a request is running)"])
        self.assertFalse(summary["cancelled"])
        self.assertIn("describe", summary["applied"])

    def test_history_is_newest_first_marks_undone_and_survives_bad_lines(self):
        s = self.two()
        d = make(s, Fake(lambda goal, messages: {"ops": [{"op": "describe", "category": "a", "about": "letters"}]}), clock=lambda: NIGHT)
        self.assertEqual(d.history(), [])                                # no file yet
        first, _ = quiet(d.run, force=True)
        d.clock = lambda: NIGHT + 60
        s.apply([{"op": "describe", "category": "a", "about": "other"}], source="dream", batch="x")      # something to run on
        second, _ = quiet(d.run, force=True)
        path = os.path.join(os.path.dirname(s.path), "dream.jsonl")
        with open(path, "a") as f:
            f.write("not json\n[1]\n{\"no\": \"run\"}\n")
        s.undo(first["run"])
        runs = d.history()
        self.assertEqual([r["run"] for r in runs], [second["run"], first["run"]])
        self.assertEqual([r["undone"] for r in runs], [False, True])
        self.assertEqual(runs[0]["applied"], second["applied"])
        self.assertEqual([r["run"] for r in d.history(1)], [second["run"]])
        for bad in (0, 101, "5", True):
            with self.subTest(bad=bad), self.assertRaises(ValueError):
                d.history(bad)


class Http(unittest.TestCase):
    """Every /notes/* route through the real handler."""

    def setUp(self):
        self.svc, _ = service(["ok"])
        self.httpd = None

    def tearDown(self):
        if self.httpd:
            self.httpd.shutdown()
            self.httpd.server_close()

    def start(self, with_store=True, with_dream=False, **attrs):
        for k, v in attrs.items():
            setattr(self.svc, k, v)
        if with_store:
            self.svc.notes = store()
        if with_dream:
            self.svc.dream = make(self.svc.notes, Fake(lambda goal, messages: {"ops": []}), clock=lambda: NIGHT)
        self.httpd = serve(self.svc, port=0)
        return self.svc.notes

    def call(self, method, path, body=None, headers=None, raw=None):
        conn = http.client.HTTPConnection("127.0.0.1", self.httpd.server_address[1], timeout=15)
        h = {} if method == "GET" else {"Content-Type": "application/json"}
        h.update(headers or {})
        try:
            conn.request(method, path, raw if raw is not None else None if body is None else json.dumps(body), h)
            r = conn.getresponse()
            data = r.read().decode()
            try:
                return r.status, json.loads(data)
            except ValueError:
                return r.status, data
        finally:
            conn.close()

    def get(self, path, **kw):
        return self.call("GET", path, **kw)

    def post(self, path, body=None, **kw):
        return self.call("POST", path, {} if body is None else body, **kw)

    def test_every_route_is_404_without_a_store_and_the_dream_routes_without_a_dream(self):
        self.start(with_store=False)
        for path in ("/notes/overview", "/notes/stamp", "/notes/list", "/notes/note?id=1", "/notes/global", "/notes/dream/log",
                     "/notes/batch?id=x", "/notes/inbox"):
            with self.subTest(path=path):
                status, body = self.get(path)
                self.assertEqual(status, 404)
                self.assertIn("message", body["error"])
        for path in ("/notes/create", "/notes/edit", "/notes/delete", "/notes/restore", "/notes/revert", "/notes/undo",
                     "/notes/inbox/restore", "/notes/inbox/dismiss", "/notes/dream/run", "/notes/dream/cancel"):
            with self.subTest(path=path):
                self.assertEqual(self.post(path)[0], 404)
        self.httpd.shutdown()
        self.httpd.server_close()
        self.start()                                                  # a store, no dream
        self.assertEqual(self.post("/notes/dream/run")[0], 404)
        self.assertEqual(self.post("/notes/dream/cancel")[0], 404)
        self.assertEqual(self.get("/notes/dream/log"), (200, {"runs": []}))
        self.assertIsNone(self.get("/notes/overview")[1]["dream"])
        self.assertEqual(self.get("/notes/stamp")[1]["dream_active"], False)

    def test_the_read_routes(self):
        s = self.start(with_dream=True)
        put_all(s, ["The deploy key rotates every ninety days", "Alice prefers tabs"], "ops")
        put_all(s, ["Always answer briefly"], "global")
        status, ov = self.get("/notes/overview")
        self.assertEqual(status, 200)
        self.assertEqual((ov["stats"]["live"], ov["global"]["rev"], ov["global"]["cap"], ov["global"]["target"], ov["stamp"]),
                         (3, 1, notes.GLOBAL_CAP, notes.GLOBAL_TARGET, s.stamp()))
        self.assertEqual(ov["global"]["tokens"], ov["stats"]["global_tokens"])
        self.assertEqual((ov["dream"]["active"], ov["dream"]["window"]), (False, "01:00-06:00"))
        self.assertEqual(self.get("/notes/stamp"), (200, {"stamp": s.stamp(), "dream_active": False}))
        status, lst = self.get("/notes/list")
        self.assertEqual((status, lst["total"], lst["notes"][0]["id"]), (200, 3, "global#3"))
        status, lst = self.get("/notes/list?category=ops&limit=1&offset=1")
        self.assertEqual((lst["total"], [n["id"] for n in lst["notes"]]), (2, ["ops#1"]))
        ui(s, [{"op": "delete", "id": "ops#2", "why": "x"}])
        self.assertEqual([n["id"] for n in self.get("/notes/list?deleted=1")[1]["notes"]], ["ops#2"])
        status, found = self.get("/notes/list?q=deploy+key&category=ops")
        self.assertEqual((status, found["query"], found["notes"][0]["id"]), (200, "deploy key", "ops#1"))
        self.assertEqual(set(found["notes"][0]) - {"id", "note", "category", "title", "kind", "text", "created", "updated", "hits",
                                                   "deleted", "replaced_by", "revs", "near", "tags", "preference"}, {"score"})
        self.assertEqual(rows(s, "SELECT SUM(hits) FROM notes"), [(0,)])
        status, n = self.get("/notes/note?id=" + quote("ops#1"))
        self.assertEqual((status, n["id"], n["history"][0]["op"]), (200, "ops#1", "add"))
        status, g = self.get("/notes/global")
        self.assertEqual((status, g["rev"], g["text"], g["cap"], g["target"]), (200, 1, s.global_text(), notes.GLOBAL_CAP, notes.GLOBAL_TARGET))
        self.assertEqual((g["tokens"], g["placement"]), (s.count_tokens(g["text"]), "system message after the client's leading system messages; new conversations only"))
        batch = ui(s, [{"op": "edit", "id": "ops#1", "text": "newer"}]) and rows(s, "SELECT batch FROM revs ORDER BY id DESC")[0][0]
        status, b = self.get("/notes/batch?id=" + batch)
        self.assertEqual((status, b["undone"], [r["op"] for r in b["revs"]]), (200, False, ["edit"]))
        with open(os.path.join(os.path.dirname(s.path), "dream.jsonl"), "w") as f:
            f.write(json.dumps({"run": "r1", "applied": {}}) + "\n")
        self.assertEqual(self.get("/notes/dream/log")[1]["runs"], [{"run": "r1", "applied": {}, "undone": False}])
        self.assertEqual(self.get("/notes/dream/log?limit=1")[0], 200)

    def test_the_write_routes_and_their_undo(self):
        s = self.start()
        status, out = self.post("/notes/create", {"category": "Ops", "title": "Key", "text": "The deploy key rotates", "kind": "decision"})
        self.assertEqual((status, out["result"]), (200, {"id": "ops#1", "status": "saved"}))
        self.assertRegex(out["batch"], r"^ui-\d{8}T\d{6}Z-[0-9a-f]{4}$")
        row = s.note("ops#1")
        self.assertEqual((row["title"], row["kind"], row["history"][0]["source"]), ("Key", "decision", "ui"))
        status, again = self.post("/notes/create", {"category": "ops", "text": "The deploy key rotates"})
        self.assertEqual((status, again["result"]), (200, {"id": "ops#1", "status": "duplicate"}))
        status, edit = self.post("/notes/edit", {"id": "ops#1", "text": "The key rotates monthly", "category": "infra", "kind": "fact"})
        self.assertEqual((status, [r["status"] for r in edit["results"]]), (200, ["edited", "moved"]))
        self.assertEqual(s.note("infra#1")["text"], "The key rotates monthly")
        self.assertEqual({h["batch"] for h in s.note("infra#1")["history"][:2]}, {edit["batch"]})
        status, same = self.post("/notes/edit", {"id": "infra#1", "category": "infra", "title": "Renamed"})
        self.assertEqual((status, [r["status"] for r in same["results"]]), (200, ["edited"]))
        status, undone = self.post("/notes/undo", {"batch": edit["batch"]})
        self.assertEqual((status, undone), (200, {"reverted": 2}))
        self.assertEqual(rows(s, "SELECT source FROM revs WHERE op = 'undo'"), [("ui",), ("ui",)])
        self.assertEqual(s.note("ops#1")["text"], "The deploy key rotates")
        self.assertEqual(self.post("/notes/undo", {"batch": edit["batch"]}), (200, {"reverted": 0}))
        status, gone = self.post("/notes/delete", {"id": "ops#1"})
        self.assertEqual((status, gone["result"]["status"]), (200, "deleted"))
        self.assertEqual(s.note("ops#1")["history"][0]["after"]["why"], "deleted in the notes page")
        status, back = self.post("/notes/restore", {"id": "ops#1"})
        self.assertEqual((status, back["result"]), (200, {"id": "ops#1", "status": "restored"}))
        self.assertIsNone(s.note("ops#1")["deleted"])
        self.assertEqual(s.note("ops#1")["history"][-1]["op"], "add")
        rev = s.note("ops#1")["history"][-1]["rev"]
        status, rv = self.post("/notes/revert", {"rev": rev})
        self.assertEqual((status, rv["result"]), (200, {"id": "ops#1", "status": "reverted"}))
        self.assertIsNotNone(s.note("ops#1")["deleted"])
        self.assertEqual(self.post("/notes/undo", {"batch": rv["batch"]}), (200, {"reverted": 1}))
        self.assertIsNone(s.note("ops#1")["deleted"])
        self.post("/notes/delete", {"id": "ops#1", "why": "dup"})
        self.assertEqual(s.note("ops#1")["history"][0]["after"]["why"], "dup")

    def test_a_dream_batch_is_undone_with_source_dream(self):
        s = self.start()
        put_all(s, ["one"], "ops")
        s.apply([{"op": "edit", "id": "ops#1", "text": "two"}], source="dream", batch="20261215T200000Z")
        self.assertEqual(self.post("/notes/undo", {"batch": "20261215T200000Z"}), (200, {"reverted": 1}))
        self.assertEqual(rows(s, "SELECT source FROM revs WHERE op = 'undo'"), [("dream",)])

    def test_refused_ops_are_409_with_the_result(self):
        s = self.start()
        put_all(s, ["live note"], "ops")
        status, out = self.post("/notes/restore", {"id": "ops#1"})
        self.assertEqual(status, 409)
        self.assertIn("not deleted", out["result"]["error"])
        self.assertTrue(out["batch"])
        self.assertEqual(self.post("/notes/delete", {"id": "ops#1", "why": "x"})[0], 200)
        status, out = self.post("/notes/edit", {"id": "ops#1", "text": "edit a deleted one"})
        self.assertEqual((status, "no live note" in out["results"][0]["error"]), (409, True))
        self.assertEqual(self.post("/notes/delete", {"id": "ops#1"})[0], 409)
        self.assertEqual(self.post("/notes/revert", {"rev": 99999})[0], 409)
        s.max_notes = 1
        put_all(s, ["fills it"], "ops")
        status, out = self.post("/notes/create", {"category": "ops", "text": "no room for this"})
        self.assertEqual((status, "store is full" in out["result"]["error"]), (409, True))
        self.assertEqual(self.post("/notes/restore", {"id": "ops#1"})[0], 409)
        # a "similar" or "duplicate" create is shown to the user, not an error
        s.max_notes = 5
        self.assertEqual(self.post("/notes/create", {"category": "ops", "text": "fills it"})[1]["result"]["status"], "duplicate")

    def test_bad_input_is_400(self):
        s = self.start(with_dream=True)
        put_all(s, ["a note"], "ops")
        for path in ("/notes/list?limit=0", "/notes/list?limit=101", "/notes/list?limit=x", "/notes/list?limit=-1", "/notes/list?offset=-1",
                     "/notes/list?q=x&limit=21", "/notes/list?deleted=2", "/notes/list?category=Bad%20Cat!", "/notes/list?q=x&category=nosuch",
                     "/notes/list?q=" + "x" * 301, "/notes/note", "/notes/note?id=zzz", "/notes/note?id=ops%2399", "/notes/batch",
                     "/notes/batch?id=a%20b", "/notes/batch?id=" + "x" * 65, "/notes/inbox?limit=0", "/notes/inbox?limit=101",
                     "/notes/inbox?offset=-1", "/notes/dream/log?limit=0", "/notes/dream/log?limit=101"):
            with self.subTest(path=path):
                status, body = self.get(path)
                self.assertEqual(status, 400, body)
                self.assertTrue(body["error"]["message"])
        big = "x" * (notes.MAX_NOTE + 1)
        for path, body in (("/notes/create", {"category": "ops", "text": big}),
                           ("/notes/create", {"category": "ops"}),
                           ("/notes/create", {"category": "ops", "text": ""}),
                           ("/notes/create", {"category": "Bad Cat!", "text": "x"}),
                           ("/notes/create", {"text": "x"}),
                           ("/notes/create", {"category": "ops", "text": "x", "kind": "joke"}),
                           ("/notes/create", {"category": "ops", "text": "x", "title": "w " * 13}),
                           ("/notes/create", {"category": "ops", "text": 12}),
                           ("/notes/edit", {"id": "ops#1", "text": big}),
                           ("/notes/edit", {"id": "ops#1"}),
                           ("/notes/edit", {"id": "ops#1", "category": "ops"}),
                           ("/notes/edit", {"id": "nope", "text": "x"}),
                           ("/notes/edit", {"id": "ops#99", "category": "other"}),
                           ("/notes/edit", {"id": True, "text": "x"}),
                           ("/notes/edit", {"id": "ops#1", "kind": "joke"}),
                           ("/notes/delete", {}),
                           ("/notes/delete", {"id": "ops#1", "why": 5}),
                           ("/notes/delete", {"id": "ops#1", "why": "  "}),
                           ("/notes/restore", {"id": "ops#99"}),
                           ("/notes/restore", {"id": 1.5}),
                           ("/notes/revert", {"rev": "1"}),
                           ("/notes/revert", {"rev": 0}),
                           ("/notes/revert", {"rev": True}),
                           ("/notes/revert", {}),
                           ("/notes/undo", {}),
                           ("/notes/undo", {"batch": "bad batch!"}),
                           ("/notes/undo", {"batch": 5}),
                           ("/notes/inbox/restore", {}),
                           ("/notes/inbox/restore", {"id": "ops#1"}),
                           ("/notes/inbox/restore", {"id": 1.5}),
                           ("/notes/inbox/dismiss", {}),
                           ("/notes/inbox/dismiss", {"id": "x"}),
                           ("/notes/inbox/dismiss", {"id": "inbox#1", "why": 5})):
            with self.subTest(path=path, body=str(body)[:60]):
                status, out = self.post(path, body)
                self.assertEqual(status, 400, out)
        self.assertEqual(rows(s, "SELECT COUNT(*) FROM revs"), [(1,)])      # nothing of the bad ones was written
        for raw in ("[]", "not json", '"x"'):
            self.assertEqual(self.call("POST", "/notes/create", raw=raw)[0], 400, raw)
        self.assertEqual(self.call("POST", "/notes/create", raw="{" + '"text": "' + "x" * (70 << 10) + '"}')[0], 413)

    def test_post_needs_json_and_our_own_origin_and_a_get_on_a_post_route_is_405(self):
        s = self.start(with_dream=True)
        paths = ("/notes/create", "/notes/edit", "/notes/delete", "/notes/restore", "/notes/revert", "/notes/undo",
                 "/notes/inbox/restore", "/notes/inbox/dismiss", "/notes/dream/run", "/notes/dream/cancel")
        for path in paths:
            with self.subTest(path=path):
                self.assertEqual(self.call("POST", path, raw="{}", headers={"Content-Type": "text/plain"})[0], 415)
                self.assertEqual(self.call("POST", path, raw="a=b", headers={"Content-Type": "application/x-www-form-urlencoded"})[0], 415)
                self.assertEqual(self.post(path, headers={"Origin": "http://evil.example.com"})[0], 403)
                self.assertEqual(self.get(path)[0], 405)
        self.assertEqual(s.count(), 0)
        # the page's own origin is fine
        port = self.httpd.server_address[1]
        status, out = self.post("/notes/create", {"category": "ops", "text": "from the page"},
                                headers={"Origin": f"http://127.0.0.1:{port}", "Host": f"127.0.0.1:{port}"})
        self.assertEqual(status, 200, out)

    def test_with_an_api_key_every_route_is_401_without_it(self):
        s = self.start(with_dream=True, api_key="s3cret")
        put_all(s, ["a note"], "ops")
        auth = {"Authorization": "Bearer s3cret"}
        for path in ("/notes/overview", "/notes/stamp", "/notes/list", "/notes/note?id=1", "/notes/global", "/notes/dream/log",
                     "/notes/batch?id=x", "/notes/inbox"):
            with self.subTest(path=path):
                self.assertEqual(self.get(path)[0], 401)
                self.assertEqual(self.get(path, headers={"Authorization": "Bearer wrong"})[0], 401)
                self.assertEqual(self.get(path, headers=auth)[0], 200)
        for path in ("/notes/create", "/notes/edit", "/notes/delete", "/notes/restore", "/notes/revert", "/notes/undo",
                     "/notes/inbox/restore", "/notes/inbox/dismiss", "/notes/dream/run", "/notes/dream/cancel"):
            with self.subTest(path=path):
                self.assertEqual(self.post(path, {"category": "ops", "text": "x"})[0], 401)
        self.assertEqual(s.count(), 1)
        self.assertEqual(self.post("/notes/create", {"category": "ops", "text": "with key"}, headers=auth)[0], 200)
        self.assertEqual(self.get("/health")[0], 200)

    def test_the_inbox_routes_and_the_owner_restore_and_dismiss(self):
        s = self.start()
        s.bound("qwen4-base", "conv-1").take([{"category": "ops", "text": "raw one"}, {"category": "ops", "text": "raw two"}])
        s.curate([{"id": "inbox#1", "action": "accept", "category": "ops", "title": "one", "text": "raw one", "kind": "fact"},
                  {"id": "inbox#2", "action": "reject", "why": "filler"}], notes.curator_batch())
        status, lst = self.get("/notes/inbox")
        self.assertEqual((status, lst["total"]), (200, 2))
        newest, older = lst["items"]
        self.assertEqual({k: older[k] for k in ("id", "category", "title", "text", "kind", "alias", "conv", "status", "note", "reason")},
                         {"id": "inbox#1", "category": "ops", "title": "raw one", "text": "raw one", "kind": "fact",
                          "alias": "qwen4-base", "conv": "conv-1", "status": "accepted", "note": "ops#1", "reason": None})
        self.assertEqual(older["revised"], {"category": "ops", "title": "one", "text": "raw one", "kind": "fact", "tags": []})
        self.assertEqual((newest["id"], newest["status"], newest["reason"]), ("inbox#2", "rejected", "filler"))
        self.assertEqual(sorted(newest), sorted(["id", "category", "title", "text", "kind", "replaces", "alias", "conv", "created",
                                                 "status", "note", "reason", "revised", "batch", "tries", "tried", "at", "tags"]))
        self.assertEqual(self.get("/notes/overview")[1]["stats"]["inbox"], {"processing": 0, "rejected": 1})
        self.assertEqual(self.get("/notes/inbox?limit=1&offset=1")[1]["items"][0]["id"], "inbox#1")
        # restore the rejected one as it was written: a ui batch (undoable), the inbox says accepted
        status, out = self.post("/notes/inbox/restore", {"id": "inbox#2"})
        self.assertEqual((status, out["result"]), (200, {"id": "inbox#2", "status": "accepted", "note": "ops#2"}))
        self.assertRegex(out["batch"], r"^ui-\d{8}T\d{6}Z-[0-9a-f]{4}$")
        self.assertEqual(s.note("ops#2")["text"], "raw two")
        self.assertEqual(self.post("/notes/undo", {"batch": out["batch"]}), (200, {"reverted": 1}))
        self.assertEqual(self.post("/notes/inbox/restore", {"id": "inbox#2"})[0], 409)     # settled
        status, out = self.post("/notes/inbox/dismiss", {"id": "inbox#1"})
        self.assertEqual((status, out), (200, {"result": {"id": "inbox#1", "status": "dismissed"}}))
        self.assertEqual(self.post("/notes/inbox/dismiss", {"id": "inbox#1"})[0], 409)
        self.assertEqual(self.get("/notes/inbox")[1]["items"][0]["status"], "accepted")
        self.assertEqual(self.get("/notes/inbox")[1]["total"], 1)

    def test_notes_global_is_the_block_a_new_conversation_gets_and_an_edit_reaches_only_new_ones(self):
        s = self.start()
        put_all(s, ["Always answer briefly"], "global", kind="pref")
        put_all(s, ["The deploy key rotates"], "ops")
        first = [{"role": "system", "content": "S"}, {"role": "user", "content": "hi"}]
        prepared = {}
        out, _ = self.svc._with_notes(first, prepared)
        block = self.get("/notes/global")[1]["text"]
        self.assertIn("global#1", block)
        self.assertEqual(prepared["notes_block"], block)
        self.assertEqual(out, [first[0], {"role": "system", "content": block}, first[1]])
        status, edit = self.post("/notes/edit", {"id": "global#1", "text": "Always answer in Vietnamese"})
        self.assertEqual(status, 200, edit)
        new_block = self.get("/notes/global")[1]
        self.assertNotEqual(new_block["text"], block)
        self.assertEqual(new_block["rev"], 2)
        again = {}                                                   # the same conversation, one request later
        self.assertEqual(self.svc._with_notes(first, again)[0][1]["content"], block)
        self.assertEqual(again["notes_block"], block)
        other, fresh = [{"role": "system", "content": "S"}, {"role": "user", "content": "a new topic"}], {}
        self.assertEqual(self.svc._with_notes(other, fresh)[0][1]["content"], new_block["text"])
        self.assertEqual(fresh["notes_block"], new_block["text"])

    def test_the_page_is_served_without_a_key(self):
        self.start(api_key="s3cret")
        status, body = self.get("/notes")
        self.assertEqual(status, 200)
        self.assertIn("<html", body.lower())
        self.assertIn('id="root"', body)                             # the one shell, which opens on the Notes page

    def test_dream_run_is_202_or_409_and_cancel_answers(self):
        s = self.start(with_dream=True)
        put_all(s, ["alpha one", "beta two"], "a")
        release = threading.Event()
        entered = threading.Event()

        def ask(messages, schema, cancel):
            entered.set()
            cancel.wait(5)
            return '{"ops": []}'
        self.svc.dream.ask = ask
        out, _ = quiet(self.post, "/notes/dream/run")
        self.assertEqual(out, (202, {"started": True}))
        self.assertTrue(entered.wait(5))
        status, again = self.post("/notes/dream/run")
        self.assertEqual((status, again), (409, {"started": False, "skipped": "a dream is already running"}))
        self.assertEqual(self.get("/notes/stamp")[1]["dream_active"], True)
        self.assertEqual(self.get("/notes/overview")[1]["dream"]["active"], True)
        self.assertEqual(self.post("/notes/dream/cancel"), (200, {"cancelled": True}))
        deadline = time.time() + 5
        while self.svc.dream.active and time.time() < deadline:
            time.sleep(0.01)
        self.assertEqual(self.post("/notes/dream/cancel"), (200, {"cancelled": False}))
        self.svc.dream.busy = lambda force=False: "a request is in flight"
        self.assertEqual(self.post("/notes/dream/run"), (409, {"started": False, "skipped": "a request is in flight"}))

    def test_the_old_dream_route_is_unchanged(self):
        s = self.start(with_dream=True)
        put_all(s, ["alpha one", "beta two"], "a")
        self.svc.dream = make(s, Fake(lambda goal, messages: {"ops": [{"op": "describe", "category": "a", "about": "letters"}]}),
                              clock=lambda: DAY)
        (status, body), _ = quiet(self.post, "/notes/dream")
        self.assertEqual((status, body["applied"], body["cancelled"]), (200, {"describe": 2}, False))
        self.assertEqual(self.get("/notes/dream")[0], 405)

    def test_a_sqlite_failure_is_503(self):
        s = self.start()
        s.path = os.path.join(os.path.dirname(s.path), "missing", "notes.sqlite")
        self.assertEqual(self.get("/notes/overview")[0], 503)
        self.assertEqual(self.post("/notes/create", {"category": "ops", "text": "x"})[0], 503)


if __name__ == "__main__":
    unittest.main()
