"""The console's conversations (serve/chats.py, serve/api/chats.py)."""
import gzip
import http.client
import json
import os
import sqlite3
import stat
import tempfile
import threading
import unittest
import zlib
from unittest import mock

from serve import chats
from serve.api import chats as api
from serve.tests.test_train import Base

ID = "c-12345678"
DOC = {"rev": 0, "title": "Hỏi về engine", "settings": {"model": "m", "permit": "auto"}, "messages": [{"role": "user", "content": "chào 👋"}, {"role": "assistant", "content": "x" * 5000}]}


class Store(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.now, self.path = 100.0, os.path.join(tmp.name, "state", "chats.sqlite")
        self.chats = chats.Chats(self.path, clock=lambda: self.now)

    def test_saved_read_listed_deleted(self):
        self.assertEqual(self.chats.list()["chats"], [])
        self.assertEqual(self.chats.save(ID, DOC), {"id": ID, "rev": 1, "updated": 100.0})
        self.assertEqual(stat.S_IMODE(os.stat(self.path).st_mode), 0o600)
        again = chats.Chats(self.path)                      # after a restart
        self.assertEqual(again.get(ID), {"id": ID, "updated": 100.0, **DOC, "rev": 1})
        self.now = 200.0
        self.chats.save("c-87654321", {**DOC, "title": " t " * 100})
        self.assertEqual([(c["id"], c["messages"], len(c["title"]) <= chats.TITLE_MAX) for c in self.chats.list()["chats"]], [("c-87654321", 2, True), (ID, 2, True)])
        self.chats.delete(ID)
        for gone in (self.chats.get, self.chats.delete):
            with self.assertRaises(KeyError):
                gone(ID)

    def test_two_pages_never_overwrite_each_other(self):
        self.chats.save(ID, DOC)
        self.chats.save(ID, {**DOC, "rev": 1, "title": "first"})
        for rev in (0, 1, 3):
            with self.assertRaises(chats.Newer) as at:
                self.chats.save(ID, {**DOC, "rev": rev, "title": "late"})
            self.assertEqual(at.exception.rev, 2)
        self.assertEqual(self.chats.get(ID)["title"], "first")
        won, lost = [], []

        def save():
            try:
                won.append(chats.Chats(self.path).save(ID, {**DOC, "rev": 2}))
            except chats.Newer:
                lost.append(1)
        threads = [threading.Thread(target=save) for _ in range(8)]
        [t.start() for t in threads], [t.join() for t in threads]
        self.assertEqual((len(won), len(lost)), (1, 7))

    def test_the_end_first(self):
        rows = [{"role": "user", "content": str(i)} for i in range(100)]
        big, small = "data:image/png;base64," + "A" * chats.FILE_LATER, "data:text/plain;base64,QQ=="
        rows[98] = {"role": "user", "content": "98", "files": [{"name": "a", "url": big}, {"name": "b", "url": small}]}
        self.chats.save(ID, {**DOC, "messages": rows})
        got = self.chats.last(ID)
        self.assertEqual((got["before"], [m["content"] for m in got["messages"]], got["rev"], got["settings"]), (70, [str(i) for i in range(70, 100)], 1, DOC["settings"]))
        self.assertEqual(got["messages"][28]["files"], [{"name": "a", "url": "", "later": True}, {"name": "b", "url": small}])
        self.assertEqual(self.chats.get(ID)["messages"], rows)
        self.chats.save(ID, {**DOC, "rev": 1, "messages": [*rows, {"role": "tool", "content": "x" * chats.LAST_CHARS}, {"role": "tool", "content": "y" * chats.LAST_CHARS}]})
        self.assertEqual((self.chats.last(ID)["before"], len(self.chats.last(ID)["messages"])), (101, 1))      # never nothing
        self.chats.save(ID, {**DOC, "rev": 2, "messages": []})
        self.assertEqual((self.chats.last(ID)["before"], self.chats.last(ID)["messages"]), (0, []))

    def test_only_the_new_end_is_sent(self):
        a, b, c = ({"role": "user", "content": x} for x in "abc")
        self.chats.save(ID, {**DOC, "messages": [a, b]})
        self.chats.save(ID, {**DOC, "rev": 1, "keep": 2, "messages": [c]})
        self.assertEqual((self.chats.get(ID)["messages"], self.chats.list()["chats"][0]["messages"]), ([a, b, c], 3))
        self.chats.save(ID, {**DOC, "rev": 2, "keep": 1, "messages": [c]})                                   # an edit in the middle
        self.assertEqual(self.chats.get(ID)["messages"], [a, c])
        self.chats.save(ID, {**DOC, "rev": 3, "keep": 2, "title": "t", "messages": []})                      # settings or title only
        self.assertEqual((self.chats.get(ID)["messages"], self.chats.get(ID)["title"]), ([a, c], "t"))
        for ident, rev, at in ((ID, 3, 4), ("c-87654321", 1, 0)):
            with self.assertRaises(chats.Newer) as err:
                self.chats.save(ident, {**DOC, "rev": rev, "keep": 1, "messages": [b]})
            self.assertEqual(err.exception.rev, at)
        for keep in (3, -1, True, "1"):
            with self.assertRaises(chats.Invalid):
                self.chats.save(ID, {**DOC, "rev": 4, "keep": keep, "messages": [b]})
        with mock.patch.object(chats, "BODY_MAX", 100), self.assertRaises(chats.Invalid):
            self.chats.save(ID, {**DOC, "rev": 4, "keep": 1, "messages": [{"role": "user", "content": "x" * 100}]})
        self.assertEqual(self.chats.get(ID)["messages"], [a, c])

    def test_forks(self):
        a, b, c = ({"role": "user", "content": x} for x in "abc")
        one, two, three = "c-fork-one", "c-fork-two", "c-fork-three"
        self.chats.save(ID, {**DOC, "messages": [a, b]})
        self.chats.save(one, {**DOC, "keep": 1, "messages": [c], "fork": {"main": ID, "at": 1, "from": [ID, 1]}})
        self.assertEqual((self.chats.get(one)["messages"], self.chats.get(one)["fork"], self.chats.last(one)["fork"]), ([a, c], {"main": ID, "at": 1}, {"main": ID, "at": 1}))
        self.chats.save(two, {**DOC, "keep": 2, "messages": [b], "fork": {"main": one, "at": 1, "from": [one, 1]}})      # a fork of a fork: under the same main chat
        self.assertEqual((self.chats.get(two)["messages"], self.chats.get(two)["fork"]["main"]), ([a, c, b], ID))
        self.assertEqual({c["id"]: c.get("main") for c in self.chats.list()["chats"]}, {ID: None, one: ID, two: ID})
        self.assertNotIn("fork", self.chats.get(ID))
        with self.assertRaises(chats.Invalid):                                                                       # the main chat went on: the page sends all of it
            self.chats.save(three, {**DOC, "keep": 1, "messages": [b], "fork": {"main": ID, "at": 1, "from": [ID, 7]}})
        for bad in ({"main": ID}, {"main": ID, "at": -1}, {"main": three, "at": 1}, {"main": ID, "at": 1, "from": [ID]}, "x"):
            with self.assertRaises(chats.Invalid, msg=bad):
                self.chats.save(three, {**DOC, "messages": [a], "fork": bad})
        self.chats.save(one, {**DOC, "rev": 1, "keep": 2, "messages": [b]})                                           # a page that knows no forks goes on with it
        self.assertEqual(self.chats.get(one)["fork"], {"main": ID, "at": 1})
        self.assertEqual((self.chats.forks(ID), self.chats.forks(one)), (([one, two], []), ([], [ID, two])))
        with self.assertRaises(chats.Forked) as err:
            self.chats.delete(ID, 1)
        self.assertEqual((err.exception.forks, len(self.chats.list()["chats"])), (2, 3))
        self.chats.delete(one)
        self.assertEqual({c["id"] for c in self.chats.list()["chats"]}, {ID, two})
        self.chats.delete(ID, 1)
        self.assertEqual(self.chats.list()["chats"], [])

    def test_the_release_before_forks_and_back(self):
        a = {"role": "user", "content": "a"}
        old = lambda sql, *args: self._raw(sql, args)
        os.makedirs(os.path.dirname(self.path))
        old("CREATE TABLE IF NOT EXISTS chats (id TEXT PRIMARY KEY, title TEXT NOT NULL, rev INTEGER NOT NULL, created REAL NOT NULL, updated REAL NOT NULL, messages INTEGER NOT NULL, doc BLOB NOT NULL)")
        doc = zlib.compress(json.dumps({"settings": {}, "messages": [a]}).encode())
        write = lambda ident, rev: old("INSERT OR REPLACE INTO chats VALUES (?, ?, ?, ?, ?, ?, ?)", ident, "t", rev, 1.0, 1.0, 1, doc)       # as 30e writes
        write(ID, 1)
        self.assertEqual(self.chats.get(ID)["messages"], [a])
        self.chats.save("c-fork-one", {**DOC, "messages": [a], "fork": {"main": ID, "at": 0}})
        write("c-fork-one", 2)
        write(ID, 2)
        self.assertEqual({c["id"]: (c["rev"], c.get("main")) for c in self.chats.list()["chats"]}, {ID: (2, None), "c-fork-one": (2, ID)})
        old("DELETE FROM chats WHERE id = ?", ID)
        self.assertEqual((self.chats.list()["chats"][0].get("main"), self.chats.get("c-fork-one").get("fork")), (None, None))      # a chat of its own then

    def _raw(self, sql, args):
        db = sqlite3.connect(self.path)
        with db:
            db.execute(sql, args)
        db.close()

    def test_what_is_refused(self):
        for ident, spec in (("short", DOC), (ID, {**DOC, "rev": "1"}), (ID, {**DOC, "rev": True}), (ID, {**DOC, "title": " "}), (ID, {**DOC, "messages": [1]}), (ID, {**DOC, "settings": []}), (ID, {**DOC, "x": 1}), (ID, {})):
            with self.assertRaises(chats.Invalid, msg=(ident, spec)):
                self.chats.save(ident, spec)
        with mock.patch.object(chats, "CHATS_MAX", 1):
            self.chats.save(ID, DOC)
            self.chats.save(ID, {**DOC, "rev": 1})
            with self.assertRaises(chats.Invalid):
                self.chats.save("c-87654321", DOC)


class Http(Base):
    def test_over_http(self):
        self.assertEqual(self.request("GET", "/v1/chats"), (200, {"available": False, "chats": []}))
        self.assertEqual(self.request("GET", f"/v1/chats/{ID}")[0], 404)
        self.svc.chats = chats.Chats(os.path.join(self.tmp, "chats.sqlite"))
        big = {**DOC, "messages": [{"role": "tool", "content": "y" * 6_000_000}]}
        self.assertEqual(self.request("POST", f"/v1/chats/{ID}", big)[1]["rev"], 1)
        self.assertEqual(self.request("GET", f"/v1/chats/{ID}")[1]["messages"], big["messages"])
        raw = http.client.HTTPConnection("127.0.0.1", self.port)
        raw.request("GET", f"/v1/chats/{ID}", headers={"Accept-Encoding": "gzip"})
        got = raw.getresponse()
        packed = got.read()
        raw.close()
        self.assertEqual((got.getheader("Content-Encoding"), len(packed) < 100_000, json.loads(gzip.decompress(packed))["messages"]), ("gzip", True, big["messages"]))
        self.assertEqual(self.request("GET", f"/v1/chats/{ID}/last")[1]["before"], 0)
        self.assertEqual(self.request("GET", "/v1/chats/c-87654321/last")[0], 404)
        self.assertEqual(self.request("POST", f"/v1/chats/{ID}/last", {})[0], 404)
        status, got = self.request("POST", f"/v1/chats/{ID}", DOC)
        self.assertEqual((status, got["rev"]), (409, 1))
        self.assertEqual(self.request("POST", f"/v1/chats/{ID}", {"rev": 1})[0], 400)
        self.assertEqual(self.request("GET", "/v1/chats")[1]["chats"][0]["title"], "Hỏi về engine")
        self.assertEqual(self.request("POST", "/v1/chats/c-fork-one", {**DOC, "fork": {"main": ID, "at": 0}})[0], 200)
        status, got = self.request("POST", f"/v1/chats/{ID}/delete", {})
        self.assertEqual((status, got["forks"]), (409, 1))
        self.assertEqual(self.request("POST", f"/v1/chats/{ID}/delete", {"forks": 1})[0], 200)
        self.assertEqual(self.request("GET", "/v1/chats")[1]["chats"], [])
        for path in (f"/v1/chats/{ID}/delete", "/v1/chats", "/v1/chats/A_B"):
            self.assertEqual(self.request("POST", path, {})[0], 404, path)

    def test_no_other_site_and_no_stranger(self):
        self.svc.chats = chats.Chats(os.path.join(self.tmp, "chats.sqlite"))
        self.assertEqual(self.request("POST", f"/v1/chats/{ID}", DOC, {"Origin": "https://evil.example", "Sec-Fetch-Site": "cross-site"})[0], 403)
        self.assertTrue(api.owns("/v1/chats/x") and not api.owns("/v1/chatsx") and not api.owns("/v1/chat/completions"))


del Base
