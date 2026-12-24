"""The console's conversations (serve/chats.py, serve/api/chats.py)."""
import os
import stat
import tempfile
import threading
import unittest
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
        status, got = self.request("POST", f"/v1/chats/{ID}", DOC)
        self.assertEqual((status, got["rev"]), (409, 1))
        self.assertEqual(self.request("POST", f"/v1/chats/{ID}", {"rev": 1})[0], 400)
        self.assertEqual(self.request("GET", "/v1/chats")[1]["chats"][0]["title"], "Hỏi về engine")
        self.assertEqual(self.request("POST", f"/v1/chats/{ID}/delete", {})[0], 200)
        for path in (f"/v1/chats/{ID}/delete", "/v1/chats", "/v1/chats/A_B"):
            self.assertEqual(self.request("POST", path, {})[0], 404, path)

    def test_no_other_site_and_no_stranger(self):
        self.svc.chats = chats.Chats(os.path.join(self.tmp, "chats.sqlite"))
        self.assertEqual(self.request("POST", f"/v1/chats/{ID}", DOC, {"Origin": "https://evil.example", "Sec-Fetch-Site": "cross-site"})[0], 403)
        self.assertTrue(api.owns("/v1/chats/x") and not api.owns("/v1/chatsx") and not api.owns("/v1/chat/completions"))


del Base
