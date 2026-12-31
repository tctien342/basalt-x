"""The Cache Prune page's routes (serve/caches.py): what is listed, that a reset empties that cache alone, and who may ask. Everything is in a folder of the test."""
import json
import os
import queue
import sqlite3
import threading
import unittest
from contextlib import closing
from pathlib import Path
from types import SimpleNamespace
from unittest import mock

from serve import caches, helper
from serve.api import documents
from serve.engine.errors import EngineDied
from serve.engine.process import ProcessEngine
from serve.engine.vision import AutoVision, EngineVision
from serve.knowledge import center as kc
from serve.tests.test_knowledge import Site
from serve.tests.test_train import Base

ROWS = [{"key": "chats-ram", "place": "ram", "bytes": 900, "room": 1000, "entries": 2, "filling_s": 5, "reset": True},
        {"key": "prompt-starts", "place": "ssd", "bytes": 40, "room": 0, "entries": 1, "filling_s": 5, "reset": True}]


class Routes(Base):
    def setUp(self):
        super().setUp()
        documents.forget()
        self.addCleanup(documents.forget)
        self.asked = []
        patch = mock.patch.dict(os.environ)
        patch.start()
        self.addCleanup(patch.stop)
        os.environ.pop(caches.KERNELS, None)

    def engine_with(self, reset=lambda key: 900, rows=ROWS):
        self.engine.info = {**(getattr(self.engine, "info", None) or {}), "caches": 1}
        self.engine.caches = lambda timeout: [dict(r) for r in rows]

        def one(key):
            self.asked.append(key)
            return reset(key)
        self.engine.reset_cache = one
        self.svc.caches.told._of.clear()

    def rows(self):
        self.svc.caches.told._of.clear()
        status, body = self.request("GET", "/v1/caches")
        self.assertEqual(status, 200)
        return body, {r["key"]: r for r in body["caches"]}

    def reset(self, key, headers=None):
        return self.request("POST", "/v1/caches/reset", {"key": key}, *([headers] if headers else []))

    def test_the_engines_rows_come_first_and_the_places_have_totals(self):
        body, rows = self.rows()
        self.assertEqual((body["engine"], list(rows)), ("unknown", ["documents"]))      # an older engine names none
        self.engine_with()
        body, rows = self.rows()
        self.assertEqual((body["engine"], body["caches"][:2]), ("up", ROWS))
        self.assertGreater(body["places"]["ram"]["total"], body["places"]["ram"]["used"])
        self.assertGreater(body["places"]["ssd"]["total"], 0)

    def test_a_reset_asks_the_engine_for_that_one(self):
        self.engine_with()
        self.svc.warm = mock.Mock()
        self.assertEqual(self.reset("chats-ram"), (200, {"key": "chats-ram", "freed": 900}))
        self.svc.warm.cleared.assert_not_called()
        self.assertEqual(self.reset("prompt-starts")[0], 200)
        self.svc.warm.cleared.assert_called_once()                                      # so that they are read again
        self.assertEqual(self.asked, ["chats-ram", "prompt-starts"])

    def test_what_is_refused_says_why(self):
        self.assertEqual(self.reset("chats-ram")[0], 409)                               # an engine that cannot
        for exc, code in ((ValueError("expert-profile: a request is running"), 409), (TimeoutError("x"), 504), (EngineDied("the engine ended"), 503)):
            self.engine_with(lambda key, exc=exc: (_ for _ in ()).throw(exc))
            status, body = self.reset("expert-profile")
            self.assertEqual(status, code)
            if code != 504:
                self.assertEqual(body["error"]["message"], str(exc))
        for bad in ({}, {"key": 1}, {"key": ""}, {"key": "a", "more": 1}):
            self.assertEqual(self.request("POST", "/v1/caches/reset", bad)[0], 400, bad)
        self.engine.asleep = True
        self.assertIn("asleep", self.reset("chats-ram")[1]["error"]["message"])
        self.assertEqual(self.rows()[0]["engine"], "asleep")

    def test_only_the_own_page_and_the_key(self):
        self.engine_with()
        self.assertEqual(self.reset("chats-ram", {"Origin": "https://evil.example", "Sec-Fetch-Site": "cross-site"})[0], 403)
        self.assertEqual(self.asked, [])
        with mock.patch.object(self.httpd.RequestHandlerClass, "_authorized", lambda h: h._json(401, {"error": {}}) or False):
            self.assertEqual((self.request("GET", "/v1/caches")[0], self.reset("documents")[0]), (401, 401))

    def test_documents_and_pictures(self):
        documents._cache["pdf:1"] = (3, 3, [{"type": "text", "text": "x" * 500}])
        see = EngineVision({})
        see.attach(SimpleNamespace(encode_images=lambda jobs: [out.write_bytes(b"sve") and "OK 7 2 2 5" for _, out in jobs]))
        self.addCleanup(see.close)
        see.encode([b"one", b"two"])
        see._pin(held := next(iter(see.cache)), [])                                     # a request uses the first
        self.svc.vision = see
        rows = self.rows()[1]
        self.assertGreaterEqual(rows["documents"]["bytes"], 500)
        self.assertEqual((rows["documents"]["entries"], rows["picture-files"]["entries"], rows["picture-files"]["bytes"]), (1, 2, 6))
        self.assertEqual([self.reset(k)[0] for k in ("documents", "picture-files")], [200, 200])
        self.assertEqual((documents.kept(), list(see.cache), see.cache_bytes), ((0, 0), [held], 3))
        self.assertEqual(self.asked, [])

    def test_with_vision_auto_the_pictures_of_both_encoders_count_and_go(self):
        see = AutoVision({"vision_bin": "basalt-vision", "model": "test"}, start=False)
        self.addCleanup(see.close)
        see.attach(SimpleNamespace(encode_images=lambda jobs: [out.write_bytes(b"sve") and "OK 7 2 2 5" for _, out in jobs]))
        see.cpu._enc = lambda img, out: out.write_bytes(b"small") and "OK 7 2 2 5"
        see.cpu.alive = lambda: True
        for small in (True, False):
            with mock.patch.object(see, "on_cpu", lambda images, small=small: small):
                see.encode([b"one"])
        self.svc.vision = see
        row = self.rows()[1]["picture-files"]
        self.assertEqual((row["entries"], row["bytes"]), (2, 8))
        self.assertEqual(self.reset("picture-files"), (200, {"key": "picture-files", "freed": 8}))
        self.assertEqual((see.cache, see.cpu.cache), ({}, {}))

    def test_the_engines_picture_cache_is_listed_only_where_it_can_hold_one(self):
        self.engine_with(rows=[{"key": "pictures", "place": "ram", "bytes": 0, "room": 9, "entries": 0, "reset": True}])
        self.assertNotIn("pictures", self.rows()[1])
        self.svc.vision = SimpleNamespace(media_cache=True)
        self.assertIn("pictures", self.rows()[1])

    def test_the_search_vectors_are_made_again_from_the_kept_text(self):
        know = kc.KnowledgeCenter(os.path.join(self.tmp, "knowledge"), web=Site().web, train=self.center, helper=helper.Helper())
        self.addCleanup(know.close)
        self.svc.knowledge, index = know, know.index
        with closing(sqlite3.connect(index.path)) as db, db:
            db.executemany("INSERT INTO vectors VALUES (?, 'm', ?)", [("a", b"1234"), ("b", b"5678"), ("c", None)])
            db.execute("INSERT INTO sources VALUES ('s', 1, 1.0, NULL)")
        index.matrix["s"] = ("mark", [], None)
        self.assertEqual({k: self.rows()[1]["knowledge-vectors"][k] for k in ("entries", "bytes", "reset")}, {"entries": 2, "bytes": 8, "reset": True})
        index.wake.clear()
        self.assertEqual(self.reset("knowledge-vectors"), (200, {"key": "knowledge-vectors", "freed": 8}))
        self.assertEqual((index.vectors_kept(), index.matrix, index.wake.is_set()), ((0, 0), {}, True))
        with closing(sqlite3.connect(index.path)) as db:
            self.assertEqual(db.execute("SELECT count(*) FROM sources").fetchone()[0], 1)

    def test_the_gpu_programs_go_only_while_nothing_uses_them(self):
        folder = Path(self.tmp, "kernels")
        (folder / "a").mkdir(parents=True)
        (folder / "a" / "x").write_bytes(b"12345")
        (folder / "index").write_bytes(b"123")
        os.environ[caches.KERNELS] = str(folder)
        row = self.rows()[1]["gpu-programs"]
        self.assertEqual((row["bytes"], row["entries"], row["reset"]), (8, 2, False))
        self.assertIn("Unload", row["why"])
        self.assertEqual(self.reset("gpu-programs")[0], 409)
        with mock.patch.object(self.svc, "loaded", return_value=False):
            with mock.patch.object(self.center.runner, "proc", mock.Mock(poll=lambda: None)):
                self.assertEqual(self.reset("gpu-programs")[0], 409)
            self.assertEqual(sorted(p.name for p in folder.iterdir()), ["a", "index"])
            self.assertEqual(self.reset("gpu-programs"), (200, {"key": "gpu-programs", "freed": 8}))
        self.assertEqual(list(folder.iterdir()), [])


class Lines(unittest.TestCase):
    """The engine's CACHE lines (ProcessEngine): each call takes its own answer."""

    def fake(self, *answers):
        e = ProcessEngine("missing-executable", [], lazy=True)
        e.ended, e.cache_q, e.cache_lock, e.wlock = False, queue.Queue(), threading.Lock(), threading.Lock()
        self.writes = []

        def write(line):
            self.writes.append(line)
            for a in answers:
                e.cache_q.put(a)
        e.proc = SimpleNamespace(poll=lambda: None, terminated=False, stdin=SimpleNamespace(write=write, flush=lambda: None), terminate=lambda: None)
        return e

    def test_the_listing_and_a_reset(self):
        self.assertEqual(self.fake("CACHE " + json.dumps({"caches": ROWS}) + "\n").caches(timeout=5), ROWS)
        self.assertEqual(self.writes, ["CACHE\n"])
        e = self.fake('CACHE {"caches":[]}\n', "CACHE conversations=0 ram_mib=0 disk_conversations=0 disk_mib=0\n", "CACHE OK ngram-rows bytes=123\n")
        self.assertEqual(e.reset_cache("ngram-rows", timeout=5), 123)                   # what an earlier call left is passed over
        self.assertEqual(self.writes, ["CACHE RESET ngram-rows\n"])

    def test_the_engines_reason(self):
        with self.assertRaisesRegex(ValueError, "^expert-profile: a request is running$"):
            self.fake("CACHE ERR expert-profile: a request is running\n").reset_cache("expert-profile", timeout=5)
        with self.assertRaises(TimeoutError):
            self.fake().caches(timeout=0.1)


del Base

if __name__ == "__main__":
    unittest.main()
