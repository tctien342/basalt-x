"""The Engine page while the engine reads a long prompt and answers nothing (serve/engine/last_answer.py): its settings, matrix, profile and caches."""
import json
import threading
import time
import unittest
import urllib.error
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from serve.engine import last_answer
from serve.engine.mock import MockEngine
from serve.engine_settings import EngineSettings
from serve.frontend import ChatTemplate
from serve.handler import serve
from serve.service import Service
from serve.tests.test_engine_settings import dream
from serve.util.text import ByteTokenizer

ROOT = Path(__file__).resolve().parents[2]
FOUR = ("/v1/engine/settings", "/v1/engine/experts", "/v1/engine/profile", "/v1/caches")


class Reading(MockEngine):
    """Takes its lines one after the other, and only while `free` is set."""

    def __init__(self):
        super().__init__(ByteTokenizer(), "ok")
        self.free, self.line, self.gen, self.up, self.held = threading.Event(), threading.Lock(), 1, True, 7 << 20
        self.free.set()
        self.info = {"settings": 1, "matrix": 1, "profile": 1, "caches": 1}

    def alive(self):
        return self.up

    def restart(self, tries=1):
        self.gen, self.up = self.gen + 1, True

    def _turn(self, answer):
        with self.line:
            if not self.free.wait(20):
                raise TimeoutError("late")
            return answer()

    def set_command(self, command, timeout=120.0):
        return self._turn(lambda: super(Reading, self).set_command(command, timeout))

    def caches(self, timeout=30.0):
        return self._turn(lambda: [{"key": "chats-ram", "place": "ram", "bytes": self.held, "room": 1 << 30, "entries": 3, "filling_s": 9, "reset": True}])

    def reset_cache(self, key):
        freed, self.held = self._turn(lambda: self.held), 0
        return freed


class Busy(unittest.TestCase):
    def setUp(self):
        self.engine, tok = Reading(), ByteTokenizer()
        self.svc = Service(self.engine, tok, ChatTemplate.from_file(ROOT / "serve/chat_template.jinja"))
        self.svc.engine_settings, self.svc.dream = EngineSettings(), dream()
        self.httpd = serve(self.svc, port=0)
        self.addCleanup(self.httpd.server_close)
        self.addCleanup(self.httpd.shutdown)
        self.addCleanup(self.engine.free.set)

    def call(self, path, body=None):
        req = urllib.request.Request(f"http://127.0.0.1:{self.httpd.server_address[1]}{path}", None if body is None else json.dumps(body).encode(), {"Content-Type": "application/json"})
        try:
            with urllib.request.urlopen(req, timeout=15) as r:
                return r.status, json.loads(r.read())
        except urllib.error.HTTPError as e:
            return e.code, json.loads(e.read())

    def four(self):
        began = time.monotonic()
        with ThreadPoolExecutor(4) as pool:
            got = list(pool.map(self.call, FOUR))
        self.assertLess(time.monotonic() - began, 1.0)
        self.assertEqual([status for status, _ in got], [200] * 4)
        return [body for _, body in got]

    def value(self, key):
        return next(r["value"] for r in self.call(FOUR[0])[1]["settings"] if r["key"] == key)

    def later(self, path, body):
        """A change that waits for the engine; its answer once it is there."""
        pool = ThreadPoolExecutor(1)
        self.addCleanup(pool.shutdown)
        return pool.submit(self.call, path, body)

    def test_the_four_come_at_once_and_say_how_old_they_are(self):
        self.assertFalse(any("as_of_s" in body for body in self.four()))
        self.engine.free.clear()
        self.svc.dream.idle_min = 45
        self.svc.engine_settings.told.of(self.svc)._at -= 60
        settings, *rest = self.four()
        self.assertEqual(settings["as_of_s"], 60)
        self.assertFalse(any("as_of_s" in body for body in rest))
        self.assertEqual(next(r["value"] for r in settings["settings"] if r["key"] == "notes-dream-idle-min"), 45)     # the server's own part is of now
        self.assertEqual(rest[2]["caches"][0]["bytes"], 7 << 20)

    def test_a_change_holds_nobody_up_and_shows_in_the_next_look(self):
        self.four()
        self.engine.free.clear()
        self.four()                                                             # looks from before the change are under way
        change = self.later(FOUR[0], {"set": {"adapt-every": 8}})
        self.assertEqual(self.value("adapt-every"), 16)                         # not taken yet, not said
        self.four()
        self.assertFalse(change.done())
        self.engine.free.set()
        status, body = change.result(10)
        self.engine.free.clear()
        self.assertEqual((status, body["applied"]), (200, [{"key": "adapt-every", "from": 16, "to": 8}]))
        self.assertEqual((self.value("adapt-every"), self.value("adapt-every")), (8, 8))

    def test_a_cache_that_was_emptied_and_a_measurement_that_began_show_at_once(self):
        self.addCleanup(lambda: self.svc.engine_settings.windows._watch(self.svc, False))
        self.four()
        self.assertEqual(self.call("/v1/caches/reset", {"key": "chats-ram"})[0], 200)
        self.assertEqual(self.call(FOUR[2], {"windows": 8})[1]["state"], "waiting")
        self.engine.free.clear()
        _, _, profile, caches = self.four()
        self.assertEqual((caches["caches"][0]["bytes"], "entries" in caches["caches"][0]), (0, False))
        self.assertEqual((profile["state"], profile["want"]), ("waiting", 8))

    def test_another_engine_process_and_a_wake_begin_anew(self):
        self.four()
        self.engine.settings[1]["value"] = 32
        self.engine.free.clear()
        self.engine.gen += 1
        look = self.later(FOUR[0], None)
        time.sleep(0.5)
        self.assertFalse(look.done())                                           # nothing of the process before is shown
        self.engine.free.set()
        self.assertEqual(next(r["value"] for r in look.result(10)[1]["settings"] if r["key"] == "adapt-every"), 32)
        self.engine.asleep = True
        self.assertEqual([self.call(p)[0] for p in FOUR], [200, 503, 503, 200])
        before = self.svc.engine_settings.told.of(self.svc)
        self.engine.asleep = False
        self.svc.engine_settings.loaded(self.svc)                               # as after a wake
        self.assertIsNot(self.svc.engine_settings.told.of(self.svc), before)

    def test_the_first_look_after_a_start_does_not_wait(self):
        self.engine.up = False
        with self.svc.fifo:
            self.svc.ensure_loaded()
        for told in (self.svc.engine_settings.told, self.svc.engine_settings.matrix, self.svc.engine_settings.windows.told, self.svc.caches.told):
            (told.of(self.svc)._asking or threading.Event()).wait(2 if told.of(self.svc)._asking else 0)
        self.engine.free.clear()
        self.assertEqual([len(body) > 1 for body in self.four()], [True] * 4)

    def test_the_age(self):
        self.assertEqual((last_answer.aged({}, 2.9), last_answer.aged({}, 19.6)), ({}, {"as_of_s": 20}))


if __name__ == "__main__":
    unittest.main()
