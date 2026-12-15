"""The nightly dream (serve/dream.py): window/tz/once-per-night, busy, ops applied under one batch, invalid or refused
answers, cancel by an arriving request, the mistakes and global steps, the undo CLI. A temp store with a fake embed and a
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
from datetime import datetime, timezone

from serve import dream, notes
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
    for it in items:
        r = s.take([it])["results"][0]
        assert r.get("status") == "saved", r
    return s


def goal_of(messages) -> str:
    return messages[1]["content"].split("\n", 1)[0]


def ids_of(messages) -> list[str]:
    return [json.loads(line)["id"] for line in messages[1]["content"].split("\n")[1:]]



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
    """`ask`: answers by `reply(goal, messages)` (a dict of ops, a str, or an exception to raise); like the bridge, every
    call counts as an arrival through `self.dream.arrived()`."""

    def __init__(self, reply=None):
        self.reply, self.calls, self.dream = reply or (lambda goal, messages: {"ops": []}), [], None

    def __call__(self, messages, schema, cancel):
        self.calls.append(messages)
        if self.dream:
            self.dream.arrived()
        out = self.reply(goal_of(messages), messages)
        if isinstance(out, Exception):
            raise out
        return out if isinstance(out, str) else json.dumps(out)


def make(store, ask=None, clock=None, busy=None, idle_min=0, window="01:00-06:00", tz=HCM):
    ask = ask or Fake()
    d = dream.Dream(store, ask, window=window, tz=tz, idle_min=idle_min, busy=busy or (lambda force=False: None),
                    clock=clock or (lambda: NIGHT))
    if isinstance(ask, Fake):
        ask.dream = d
    return d


def quiet(fn, *args, **kw):
    out = io.StringIO()
    with contextlib.redirect_stdout(out):
        res = fn(*args, **kw)
    return res, out.getvalue()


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
        self.assertFalse(ran["cancelled"])                           # its own arrivals did not cancel it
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
            ids = ids_of(messages)
            return {"ops": [{"op": "merge", "ids": ids[:2], "category": "proj", "title": "deploy key rotation",
                             "text": "the deploy key rotates every ninety days", "kind": "fact"},
                            {"op": "describe", "category": "proj", "about": "project facts"}]}

        d = make(s, Fake(reply))
        summary, out = quiet(d.run)
        self.assertEqual(summary["applied"], {"merge": 1, "describe": 1})
        self.assertEqual((summary["notes_before"], summary["notes_after"]), (3, 2))
        self.assertEqual(summary["done"], ["category proj"])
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
            if "`a`" in goal:
                return "not json at all"
            ids = ids_of(messages)
            return {"ops": [{"op": "delete", "id": ids[0]},                       # the store refuses: no why
                            {"op": "delete", "id": "a#1", "why": "junk"},         # not offered in this step
                            {"op": "add", "category": "b", "title": "x", "text": "y"},   # not allowed in a category step
                            {"op": "describe", "category": "b", "about": "bee"}]}

        summary, _ = quiet(make(s, Fake(reply)).run)
        self.assertEqual(summary["skipped"], ["category a: answer is not the expected JSON"])
        self.assertEqual(summary["done"], ["category b"])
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

    def test_mistakes_step_grows_the_mistakes_category(self):
        s = seeded(item("proj", "forgot to run the build before testing", "stale build", "mistake"),
                   item("web", "css grid broke the layout once", "css grid", "mistake"),
                   item("proj", "ordinary fact", "fact"))

        def reply(goal, messages):
            if "`mistakes`" not in goal:
                return {"ops": []}
            return {"ops": [{"op": "add", "category": "mistakes", "title": "build before testing", "kind": "mistake",
                             "text": "Testing a stale build misleads; rebuild first."},
                            {"op": "add", "category": "proj", "title": "wrong place", "text": "refused", "kind": "mistake"}]}

        summary, _ = quiet(make(s, Fake(reply)).run)
        self.assertEqual(summary["applied"], {"add": 1})
        self.assertEqual(summary["refused"], {"add": 1})
        self.assertEqual([n["title"] for n in s.dump("mistakes")], ["build before testing"])
        self.assertEqual(len(s.dump("proj")) + len(s.dump("web")), 3)    # the sources stay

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
        self.assertEqual(len(ask.calls), 1)                          # under target: no second pass
        self.assertEqual(summary["skipped"], [])

    def test_global_still_over_is_logged_after_one_recheck(self):
        words = lambda i: " ".join(f"r{i}w{j}" for j in range(130))
        s = seeded(*[item("global", words(i), f"rule {i}", "pref") for i in range(6)])
        ask = Fake()
        summary, _ = quiet(make(s, ask).run)
        self.assertEqual(len(ask.calls), 2)
        self.assertEqual(summary["skipped"], [f"global is still over {notes.GLOBAL_TARGET} tokens"])


def s_count(store, run) -> int:
    with contextlib.closing(sqlite3.connect(store.path)) as db:
        return db.execute("SELECT COUNT(*) FROM revs WHERE batch = ? AND op != 'undo'", (run,)).fetchone()[0]


class Cancel(unittest.TestCase):
    def test_arrival_mid_step_drops_the_step_and_returns_at_once(self):
        s = seeded(item("a", "alpha one"), item("a", "beta two"), item("b", "gamma three"), item("b", "delta four"))
        stuck = threading.Event()

        def ask(messages, schema, cancel):
            d.arrived()                                              # the dream's own request reaches the bridge
            if "`a`" in goal_of(messages):
                return json.dumps({"ops": [{"op": "describe", "category": "a", "about": "kept"}]})
            stuck.set()
            cancel.wait(5)                                           # the handler hung up: the generation ends
            return json.dumps({"ops": [{"op": "describe", "category": "b", "about": "must not apply"}]})

        d = make(s, ask)
        threading.Thread(target=lambda: (stuck.wait(5), time.sleep(0.1), d.arrived())).start()
        t0 = time.monotonic()
        summary, _ = quiet(d.run)
        self.assertLess(time.monotonic() - t0, 1.0)
        self.assertTrue(summary["cancelled"])
        self.assertLess(summary["cancel_s"], 1.0)
        self.assertEqual(summary["applied"], {"describe": 1})        # step a stays, step b is dropped
        self.assertEqual(summary["done"], ["category a"])
        self.assertIsNone(d.meta("dream_last"))                      # a cancelled run does not use up the night
        with contextlib.closing(sqlite3.connect(s.path)) as db:
            self.assertEqual(db.execute("SELECT about FROM categories WHERE slug = 'b'").fetchone()[0], "")

    def test_arrival_between_steps_cancels_and_no_run_means_no_cancel(self):
        d = make(seeded())
        d.arrived()
        self.assertFalse(d.cancel.is_set())                          # no run in progress
        d.active = True
        d.arrived()                                                  # asking is None: not the dream's own request
        self.assertTrue(d.cancel.is_set())
        ask = Fake()
        d.ask = ask
        with self.assertRaises(dream.Cancelled):
            d.step({"done": [], "skipped": [], "applied": {}, "refused": {}}, "r", "n", "category", [], "a")
        self.assertEqual(ask.calls, [])

    def test_ask_error_skips_the_step_only(self):
        s = seeded(item("a", "alpha one"), item("a", "beta two"), item("b", "gamma three"), item("b", "delta four"))
        ask = Fake(lambda goal, messages: RuntimeError("HTTP 500") if "`a`" in goal else {"ops": []})
        summary, _ = quiet(make(s, ask).run)
        self.assertEqual(summary["skipped"], ["category a: ask failed: HTTP 500"])
        self.assertEqual(summary["done"], ["category b"])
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
        self.assertFalse(ok({"op": "merge", "ids": ["a#4", "a#5"], "category": "a"}, "mistakes", {"4", "5"}))
        self.assertTrue(ok({"op": "merge", "ids": ["a#4", "a#5"], "category": "mistakes"}, "mistakes", {"4", "5"}))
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
                out = json.dumps({"choices": [{"message": {"content": '{"ops": []}'}}]} if body["model"] != "bad" else {}).encode()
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
    def test_the_request_is_thinking_off_greedy_and_schema_constrained(self):
        srv = Server()
        self.addCleanup(srv.close)
        ask = dream.http_ask("127.0.0.1", srv.server_address[1], "base", lambda: "k3y")
        self.assertEqual(ask([{"role": "user", "content": "hi"}], dream.SCHEMA, threading.Event()), '{"ops": []}')
        path, auth, body = srv.seen[0]
        self.assertEqual((path, auth, body["model"], body["temperature"], body["reasoning_effort"]),
                         ("/v1/chat/completions", "Bearer k3y", "base", 0, "none"))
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

    def test_every_load_is_an_arrival_and_cancels_a_dream_in_progress(self):
        svc, _ = service(["ok"])
        s = seeded(item("a", "alpha one"), item("a", "beta two"))
        asking = threading.Event()

        def ask(messages, schema, cancel):
            svc.load()                                               # the dream's own request reaching the bridge
            asking.set()
            cancel.wait(5)
            return '{"ops": [{"op": "describe", "category": "a", "about": "no"}]}'

        svc.dream = make(s, ask)
        threading.Thread(target=lambda: (asking.wait(5), svc.load())).start()     # a user's request
        t0 = time.monotonic()
        summary, _ = quiet(svc.dream.run)
        self.assertLess(time.monotonic() - t0, 1.0)
        self.assertTrue(summary["cancelled"])
        self.assertEqual(summary["applied"], {})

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
        self.assertEqual((status, body["applied"], body["cancelled"]), (200, {"describe": 1}, False))
        svc.dream.busy = lambda force=False: "a request is in flight"
        self.assertEqual(post()[1], {"run": None, "skipped": "a request is in flight"})


if __name__ == "__main__":
    unittest.main()
