"""The finished requests kept on disk (serve/request_log.py) and how the monitor lists and reads them."""
import zlib
import json
import os
import stat
import tempfile
import threading
import types
import unittest

from serve import monitor
from serve.request_log import RequestLog, text_only


def _svc(log):
    return types.SimpleNamespace(status_lock=threading.Lock(), model="m", last_timings=None, live_reqs={}, request_log=log,
                                 request_ctx=types.SimpleNamespace(background=None))


class Kept(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.path, self.now = os.path.join(tmp.name, "requests.sqlite"), None
        self.svc = self.start()

    def start(self):
        import time
        svc = _svc(RequestLog(self.path, clock=lambda: self.now or time.time()))
        svc.monitor = monitor.Monitor(svc)
        return svc

    def ask(self, text, model="m", think="", answer="fine", fail=False, path="/v1/chat/completions", headers=None, peer=None, **req):
        mon = self.svc.monitor
        rec = mon.begin(path, {"model": model, "messages": [{"role": "user", "content": text}], **req}, headers=headers, peer=peer)
        if fail:
            mon.json(500, {"error": {"message": "broke"}})
        else:
            list(mon.capture(iter([{"choices": [{"delta": {"reasoning_content": think}}]}, {"choices": [{"delta": {"content": answer}}]},
                                   {"choices": [], "usage": {"prompt_tokens": 9, "completion_tokens": 4}, "timings": {"prompt_ms": 5.0}}]), "openai"))
            with mon.lock:
                mon.settled({"id": "r_1", "finish": "stop", "slot": 2, "quality_mode": "performance", "drafts_offered": 8, "drafts_accepted": 6})
        mon.finish()
        self.svc.request_log.flush()
        return rec

    def test_a_request_reads_the_same_after_a_restart(self):
        rec = self.ask("why?", think="hm", answer="because", tools=[{"name": "look", "input_schema": {}}])
        before = {k: v for k, v in self.svc.monitor.detail(rec).items()}
        row = monitor.gather([self.svc])["requests"][0]
        self.svc = self.start()
        self.assertEqual(monitor.gather([self.svc], rec["id"]), before)
        self.assertEqual(monitor.gather([self.svc])["requests"], [row])
        self.assertEqual((before["output"], before["reasoning"], before["engine"]["slot"], before["usage"]["prompt_tokens"]), ("because", "hm", 2, 9))
        self.assertGreaterEqual(before["wrote_s"], before["first_token_s"])
        self.assertEqual((row["asked"], row["engine"]["finish"], "input" in row), ("why?", "stop", False))
        self.assertEqual(stat.S_IMODE(os.stat(self.path).st_mode), 0o600)

    def test_the_whole_text_is_kept_and_no_files(self):
        long, png = "word " * 60_000, "data:image/png;base64," + "A" * 400_000
        rec = self.ask([{"type": "image_url", "image_url": {"url": png}}, {"type": "text", "text": long}])
        got = monitor.gather([self.svc], rec["id"])
        self.assertIn(long, got["input"])
        self.assertFalse(got["input_truncated"])
        self.assertNotIn("AAAA", got["input"])
        self.assertIn("[image/png, 292 KB]", got["input"])
        self.assertIsNone(rec["_raw"])
        body = {"type": "image", "source": {"type": "base64", "media_type": "image/jpeg", "data": "B" * 4096}, "data": "C" * 4096}
        self.assertEqual(text_only(body)["source"]["data"], "[image/jpeg, 3 KB]")
        self.assertEqual(text_only(body)["data"], "C" * 4096)                       # no part says what it is: text

    def test_of_a_very_long_request_only_what_the_page_can_show_is_kept(self):
        rec = self.ask("word " * (monitor.KEPT_WHOLE // 5 + 1))
        got = monitor.gather([self.svc], rec["id"])
        self.assertEqual((len(got["input"]), got["input_truncated"]), (monitor.CHARS, True))

    def test_a_picture_inside_a_text_is_a_note_also_in_older_records(self):
        data = "QUJD" * 100_000
        said = f"Here.\n\n![/tmp/cat.png](data:image/png;base64,{data})\n\nDone."
        small = "Here.\n\n![/tmp/cat.png](image/png,292KB)\n\nDone."
        self.assertEqual(text_only({"content": said}), {"content": small})
        self.assertEqual(text_only(f'<img src="data:image/png;base64,{data}">'), '<img src="[image/png, 292 KB]">')
        for size in (1, 7, 16_384, len(said)):                                      # however it is streamed, and what follows it is not cut
            buf = monitor._TextBuf()
            pieces = [said[:60], *(said[i:i + size] for i in range(60, len(said), size))] if size > 1 else [said[:60], *said[60:5000], said[5000:]]
            self.assertFalse(any([buf.append(p) for p in pieces]))
            self.assertEqual((buf.text(), buf.length), (small, len(small)))
        rec = self.ask("why?")
        self.svc.request_log.flush()
        with self.svc.request_log._db() as db:
            db.execute("UPDATE requests SET doc = ?", (zlib.compress(json.dumps({"output": said, "input": json.dumps({"messages": [{"content": said}]})}).encode()),))
        got = self.svc.request_log.get(rec["id"])
        self.assertEqual((got["output"], json.loads(got["input"])["messages"][0]["content"]), (small, small))

    def test_the_list_is_filtered_counted_and_paged_by_the_server(self):
        for i in range(5):
            self.ask(f"Question {i}", model="a" if i % 2 else "b")
        self.ask("it broke", fail=True)
        live = self.svc.monitor.begin("/v1/chat/completions", {"model": "a", "messages": [{"role": "user", "content": "now"}]})

        def asked(**q):
            return [r["asked"] for r in monitor.gather([self.svc], **q)["requests"]]
        self.assertEqual(asked()[:3], ["now", "it broke", "Question 4"])
        self.assertEqual(asked(model="a"), ["now", "Question 3", "Question 1"])
        self.assertEqual(asked(state="error"), ["it broke"])
        self.assertEqual(asked(state="running"), ["now"])
        self.assertEqual(asked(find="question 2"), ["Question 2"])
        self.assertEqual(asked(kind="decision"), [])
        got = monitor.gather([self.svc], limit=2)
        self.assertEqual((len(got["requests"]), got["more"], got["days"]), (3, True, 7))
        self.assertEqual(sum(g["count"] for g in got["groups"]), 7)
        self.assertEqual(monitor.clear([self.svc]), {"remaining": 1})
        self.assertEqual(asked(), ["now"])
        self.svc.monitor.trace.record = live
        self.svc.monitor.finish()                                                   # cleared while it ran: not kept
        self.svc.request_log.flush()
        self.assertEqual(asked(), [])

    def test_who_asked_is_kept_and_can_be_asked_for(self):
        mon = self.svc.monitor
        for agent in ("opencode/1.19.6", "claude-cli/2.1.358 (external, cli)", "opencode/1.19.7"):
            mon.begin("/v1/chat/completions", {"model": "m", "messages": [{"role": "user", "content": agent}]}, headers={"User-Agent": agent, "X-Private": "secret"})
            mon.finish()
        self.svc.request_log.flush()
        got = monitor.gather([self.svc], who="opencode")
        self.assertEqual([(r["asked"], r["who"]["version"]) for r in got["requests"]], [("opencode/1.19.7", "1.19.7"), ("opencode/1.19.6", "1.19.6")])
        self.assertEqual({g["who"]: g["count"] for g in got["groups"]}, {"opencode": 2, "claude-code": 1})
        self.assertEqual([w["name"] for w in got["whos"]], ["Claude Code", "OpenCode"])
        self.assertNotIn("secret", json.dumps(monitor.gather([self.svc], got["requests"][0]["id"])))

    def _from(self, peer, text):
        """A finished chat of a program that says only its library."""
        return self.ask(text, headers={"User-Agent": "Python/3.11 aiohttp/3.12.15"}, peer=(peer, 1))["id"]

    def test_a_client_is_known_by_what_only_it_asks_or_by_its_owner(self):
        title = "### Task:\nGenerate a concise title summarizing the chat history.\n### Guidelines:"
        first, other = self._from("192.0.2.57", "a tide clock"), self._from("192.0.2.58", "a script")
        ids = lambda: {r["asked"]: r["who"]["id"] for r in monitor.gather([self.svc])["requests"] if not r["asked"].startswith("###")}
        self.assertEqual(ids(), {"a tide clock": "python", "a script": "python"})
        self._from("192.0.2.57", title)
        self.assertEqual(ids(), {"a tide clock": "open-webui", "a script": "python"})                          # an earlier one too, and nobody else
        self.assertEqual(monitor.gather([self.svc], first)["who"]["how"], "words")
        self.assertEqual({g["who"]: g["count"] for g in monitor.gather([self.svc])["groups"]}, {"open-webui": 2, "python": 1})
        self.assertEqual([r["id"] for r in monitor.gather([self.svc], who="python")["requests"]], [other])

        self.ask("from a harness", headers={"User-Agent": "opencode/1.19.7"})
        self.ask("from nowhere", headers={})
        others = monitor.gather([self.svc], who="other")
        self.assertEqual([r["asked"] for r in others["requests"]], ["from nowhere", "a script"])               # what is known of each stays with it
        self.assertEqual({w["id"] for w in others["whos"] if w.get("other")}, {"python", "unknown"})

        key = monitor.gather([self.svc], first)["from"]["key"]
        self.assertEqual(monitor.name_client([self.svc], {"key": key, "client": "name:Kitchen tablet"})[0], 200)
        self.assertEqual(ids()["a tide clock"], "name:Kitchen tablet")                                         # the owner's word goes first
        self.assertIn({"id": "name:Kitchen tablet", "name": "Kitchen tablet", "kind": "named"}, monitor.gather([self.svc])["whos"])
        self.svc = self.start()                                                                                # kept over a restart, with the same key
        self.assertEqual(ids()["a tide clock"], "name:Kitchen tablet")
        self.assertEqual(monitor.gather([self.svc], self._from("192.0.2.57", "after the restart"))["who"]["name"], "Kitchen tablet")
        self.assertEqual(monitor.name_client([self.svc], {"key": key, "client": None}), (200, {"client": None}))
        self.assertEqual(ids()["a tide clock"], "open-webui")                                                  # taken back: what the words showed
        for bad in ({}, {"key": key}, {"key": "x", "client": "pi"}, {"key": key, "client": "nobody"}):
            self.assertEqual(monitor.name_client([self.svc], bad)[0], 400)
        monitor.name_client([self.svc], {"key": key, "client": "librechat"})
        self.svc.request_log.clear()                                                                           # forgets what the words showed, not what the owner said
        self.assertEqual(set(self.svc.request_log.called.values()), {("librechat", "hand")})
        self.assertFalse([f for f in os.listdir(os.path.dirname(self.path)) if b"192.0.2.57" in open(os.path.join(os.path.dirname(self.path), f), "rb").read()])

    def test_who_asked_of_requests_from_before_it_was_kept_comes_from_their_text(self):
        old = self.ask("older", system="You are Claude Code, Anthropic's official CLI for Claude.")
        self.ask("nobody says")
        log = self.svc.request_log
        with log._db() as db:
            db.execute("UPDATE requests SET summary = json_remove(summary, '$.who'), doc = doc")
            for ident, doc in db.execute("SELECT id, doc FROM requests").fetchall():
                db.execute("UPDATE requests SET doc = ? WHERE id = ?", (zlib.compress(json.dumps({k: v for k, v in json.loads(zlib.decompress(doc)).items() if k != "who"}).encode()), ident))
            before = db.execute("SELECT * FROM requests").fetchall()
        self.svc = self.start()
        self.ask("new")                                                             # the older ones are read before the first is written
        self.assertEqual([r["asked"] for r in monitor.gather([self.svc], who="claude-code")["requests"]], ["older"])
        self.assertEqual([r["asked"] for r in monitor.gather([self.svc], who="unknown")["requests"]], ["new", "nobody says"])
        self.assertEqual(monitor.gather([self.svc], old["id"])["who"]["id"], "claude-code")
        with self.svc.request_log._db() as db:                                      # and stay as they were
            self.assertEqual(db.execute("SELECT * FROM requests WHERE json_extract(summary, '$.asked') != 'new'").fetchall(), before)

    def test_a_list_goes_on_where_the_last_page_ended(self):
        for i in range(7):
            self.ask(f"q{i}")
        seen, before, more = [], float("inf"), True
        while more:
            got = monitor.gather([self.svc], limit=3, before=before)
            seen, before, more = seen + [r["asked"] for r in got["requests"]], got["requests"][-1]["started_at"], got["more"]
        self.assertEqual(seen, [f"q{i}" for i in reversed(range(7))])

    def test_older_than_a_week_goes_and_not_before(self):
        import time
        rec = self.ask("old")
        for days, there in ((6.9, True), (7.1, False)):
            self.now, self.svc.request_log.pruned = time.time() + days * 86400, 0.0
            self.ask("new")
            self.assertEqual(monitor.gather([self.svc], rec["id"]) is not None and self.svc.request_log.get(rec["id"]) is not None, there)

    def test_a_disk_that_fails_costs_no_reply(self):
        self.svc.request_log._db = lambda: (_ for _ in ()).throw(OSError("disk full"))
        import contextlib
        import io
        with contextlib.redirect_stderr(io.StringIO()) as err:
            rec = self.ask("still answered")
        self.assertIn("not kept", err.getvalue())
        self.assertEqual(rec["state"], "completed")


class OverHttp(unittest.TestCase):
    def test_a_chat_is_kept_with_the_engines_own_account(self):
        import json
        import urllib.request
        from pathlib import Path

        from serve.engine.mock import MockEngine
        from serve.frontend import ChatTemplate
        from serve.handler import serve
        from serve.service import Service
        from serve.util.text import ByteTokenizer
        tok, root = ByteTokenizer(), Path(__file__).resolve().parents[2]
        with tempfile.TemporaryDirectory() as tmp:
            svc = Service(MockEngine(tok, "ok then", max_context=4096), tok, ChatTemplate.from_file(root / "serve/chat_template.jinja"))
            svc.request_log = RequestLog(os.path.join(tmp, "requests.sqlite"))
            httpd = serve(svc, port=0)
            self.addCleanup(httpd.server_close)
            self.addCleanup(httpd.shutdown)
            base = f"http://127.0.0.1:{httpd.server_address[1]}"

            def get(path):
                with urllib.request.urlopen(base + path, timeout=20) as r:
                    return json.load(r)
            for stream in (False, True):
                body = {"messages": [{"role": "user", "content": f"hi {stream}"}], "stream": stream, "max_tokens": 50}
                with urllib.request.urlopen(urllib.request.Request(base + "/v1/chat/completions", json.dumps(body).encode(), {"Content-Type": "application/json"}), timeout=20) as r:
                    r.read()
            for _ in range(100):
                if len(svc.monitor.records) == 2 and all(r["_saved"] for r in list(svc.monitor.records)):
                    break
                __import__("time").sleep(0.02)
            rows = get("/api/monitor?limit=1&find=HI&kind=chat")
            self.assertEqual((len(rows["requests"]), rows["more"], rows["requests"][0]["asked"]), (1, True, "hi True"))
            for row in get("/api/monitor")["requests"]:
                got = get(f"/api/monitor?id={row['id']}")
                self.assertEqual((got["output"], got["engine"]["path"], got["state"]), ("ok then", "/v1/chat/completions", "completed"))
                self.assertIn(got["engine"]["finish"], ("stop", "length"))
                self.assertGreater(got["engine"]["output_tokens"], 0)


if __name__ == "__main__":
    unittest.main()
