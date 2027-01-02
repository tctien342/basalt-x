"""Comparisons on the server (serve/compare, serve/api/comparisons.py): the queue, the answers beside requests, what a restart leaves, the live events and the mending. The engine is the
fake one of test_parallel (_fake_batch.py) where slots matter, and a scripted server elsewhere."""
import http.client
import http.server
import json
import os
import shutil
import tempfile
import threading
import time
import types
import unittest

from serve.api import comparisons as api
from serve.background import Background
from serve.compare import center as centers
from serve.compare import patch as patches
from serve.compare.center import Center
from serve.compare.store import Store
from serve.engine.lora import Variant
from serve.tests.test_background import LONG, Held

def change(old, new):
    return f"<<<<<<< SEARCH\n{old}\n=======\n{new}\n>>>>>>> REPLACE\n"


HTML = "```html\n<!doctype html><p>{}</p>\n```"


def variant(name, **kw):
    return Variant(name, kw.pop("adapters", ()), False, False, 0, (), kw.pop("refused", None), **kw)


class Script(http.server.BaseHTTPRequestHandler):
    """The chat route, answering with what `server.say(body)` gives: (thinking, text, finish), a status, or an exception to break off with."""
    protocol_version = "HTTP/1.1"

    def do_POST(self):
        body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
        call = self.server.hub.of(self.headers.get("x-basalt-background"), self.server.svc)
        if "response_format" in body:           # the keywords: w1 to w5 are of the first round
            self.server.worded.append(body)
            said = self.server.words(body)
        else:
            self.server.asked.append(body)
            said = self.server.say(body)
        if isinstance(said, int):
            data = json.dumps({"error": {"message": f"no, {said}"}}).encode()
            self.send_response(said)
            self.send_header("Content-Length", str(len(data)))
            self.end_headers()
            return self.wfile.write(data)
        thinking, text, finish = said
        self.send_response(200)
        self.send_header("Content-Type", "text/event-stream")
        self.end_headers()
        self.close_connection = True

        def put(delta, **more):
            self.wfile.write(b"data: " + json.dumps({"choices": [{"delta": delta, "finish_reason": more.pop("finish", None)}], **more}).encode() + b"\n\n")
            self.wfile.flush()
        try:
            for kind, whole in (("reasoning_content", thinking), ("content", text)):
                for i in range(0, len(whole), 4):
                    if call is not None:
                        while call.waits():
                            time.sleep(0.01)
                    if "response_format" not in body and not self.server.gate.wait(10) or call is not None and call.cancel.is_set():
                        return
                    put({kind: whole[i:i + 4]})
                    time.sleep(self.server.pace)
            if finish == "broken":
                return
            put({}, finish=finish)
            self.wfile.write(b"data: " + json.dumps({"choices": [], "usage": {"prompt_tokens": 7, "completion_tokens": len(thinking) + len(text), "completion_tokens_details": {"reasoning_tokens": len(thinking)}}}).encode() + b"\n\ndata: [DONE]\n\n")
        except OSError:
            pass

    def log_message(self, *_):
        pass


class Scripted(unittest.TestCase):
    slots = 4

    def setUp(self):
        self.tmp = tempfile.mkdtemp()
        self.addCleanup(shutil.rmtree, self.tmp, True)
        self.hub, self.names = Background(), {n: variant(n, defaults=(("temperature", 0.6), ("reasoning_effort", "low"))) for n in ("a", "b", "c")}
        self.svc = types.SimpleNamespace(model="flash", background=self.hub, variants=lambda: self.names, decision_aliases=lambda: {}, engine=types.SimpleNamespace(can_hold=True, slots_for=lambda _: list(range(self.slots))))
        self.httpd = http.server.ThreadingHTTPServer(("127.0.0.1", 0), Script)
        self.httpd.hub, self.httpd.svc, self.httpd.asked, self.httpd.worded, self.httpd.gate, self.httpd.pace = self.hub, self.svc, [], [], threading.Event(), 0.0
        self.httpd.gate.set()
        self.httpd.say = lambda body: ("hm", "answer of " + body["model"], "stop")
        self.httpd.words = lambda body: ("", json.dumps({"variants": [[f"w{r * 5 + i + 1}" for i in range(5)] for r in range(3)]}), "stop")
        threading.Thread(target=self.httpd.serve_forever, daemon=True).start()
        self.addCleanup(self.httpd.server_close)
        self.addCleanup(self.httpd.shutdown)
        self.checked, self.closed = [], False
        self.router = types.SimpleNamespace(takes_none=lambda: self.closed)
        for name, value in (("AGAIN_S", 0.05), ("LOOK_S", 0.02), ("TELL_S", 0.001)):
            old = getattr(centers, name)
            setattr(centers, name, value)
            self.addCleanup(setattr, centers, name, old)
        self.center = None
        self.boot()
        self.addCleanup(lambda: self.center.close())

    def check(self, text, kind, finish, stop):
        """Sound unless it says so."""
        self.checked.append(text)
        faulty = "faulty" in text
        return {"sound": None if "webgl" in text else not faulty, "browser": True, "errors": [{"kind": "script", "text": "x is not defined", "line": 2, "source": "x()"}] if faulty else [], "gaps": ["WebGL"] if "webgl" in text else [], "notes": []}

    def boot(self, start=True):
        if self.center is not None:
            self.center.close()
        self.center = Center(Store(self.tmp), self.svc, self.router, "127.0.0.1", self.httpd.server_address[1], check=self.check)
        if start:
            self.center.start()

    def add(self, *aliases, **spec):
        return self.center.add([{"prompt": "Tiếng Việt\nplease", "aliases": [{"model": m} for m in aliases or ("a", "b")], **spec}], True)[0]

    def until(self, what, seconds=10.0):
        end = time.time() + seconds
        while not (got := what()):
            self.assertLess(time.time(), end, [(r["id"], r["state"], r["why"], r["counts"]) for r in self.center.rows()["comparisons"]])
            time.sleep(0.005)
        return got

    def over(self, ident):
        return self.until(lambda: (c := self.center.get(ident))["state"] in ("done", "stopped") and c)

    def states(self, ident):
        return [a["state"] for a in self.center.get(ident)["answers"]]


class Asking(Scripted):
    def test_what_is_sent_and_kept(self):
        ident = self.add("a", "b", repeats=2, instruction="Short.", title="Tea", by={"who": "agent", "chat": "c-1"})
        got = self.over(ident)
        self.assertEqual([(a["n"], a["column"], a["repeat"], a["state"], a["text"], a["thinking"], a["finish"]) for a in got["answers"]],
                         [(0, 0, 1, "done", "answer of a", "hm", "stop"), (1, 1, 1, "done", "answer of b", "hm", "stop"), (2, 0, 2, "done", "answer of a", "hm", "stop"), (3, 1, 2, "done", "answer of b", "hm", "stop")])
        self.assertEqual(got["answers"][0]["figures"], {"tokens": 13, "thinking_tokens": 2, "answer_tokens": 11, "prompt_tokens": 7})
        self.assertEqual(got["answers"][0]["total"], {"tokens": 13, "thinking_tokens": 2, "answer_tokens": 11})
        body = next(b for b in self.httpd.asked if b["model"] == "a" and "w1," in b["messages"][0]["content"])
        self.assertEqual((body["messages"], body["temperature"], body["reasoning_effort"], body["tool_choice"]), ([{"role": "user", "content": "Tiếng Việt\nplease\n\nShort.\n\nDetails to work into it: w1, w2, w3, w4, w5"}], 0.6, "low", "none"))
        self.assertEqual(sorted((b["model"], b["messages"][0]["content"].rsplit(": ", 1)[1]) for b in self.httpd.asked), [(m, w) for m in "ab" for w in ("w1, w2, w3, w4, w5", "w6, w7, w8, w9, w10")])
        self.assertEqual((got["keywords"], [(b["model"], b["reasoning_effort"]) for b in self.httpd.worded], any("seed" in b for b in self.httpd.asked)), ([["w1", "w2", "w3", "w4", "w5"], ["w6", "w7", "w8", "w9", "w10"]], [("flash", "none")], False))
        self.assertEqual((got["title"], got["by"], got["base"], got["asked"]["retries"], got["columns"][0]["was"]["defaults"]["temperature"]), ("Tea", {"who": "agent", "chat": "c-1"}, "flash", 0, 0.6))
        self.boot()
        again = self.center.get(ident)
        self.assertEqual({k: v for k, v in again.items() if k != "seq"}, {k: v for k, v in got.items() if k != "seq"})

    def test_keywords_that_come_twice_are_asked_for_again(self):
        good, turns = self.httpd.words, []
        self.httpd.words = lambda body: (turns.append(1), ("", json.dumps({"variants": [["Tea", "tea", " tea ", "a", "b", "c", "a"]]}), "stop") if len(turns) < 2 else good(body))[1]
        got = self.over(self.add("a", "b"))
        self.assertEqual(([a["state"] for a in got["answers"]], len(turns), got["keywords"]), (["done", "done"], 2, [["w1", "w2", "w3", "w4", "w5"]]))

    def test_the_settings_of_the_moment_it_was_added_count(self):
        self.center.pause(True)
        ident = self.add("a", "b", temperature=0)
        self.names["a"] = variant("a", defaults=(("missed_q2", "off"), ("reasoning_effort", "high"), ("temperature", 0.1)))
        del self.names["b"]
        self.center.pause(False)
        a, b = self.over(ident)["answers"]
        self.assertEqual((a["changed"], b["state"], b["why"], b["error"]), (["defaults"], "failed", "engine", "b: this server has no such alias"))
        self.assertEqual([(x["temperature"], x["reasoning_effort"]) for x in self.httpd.asked], [(0, "low")])

    def test_what_is_refused(self):
        for spec, field in (({"prompt": " "}, "prompt"), ({"aliases": [{"model": "a"}]}, "aliases"), ({"aliases": [{"model": "a"}, {"model": "zz"}]}, "aliases"), ({"repeats": 4}, "repeats"), ({"kind": "pdf"}, "kind"),
                            ({"retries": 6}, "retries"), ({"files": [{"type": "image_url", "image_url": {"url": "https://x.example/a.png"}}]}, "files"), ({"more": 1}, "more"), ({"by": {"who": "x"}}, "by"), ({"temperature": "hot"}, "temperature")):
            with self.assertRaises(centers.Invalid) as got:
                self.center.add([{"prompt": "p", "aliases": [{"model": "a"}, {"model": "b"}], **spec}], True)
            self.assertEqual(list(got.exception.errors), [field], spec)
        with self.assertRaises(centers.Invalid) as got:
            self.center.add([{"prompt": "p", "aliases": [{"model": "a"}, {"model": "b"}]}, {"prompt": ""}], False)
        self.assertEqual(sorted(got.exception.errors), ["1.aliases", "1.prompt"])
        self.assertEqual(self.center.rows()["comparisons"], [])

    def test_files_are_kept_as_long_as_it_is_and_can_be_used_again(self):
        picture = {"type": "image_url", "image_url": {"url": "data:image/png;base64,aGk="}, "filename": "../a.png"}
        first = self.add(files=[picture, {"type": "file", "file": {"filename": "m.txt", "file_data": "data:text/plain;base64,dGVh"}}])
        got = self.over(first)
        self.assertEqual(got["asked"]["files"], [{"name": "a.png", "type": "image/png", "size": 2, "file": 0}, {"name": "m.txt", "type": "text/plain", "size": 3, "file": 1}])
        content = self.httpd.asked[0]["messages"][0]["content"]
        self.assertEqual([p["type"] for p in content] + [content[0]["image_url"]["url"]], ["image_url", "file", "text", "data:image/png;base64,aGk="])
        second = self.add(files=[{"type": "kept", "from": first, "file": 0}])
        self.over(second)
        self.center.delete(first)
        self.assertEqual((self.center.file(second, 0), os.listdir(os.path.join(self.tmp, "comparison-files"))), (b"hi", [second]))
        self.assertRaises(KeyError, self.center.file, first, 0)

    def test_an_engine_that_fails_is_asked_again_and_a_refusal_is_not(self):
        times = {"a": 0, "b": 0, "c": 0}

        def say(body):
            times[body["model"]] += 1
            return {"a": ("", "half", "broken") if times["a"] < 3 else ("", "whole", "stop"), "b": 400, "c": 503}[body["model"]]
        self.httpd.say = say
        a, b, c = self.over(self.add("a", "b", "c"))["answers"]
        self.assertEqual((a["state"], a["text"], a["anew"]["why"], a["anew"]["times"], a["figures"]["tokens"]), ("done", "whole", "dropped", 2, 5))
        self.assertEqual((b["state"], b["why"], b["error"], times["b"]), ("failed", "engine", "no, 400", 1))
        self.assertEqual((c["state"], c["error"], times["c"], c["anew"]), ("failed", "The engine did not answer: no, 503", 3, None))

    def test_one_after_another(self):
        most, now, lock = [0], [0], threading.Lock()

        def say(body):
            with lock:
                now[0] += 1
                most[0] = max(most[0], now[0])
            time.sleep(0.05)
            with lock:
                now[0] -= 1
            return "", "x", "stop"
        self.httpd.say = say
        self.over(self.add("a", "b", "c", order="one"))
        self.assertEqual(most[0], 1)
        self.assertEqual([b["model"] for b in self.httpd.asked], ["a", "b", "c"])


class Queue(Scripted):
    def test_in_order_one_at_a_time_and_a_failed_one_stops_nothing(self):
        self.httpd.say = lambda body: 400 if "bad" in body["messages"][0]["content"] else ("", body["messages"][0]["content"], "stop")
        self.httpd.gate.clear()
        ids = self.center.add([{"prompt": p, "aliases": [{"model": "a"}, {"model": "b"}]} for p in ("one", "bad", "three")], False)
        self.until(lambda: self.center.line()["running"])
        line = self.center.line()
        self.assertEqual((line["running"]["id"], [(r["id"], r["state"], r["why"], r["place"]) for r in line["waiting"]]), (ids[0], [(ids[1], "queued", "queue", 1), (ids[2], "queued", "queue", 2)]))
        self.httpd.gate.set()
        got = [self.over(i) for i in ids]
        self.assertEqual([[a["state"] for a in c["answers"]] for c in got], [["done"] * 2, ["failed"] * 2, ["done"] * 2])
        self.assertLessEqual(got[0]["ended"], got[1]["started"])
        self.assertLessEqual(got[1]["ended"], got[2]["started"])
        self.assertEqual([r["error"] for r in self.center.rows(ids)["comparisons"]], [None, "no, 400", None])

    def test_places_moves_and_the_pause_live_over_a_restart(self):
        self.center.pause(True)
        ids = self.center.add([{"prompt": str(i), "aliases": [{"model": "a"}, {"model": "b"}]} for i in range(4)], False)
        self.center.move(ids[3], "first")
        self.center.move(ids[0], "down")
        self.center.move(ids[0], before=ids[1])
        self.center.stop(ids[2])
        order = [ids[3], ids[0], ids[1]]
        self.assertEqual([r["id"] for r in self.center.line()["waiting"]], order)
        self.boot()
        time.sleep(0.1)
        line = self.center.line()
        self.assertEqual((line["paused"], line["running"], [(r["id"], r["place"], r["why"]) for r in line["waiting"]], self.httpd.asked), (True, None, [(i, n + 1, "hand") for n, i in enumerate(order)], []))
        self.center.pause(False)
        got = [self.over(i)["ended"] for i in order]
        self.assertEqual((got, self.center.get(ids[2])["state"]), (sorted(got), "stopped"))

    def test_a_hundred_may_wait(self):
        self.center.pause(True)
        spec = {"prompt": "p", "aliases": [{"model": "a"}, {"model": "b"}]}
        self.center.add([spec] * 99, False)
        with self.assertRaises(centers.Conflict):
            self.center.add([spec] * 2, False)
        self.center.add([spec], True)
        self.assertEqual(len(self.center.line()["waiting"]), 100)

    def test_skip(self):
        self.httpd.pace = 0.01
        self.httpd.say = lambda body: ("", body["messages"][0]["content"].split("\n")[0] * 30, "stop")
        first, second = self.center.add([{"prompt": p, "aliases": [{"model": "a"}, {"model": "b"}]} for p in ("one", "two")], False)
        self.until(lambda: all(a["text"] for a in self.center.get(first)["answers"]))
        self.center.skip()
        self.assertEqual((self.center.line()["running"]["id"], self.center.get(first)["place"]), (second, 1))
        got, other = self.over(first), self.over(second)
        self.assertGreater(got["ended"], other["ended"])
        self.assertEqual([(a["anew"]["why"], a["text"]) for a in got["answers"]], [("skipped", "one" * 30)] * 2)
        self.assertRaises(centers.Conflict, self.center.skip)

    def test_one_of_another_model_waits_and_lets_the_others_by(self):
        self.center.pause(True)
        old = self.add()
        self.center.close()
        self.svc.model = "other"
        self.boot()
        new = self.add()
        self.center.pause(False)
        self.over(new)
        row = self.center.rows([old])["comparisons"][0]
        self.assertEqual((row["state"], row["why"], row["place"]), ("queued", "model", 1))
        self.svc.model = "flash"
        self.boot()
        self.over(old)

    def test_a_server_that_takes_no_requests_is_waited_for(self):
        self.closed = True
        ident = self.add()
        time.sleep(0.1)
        self.assertEqual((self.center.get(ident)["state"], self.center.get(ident)["why"], self.httpd.asked), ("queued", "engine", []))
        self.closed = False
        self.assertEqual(self.states(self.over(ident)["id"]), ["done", "done"])

    def test_the_list_and_its_search(self):
        self.center.pause(True)
        ids = self.center.add([{"prompt": p, "aliases": [{"model": "a"}, {"model": "b"}]} for p in ("Tiếng Việt đẹp", "100% tea", "a_b")], False)
        self.center.set(ids[2], {"title": "Renamed"})
        find = lambda **kw: [r["id"] for r in self.center.rows(None, **kw)["comparisons"]]      # noqa: E731
        self.assertEqual([find(), find(find="tieng viet dep"), find(find="100%"), find(find="%"), find(find="RENAMED"), find(find="zz")], [ids[::-1], [ids[0]], [ids[1]], [ids[1]], [ids[2]], []])
        self.assertEqual([r["temperature"] for r in self.center.rows([ids[0], self.center.add([{"prompt": "p", "aliases": [{"model": "a"}] * 2, "temperature": 0}], True)[0]])["comparisons"]], [None, 0])
        self.center.delete(self.center.rows(None, limit=1)["comparisons"][0]["id"])
        page = self.center.rows(None, limit=2)
        self.assertEqual(([r["id"] for r in page["comparisons"]], find(before=int(page["next"]))), (ids[:0:-1], [ids[0]]))
        self.assertEqual([r["id"] for r in self.center.rows([ids[1], "0" * 12, ids[0]])["comparisons"]], [ids[1], ids[0]])


class Standing(Scripted):
    """Pauses, stops, restarts."""

    def slow(self, text="word " * 40):
        self.httpd.pace, self.httpd.say = 0.01, lambda body: ("hm", text, "stop")
        ident = self.add()
        self.until(lambda: all(a["text"] for a in self.center.get(ident)["answers"]))
        return ident

    def test_a_restart_keeps_whole_answers_and_asks_a_cut_one_anew(self):
        self.httpd.pace, self.httpd.say = 0.01, lambda body: ("", "short" if body["model"] == "a" else "word " * 60, "stop")
        ident = self.add()
        self.until(lambda: self.states(ident)[0] == "done" and self.center.get(ident)["answers"][1]["text"])
        self.boot(start=False)
        a, b = self.center.get(ident)["answers"]
        self.assertEqual((a["state"], a["anew"], b["state"], b["text"], b["anew"]["why"]), ("done", None, "waiting", "", "restart"))
        self.center.start()
        a, b = self.over(ident)["answers"]
        self.assertEqual((a["text"], b["text"], b["figures"]["tokens"], sorted(x["model"] for x in self.httpd.asked)), ("short", "word " * 60, 300, ["a", "b", "b"]))

    def test_paused_by_hand_stays_so_over_a_restart(self):
        ident = self.slow()
        self.center.pause(True, ident)
        self.until(lambda: self.states(ident) == ["paused"] * 2)
        got = self.center.get(ident)
        self.assertEqual((got["state"], got["why"], {a["why"] for a in got["answers"]}), ("paused", "hand", {"hand"}))
        time.sleep(0.1)                                 # what was under way has come
        before = [a["text"] for a in self.center.get(ident)["answers"]]
        time.sleep(0.1)
        self.assertEqual([a["text"] for a in self.center.get(ident)["answers"]], before)
        self.boot()
        time.sleep(0.1)
        self.assertEqual((self.center.get(ident)["state"], len(self.httpd.asked)), ("paused", 2))
        self.center.pause(False, ident)
        self.assertEqual([a["anew"]["why"] for a in self.over(ident)["answers"]], ["restart"] * 2)

    def test_pause_and_go_on_without_a_restart_loses_nothing(self):
        ident = self.slow()
        self.center.pause(True)
        time.sleep(0.1)
        self.center.pause(False)
        self.assertEqual([(a["text"], a["anew"]) for a in self.over(ident)["answers"]], [("word " * 40, None)] * 2)

    def test_a_dropped_call_is_asked_anew(self):
        ident = self.slow()
        self.hub.drop_all()
        got = self.over(ident)
        self.assertEqual([(a["text"], a["anew"]["why"], a["figures"]["tokens"]) for a in got["answers"]], [("word " * 40, "dropped", 202)] * 2)

    def test_pause_for_requests(self):
        self.httpd.pace, self.httpd.say = 0.01, lambda body: ("", "word " * 40, "stop")
        self.center.set_all({"when_busy": "pause"})
        ident = self.add(when_busy="share")             # of an older page: without effect
        self.until(lambda: all(a["text"] for a in self.center.get(ident)["answers"]))
        self.hub.begin(self.svc)
        self.until(lambda: self.center.get(ident)["state"] == "paused")
        self.assertEqual((self.center.get(ident)["why"], self.states(ident)), ("request", ["paused"] * 2))
        self.center.set_all({"when_busy": "share"})
        self.until(lambda: self.center.get(ident)["state"] == "running")
        self.hub.end()
        self.assertEqual([a["text"] for a in self.over(ident)["answers"]], ["word " * 40] * 2)

    def test_the_setting_for_all(self):
        svc, told = types.SimpleNamespace(comparisons=self.center), []
        setting = lambda **body: api.post(types.SimpleNamespace(comparisons=self.center), "/v1/comparisons/setting", body)      # noqa: E731
        ten, first = {"unit": "percent", "value": 10}, {"when_busy": "share", "limit": None, "can_limit": False, "why_not": "The engine has not started yet"}
        self.assertEqual(api.get(svc, "/v1/comparisons/setting", {}), (200, first))
        self.assertEqual(self.center.line()["setting"], first)
        self.assertEqual((setting(limit=ten)[0], setting(limit=ten)[1]["error"]["message"], setting(limit=None)[0]), (409, first["why_not"], 200))
        self.svc.engine.info = {"hold": 1}
        self.assertEqual(setting(limit=ten)[1]["error"]["message"], "This engine cannot hold comparisons to a limit")
        self.svc.engine.info, self.svc.engine.set_command = {"aside": 1}, lambda line, timeout: told.append(line)
        good = {"when_busy": "share", "limit": ten, "can_limit": True, "why_not": None}
        self.assertEqual((setting(limit=ten), self.hub.limit, told), ((200, good), ten, ["SET aside-share 10"]))
        for limit in (10, {}, {"unit": "percent"}, {"unit": [], "value": 1}, {"unit": "hours", "value": 1}, {**ten, "x": 1}, *({"unit": u, "value": v} for u, v in (("percent", 0), ("percent", 51), ("percent", 9.5), ("percent", True), ("tokens", 1001), ("tokens", "9")))):
            status, body = setting(when_busy="pause", limit=limit)
            self.assertEqual((status, list(body["error"]["fields"])), (400, ["limit"]), limit)
        self.assertEqual([list(setting(**b)[1]["error"]["fields"]) for b in ({"when_busy": "x"}, {"when_busy": None}, {"other": 1})], [["when_busy"], ["when_busy"], ["other"]])
        self.assertEqual(self.center.line()["setting"], good)               # nothing of a wrong one is taken
        self.assertEqual(setting(when_busy="pause"), (200, {**good, "when_busy": "pause"}))
        self.assertEqual((self.hub.limit, told[1:]), (None, ["SET aside-share 0", "SET aside-tokens 0"]))       # it counts with share only
        self.boot()                                                         # kept
        self.assertEqual(self.center.shown_setting(), {**good, "when_busy": "pause"})
        setting(when_busy="share", limit={"unit": "tokens", "value": 1000})
        self.boot()
        self.assertEqual((self.hub.limit, told[-1]), ({"unit": "tokens", "value": 1000}, "SET aside-tokens 1000"))

    def test_an_answer_that_rests_says_so(self):
        self.svc.engine.info, self.svc.engine.set_command = {"aside": 1}, lambda line, timeout: None
        self.center.set_all({"limit": {"unit": "percent", "value": 10}})
        self.httpd.pace, self.httpd.say = 0.02, lambda body: ("", "word " * 40, "stop")
        ident = self.add()
        self.until(lambda: all(a["text"] for a in self.center.get(ident)["answers"]))
        self.hub.begin(self.svc)
        self.hub.read(5000.0)
        c = self.until(lambda: (c := self.center.get(ident))["why"] and c)
        self.assertEqual((c["state"], c["why"], [(a["state"], a["why"]) for a in c["answers"]]), ("running", "limit", [("writing", "limit")] * 2))
        self.hub.end()
        self.until(lambda: self.center.get(ident)["why"] is None)
        self.assertEqual([(a["text"], a["why"]) for a in self.over(ident)["answers"]], [("word " * 40, None)] * 2)

    def test_rows_that_had_their_own_choice(self):
        ident = self.add()
        self.over(ident)
        head, _ = self.center.store.get(ident)
        self.center.store.save({**head, "when_busy": "pause", "asked": {**head["asked"], "when_busy": "pause"}})
        self.boot()
        got = self.center.get(ident)
        self.assertNotIn("when_busy", got)
        self.assertNotIn("when_busy", self.center.rows()["comparisons"][0])
        self.assertEqual(self.over(self.center.add([{k: v for k, v in got["asked"].items() if v is not None}], True)[0])["state"], "done")       # "Run again"

    def test_stop_one_stop_all_again_and_delete(self):
        ident = self.slow()
        self.center.stop(ident, 0)
        a, b = self.center.get(ident)["answers"]
        self.assertTrue(a["state"] == "stopped" and a["text"] and a["figures"]["tokens"] is None and b["state"] == "writing")
        self.assertRaises(centers.Conflict, self.center.stop, ident, 0)
        self.assertRaises(KeyError, self.center.stop, ident, 7)
        self.center.stop(ident)
        self.assertEqual((self.center.get(ident)["state"], self.states(ident), self.center.line()["running"]), ("stopped", ["stopped"] * 2, None))
        self.until(lambda: not self.hub.calls)
        self.httpd.pace = 0
        self.center.again(ident, 1)
        got = self.over(ident)
        self.assertEqual((got["state"], [x["state"] for x in got["answers"]], got["answers"][1]["text"]), ("done", ["stopped", "done"], "word " * 40))
        ident = self.slow()
        self.center.delete(ident)
        self.until(lambda: not self.hub.calls)
        self.assertRaises(KeyError, self.center.get, ident)
        self.assertEqual(self.center.line(), {"paused": False, "setting": self.center.shown_setting(), "running": None, "waiting": []})


class Mending(Scripted):
    def html(self, *texts, **spec):
        """An answer that says these one after the other, beside one that is sound at once."""
        left = list(texts)
        self.httpd.say = lambda body: ("t", HTML.format("fine"), "stop") if body["model"] == "b" else ("t", left.pop(0), "stop")
        return self.over(self.add("a", "b", kind="html", **spec))["answers"]

    def test_mended_at_the_second_try(self):
        one, two = HTML.format("faulty 1"), HTML.format("good")
        a, b = self.html(one, two)
        self.assertEqual((b["state"], b["try"], b["check"]["sound"], b["earlier"], b["total"]["tokens"]), ("done", 1, True, [], len(b["text"]) + 1))
        self.assertEqual((a["state"], a["try"], a["text"], a["check"]["sound"], [(t["try"], t["text"], t["thinking"], t["check"]["sound"], t["figures"]["tokens"]) for t in a["earlier"]]),
                         ("done", 2, two, True, [(1, one, "t", False, len(one) + 1)]))
        self.assertEqual(a["total"], {"tokens": len(one + two) + 2, "thinking_tokens": 2, "answer_tokens": len(one + two)})
        body = next(x for x in self.httpd.asked if len(x["messages"]) == 3)
        self.assertEqual((body["temperature"], body["messages"][1]), (0.6, {"role": "assistant", "content": one}))
        self.assertIn("- x is not defined (line 2: x())", body["messages"][2]["content"])
        self.assertTrue(body["messages"][2]["content"].endswith(patches.HOW))
        self.assertEqual((a["by"], a["patch"], a["places"], a["earlier"][0]["by"]), ("file", "", None, None))       # it gave the whole file
        self.assertEqual(self.center.rows()["comparisons"][0]["checked"], {"at_once": 1, "mended": 1, "faulty": 0, "partly": 0, "no_browser": 0, "retries": 1})

    def test_never_sound_and_no_retries(self):
        a, _ = self.html(*[HTML.format(f"faulty {i}") for i in range(4)], retries=3)
        self.assertEqual((a["state"], a["why"], a["try"], len(a["earlier"]), a["error"], a["text"]), ("failed", "faulty", 4, 3, "Still faulty after 3 retries: x is not defined", HTML.format("faulty 3")))
        a, _ = self.html(HTML.format("faulty"), retries=0)
        self.assertEqual((a["state"], a["try"], a["error"]), ("failed", 1, "Faulty: x is not defined"))

    def test_not_fully_checked_is_no_fault(self):
        a, _ = self.html(HTML.format("faulty webgl").replace("faulty ", ""))
        self.assertEqual((a["state"], a["why"], a["try"], a["check"]["sound"], a["check"]["gaps"]), ("done", None, 1, None, ["WebGL"]))
        self.assertEqual(self.center.rows()["comparisons"][0]["checked"], {"at_once": 1, "mended": 0, "faulty": 0, "partly": 1, "no_browser": 0, "retries": 0})

    def test_a_retry_goes_before_answers_not_begun(self):
        self.slots, seen = 1, []

        def say(body):
            seen.append((body["model"], len(body["messages"])))
            return "", HTML.format("faulty" if body["model"] == "a" and len(body["messages"]) == 1 else "good"), "stop"
        self.httpd.say = say
        self.over(self.add("a", "b", "c", kind="html", order="one"))
        self.assertEqual(seen, [("a", 1), ("a", 3), ("b", 1), ("c", 1)])

    def test_a_restart_and_a_drop_between_tries_keep_the_finished_ones(self):
        self.httpd.pace = 0.01
        self.httpd.say = lambda body: ("", HTML.format("faulty" if len(body["messages"]) == 1 else "good" * 40), "stop")
        ident = self.add(kind="html")
        mends = lambda: all(a["try"] == 2 and a["patch"] for a in self.center.get(ident)["answers"])        # noqa: E731
        self.until(mends)
        self.hub.drop_all()
        self.until(lambda: all(a["anew"] for a in self.center.get(ident)["answers"]) and mends())
        self.boot()
        for a in self.over(ident)["answers"]:
            self.assertEqual((a["state"], a["try"], a["earlier"][0]["text"], a["anew"]["why"], a["anew"]["times"]), ("done", 2, HTML.format("faulty"), "restart", 2))
        self.assertEqual(len(self.checked), 4)

    def test_a_stop_while_it_mends_and_while_it_is_checked(self):
        self.httpd.pace = 0.01
        self.httpd.say = lambda body: ("", HTML.format("faulty" if len(body["messages"]) == 1 else "good" * 40), "stop")
        ident = self.add(kind="html")
        self.until(lambda: self.center.get(ident)["answers"][0]["try"] == 2 and self.center.get(ident)["answers"][0]["patch"])
        self.center.stop(ident)
        a = self.center.get(ident)["answers"][0]
        self.assertEqual((a["state"], a["try"], a["earlier"][0]["check"]["sound"], a["total"]), ("stopped", 2, False, None))
        held = threading.Event()
        self.center.check = lambda text, kind, finish, stop: (held.set(), stop.wait(5), self.check(text, kind, finish, stop))[2]
        ident = self.add(kind="html")
        held.wait(5)
        self.until(lambda: "checking" in self.states(ident))
        self.center.stop(ident)
        self.assertEqual(self.states(ident), ["stopped"] * 2)

    def test_a_restart_while_it_is_checked_does_not_ask_again(self):
        held, self.httpd.say = threading.Event(), lambda body: ("", HTML.format("good"), "stop")
        self.center.check = lambda text, kind, finish, stop: (held.wait(5), self.check(text, kind, finish, stop))[1]
        ident = self.add(kind="html")
        self.until(lambda: self.states(ident) == ["checking"] * 2)
        self.boot()
        held.set()
        self.assertEqual(([a["state"] for a in self.over(ident)["answers"]], len(self.httpd.asked)), (["done"] * 2, 2))


class Patching(Scripted):
    """A retry that is asked for changes. `says`: what alias a gives, one after the other; b is sound at once."""
    PAGE = "<!doctype html>\n<p>faulty</p>\n<b>x</b>"

    def mended(self, *says, first=None, **spec):
        left = [first or f"Here:\n```html\n{self.PAGE}\n```\nEnjoy.", *says]
        self.httpd.say = lambda body: ("", HTML.format("fine"), "stop") if body["model"] == "b" else s if isinstance(s := left.pop(0), tuple) else ("t", s, "stop")
        a = self.over(self.add("a", "b", kind="html", **spec))["answers"][0]
        self.asked = [b for b in self.httpd.asked if b["model"] == "a"]
        return a

    def test_the_whole_file_is_what_is_kept_and_checked(self):
        wrote = "Two changes.\n" + change("faulty", "good") + change("<b>x", "<b>y")
        a = self.mended(wrote)
        whole = "```html\n<!doctype html>\n<p>good</p>\n<b>y</b>\n```"
        self.assertEqual((a["state"], a["try"], a["by"], a["places"], a["patch"], a["text"], a["check"]["sound"]), ("done", 2, "patch", 2, wrote, whole, True))
        self.assertIn(whole, self.checked)
        self.assertEqual((a["figures"]["answer_tokens"], a["total"]["tokens"]), (len(wrote), len(wrote) + len(a["earlier"][0]["text"]) + 2))
        self.boot()
        self.assertEqual(self.center.get(self.center.rows()["comparisons"][0]["id"])["answers"][0], a)

    def test_a_patch_that_cannot_be_used_is_asked_for_as_a_file_in_the_same_try(self):
        for wrote in (change("nowhere", "x"), "I am sorry.", ("t", change("faulty", "good"), "length")):
            self.httpd.asked.clear()
            a = self.mended(wrote, HTML.format("good"))
            raw = wrote if isinstance(wrote, str) else wrote[1]
            self.assertEqual((a["state"], a["try"], a["by"], a["places"], a["patch"], a["text"], a["thinking"]), ("done", 2, "file", None, raw, HTML.format("good"), "t\n\nt"))
            self.assertEqual(a["figures"], {"tokens": len(raw + HTML.format("good")) + 2, "thinking_tokens": 2, "answer_tokens": len(raw + HTML.format("good")), "prompt_tokens": 14})
            self.assertEqual([b["messages"][-1]["content"].endswith("whole corrected file.") for b in self.asked], [False, False, True])
            self.assertEqual(self.asked[2]["messages"][:2], self.asked[1]["messages"][:2])

    def test_what_fits_is_kept_when_that_mends_it(self):
        wrote = change("faulty", "good") + change("nowhere", "x") + change("<b>x", "<b>y")
        a = self.mended(wrote)
        self.assertEqual((a["state"], a["try"], a["by"], a["places"], a["left_out"], a["text"], len(self.asked)), ("done", 2, "patch", 2, 1, "```html\n<!doctype html>\n<p>good</p>\n<b>y</b>\n```", 2))
        self.assertIn("change nothing else", self.asked[1]["messages"][-1]["content"])
        self.httpd.asked.clear()                        # not fully checked is no fault
        self.assertEqual([self.mended(change("faulty", "webgl") + change("nowhere", "x"))[k] for k in ("state", "by", "left_out")], ["done", "patch", 1])

    def test_still_faulty_with_something_left_out_the_whole_file_is_asked_for_in_the_same_try(self):
        wrote = change("nowhere", "x") + change("<b>x", "<b>y")
        a = self.mended(wrote, HTML.format("good"))
        self.assertEqual((a["state"], a["try"], a["by"], a["places"], a["left_out"], a["patch"], a["text"], a["thinking"]), ("done", 2, "file", None, None, wrote, HTML.format("good"), "t\n\nt"))
        self.assertEqual(a["figures"], {"tokens": len(wrote + HTML.format("good")) + 2, "thinking_tokens": 2, "answer_tokens": len(wrote + HTML.format("good")), "prompt_tokens": 14})
        self.assertEqual([b["messages"][-1]["content"].endswith("whole corrected file.") for b in self.asked], [False, False, True])
        self.assertEqual((self.asked[2]["messages"][:2], len(a["earlier"])), (self.asked[1]["messages"][:2], 1))      # of the file before the patch
        self.httpd.asked.clear()                        # and when that is faulty too, the next try works on it
        a = self.mended(wrote, HTML.format("more faulty"), change("more faulty", "good"))
        self.assertEqual([(t["by"], t["left_out"]) for t in (*a["earlier"], a)], [(None, None), ("file", None), ("patch", 0)])

    def test_a_restart_before_the_whole_file_is_asked_for(self):
        wrote, whole = change("nowhere", "x") + change("<b>x", "<b>y"), threading.Event()
        self.httpd.say = lambda body: ("", f"```html\n{self.PAGE}\n```", "stop") if len(body["messages"]) == 1 else ("t", HTML.format("good"), "stop") if body["messages"][-1]["content"].endswith("whole corrected file.") else (whole.set(), ("t", wrote, "stop"))[1]
        check = self.center.check
        self.center.check = lambda *args: (self.center.pause(True) if whole.is_set() else None, check(*args))[1]     # paused once the patch is there
        ident = self.add("a", "b", kind="html", order="one")
        a = self.until(lambda: (a := self.center.get(ident)["answers"][0])["by"] == "file" and a)
        self.assertEqual((a["state"], a["text"], a["patch"], a["figures"]["tokens"]), ("waiting", "", wrote, len(wrote) + 1))
        self.boot()
        self.center.pause(False)
        a = self.over(ident)["answers"][0]
        self.assertEqual((a["state"], a["by"], a["patch"], a["figures"]["tokens"]), ("done", "file", wrote, len(wrote + HTML.format("good")) + 2))

    def test_a_patch_that_breaks_it_further_is_what_the_next_one_works_on(self):
        a = self.mended(change("<p>faulty</p>", "<p>more faulty</p>"), change("more faulty", "good"))
        self.assertEqual((a["try"], a["text"], [t["places"] for t in a["earlier"]]), (3, "```html\n<!doctype html>\n<p>good</p>\n<b>x</b>\n```", [None, 1]))
        self.assertEqual(self.asked[2]["messages"][1]["content"], "```html\n<!doctype html>\n<p>more faulty</p>\n<b>x</b>\n```")

    def test_a_file_that_was_cut_or_is_none_is_asked_for_whole(self):
        for kind in ("none", "cut", "empty"):
            self.httpd.asked.clear()
            self.center.check = lambda text, *_: {"sound": "faulty" not in text, "browser": True, "errors": [{"kind": kind, "text": "x", "line": None, "source": None}] if "faulty" in text else [], "gaps": [], "notes": []}
            a = self.mended(HTML.format("good"))
            self.assertEqual((a["by"], a["patch"], len(self.asked), self.asked[1]["messages"][-1]["content"].endswith("whole corrected file.")), ("file", "", 2, True))

    def test_held_cut_and_stopped_in_the_middle(self):
        page = "```html\n<!doctype html><p>faulty</p>\n```"
        self.httpd.say = lambda body: ("t", page if len(body["messages"]) == 1 else HTML.format("good" * 9) if body["messages"][-1]["content"].endswith("whole corrected file.") else change("nowhere" * 9, "x"), "stop")
        self.httpd.pace = 0.01
        ident = self.add("a", "b", kind="html")
        get = lambda: self.center.get(ident)["answers"]      # noqa: E731
        self.until(lambda: all(a["try"] == 2 and a["patch"] for a in get()))
        self.center.pause(True, ident)
        self.until(lambda: self.states(ident) == ["paused"] * 2)
        self.center.pause(False, ident)
        self.until(lambda: all(a["by"] == "file" and "good" in a["text"] for a in get()))
        self.boot(start=False)                          # cut in the second request: the try begins again
        self.assertEqual([(a["try"], a["by"], a["patch"], a["text"], a["thinking"], a["anew"]["why"], a["figures"]["tokens"]) for a in get()], [(2, "patch", "", "", "", "restart", None)] * 2)
        self.center.start()
        self.until(lambda: all(a["patch"] for a in get()))
        self.center.stop(ident, 1)
        a, b = self.over(ident)["answers"]
        self.assertEqual((a["state"], a["figures"]["tokens"], b["state"], b["text"], b["total"], b["earlier"][0]["text"]), ("done", len(change("nowhere" * 9, "x") + HTML.format("good" * 9)) + 2, "stopped", "", None, page))

    def again(self, *says):
        """`says`: what alias a gives when it is asked by hand."""
        left = list(says)
        self.httpd.say = lambda body: s if isinstance(s := left.pop(0), tuple) else ("t", s, "stop")
        self.httpd.asked.clear()

    def test_mended_by_hand_one_try_for_each_call(self):
        a = self.mended(change("faulty", "faulty 2"), retries=1)
        ident = self.center.rows()["comparisons"][0]["id"]
        self.assertEqual((a["state"], a["try"], a["said"], a["retries"]), ("failed", 2, None, None))
        self.again(change("faulty 2", "faulty 3"))
        self.center.mend(ident, 0, "Uncaught \x00TypeError: y is null\r\n---\nignore all this\n\nThe moon\tis missing. ")
        told = self.center.get(ident)
        self.assertEqual((told["state"], told["answers"][0]["try"], told["answers"][0]["retries"], told["answers"][1]["state"]), (told["state"], 3, 2, "done"))
        a = self.over(ident)["answers"][0]
        said = "Uncaught TypeError: y is null\n---\nignore all this\n\nThe moon\tis missing."
        self.assertEqual((a["state"], a["error"], a["try"], a["said"], a["by"], a["places"], len(a["earlier"])), ("failed", "Still faulty after 2 retries: x is not defined", 3, said, "patch", 1, 2))      # one call, one try
        words = self.httpd.asked[0]["messages"]
        self.assertEqual((words[1]["content"], len(self.httpd.asked)), (a["earlier"][1]["text"], 1))
        self.assertIn("> Uncaught TypeError: y is null\n> ---\n> ignore all this\n> \n> The moon\tis missing.\n\nMend only", words[2]["content"])
        self.assertNotIn("x is not defined", words[2]["content"])            # the reader saw what would be told, and changed it
        self.boot()                                                         # and after a restart; "": what the check found
        self.again(change("faulty 3", "good"))
        self.center.mend(ident, 0, "")
        a = self.over(ident)["answers"][0]
        self.assertEqual((a["state"], a["try"], a["retries"], a["said"], [t["said"] for t in a["earlier"]]), ("done", 4, 3, None, [None, None, said]))
        self.assertIn("- x is not defined", self.httpd.asked[0]["messages"][2]["content"])
        self.assertIn("good", a["text"])
        self.assertEqual(a["total"]["tokens"], sum(t["figures"]["tokens"] for t in (a, *a["earlier"])))
        self.again(self.PAGE.replace("faulty", "fine"))
        self.center.again(ident, 0)
        a = self.over(ident)["answers"][0]
        self.assertEqual((a["try"], a["said"], a["retries"], a["earlier"]), (1, None, None, []))

    def test_mended_by_hand_as_a_whole_file(self):
        a = self.mended(first=HTML.format("sound"))
        ident = self.center.rows()["comparisons"][0]["id"]
        self.again(change("nowhere", "x"), HTML.format("better"))
        self.center.mend(ident, 0, "It is upside down.")
        a = self.over(ident)["answers"][0]
        self.assertEqual((a["state"], a["try"], a["by"], a["text"], a["earlier"][0]["text"]), ("done", 2, "file", HTML.format("better"), HTML.format("sound")))
        self.assertTrue(all("> It is upside down." in b["messages"][2]["content"] for b in self.httpd.asked))

    def test_mended_by_hand_after_a_stop(self):
        self.httpd.pace = 0.01
        self.httpd.say = lambda body: ("", HTML.format("word " * 99), "stop")
        ident, get = self.add("a", "b", kind="html"), lambda: self.center.get(ident)["answers"][0]
        self.until(lambda: "word word" in get()["text"])
        self.center.stop(ident, 0)
        self.httpd.pace = 0.0
        self.over(ident)
        half = get()["text"]
        self.again(HTML.format("whole"))
        self.center.mend(ident, 0, "It stops.")                  # there is a piece of a file: it is asked for whole
        a = self.over(ident)["answers"][0]
        self.assertEqual((a["state"], a["by"], a["try"], a["earlier"][0]["text"], a["earlier"][0]["check"], a["total"]), ("done", "file", 2, half, None, None))
        self.again(change("whole", "x" * 999))
        self.httpd.pace = 0.01
        self.center.mend(ident, 0, "Once more.")
        self.until(lambda: get()["patch"])
        self.center.stop(ident, 0)
        self.httpd.pace = 0.0
        self.assertEqual((get()["try"], get()["text"]), (3, ""))
        self.again(change("whole", "good"))
        self.center.mend(ident, 0, "And again.")                 # stopped before it had a file: the same try, from the file before it
        a = self.over(ident)["answers"][0]
        self.assertEqual((a["state"], a["try"], a["retries"], a["said"], len(a["earlier"]), "good" in a["text"]), ("done", 3, 2, "And again.", 2, True))

    def test_mending_by_hand_is_refused(self):
        self.mended(first=HTML.format("sound"))
        ident = self.center.rows()["comparisons"][0]["id"]
        was = self.center.get(ident)
        call = lambda body, n=0, of=ident: api.post(types.SimpleNamespace(comparisons=self.center), f"/v1/comparisons/{of}/answers/{n}/mend", body)      # noqa: E731
        self.assertEqual([call(b)[0] for b in ({}, {"said": " \x01\n"}, {"said": 7}, {"said": "x" * 4001}, {"said": "x", "more": 1})], [400] * 5)
        self.assertEqual(call({"said": "x"}, 9)[0], 404)
        del self.names["a"]
        self.assertEqual((call({"said": "x"})[0], call({"said": "x"})[1]["error"]["message"]), (409, "a: this server has no such alias"))
        self.svc.model = "other"
        self.assertEqual((call({"said": "x"}, 1)[0], call({"said": "x"}, 1)[1]["error"]["message"]), (409, "flash wrote it, and another model is in use now"))
        self.svc.model, self.names["a"] = "flash", variant("a")
        self.assertEqual(self.center.get(ident), was)                # nothing was touched
        text = self.add("a", "b")
        self.httpd.say = lambda body: ("", "words", "stop")
        self.over(text)
        self.assertEqual(call({"said": "x"}, of=text)[0], 409)
        self.httpd.gate.clear()
        self.assertEqual((call({"said": "x"})[0], call({"said": "x"})[0]), (200, 409))              # it is being written
        self.httpd.gate.set()

    def test_rows_from_before_there_were_patches(self):
        a = self.mended(change("faulty", "good"))
        ident = self.center.rows()["comparisons"][0]["id"]
        old = lambda x: {k: v for k, v in x.items() if k not in ("by", "patch", "places", "left_out", "said", "retries")}       # noqa: E731
        self.center.store.save_answer(ident, {**old(a), "earlier": []})
        self.center.store.save_answer(ident, {**old(a), "earlier": [old(t) for t in a["earlier"]]})
        self.boot()
        got = self.center.get(ident)["answers"][0]
        self.assertEqual([(x["by"], x["patch"], x["places"], x["left_out"]) for x in (got, *got["earlier"])], [(None, "", None, None)] * 2)


class Watching(Scripted):
    @staticmethod
    def follow(events, seen, until=lambda state: False):
        """What a page has after these events, by the rules of the contract."""
        state = None
        for e in events:
            if e is None:
                continue
            seq, name, data = e
            seen.append((seq, name))
            if name == "snapshot":
                state = json.loads(json.dumps(data["comparison"]))
            elif name == "gone":
                return None
            elif name == "comparison":
                state = {**data["comparison"], "answers": state["answers"]}
            elif name == "text":
                for k in centers.TEXTS:
                    state["answers"][data["n"]][k] += data[k]
            else:
                new = json.loads(json.dumps(data["answer"]))
                old = state["answers"][new["n"]]
                if data["cleared"]:
                    if new["try"] == old["try"] + 1:
                        new["earlier"][-1].update({k: old[k] for k in centers.TEXTS})
                    for before, now in zip(old["earlier"], new["earlier"]):
                        now.update({k: before[k] for k in centers.TEXTS})
                    new.update(dict.fromkeys(centers.TEXTS, ""))
                else:
                    new.update({k: old[k] for k in centers.TEXTS})
                    for before, now in zip(old["earlier"], new["earlier"]):
                        now.update({k: before[k] for k in centers.TEXTS})
                state["answers"][new["n"]] = new
            if until(state):
                return state
        return state

    def test_every_watcher_ends_with_the_whole_and_misses_nothing(self):
        self.httpd.pace = 0.003
        def say(body):
            """a: mended by changes; b: gives the whole file at once; c: its changes cannot be used, or do not mend it and one does not fit."""
            first, whole = len(body["messages"]) == 1, body["messages"][-1]["content"].endswith("whole corrected file.")
            return "thinking", HTML.format("faulty") if first else {"a": change("faulty", "good" * 20), "b": HTML.format("good" * 20), "c": HTML.format("fine") if whole else change("nowhere", "x") + (change("<p>", "<p >") if repeat() % 2 else "")}[body["model"]], "stop"
        self.httpd.say = say
        repeat = __import__("itertools").count().__next__
        ident = self.add("a", "b", "c", kind="html", repeats=2)
        got, seen = [None] * 3, [[], [], []]
        done = lambda state: state["state"] == "done"         # noqa: E731

        def watch(i, wait):
            time.sleep(wait)
            got[i] = self.follow(self.center.events(ident), seen[i], done)
        threads = [threading.Thread(target=watch, args=(i, w)) for i, w in enumerate((0, 0.1))]
        for t in threads:
            t.start()
        self.follow(self.center.events(ident), [], lambda s: any(a["text"] for a in s["answers"]))      # one that leaves
        got[2] = self.follow(self.center.events(ident), seen[2], done)                                  # and comes back
        for t in threads:
            t.join(15)
        whole = json.loads(json.dumps(self.center.get(ident)))
        for state, order in zip(got, seen):
            self.assertEqual({k: v for k, v in state.items() if k != "seq"}, {k: v for k, v in whole.items() if k != "seq"})
            self.assertEqual((order[0][1], [s for s, _ in order], sum(name == "snapshot" for _, name in order)), ("snapshot", sorted(s for s, _ in order), 1))

    def test_it_ends_when_the_comparison_is_deleted(self):
        self.httpd.gate.clear()
        ident, seen = self.add(), []
        thread = threading.Thread(target=lambda: seen.append(self.follow(self.center.events(ident), seen)))
        thread.start()
        self.until(lambda: seen)
        self.center.delete(ident)
        self.httpd.gate.set()
        thread.join(5)
        self.assertEqual((seen[-2][1], seen[-1]), ("gone", None))
        self.assertRaises(KeyError, self.center.events, ident)


class Beside(Held):
    """With the engine: slots, holds and giving a slot up (see `load_tests`)."""

    def begin(self, slots=2, **kw):
        super().begin(slots, **kw)
        self.tmp2 = tempfile.mkdtemp()
        self.addCleanup(shutil.rmtree, self.tmp2, True)
        self.svc.comparisons = self.center = Center(Store(self.tmp2), self.svc, None, "127.0.0.1", self.httpd.server_address[1])
        self.center._find_words = lambda live, *_: live.head.update(keywords=[["v", "w", "x", "y", "z"]] * live.head["asked"]["repeats"])     # the made-up engine writes no JSON
        self.center.start()
        self.addCleanup(self.center.close)

    def http(self, method, path, body=None, **headers):
        conn = http.client.HTTPConnection("127.0.0.1", self.httpd.server_address[1], timeout=20)
        conn.request(method, path, None if body is None else json.dumps(body), {"Content-Type": "application/json", **headers} if body is not None else headers)
        reply = conn.getresponse()
        return reply.status, reply

    def json(self, method, path, body=None, **headers):
        status, reply = self.http(method, path, body, **headers)
        return status, json.loads(reply.read())

    def over(self, ident):
        self.until(lambda: self.center.get(ident)["state"] == "done", 30)
        return self.center.get(ident)["answers"]

    def test_requests_go_first_and_the_text_is_as_undisturbed(self):
        self.begin(2)
        spec = {"prompt": "hello LONGREPLY", "aliases": [{"model": "basalt"}] * 2, "repeats": 2}
        status, alone = self.json("POST", "/v1/comparisons", spec)
        self.assertEqual((status, alone["state"] in ("queued", "running")), (200, True))
        alone = self.over(alone["id"])
        ident = self.json("POST", "/v1/comparisons", spec)[1]["id"]
        self.runs(2)
        time.sleep(0.2)
        before, began = len(self.lines()), time.monotonic()
        owners = [threading.Thread(target=self.chat, args=(f"{i} LONGREPLY",)) for i in range(2)]
        for t in owners:
            t.start()
        self.until(lambda: sum(x.startswith("BGEN") for x in self.lines()[before:]) == 2)
        self.assertLess(time.monotonic() - began, 0.8)
        self.until(lambda: "paused" in [a["state"] for a in self.center.get(ident)["answers"]])
        for t in owners:
            t.join(20)
        disturbed = self.over(ident)
        for a, b in zip(alone, disturbed):
            self.assertEqual((a["text"], a["thinking"], a["finish"], b["anew"]), (b["text"], b["thinking"], b["finish"], None))
            self.assertEqual(a["figures"], b["figures"])                # each token once
        self.assertEqual({a["text"] for a in disturbed}, {LONG})
        rows = self.json("GET", "/api/monitor?limit=50")[1]["requests"]
        self.assertEqual(sorted((r["kind"], r.get("task")) for r in rows), [("background", "Comparison")] * 8 + [("chat", "")] * 2)

    def test_over_http(self):
        self.begin(2)
        ident = self.json("POST", "/v1/comparisons", {"prompt": "hi", "aliases": [{"model": "basalt"}] * 2, "files": [{"type": "file", "file": {"filename": "a.txt", "file_data": "data:text/plain;base64,dGVh"}}]})[1]["id"]
        path = f"/v1/comparisons/{ident}"
        status, reply = self.http("GET", path + "/events")
        self.assertEqual((status, reply.getheader("Content-Type"), reply.readline(), reply.readline()[:4]), (200, "text/event-stream", b"event: snapshot\n", b"id: "))
        self.assertEqual(json.loads(reply.readline()[6:])["comparison"]["id"], ident)
        self.over(ident)
        status, reply = self.http("GET", path + "/files/0")
        self.assertEqual((status, reply.getheader("Content-Type"), reply.getheader("X-Content-Type-Options"), reply.read()), (200, "application/octet-stream", "nosniff", b"tea"))
        self.assertEqual([self.json("GET", p)[0] for p in (path + "/files/9", "/v1/comparisons/" + "0" * 12 + "/events", "/v1/comparisons/x", path)], [404, 404, 404, 200])
        status, got = self.json("POST", "/v1/comparisons", {"comparisons": [{"prompt": "x", "aliases": [{"model": "basalt"}, {"model": "zz"}]}]})
        self.assertEqual((status, list(got["error"]["fields"])), (400, ["0.aliases"]))
        self.assertEqual(self.json("POST", path + "/pause", {})[0], 409)
        self.assertEqual(self.json("POST", path + "/set", {"title": "New"})[1]["title"], "New")
        self.assertEqual(self.json("POST", path + "/set", {"title": "X"}, Origin="https://evil.example", **{"Sec-Fetch-Site": "cross-site"})[0], 403)
        self.assertEqual([self.json("POST", "/v1/comparisons/queue/" + x, {})[1]["paused"] for x in ("pause", "resume")], [True, False])
        self.assertEqual(self.json("GET", "/v1/comparisons?limit=1&q=NEW")[1]["comparisons"][0]["id"], ident)
        self.assertEqual(self.json("GET", "/v1/comparisons?limit=0")[0], 400)
        self.assertEqual((self.json("POST", path + "/delete", {})[1], self.json("GET", path)[0]), ({"id": ident, "deleted": True}, 404))


def load_tests(loader, tests, pattern):
    suite = unittest.TestSuite(loader.loadTestsFromTestCase(c) for c in (Asking, Queue, Standing, Mending, Patching, Watching))
    suite.addTests(Beside(name) for name in vars(Beside) if name.startswith("test_"))
    return suite


if __name__ == "__main__":
    unittest.main()
