"""The helper (serve/helper.py): its settings and their API, who does which job, and what happens when it is away or answers nonsense: curator, dream,
training rows and the adapters' writer through a stand-in endpoint over HTTP. Temp files, no engine, no GPU."""
from __future__ import annotations

import json
import os
import tempfile
import threading
import unittest
from pathlib import Path
from unittest import mock

from serve.background import Background
from serve import curator, dream, helper
from serve.api import helper as api
from serve.engine import lora_writer
from serve.tests.test_curator import ACCEPT, Ask, answer
from serve.tests.test_dream import HCM, NIGHT, Fake, item, quiet, seeded
from serve.tests.test_knowledge import Assistant
from serve.handler import serve
from serve.tests.test_notes import rows, store
from serve.tests.test_thinking_batch import run, service
from serve.train import evaluate as ev
from serve.train.manager import TrainCenter
from serve.train.store import Invalid


def aliases(*names):
    return mock.Mock(variants=lambda: {n: mock.Mock(refused=None) for n in names} | {"broken": mock.Mock(refused="no file")}, decision_aliases=lambda: {n: None for n in names if n != "looped"})


class Base(unittest.TestCase):
    def setUp(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.path = os.path.join(folder.name, "serve.helper.json")
        self.helper = helper.Helper(self.path)
        self.helper.services = [aliases("base", "uncen")]
        self.replies = []
        self.far = Assistant(lambda q: self.replies.pop(0) if len(self.replies) > 1 else self.replies[0])
        self.addCleanup(self.far.server_close)
        self.addCleanup(self.far.shutdown)
        self.spec = {"url": self.far.url, "model": "small"}

    def choose(self, key, who=helper.HELPER, default="base", **spec):
        job = self.helper.job(key, lambda: default)
        self.helper.save({"helper": {**self.spec, **spec}, "jobs": {key: who}})
        return job


class Settings(Base):
    def test_kept_private_and_shown_without_the_key(self):
        self.helper.job("notes-curator", lambda: "base")
        svc = mock.Mock(helper=self.helper)
        code, got = api.post(svc, "/v1/helper", {"helper": {**self.spec, "key": "sekret", "top_p": 0.9, "top_k": 40, "max_tokens": 2000, "seconds": 60, "calls": 6}, "jobs": {"notes-curator": "@helper"}})
        self.assertEqual((code, got["helper"]), (200, {"url": self.far.url + "/v1", "model": "small", "calls": 6, "key": True, "thinking": None, "temperature": None, "top_p": 0.9, "top_k": 40, "max_tokens": 2000, "seconds": 60, "public": False, "away": False}))
        row = got["jobs"][0]
        self.assertEqual((row["choice"], row["default"], row["now"], row["trouble"]), ("@helper", "base", "@helper", None))
        self.assertEqual(got["aliases"], ["base", "uncen"])
        self.assertEqual(Path(self.path).stat().st_mode & 0o777, 0o600)
        self.assertEqual(self.far.keys, {"Bearer sekret"})
        for code, out in (api.get(svc, "/v1/helper"), api.post(svc, "/v1/helper/look", {"url": self.far.url}), api.post(svc, "/v1/helper", {"helper": {**self.spec, "key": "bad key"}})):
            self.assertNotIn("sekret", json.dumps(out))
        self.assertEqual(helper.Helper(self.path).endpoint().key, "sekret")                 # over a restart
        self.helper.save({"helper": self.spec})                                             # left out: the saved one, for this address only
        self.assertEqual(self.helper.endpoint().key, "sekret")
        other = Assistant()
        self.addCleanup(other.server_close)
        self.addCleanup(other.shutdown)
        self.helper.look({"url": other.url})
        self.assertEqual(other.keys, {None})
        self.assertFalse(self.helper.save({"helper": {**self.spec, "key": ""}})["helper"]["key"])
        got = self.helper.save({"helper": None})                                            # without it the jobs are done as before
        self.assertEqual((got["helper"], got["jobs"][0]["choice"], got["jobs"][0]["now"]), (None, None, "base"))

    def test_what_is_refused(self):
        self.helper.job("notes-dream", lambda: "base")
        for spec, field in (({"helper": {**self.spec, "model": "gate/claude-x"}}, "model"), ({"helper": {**self.spec, "model": "none"}}, "model"), ({"helper": {**self.spec, "calls": 17}}, "calls"), ({"helper": {**self.spec, "url": "ftp://x"}}, "url"),
                            ({"helper": {**self.spec, "url": "http://u:p@x"}}, "url"), ({"helper": {**self.spec, "url": "https://api.anthropic.com"}}, "url"), ({"helper": {**self.spec, "key": "a b"}}, "key"), ({"helper": {**self.spec, "thinking": 1}}, "thinking"),
                            ({"helper": {**self.spec, "temperature": 3}}, "temperature"), ({"helper": {**self.spec, "top_k": 1.5}}, "top_k"), ({"helper": {**self.spec, "seconds": True}}, "seconds"), ({"judge": None}, "body"), ({}, "body"),
                            ({"jobs": {"notes-dream": "@helper"}}, "notes-dream"), ({"jobs": {"notes-dream": "broken"}}, "notes-dream"), ({"jobs": {"knowledge-writer": None}}, "knowledge-writer")):
            with self.assertRaises(Invalid) as e:
                self.helper.save(spec)
            self.assertIn(field, e.exception.errors, spec)
        self.assertFalse(os.path.exists(self.path))
        self.far.status = 302                                                               # no redirect is followed
        with self.assertRaisesRegex(helper.Away, "HTTP 302"):
            self.helper.look({"url": self.far.url})
        self.far.status, self.far.model, self.replies = 200, "claude-x", ["{}"]             # it answers with another model than it was asked for
        with self.assertRaisesRegex(RuntimeError, "must not train"):
            self.helper.try_it(self.spec)

    def test_what_is_sent_and_the_try(self):
        self.replies = ['{"services": [{"name": "console", "port": 8080}, {"name": "database", "port": 5432}]}']
        got = self.helper.try_it(self.spec)
        self.assertEqual((got["problem"], got["tok_s"], got["thought"]), (None, 101.0, False))
        self.assertNotIn("chat_template_kwargs", self.far.asked[-1])
        self.assertEqual(self.far.asked[-1]["tool_choice"], "none")                         # the helper may be this very server
        self.far.strict = True                                                              # as OpenAI's own server
        self.assertIsNone(self.helper.try_it(self.spec)["problem"])
        self.assertNotIn("tool_choice", self.far.asked[-1])
        self.assertIsNone(self.helper.try_it({**self.spec, "thinking": False})["problem"])
        self.assertFalse({"tool_choice", "chat_template_kwargs", "thinking_budget_tokens"} & set(self.far.asked[-1]))
        self.far.strict = False
        got = self.helper.try_it({**self.spec, "thinking": True, "temperature": 0, "top_k": 5})     # what it thought is not read as its answer
        q = self.far.asked[-1]
        self.assertEqual((got["problem"], q["temperature"], q["top_k"], q["chat_template_kwargs"], q["max_tokens"]), (None, 0, 5, {"enable_thinking": True}, 1000 + helper.THOUGHT))
        self.assertNotIn("thinking_budget_tokens", q)
        self.helper.try_it({**self.spec, "thinking": False, "max_tokens": 500})
        q = self.far.asked[-1]
        self.assertEqual((q["chat_template_kwargs"], q["thinking_budget_tokens"], q["max_tokens"]), ({"enable_thinking": False}, 0, 500))
        self.far.end = "length"
        self.assertIn("a reply that was cut", self.helper.try_it(self.spec)["problem"])

    def test_calls_side_by_side_over_all_jobs(self):
        self.replies, self.far.hold = ["{}"], threading.Event()
        jobs = [self.choose(k, calls=2) for k in ("notes-curator", "notes-dream")]
        self.helper.save({"jobs": {"notes-curator": "@helper"}})
        threads = [threading.Thread(target=j.outside().ask(max_tokens=9, temperature=0), args=([], {}, threading.Event())) for j in jobs * 3]
        for t in threads:
            t.start()
        threading.Timer(0.5, self.far.hold.set).start()
        for t in threads:
            t.join(10)
        self.assertEqual((len(self.far.asked), self.far.most), (6, 2))


class Advisor(Base):
    def test_an_endpoint_of_its_own_that_gets_its_job(self):
        job, other = self.helper.job("train-advisor", lambda: "base"), self.helper.job("notes-dream", lambda: "base")
        got = self.helper.save({"advisor": {**self.spec, "key": "sekret"}})
        self.assertEqual((got["helper"], got["advisor"]["model"], got["advisor"]["key"], got["jobs"][0]["choice"], got["jobs"][0]["now"]), (None, "small", True, "@advisor", "@advisor"))
        self.assertIsNone(other.outside())
        with self.assertRaises(Invalid) as e:
            self.helper.save({"jobs": {"notes-dream": "@advisor"}})
        self.assertIn("only reviews", e.exception.errors["notes-dream"])
        self.replies = ["{}"]
        self.assertEqual(job.do(lambda e: e.ask(max_tokens=9, temperature=0)([], {}, threading.Event())["content"], None), "{}")
        self.assertEqual(self.helper.shown()["jobs"][0]["last"]["by"], "@advisor")
        self.helper.save({"helper": self.spec, "jobs": {"notes-dream": "@helper"}})
        self.far.status = 503                                                               # each is away for itself
        self.assertEqual(quiet(job.do, lambda e: e.ask(max_tokens=9, temperature=0)([], {}, threading.Event()), lambda: "ours")[0], "ours")
        shown = self.helper.shown()
        self.assertEqual((shown["advisor"]["away"], shown["away"], other.outside() is not None), (True, False, True))
        self.far.status = 200
        self.helper.save({"jobs": {"train-advisor": "uncen"}})
        self.assertEqual(self.helper.save({"advisor": self.spec})["jobs"][0]["choice"], "uncen")             # a change of it leaves the owner's choice
        self.helper.save({"jobs": {"train-advisor": "@advisor"}})
        got = self.helper.save({"advisor": None})
        self.assertEqual((got["advisor"], got["jobs"][0]["choice"], got["jobs"][1]["choice"]), (None, None, "@helper"))


class Jobs(Base):
    def test_the_alias_that_does_a_job(self):
        job = self.helper.job("notes-curator", lambda: "base")
        self.assertEqual((job.outside(), job.alias()), (None, "base"))
        self.helper.save({"jobs": {"notes-curator": "uncen"}})
        self.assertEqual(job.alias(), "uncen")
        self.helper.services = [aliases("base")]                                            # no longer served
        self.assertEqual(job.alias(), "base")

    def test_what_a_job_says_itself(self):
        says = {"effort": "low", "temperature": 0.6, "max_tokens": 900}
        for key, kept in (("lora-alias", {}), ("knowledge-checker", {"temperature": 0.6}), ("web-guard", says)):
            job = self.helper.job(key, lambda: "base")
            self.assertEqual(job.own(job.alias(), says), says)                              # nobody chose: as before
            self.helper.save({"jobs": {key: "uncen"}})
            self.assertEqual({k: v for k, v in job.own(job.alias(), says).items() if v is not None}, kept)
            asked = mock.Mock()
            job.through(asked)("uncen", [], None, temperature=0.6, schema={})
            self.assertEqual({k: v for k, v in asked.call_args.kwargs.items() if v is not None}, {"schema": {}, **({"temperature": 0.6} if kept else {})})

    def test_only_what_can_do_a_job_is_taken(self):
        self.helper.services = [aliases("base", "looped")]
        self.helper.job("web-check", lambda: "built-in")
        self.helper.job("train-judge", lambda: "base")
        self.assertEqual(self.helper.shown()["deciders"], ["base"])
        for jobs in ({"web-check": "looped"}, {"train-judge": helper.HELPER}):
            with self.assertRaises(Invalid) as e:
                self.helper.save({"helper": self.spec, "jobs": jobs})
            self.assertEqual(list(e.exception.errors), list(jobs))
        self.assertEqual([j["now"] for j in self.helper.save({"jobs": {"web-check": "base"}})["jobs"]], ["base", "base"])

    def test_away_and_back(self):
        job = self.choose("train-rows")
        self.far.status = 503
        got, said = quiet(job.do, lambda e: e.ask(max_tokens=9, temperature=0)([], {}, threading.Event()), lambda: "ours")
        self.assertEqual((got, said.count("\n")), ("ours", 1))
        self.assertIn("base does it", said)
        shown = self.helper.shown()
        self.assertEqual((shown["away"], shown["jobs"][0]["now"], "HTTP 503" in shown["jobs"][0]["trouble"]["why"]), (True, "base", True))
        self.assertEqual((job.do(lambda e: self.fail("asked again at once"), lambda: "ours")), "ours")
        self.far.status, self.replies, self.helper.away = 200, ["{}"], {}
        self.assertEqual(job.do(lambda e: e.ask(max_tokens=9, temperature=0)([], {}, threading.Event())["content"], None), "{}")
        self.assertIsNone(self.helper.shown()["jobs"][0]["trouble"])


class Curating(Base):
    def run_with(self, *replies, ask=None, status=200):
        s = store()
        s.submit([{"category": "ops", "text": "The deploy key rotates every ninety days"}])
        self.replies, self.far.status = list(replies), status
        ask = ask or Ask(answer(ACCEPT))
        (out, _), job = quiet(curator.Curator(s, ask, clock=lambda: 1000.0, job=self.choose_as(status)).drain), self.helper.jobs["notes-curator"]
        return s, ask, out[0], job

    def choose_as(self, status):
        self.far.status = 200
        job = self.choose("notes-curator")
        self.far.status = status
        return job

    def test_the_helper_decides(self):
        s, ask, out, _ = self.run_with(answer(ACCEPT))
        self.assertEqual((out["applied"], out["calls"], ask.calls), ({"accepted": 1}, 1, []))
        self.assertEqual(s.count(), 1)

    def test_no_note_is_lost_when_it_cannot(self):
        for replies, status, calls in ((["nonsense"], 200, 3), ([answer()], 200, 3), ([answer(ACCEPT)], 503, 2)):
            s, ask, out, _ = self.run_with(*replies, status=status)
            self.assertEqual((out["applied"], out["calls"], len(ask.calls)), ({"accepted": 1}, calls, 1))
            self.assertIsNotNone(self.helper.shown()["jobs"][0]["trouble"])
        s, ask, out, _ = self.run_with("nonsense", ask=Ask(RuntimeError("bridge down")))
        self.assertEqual((out["left"], rows(s, "SELECT status FROM inbox")), ([1], [("processing",)]))


class Dreaming(Base):
    def make(self, ask=None, busy=None, idle_min=0):
        ask = ask or Fake()
        why = [None]
        d = dream.Dream(seeded(item("a", "alpha one"), item("a", "beta two")), ask, window="01:00-06:00", tz=HCM, idle_min=idle_min, clock=lambda: NIGHT, job=self.choose("notes-dream"),
                        busy=busy or (lambda force=False, requests=True: why[0] if requests else None))
        ask.dream = d
        return d, ask, why

    def test_beside_the_requests_but_in_its_window(self):
        self.replies = ['{"ops": []}']
        d, ask, why = self.make(idle_min=15)
        why[0] = "a request is in flight"
        real = d._ops
        d._ops = lambda *a: d.arrived() or real(*a)                                         # somebody chats during every step
        s, _ = quiet(d.run)
        self.assertEqual((s["cancelled"], ask.calls, len(self.far.asked) == s["calls"] > 0), (False, [], True))
        self.assertIsNotNone(d.meta("dream_last"))
        d.clock = lambda: NIGHT + 12 * 3600
        self.assertEqual(d.run()["skipped"], "outside the window")

    def test_the_gpu_lock_still_holds_it(self):
        d, _, _ = self.make(busy=lambda force=False, requests=True: "the GPU lock is held")
        self.assertEqual(d.run()["skipped"], "the GPU lock is held")

    def test_a_step_it_cannot_do_is_the_engines_when_that_is_free(self):
        self.replies = ["nonsense"]
        d, ask, why = self.make()
        s, said = quiet(d.run)
        self.assertFalse(s["cancelled"])
        self.assertEqual({e["status"] for e in s["steps"]} - {"skipped"}, {"done"})
        self.assertIn("notes-dream: its answer is not the expected JSON; base does it", said)

    def test_and_waits_for_the_engine_when_it_is_not(self):
        self.replies = ["nonsense"]
        d, ask, why = self.make()
        why[0] = "a request is in flight"
        s, said = quiet(d.run)
        self.assertTrue(s["cancelled"])
        self.assertIsNone(d.meta("dream_last"))
        self.assertIn("ended early", said)
        self.assertEqual(d.run()["skipped"], "a request is in flight")                      # the engine's rules for the rest of the night

    def test_away_before_it_begins(self):
        d, ask, why = self.make()
        self.far.status, why[0] = 503, "a request is in flight"
        got, said = quiet(d.run)
        self.assertEqual((got["skipped"], "HTTP 503" in said), ("a request is in flight", True))
        why[0] = None
        s, _ = quiet(d.run)
        self.assertEqual((s["cancelled"], len(self.far.asked)), (False, 0))


class Writers(Base):
    def test_training_rows_and_test_questions(self):
        center = TrainCenter.__new__(TrainCenter)
        center.jobs = {"train-rows": self.choose("train-rows")}
        center.call, center._ask_patiently = mock.Mock(return_value={"content": json.dumps({"rows": [{"user": "q2", "assistant": "a2"}]})}), lambda make: make(threading.Event())
        self.replies = [json.dumps({"rows": [{"user": "q", "assistant": "a"}]})]
        got, by = center._written("rows", {"name": "x", "about": "y"}, [], 1)
        self.assertEqual((got[0]["messages"][0]["content"], by, center.call.called), ("q", "small", False))
        self.replies = ["nonsense"]
        (got, by), said = quiet(center._written, "rows", {"name": "x", "about": "y"}, [], 1)
        self.assertEqual((got[0]["messages"][0]["content"], by), ("q2", "base"))
        self.assertIn("small wrote no usable rows; base does it", said)

    def test_an_adapters_description_needs_no_free_engine(self):
        ask, waited = mock.Mock(return_value='{"about": "by the engine"}'), []
        w = lora_writer.Writer(mock.Mock(), ask, None, jobs={"lora-about": self.choose("lora-about")}, card=lambda *a: "# Card\nIt speaks Polish.", free=lambda owner=False: waited.append(1))
        self.replies = ['{"about": "by the helper"}']
        self.assertEqual(w._about("a/b", "0" * 40, "", "", True), "by the helper")
        self.assertEqual((ask.called, waited), (False, []))
        self.replies = ["nonsense"]
        got, _ = quiet(w._about, "a/b", "0" * 40, "", "", True)
        self.assertEqual((got, waited), ("by the engine", [1]))


class Private(Base):
    """The owner's notes and the internal tools go into a chat, and into no background call."""

    def test_no_job_gets_the_notes_or_the_tools(self):
        words = [{"role": "user", "content": "Write one row."}]
        svc, engine = service(["ok</think>\n\n{}"] * 3)
        svc.notes = store()
        svc.notes.apply([{"op": "add", "category": "global", "title": "rule", "text": "The owner likes short answers", "kind": "pref"}], source="ui", batch="ui-1")
        inside = lambda: [w for w in ("likes short answers", "internal_mini_batch") if w in svc.tok.decode(engine.requests[-1][0])]
        run(svc, words, {})
        self.assertEqual(len(inside()), 2)                                                  # a chat has both
        httpd = serve(svc, port=0)
        self.addCleanup(httpd.server_close)
        self.addCleanup(httpd.shutdown)
        threading.Thread(target=httpd.serve_forever, daemon=True).start()
        port, schema = httpd.server_address[1], {"type": "object"}
        dream.http_ask("127.0.0.1", port, svc.model, effort="high", max_tokens=2000)(words, schema, threading.Event())                   # curator, dream, adapters, aliases
        self.assertEqual((len(engine.requests), inside()), (2, []))
        ev.Caller(Background(), "127.0.0.1", port)(svc.model, words, threading.Event(), effort="low", max_tokens=2000, schema=schema)  # knowledge, training rows and questions
        self.assertEqual((len(engine.requests), inside()), (3, []))
        self.replies = ["{}"]
        self.choose("train-rows").outside().ask(max_tokens=9, temperature=0)(words, schema, threading.Event())
        self.assertEqual((self.far.asked[-1]["messages"], "tools" in self.far.asked[-1]), (words, False))               # the helper: what the job wrote, and nothing else


if __name__ == "__main__":
    unittest.main()
