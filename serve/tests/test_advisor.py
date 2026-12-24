"""The training advisor (serve/train/advisor.py): what it is shown, who is asked, and what is made of its answer."""
import json
import threading
from unittest import mock

from serve.helper import Away, Job
from serve.tests.test_knowledge import Written
from serve.tests.test_train import Base
from serve.train import advisor
from serve.train.runner import Cancelled

POINT = {"severity": "must", "about": "rank", "finding": "12 rows", "advice": "lower it", "setting": "rank", "value": "8"}


def said(*points, verdict="change", **more):
    return {"content": json.dumps({"verdict": verdict, "summary": "Too few rows.", "points": list(points), "questions": ["Which language?"]}), **more}


class Advise(Base):
    def ask(self, ident, answer, body=None):
        """(status, reply, the call at the engine)"""
        with mock.patch.object(self.center, "call", side_effect=answer if callable(answer) else None, return_value=answer) as call:
            return (*self.request("POST", f"/v1/train/jobs/{ident}/advise", body or {}), call)

    def test_it_reads_the_job_and_changes_nothing(self):
        ident = self.job(rank=16)
        before = self.get(ident)
        status, got, call = self.ask(ident, said(POINT, {**POINT, "setting": "", "value": ""}), {"question": "ổn chưa?"})
        self.assertEqual((status, got["verdict"], got["summary"], got["questions"]), (200, "change", "Too few rows.", ["Which language?"]), got)
        self.assertEqual([p["change"] for p in got["points"]], [{"rank": 8}, None])
        self.assertEqual(got["by"], {"model": self.svc.model, "at": "this engine"})
        self.assertEqual(self.get(ident), before)
        (model, messages, _), more = call.call_args
        self.assertEqual((model, more["schema"]), (self.svc.model, advisor.SCHEMA))
        facts = json.loads(messages[1]["content"].split("\n", 1)[1].split("\n\nThe owner's question: ")[0])
        self.assertEqual((facts["goal"], facts["settings"]["rank"], facts["data"]["rows"], facts["rows_shown"][0][0]["content"][:8]), ("talk about films", 16, 12, "question"))
        self.assertIn("rank", [s["key"] for s in facts["what_each_setting_does"]])
        self.assertTrue(messages[1]["content"].endswith("ổn chưa?"))
        job = next(j for j in self.center.advisor.job.helper.shown()["jobs"] if j["key"] == "train-advisor")
        self.assertEqual(job["last"]["by"], self.svc.model)

    def test_a_setting_that_is_not_possible_is_not_offered(self):
        ident = self.job()
        got = self.ask(ident, said({**POINT, "value": "100000"}, {**POINT, "setting": "no_such", "value": "1"}, {**POINT, "value": "eight"}))[1]
        self.assertEqual([(p["change"], bool(p["refused"]), p["advice"]) for p in got["points"]], [(None, True, "lower it")] * 3)

    def test_an_answer_that_cannot_be_read(self):
        ident = self.job()
        for answer in ({"content": ""}, {"content": "[]"}, {"content": '{"verdict": "maybe"}'}, said(POINT, cut=True)):
            status, got, _ = self.ask(ident, answer)
            self.assertGreaterEqual(status, 400)
            self.assertIn("ask again", got["error"]["message"])

    def test_questions_that_are_refused(self):
        ident = self.job()
        for body in ({"question": 3}, {"question": "a" * 4001}, {"config": {}}):
            status, _, call = self.ask(ident, said(), body)
            self.assertEqual((status, call.called), (400, False), body)
        self.assertEqual(self.request("POST", "/v1/train/jobs/t-20200101-0000/advise", {})[0], 404)

    def test_the_owners_request_comes_first_then_it_is_asked_again(self):
        ident, tries = self.job(), []

        def answer(*_, **__):
            tries.append(1)
            if len(tries) == 1:
                raise Cancelled
            return said()
        self.assertEqual((self.ask(ident, answer)[0], len(tries)), (200, 2))
        with mock.patch.object(advisor, "WAIT_S", 0.0), mock.patch.object(self.center.runner, "why_waits", return_value="a request runs"):
            status, got, call = self.ask(ident, said())
        self.assertEqual((status, call.called), (409, False))
        self.assertIn("a request runs", got["error"]["message"])

    def test_one_at_a_time(self):
        ident, inside, go = self.job(), threading.Event(), threading.Event()

        def slow(*_, **__):
            inside.set()
            go.wait(10)
            return said()
        with mock.patch.object(self.center, "call", side_effect=slow):
            first = threading.Thread(target=self.request, args=("POST", f"/v1/train/jobs/{ident}/advise", {}))
            first.start()
            self.assertTrue(inside.wait(5))
            self.assertEqual(self.request("POST", f"/v1/train/jobs/{ident}/advise", {})[0], 409)
            go.set()
            first.join(10)
            self.assertEqual(self.request("POST", f"/v1/train/jobs/{ident}/advise", {})[0], 200)

    def test_a_helper_does_it_and_the_engine_when_it_is_away(self):
        ident, far = self.job(), mock.Mock(model="small")
        far.name, far.call.return_value = "far:1", said(POINT)
        with mock.patch.object(Job, "outside", return_value=far):
            status, got, call = self.ask(ident, said())
            self.assertEqual((status, got["by"], call.called), (200, {"model": "small", "at": "far:1"}, False))
            far.call.side_effect = Away("off")
            status, got, call = self.ask(ident, said())
        self.assertEqual((status, got["by"]["at"], call.called), (200, "this engine", True))

    def test_what_it_is_shown_stays_small(self):
        rows = [{"messages": [{"role": "user", "content": "x" * 50_000}, {"role": "assistant", "content": "y"}]}] * 20
        job = {"name": "n", "about": "a", "state": "ready", "why": "", "config": {}, "testset": None, "data": {"preview": rows}}
        facts = advisor.job_facts(job, {"plan": None, "pack": False, "versions": [], "metrics": {"eval": []}}, [])
        self.assertEqual(len(facts["rows_shown"]), advisor.ROWS)
        self.assertLess(len(json.dumps(facts)), 8000)


class Pack(Written):
    def test_a_source_is_reviewed_without_settings_to_take_over(self):
        with mock.patch.object(self.know.writer.train, "call", return_value=said(POINT)) as call:
            got = self.know.advise(self.ident, {"question": "đủ chưa?"})
        self.assertEqual((got["verdict"], got["points"][0]["change"], got["points"][0]["advice"]), ("change", None, "lower it"))
        facts = json.loads(call.call_args[0][1][1]["content"].split("\n", 1)[1].split("\n\nThe owner's question: ")[0])
        self.assertEqual((facts["kind"], facts["name"]), ("knowledge pack", self.know.detail(self.ident)["name"]))
        self.assertIn("facts", facts["limits"])


del Base, Written          # their own tests run where they are written
