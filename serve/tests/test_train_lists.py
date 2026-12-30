"""An expert list's job (serve/train: answers.py, the list parts of manager.py and runner.py) from its draft to an alias, with a fake trainer and a mock engine: the answers at
night only and kept one by one, the trainer behind them, the published list, its comparison with the full model. No GPU."""
import datetime as dt
import json
import tempfile
import threading
import time
import types
import unittest
import unittest.mock
from pathlib import Path
from zoneinfo import ZoneInfo

from serve import expert_modes
from serve.config import train_settings
from serve.engine.mock import MockEngine
from serve.helper import HERE
from serve.tests import test_train as J
from serve.tests.test_expert_modes import FakeEngine
from serve.train import answers, evaluate, settings, store
from serve.train.manager import Conflict
from serve.train.runner import Cancelled


class Lists(J.Base):
    def setUp(self):
        self.now = ["12:00"]
        super().setUp()
        self.engine.reply = MockEngine(self.svc.tok, "I think.\n</think>\n\nAn answer of its own.", max_context=16384, delay_s=0.002)
        self.engine.max_context = 16384
        self.engine.expert_command = FakeEngine().expert_command
        self.modes = Path(self.tmp) / "expert-modes"
        self.addCleanup(setattr, expert_modes, "LIBRARY", expert_modes.LIBRARY)
        expert_modes.LIBRARY = expert_modes.Library(self.modes, self.engine, Path(self.tmp) / "scratch", 2, 8)
        self.fake = {"layers": 2, "experts": 8, "step_s": 0.05}
        (Path(self.tmp) / "train" / "guards").mkdir()
        self.center.queue({"window": {"idle_min": 0}})

    def make_center(self):
        center = super().make_center()
        center.runner.clock = lambda: self.at(self.now[0])
        return center

    def at(self, hhmm):
        hour, minute = map(int, hhmm.split(":"))
        return dt.datetime(2026, 12, 26, hour, minute, tzinfo=ZoneInfo("Asia/Ho_Chi_Minh")).timestamp()

    def job(self, rows=12, **config):
        status, made = self.request("POST", "/v1/train/jobs", {"name": "Trợ lý code", "about": "write code", "kind": "experts", "data": {"source": "upload"}, "config": config})
        self.assertEqual((status, made["kind"], made["pack"]), (200, "experts", False), made)
        ident = made["id"]
        body = [b"".join(json.dumps({"prompt": f"question {i}", "completion": f"somebody's answer {i}"}).encode() + b"\n" for i in range(rows))]
        self.center.upload(ident, "rows.jsonl", lambda n: body.pop() if body else b"", len(body[0]))
        self.center.prepare(ident, {"mapping": {"user": "prompt", "assistant": "completion"}, "eval_share": 0.25})
        return ident

    def rows(self, ident, name):
        return store.read_lines(self.center.store.folder(ident) / "data" / name)

    def restart(self):
        self.center.close()
        self.center = self.make_center()
        self.center.start()

    def test_from_the_draft_to_an_alias(self):
        self.fake["fits"] = [384, 320]
        ident = self.job()
        self.wait_state(ident, "ready")
        self.assertEqual(self.center.detail(ident)["data"]["answers"], {"own": 0, "done": 0, "left": 12})
        with self.assertRaisesRegex(Conflict, "at night only"):
            self.center.act(ident, "start")
        self.center.edit(ident, {"config": {"size": "specialist"}})
        self.center.act(ident, "queue")
        time.sleep(0.4)
        told = self.center.detail(ident)
        self.assertEqual((told["state"], told["why"], self.engine.reply.requests), ("queued", "waiting for the night window", []))

        self.now[0] = "23:30"
        J.until(lambda: len(self.rows(ident, answers.FILE)) >= 3, "three answers")
        self.assertEqual(self.get(ident)["state"], "answering")
        self.now[0] = "07:00"                                       # the end of the window
        self.assertEqual(self.wait_state(ident, "paused")["hold"], "window")
        self.assertEqual(self.center.detail(ident)["why"], "waiting for the night window")
        self.center.act(ident, "resume")                            # by day it does not go on, whoever asks
        time.sleep(0.4)
        self.assertEqual(self.get(ident)["state"], "paused")
        kept = len(self.rows(ident, answers.FILE))
        self.restart()                                              # what was written is there after a restart
        self.fake["step_s"] = 0.3
        self.now[0] = "23:30"
        self.wait_state(ident, "running")                           # the same night
        got = self.rows(ident, answers.FILE)
        self.assertEqual((len(got), len({r["key"] for r in got}), kept >= 3), (12, 12, True))
        train, held = self.rows(ident, "train.jsonl"), self.rows(ident, "eval.jsonl")
        self.assertEqual((len(train), len(held)), (9, 3))
        said = train[0]["messages"][-1]
        self.assertEqual((said["content"], said["reasoning_content"].strip(), train[0]["reasoning_effort"], train[0]["by"]["at"]), ("An answer of its own.", "I think.", "medium", HERE))
        self.assertNotIn("somebody", json.dumps(train + held))
        self.assertTrue(all("_experts" not in s for _, s in self.engine.reply.requests))

        J.until(lambda: (self.get(ident)["progress"].get("tokens") or {}).get("done"), "tokens read")
        self.center.act(ident, "pause")
        self.wait_state(ident, "paused")
        self.fake["step_s"] = 0.05
        self.center.act(ident, "resume")
        job = self.wait_state(ident, "done")
        asked = json.loads((self.center.store.folder(ident) / "job.json").read_text())
        self.assertEqual((asked["least"], asked["counts"], asked["guard_share"], asked["guards"], asked["batch_tokens"]),
                         (256, [384, 320, 256], 0.8, str(self.center.store.root / "guards"), 4096))
        self.assertNotIn("expert_list", asked)
        self.assertEqual([v["v"] for v in job["versions"]], [1])
        found = self.center.detail(ident)["versions"][0]["found"]
        self.assertEqual((found["proposed"], found["fits"]["256"]), (320, False))

        # into use: the proposal at once, a list that did not pass only when the owner says so
        path = f"/v1/train/jobs/{ident}/versions/1/"
        status, told = self.request("POST", path + "publish", {"count": 256})
        self.assertEqual(status, 409)
        self.assertRegex(told["error"]["message"], r"would suffer: .*knowledge \(66%")
        status, told = self.request("POST", path + "publish", {})
        self.assertEqual((status, told["list"]), (202, {"id": "tro-ly-code", "v": 1, "count": 320}))
        first = expert_modes.LIBRARY.digest("tro-ly-code")
        self.assertEqual(self.request("POST", path + "publish", {"count": 256, "confirm": True})[0], 202)
        self.assertNotEqual(expert_modes.LIBRARY.digest("tro-ly-code"), first)
        kept = json.loads((self.modes / "tro-ly-code.json").read_text())
        self.assertEqual((kept["source"], kept["job"], kept["measured"]), ("own data: Trợ lý code, 12 rows", ident, found["counts"]["256"]))

        # beside the full model, without an adapter
        self.engine.reply.requests.clear()
        self.assertEqual(self.request("POST", path + "compare", {})[0], 202)
        with self.assertRaises(Conflict):
            self.center.version(ident, 1, "withdraw")
        J.until(lambda: self.center.detail(ident)["versions"][0]["report"] and self.get(ident)["state"] == "done", "the comparison")
        report = self.center.detail(ident)["versions"][0]["report"]
        self.assertEqual([f["name"] for f in report["faults"]], [*evaluate.FAULTS, "Wrong tool call"])
        n = len(evaluate.REGRESSION) + 3
        used = [s.get("_experts") for _, s in self.engine.reply.requests]
        self.assertEqual(used.count(expert_modes.LIBRARY.digest("tro-ly-code")), n)

        version = self.center.store.folder(ident) / "versions" / "v1"
        (version / "eval.partial.json").write_text("{}")
        self.center.version(ident, 1, "publish", {"count": 384})
        self.assertEqual([p.name for p in version.glob("eval*")], [])           # nothing of the other list's comparison is left

        # out again: not while something uses it
        reg = {"adapters": {}, "aliases": {"coder": {"adapters": [], "defaults": {"expert_mode": "tro-ly-code"}}}}
        self.svc.lora_library = types.SimpleNamespace(registry=lambda: reg)
        self.addCleanup(setattr, self.svc, "lora_library", None)
        with self.assertRaisesRegex(Conflict, "the alias coder"):
            self.center.version(ident, 1, "withdraw")
        reg["aliases"] = {}
        other = self.center.store.create("on it", "", {"source": "none"}, {**settings.DEFAULT_CONFIG, "expert_mode": "tro-ly-code"})["id"]
        with self.assertRaisesRegex(Conflict, "the training job on it"):
            self.center.version(ident, 1, "withdraw")
        self.center.store.delete(other)
        for call in (lambda: self.center.act(ident, "delete"), lambda: self.center.version(ident, 1, "delete")):
            with self.assertRaisesRegex(Conflict, "remove the list first"):
                call()
        self.assertIsNone(self.center.version(ident, 1, "withdraw")["list"])
        self.assertFalse((self.modes / "tro-ly-code.json").exists())
        self.svc.lora_library = None

        # again: every answer is there, so it needs no night
        self.center.act(ident, "start")
        J.until(lambda: len(self.get(ident)["versions"]) == 2 and self.get(ident)["state"] == "done", "v2")
        self.center.act(ident, "delete")

    def test_the_program_of_each_kind_of_job(self):
        ident = self.job()
        lora = self.request("POST", "/v1/train/jobs", {"name": "A style", "about": "write", "data": {"source": "upload"}})[1]["id"]
        self.center.cfg = train_settings(json.dumps({"path": self.center.cfg["path"]}))         # as a server without "module" has it
        programs = [self.center._command(self.center.store.folder(i))[0][2] for i in (ident, lora)]
        self.assertEqual(programs, ["train.prune", "train.run"])

    def test_a_new_run_starts_without_the_old_sums(self):
        self.now[0] = "23:30"
        ident = self.job()
        self.wait_state(ident, "ready")
        sums = self.center.store.folder(ident) / "sums.npz"         # of a run that was stopped; the trainer refuses it when the data or the size changed
        sums.write_bytes(b"old")
        self.center.act(ident, "queue")
        self.wait_state(ident, "done")
        self.assertFalse(sums.exists())

    def test_no_count_inside_the_limits(self):
        self.fake["fits"] = []
        self.now[0] = "23:30"
        ident = self.job()
        self.wait_state(ident, "ready")
        self.center.act(ident, "queue")
        self.wait_state(ident, "done")
        found = self.center.detail(ident)["versions"][0]["found"]
        self.assertIsNone(found["proposed"])
        with self.assertRaises(store.Invalid):
            self.center.version(ident, 1, "publish", {})
        self.center.version(ident, 1, "publish", {"count": 384, "confirm": True})

    def test_what_it_refuses(self):
        ident = self.job(rows=5)
        self.assertIn("5 usable rows", self.wait_state(ident, "draft")["why"])
        ident = self.job()
        self.wait_state(ident, "ready")
        for bad in ({"size": "tiny"}, {"rank": 8}, {"tokens": 5}, {"guard_share": 0}):
            with self.assertRaises(store.Invalid):
                self.center.edit(ident, {"config": bad})
        with self.assertRaises(Conflict):
            self.center.advise(ident, {})
        self.assertIsNone(self.center.try_config(ident, {"config": {}})["plan"])
        copy = self.center.act(ident, "duplicate")
        self.assertEqual((copy["kind"], self.get(copy["id"])["config"]), ("experts", settings.DEFAULT_LIST))
        (Path(self.tmp) / "train" / "guards").rmdir()
        with self.assertRaisesRegex(Conflict, "general texts"):
            self.center.act(ident, "queue")


class Rows(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.dir = Path(tmp.name)

    def make(self, train, held=(), **config):
        store.write_lines(self.dir / "rows.jsonl", train)
        store.write_lines(self.dir / "rows-eval.jsonl", held)
        return answers.Rows(self.dir, {"tokens": 10_000, "max_len": 1000, **config}, len, "m", ["m", "m-uncen"], "m")

    @staticmethod
    def row(i, **more):
        return {"messages": [{"role": "system", "content": "s"}, {"role": "user", "content": f"q{i}"}, {"role": "assistant", "content": "old"},
                             {"role": "user", "content": "more"}, {"role": "assistant", "content": "older"}], **more}

    def test_own_rows_stay_and_the_others_are_asked_up_to_their_first_question(self):
        here = {"model": "m-uncen", "at": HERE}
        rows = self.make([self.row(0, by=here), self.row(1, by={"model": "m", "at": "another server"}), self.row(2, synthetic=True), self.row(3)], [self.row(4)])
        self.assertEqual((rows.own, [(side, asked[-1]["content"], len(asked)) for side, _, asked in rows.todo]), (2, [("eval", "q4", 2), ("train", "q1", 2), ("train", "q3", 2)]))

    def test_rows_are_held_back_when_none_were(self):
        rows = self.make([self.row(i, synthetic=True) for i in range(100)])
        self.assertEqual((len(rows.done["eval"]), len(rows.done["train"])), (30, 70))

    def test_enough_tokens_end_the_asking(self):
        rows = self.make([self.row(i) for i in range(300)], tokens=50)
        self.assertEqual(len(rows.todo), answers.ASKED)
        call = lambda model, messages, cancel, **kw: {"content": "x" * 20}
        answers.write(rows, call, threading.Event(), 5, lambda: None)
        self.assertGreaterEqual(rows.tokens, 50)
        self.assertEqual((len(rows.done["eval"]), rows.left()), (30, 0))
        self.assertLess(len(rows.done["train"]), 10)
        again = answers.Rows(self.dir, rows.config, len, "m", ["m"], None)
        self.assertEqual((again.left(), again.save()["eval"]), (0, 30))

    def test_a_dropped_call_is_asked_again_and_a_failing_engine_ends_it(self):
        rows, tries, most, at_work = self.make([self.row(i) for i in range(12)]), {}, [0], [0]

        def call(model, messages, cancel, **kw):
            with kw["places"]:
                at_work[0] += 1
                most[0] = max(most[0], at_work[0])
                time.sleep(0.02)
                at_work[0] -= 1
            q = messages[-1]["content"]
            tries[q] = tries.get(q, 0) + 1
            if q == "q3" and tries[q] == 1:
                raise Cancelled
            return {"content": "", "cut": True} if q == "q5" else {"content": "a", "reasoning_content": "t"}
        answers.write(rows, call, threading.Event(), 3, lambda: None)
        self.assertEqual((tries["q3"], rows.answered, rows.left(), most[0] <= 3), (2, 12, 0, True))
        self.assertEqual(sum(len(v) for v in rows.done.values()), 11)           # one was still thinking at its end

        rows = self.make([self.row(i) for i in range(20, 40)])

        def broken(*a, **kw):
            raise RuntimeError("HTTP 503")
        with unittest.mock.patch.object(answers, "TRIES", 1), self.assertRaisesRegex(RuntimeError, "503"):
            answers.write(rows, broken, threading.Event(), 5, lambda: None)
        cancel = threading.Event()

        def waits(model, messages, mine, **kw):
            cancel.set()
            mine.wait(10)
            raise Cancelled
        with self.assertRaises(Cancelled):
            answers.write(rows, waits, cancel, 5, lambda: None)

    def test_faults_without_a_judge(self):
        said = lambda text, **more: {"content": text, "tool_calls": [], **more}
        good, loop = said("Hà Nội là thủ đô của Việt Nam và là một thành phố lớn."), said("Yes. " + "and so it goes on " * 6)
        found = evaluate.count_faults([("Thủ đô của Việt Nam là gì và ở đâu?", good, loop), ("What is it and where is it?", said("It is the one that is in the box."), said("It is", cut=True))], [])
        self.assertEqual([(f["base"], f["adapter"], f["total"]) for f in found], [(0, 1, 2), (0, 1, 2), (0, 1, 2)])
        self.assertIn("Do not use it", evaluate.recommend(None, [], evaluate.LIST, found))
        judged = lambda win, loss: {"win": win, "tie": 20 - win - loss, "loss": loss, "n": 20, "ci": [0.3, 0.7]}
        self.assertTrue(evaluate.recommend(judged(3, 3), [], evaluate.LIST).startswith("Use it: no loss was seen"))
        self.assertTrue(evaluate.recommend(judged(3, 5), [], evaluate.LIST).startswith("Not proven"))


if __name__ == "__main__":
    unittest.main()
