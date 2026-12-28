"""LoRA training jobs (serve/train): data checks, the state machine with a fake trainer in its own process
(train/fake_run.py), a request arriving while it trains, a restart, the night window and the HTTP routes. No GPU."""
import datetime as dt
import http.client
import json
import os
import shutil
import sys
import tempfile
import threading
import time
import unittest
from pathlib import Path
from unittest import mock
from zoneinfo import ZoneInfo

from serve import ROOT
from serve.engine.errors import EngineDied
from serve.frontend import ChatTemplate
from serve.handler import serve
from serve.router import Router
from serve.service import Service
from serve.tests.test_sleep import SleepyEngine
from serve.train import data, evaluate, runner, store
from serve.train.manager import Conflict, TrainCenter
from serve.util.text import ByteTokenizer

ROWS = [{"prompt": f"question {i}", "completion": f"answer {i}"} for i in range(12)]


class ParkedEngine(SleepyEngine):
    """A sleeping engine that says what it needs back, as the real one does."""

    def on_sleep(self):
        """What happens while the engine goes to sleep."""

    def sleep(self, ram_check=None, timeout=120.0, deep=False):
        self.on_sleep()
        got = super().sleep(ram_check, timeout, deep)
        self.parked = {0: 100}
        return got

    def discard(self):
        self.asleep = False


def until(check, what: str, seconds: float = 20.0):
    end = time.monotonic() + seconds
    while time.monotonic() < end:
        got = check()
        if got:
            return got
        time.sleep(0.02)
    raise AssertionError(f"timed out waiting for {what}")


class Base(unittest.TestCase):
    fake: dict = {}
    kill_s = 8.0

    def setUp(self):
        self.tmp = tempfile.mkdtemp()
        self.addCleanup(shutil.rmtree, self.tmp, True)
        for patch in (mock.patch.object(runner, "TICK_S", 0.05), mock.patch.object(runner, "ASAP_S", 0.3)):
            patch.start()
            self.addCleanup(patch.stop)
        tok = ByteTokenizer()
        self.engine = ParkedEngine(tok)
        self.svc = Service(self.engine, tok, ChatTemplate.from_file(ROOT / "serve" / "chat_template.jinja"))
        patch = mock.patch.object(self.svc, "park_refusal", return_value=None)
        patch.start()
        self.addCleanup(patch.stop)
        self.router = Router([self.svc])
        self.httpd = serve(self.router, port=0)
        self.port = self.httpd.server_address[1]
        self.center = self.make_center()
        self.center.start()

    def make_center(self):
        center = TrainCenter({"path": os.path.join(self.tmp, "train"), "python": sys.executable, "code": str(ROOT),
                              "module": "train.fake_run"}, self.svc, lambda: list(self.router.engines), host="127.0.0.1",
                             port=self.port, free_mib=lambda gpu: 10_000, kill_s=self.kill_s, quiet=os.path.join(self.tmp, "quiet"),
                             gpu_lock=os.path.join(self.tmp, "gpu.lock"))
        center.runner.last_user = 0             # the server has been idle for long
        describe = center.runner.describe
        center.runner.describe = lambda job: {**describe(job), "fake": self.fake}
        self.svc.train, self.svc.gpu_tenant = center, center.runner
        return center

    def tearDown(self):
        self.center.close()
        self.router.stop()
        self.httpd.shutdown()
        self.httpd.server_close()

    # -- helpers --
    def job(self, **config):
        ident = self.center.create({"name": "Film Maker", "about": "talk about films", "data": {"source": "upload"},
                                    "config": {"max_steps": 4, **config}})["id"]
        body = "".join(json.dumps(r) + "\n" for r in ROWS).encode()
        left = [body]
        self.center.upload(ident, "rows.jsonl", lambda n: left.pop() if left else b"", len(body))
        self.center.prepare(ident, {"mapping": {"user": "prompt", "assistant": "completion"}, "eval_share": 0.25})
        self.wait_state(ident, "ready")
        return ident

    def get(self, ident):
        return self.center.store.get(ident)

    def wait_state(self, ident, *states):
        try:
            return until(lambda: self.get(ident)["state"] in states and not self.get(ident)["busy"] and self.get(ident), str(states))
        except AssertionError:
            job = self.get(ident)
            raise AssertionError(f"wanted {states}: {job['state']}, {job['why']!r}, "
                                 f"{self.center.runner.log_tail(ident, 8)}") from None

    def wait_step(self, ident, step=1):
        until(lambda: self.center.runner.state_of(ident).get("step", 0) >= step, f"step {step}")

    def request(self, method, path, body=None, headers=None):
        conn = http.client.HTTPConnection("127.0.0.1", self.port, timeout=30)
        try:
            raw = body if isinstance(body, bytes) else None if body is None else json.dumps(body).encode()
            conn.request(method, path, body=raw, headers={"Content-Type": "application/json", **(headers or {})})
            response = conn.getresponse()
            return response.status, json.loads(response.read() or b"{}")
        finally:
            conn.close()

    def chat(self):
        return self.request("POST", "/v1/chat/completions", {"messages": [{"role": "user", "content": "hi"}], "max_tokens": 8,
                                                           "reasoning_effort": "none"})


class Run(Base):
    def test_the_job_learns_where_the_engines_ram_copy_is(self):
        """An engine that shares its experts (INFO experts_fd): the trainer gets the path; else it reads the pack."""
        job = {"config": {}, "data": {}}
        self.assertIsNone(self.center._describe(job)["experts_ram"])
        self.engine.info, self.engine.proc = {"experts_fd": 57}, mock.Mock(pid=4321)
        with mock.patch.object(self.engine, "alive", return_value=True):
            self.assertEqual(self.center._describe(job)["experts_ram"], "/proc/4321/fd/57")
        with mock.patch.object(self.engine, "alive", return_value=False):
            self.assertIsNone(self.center._describe(job)["experts_ram"])

    def test_prepare_start_done_and_versions(self):
        ident = self.job()
        got = self.center.detail(ident)
        self.assertEqual((got["data"]["train"], got["data"]["eval"]), (9, 3))
        self.center.act(ident, "start")
        job = self.wait_state(ident, "done")
        self.assertEqual([v["v"] for v in job["versions"]], [1])
        self.assertEqual(job["progress"]["step"], 4)
        self.assertEqual(job["progress"]["trainer"], self.center._trainer())
        self.assertEqual(self.engine.sleeps, 1)
        self.assertTrue(self.engine.deep)                            # the trainer gets the engine's RAM too
        until(lambda: not self.engine.asleep, "the wake after the run")
        detail = self.center.detail(ident)
        self.assertEqual(detail["trainer"]["phase"], "done")
        self.assertEqual(len(detail["metrics"]["train"]), 4)
        self.assertIsNone(detail["adapter"])
        self.assertIn("no LoRA library", " ".join(self.center.report(ident, 1)["notes"]))
        written = json.loads((self.center.store.folder(ident) / "job.json").read_text())
        self.assertEqual(written["base_alias"], self.svc.model)
        # a finished job trains again from a version; its old one stays
        with self.assertRaises(store.Invalid):
            self.center.edit(ident, {"config": {"init_from": "v7"}})
        self.center.edit(ident, {"config": {"init_from": "v1"}})
        self.center.act(ident, "start")
        until(lambda: [v["v"] for v in self.get(ident)["versions"]] == [1, 2] and self.get(ident)["state"] == "done", "v2")
        self.center.version(ident, 1, "delete")
        self.assertEqual([v["v"] for v in self.get(ident)["versions"]], [2])

    def test_new_data_on_a_finished_job_starts_from_nothing(self):
        ident = self.job()
        self.center.act(ident, "start")
        folder = self.center.store.folder(ident)
        self.wait_state(ident, "done")
        (folder / "checkpoints").mkdir(exist_ok=True)
        (folder / "checkpoints" / "step").write_text("4")            # what a real run leaves
        self.center.prepare(ident, {"mapping": {"user": "prompt", "assistant": "completion"}, "limit": 8})
        self.wait_state(ident, "ready")
        self.center.act(ident, "start")
        until(lambda: self.get(ident)["state"] == "done" and len(self.get(ident)["versions"]) == 2, "v2")
        self.assertEqual(len([r for r in store.read_lines(folder / "metrics.jsonl") if "loss" in r]), 4)

    def test_copies_are_numbered(self):
        ident = self.job()
        first = self.center.act(ident, "duplicate")
        second = self.center.act(ident, "duplicate")
        of_a_copy = self.center.act(first["id"], "duplicate")
        self.assertEqual([first["name"], second["name"], of_a_copy["name"]],
                         ["Film Maker (copy)", "Film Maker (copy 2)", "Film Maker (copy 3)"])

    def test_verbs_refuse_what_the_state_does_not_allow(self):
        ident = self.center.create({"name": "x", "data": {"source": "none"}})["id"]
        for verb in ("start", "queue", "resume", "stop", "pause", "unqueue"):
            with self.assertRaises(Conflict, msg=verb):
                self.center.act(ident, verb)
        self.center.act(ident, "delete")
        with self.assertRaises(KeyError):
            self.center.detail(ident)

    def test_failed_trainer_fails_the_job_and_wakes_the_engine(self):
        self.fake = {"fail": "the loss is NaN"}
        ident = self.job()
        self.center.act(ident, "start")
        self.assertEqual(self.wait_state(ident, "failed")["why"], "the loss is NaN")
        until(lambda: not self.engine.asleep, "the wake")

    def test_out_of_card_memory_goes_on_from_the_checkpoint_with_more_room(self):
        self.fake = {"oom_below": 8000, "save_at": 1}
        ident = self.job()
        self.center.act(ident, "start")
        job = self.wait_state(ident, "done")
        self.assertEqual((job["run"]["oom"], job["run"]["reserve_mib"]), (2, 5000 + 2 * 1536))
        folder = self.center.store.folder(ident)
        self.assertEqual(json.loads((folder / "job.json").read_text())["vram_reserve_mib"], 8072)
        steps = [r["step"] for r in store.read_lines(folder / "metrics.jsonl") if "loss" in r]
        self.assertEqual(steps, [1, 2, 2, 2, 3, 4])                 # each retry goes on after step 1's checkpoint
        log = (folder / "log.txt").read_text()
        self.assertIn("retry 1 of 3", log)
        self.assertIn("retry 2 of 3 from the last checkpoint, working room 8072 MiB", log)

    def test_out_of_card_memory_fails_after_three_retries(self):
        self.fake = {"oom_below": 1 << 30}
        ident = self.job()
        self.center.act(ident, "start")
        job = self.wait_state(ident, "failed")
        self.assertEqual((job["run"]["oom"], job["run"]["reserve_mib"]), (3, 5000 + 3 * 1536))
        self.assertIn("out of card memory 4 times", job["why"])
        until(lambda: not self.engine.asleep, "the wake")

    def test_regression_reads_water_in_latex(self):
        check = next(c for _, ident, _, _, c in evaluate.REGRESSION if ident == "water")
        for text in ("H2O", "H₂O", "**$H_2O$**", "$H_{2}O$", "\\text{H}_2\\text{O}"):
            self.assertTrue(check({"content": text}), text)
        self.assertFalse(check({"content": "H2SO4"}))

    def test_pause_resume_stop(self):
        self.fake = {"step_s": 0.3}
        ident = self.job(max_steps=40)
        self.center.act(ident, "start")
        self.wait_step(ident)
        self.center.act(ident, "pause")
        job = self.wait_state(ident, "paused")
        self.assertEqual(job["hold"], "user")
        until(lambda: not self.engine.asleep, "the wake")
        time.sleep(0.5)
        self.assertEqual(self.get(ident)["state"], "paused")        # the owner's pause is not resumed by itself
        step = job["progress"]["step"]
        self.center.act(ident, "resume")
        self.wait_step(ident, step + 1)
        self.center.act(ident, "stop")
        job = self.wait_state(ident, "stopped")
        self.assertEqual([v["v"] for v in job["versions"]], [1])     # the stopped run's weights are kept

    def test_a_job_does_not_go_on_with_another_pack(self):
        self.fake = {"step_s": 0.3}
        ident, other = self.job(max_steps=40), self.job()
        self.engine.model_path = "/packs/one.basalt"
        self.center.act(ident, "start")
        self.wait_step(ident)
        self.center.act(ident, "pause")
        self.wait_state(ident, "paused")
        self.engine.model_path = "/packs/two.basalt"
        with self.assertRaisesRegex(Conflict, "it began on one.basalt"):
            self.center.act(ident, "resume")
        self.center.store.update(ident, hold="engine")              # as after a request or a restart: it would go on by itself
        until(lambda: "it began on one.basalt" in self.get(ident)["why"], "the reason")
        self.center.act(other, "start")                             # the others pass it
        self.wait_state(other, "done")
        self.assertEqual(self.get(ident)["state"], "paused")
        self.engine.model_path = "/moved/one.basalt"
        self.wait_state(ident, "running")
        self.assertEqual(self.get(ident)["why"], "")


class Requests(Base):
    fake = {"step_s": 0.3}

    def idle_minutes(self, minutes):
        self.center.queue({"window": {"idle_min": minutes}})

    def test_a_request_pauses_the_run_is_served_and_the_run_goes_on_when_idle(self):
        self.idle_minutes(0.02)                                      # 1.2 s
        ident = self.job(max_steps=40)
        self.center.act(ident, "start")
        self.wait_step(ident, 2)
        self.assertTrue(self.engine.asleep)
        began = time.monotonic()
        status, body = self.chat()
        took = time.monotonic() - began
        self.assertEqual(status, 200, body)
        self.assertLess(took, 8)
        self.assertEqual(body["choices"][0]["message"]["content"], "Hello.")
        self.assertIsNotNone(self.center.runner.state_of(ident).get("step"))
        job = self.get(ident)
        self.assertEqual((job["state"], job["hold"]), ("paused", "chat"))
        step = self.center.runner.state_of(ident)["step"]
        self.wait_state(ident, "running")
        self.assertGreater(time.monotonic() - began, 1.1)           # not before the idle time after the request
        self.wait_step(ident, step + 1)                            # from its checkpoint on

    def test_a_request_while_the_engine_goes_to_sleep_turns_it_back(self):
        self.idle_minutes(0.02)
        ident = self.job()
        answers, threads = [], []

        def request():
            self.engine.on_sleep = lambda: None                      # the first sleep only
            threads.append(threading.Thread(target=lambda: answers.append(self.chat()[0])))
            threads[0].start()
            until(lambda: self.center.runner.last_user > came, "the request's arrival")

        came = self.center.runner.last_user
        self.engine.on_sleep = request
        self.center.act(ident, "start")
        until(lambda: answers, "the answer")
        self.assertEqual(answers, [200])
        self.wait_state(ident, "done")                               # and the job runs once the engine is idle again
        self.assertEqual(self.engine.sleeps, 1)                      # the first one was refused, not undone after it

    def test_an_engine_that_dies_going_to_sleep_is_started_anew_for_the_next_request(self):
        self.idle_minutes(0.02)
        self.fake = {"step_s": 0.05}
        ident = self.job(max_steps=40)
        up, starts = [True], []

        def dies():
            self.engine.on_sleep = lambda: None
            up[0] = False
            raise EngineDied("the engine ended")

        def restart(tries=3):
            self.assertEqual(self.center.runner.state_of(ident).get("phase"), "paused")   # off the cards first
            starts.append(tries)
            up[0] = True

        self.engine.on_sleep = dies
        with mock.patch.object(self.engine, "alive", side_effect=lambda: up[0]), \
                mock.patch.object(self.engine, "restart", side_effect=restart, create=True):
            self.center.act(ident, "start")
            self.wait_step(ident)                                    # a dead engine holds no card: the job runs
            self.assertEqual(self.chat()[0], 200)
            self.assertEqual(len(starts), 1)
            self.wait_state(ident, "done")

    def test_many_requests_at_once_are_all_served(self):
        self.idle_minutes(5)
        ident = self.job(max_steps=40)
        self.center.act(ident, "start")
        self.wait_step(ident)
        results = []
        threads = [threading.Thread(target=lambda: results.append(self.chat()[0])) for _ in range(4)]
        for t in threads:
            t.start()
        for t in threads:
            t.join(30)
        self.assertEqual(results, [200] * 4)
        self.assertEqual(self.wait_state(ident, "paused")["hold"], "chat")

    def test_a_deaf_trainer_is_killed(self):
        self.fake = {"step_s": 0.3, "deaf": True}
        self.center.runner.kill_s = 1.0
        self.idle_minutes(5)
        ident = self.job(max_steps=40)
        self.center.act(ident, "start")
        self.wait_step(ident)
        began = time.monotonic()
        self.assertEqual(self.chat()[0], 200)
        self.assertLess(time.monotonic() - began, 6)
        self.assertEqual(self.wait_state(ident, "paused")["state"], "paused")
        self.assertFalse(self.center.runner._alive())

    def test_sleep_and_unload_take_the_cards_back(self):
        self.idle_minutes(5)
        ident = self.job(max_steps=40)
        self.center.act(ident, "start")
        self.wait_step(ident)
        status, body = self.request("POST", "/sleep", {})
        self.assertEqual(status, 200, body)
        self.assertEqual(self.wait_state(ident, "paused")["state"], "paused")
        self.assertFalse(self.center.runner._alive())
        time.sleep(0.5)
        self.assertEqual(self.get(ident)["state"], "paused")        # the outside owner has the cards: no resume

    def test_the_trainings_own_requests_do_not_count(self):
        before = self.center.runner.last_user
        self.center.runner.arrived("basalt-train")
        self.center.runner.arrived("basalt-canary")
        self.assertEqual(self.center.runner.last_user, before)
        cancel = threading.Event()
        with self.center.runner.call(cancel):
            self.center.runner.arrived("someone")
        self.assertTrue(cancel.is_set())


class Restart(Base):
    fake = {"step_s": 0.3}

    def test_a_running_job_is_paused_and_goes_on(self):
        ident = self.job(max_steps=40)
        self.center.act(ident, "start")
        self.wait_step(ident, 2)
        self.center.close()
        self.assertFalse(self.center.runner._alive())
        self.center = self.make_center()                            # not started yet: what the files say
        job = self.get(ident)
        self.assertEqual((job["state"], job["hold"]), ("paused", "restart"))
        self.center.queue({"window": {"idle_min": 0.01}})
        step = self.center.runner.state_of(ident).get("step", 0)
        self.center.start()
        self.wait_state(ident, "running")
        self.wait_step(ident, step + 1)

    def test_a_job_that_was_running_when_the_server_died(self):
        ident = self.job()
        self.center.store.update(ident, state="running")
        self.center.close()
        self.center = self.make_center()
        self.assertEqual(self.get(ident)["state"], "paused")


class Schedule(Base):
    def at(self, hhmm):
        hour, minute = map(int, hhmm.split(":"))
        return dt.datetime(2026, 12, 23, hour, minute, tzinfo=ZoneInfo("Asia/Ho_Chi_Minh")).timestamp()

    def test_the_window_over_midnight(self):
        r = self.center.runner
        for hhmm, open_ in (("22:59", False), ("23:00", True), ("03:00", True), ("06:59", True), ("07:00", False),
                            ("12:00", False)):
            r.clock = lambda: self.at(hhmm)
            self.assertEqual(r.window_open(), open_, hhmm)
        self.center.queue({"window": {"start": "09:00", "end": "17:00"}})
        r.clock = lambda: self.at("12:00")
        self.assertTrue(r.window_open())
        self.center.queue({"window": {"enabled": False}})
        self.assertFalse(r.window_open())
        with self.assertRaises(store.Invalid):
            self.center.queue({"window": {"start": "25:00"}})

    def test_queued_jobs_run_in_order_inside_the_window_only(self):
        self.center.queue({"window": {"idle_min": 0}})
        now = ["12:00"]
        self.center.runner.clock = lambda: self.at(now[0])
        self.center.runner.last_user = 0
        first, second = self.job(), self.job()
        self.center.act(first, "queue")
        self.center.act(second, "queue")
        self.center.queue({"order": [second, first]})
        with self.assertRaises(Conflict):
            self.center.queue({"order": [first]})
        time.sleep(0.5)
        self.assertEqual([self.get(i)["state"] for i in (first, second)], ["queued", "queued"])
        self.assertEqual(self.center.overview()["runner"]["why"], "waiting for the night window")
        told = self.center.overview()["jobs"][0]["data"]                                          # enough for the way in small
        self.assertEqual((sorted(told), told["source"], told["blocks"], told["rows"] > 0), (["blocks", "rows", "source", "tests"], self.get(first)["data"]["source"], 0, True))
        now[0] = "23:30"
        self.wait_state(second, "done")
        self.wait_state(first, "done")
        self.assertLess((self.center.store.folder(second) / "versions" / "v1").stat().st_mtime,
                        (self.center.store.folder(first) / "versions" / "v1").stat().st_mtime)

    def test_the_window_end_pauses(self):
        self.fake = {"step_s": 0.3}
        self.center.queue({"window": {"idle_min": 0}})
        now = ["23:30"]
        self.center.runner.clock = lambda: self.at(now[0])
        self.center.runner.last_user = 0
        ident = self.job(max_steps=40)
        self.center.act(ident, "queue")
        self.wait_step(ident)
        now[0] = "07:00"
        job = self.wait_state(ident, "paused")
        self.assertEqual(job["hold"], "window")
        until(lambda: not self.engine.asleep, "the wake at the window's end")


class Http(Base):
    def test_routes_upload_and_guards(self):
        status, made = self.request("POST", "/v1/train/jobs", {"name": "web", "data": {"source": "upload"}})
        self.assertEqual(status, 200, made)
        path = f"/v1/train/jobs/{made['id']}/upload?name=a.csv"
        body = b"prompt,completion\nhi,hello\n"
        own = {"Content-Type": "application/octet-stream", "Origin": f"http://127.0.0.1:{self.port}"}
        status, got = self.request("POST", path, body, own)
        self.assertEqual((status, got.get("rows")), (200, 1), got)
        self.assertEqual(got["mapping_guess"], {"user": "prompt", "assistant": "completion"})
        status, _ = self.request("POST", path, body, {**own, "Origin": "http://evil.example"})
        self.assertEqual(status, 403)
        status, _ = self.request("POST", path, body, {"Content-Type": "text/plain"})
        self.assertEqual(status, 415)
        status, _ = self.request("POST", "/v1/train/jobs", b"{}", {"Content-Type": "application/octet-stream"})
        self.assertEqual(status, 415)
        status, got = self.request("GET", "/v1/train")
        self.assertEqual((status, got["available"], len(got["jobs"])), (200, True, 1))
        self.assertEqual(self.request("GET", "/v1/train/jobs/t-20260101-0000")[0], 404)
        self.assertEqual(self.request("GET", "/v1/train/jobs/..%2F..")[0], 404)
        status, got = self.request("POST", "/v1/train/jobs", {"name": "", "config": {"rank": 999}})
        self.assertEqual(status, 400)
        self.assertIn("errors", got)

    def test_the_token_is_never_answered(self):
        secret = "hf_abcdefghijklmnop1234"
        status, got = self.request("POST", "/v1/engine/secrets", {"hf-token": secret})
        self.assertEqual(status, 200, got)
        for status, got in (self.request("GET", "/v1/engine/secrets"), self.request("POST", "/v1/engine/secrets", {"hf-token": secret})):
            self.assertNotIn(secret, json.dumps(got))
            self.assertEqual(got["hf-token"]["hint"], "1234")
        file = os.path.join(self.tmp, "train", "secrets.json")
        self.assertEqual(os.stat(file).st_mode & 0o777, 0o600)
        self.assertNotIn(secret, json.dumps(self.center.overview()))
        status, got = self.request("POST", "/v1/engine/secrets", {"hf-token": None})
        self.assertEqual(got["hf-token"]["set"], False)

    def test_off_without_a_center(self):
        self.svc.train = None
        status, got = self.request("GET", "/v1/train")
        self.assertEqual((status, got["available"]), (200, False))
        self.assertEqual(self.request("GET", "/v1/engine/secrets")[0], 404)
        self.svc.train = self.center


class Data(unittest.TestCase):
    def setUp(self):
        self.tmp = Path(tempfile.mkdtemp())
        self.addCleanup(shutil.rmtree, self.tmp, True)

    def prepare(self, rows, **kw):
        args = {"limit": 100, "eval_share": 0.3, "max_len": 400, "seed": 1, "count_tokens": len, **kw}
        got = data.prepare(self.tmp, rows, {"messages": "messages"}, **args)
        read = lambda name: store.read_lines(self.tmp / name)
        return got, read("train.jsonl"), read("eval.jsonl")

    def test_a_gain_that_can_be_chance_is_not_called_proven(self):
        said = lambda win, tie, loss: evaluate.recommend({"win": win, "tie": tie, "loss": loss, "n": win + tie + loss, "ci": evaluate.interval(win, tie, win + tie + loss)}, [])
        self.assertRegex(said(24, 11, 5), "^Publish: ")
        self.assertRegex(said(14, 11, 9), "^Not proven: .* may tell")
        self.assertRegex(said(9, 11, 14), "^Not proven: .* Do not publish")
        self.assertRegex(said(5, 11, 24), "^Do not publish: ")

    def test_bad_rows_are_dropped_and_counted_and_the_split_does_not_leak(self):
        def chat(q, a, **extra):
            return {"messages": [{"role": "user", "content": q}, {"role": "assistant", "content": a}], **extra}
        rows = [chat(f"q{i % 5}", f"a{i}") for i in range(20)]
        rows += [rows[0], chat("", "x"), chat("q", "y" * 500), {"messages": [{"role": "robot", "content": "x"}]},
                 {"messages": "nope"}, {"messages": [{"role": "user", "content": "no answer"}]}]
        got, train, held = self.prepare(rows)
        self.assertEqual(got["train"] + got["eval"], 20)
        first = lambda rows: {r["messages"][0]["content"] for r in rows}
        self.assertTrue(held)
        self.assertFalse(first(train) & first(held))
        kinds = " ".join(i["message"] for i in got["issues"])
        for kind in ("duplicate", "empty turn", "longer than max_len", "unsupported role", "not a list", "no assistant turn"):
            self.assertIn(kind, kinds)
        self.assertEqual(sum(n for _, n in got["histogram"]), 20)

    def test_files_and_mappings(self):
        (self.tmp / "a.txt").write_text("one\nstill one\n\ntwo\n")
        rows = list(data.read_rows(self.tmp / "a.txt", "txt", sys.executable))
        self.assertEqual([r["text"] for r in rows], ["one\nstill one", "two"])
        self.assertEqual(data.guess(["prompt", "text"]), {"user": "prompt", "assistant": "text"})
        (self.tmp / "a.json").write_text('[{"instruction": "i", "input": "n", "output": "o"}]')
        row = next(data.read_rows(self.tmp / "a.json", "json", sys.executable))
        mapping = data.check_mapping(data.guess(list(row)), list(row))
        self.assertEqual(data.to_messages(row, mapping)[0]["content"], "i\n\nn")
        for bad in ({}, {"user": "instruction"}, {"messages": "x"}, {"user": "instruction", "assistant": "nope"}):
            with self.assertRaises(data.DataError):
                data.check_mapping(bad, list(row))
        for name in ("a.pkl", "a.py", "a"):
            with self.assertRaises(data.DataError):
                data.file_type(name)


if __name__ == "__main__":
    unittest.main()
