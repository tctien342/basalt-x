"""The settings of a training job (serve/train/settings.py): the described list, every range and target, the checks between
settings, what the engine can load, stored jobs, and the routes the page and the chat use. No GPU."""
import json
import unittest
from unittest import mock

from serve.tests.test_train import Base
from serve.train import settings
from serve.train.manager import Conflict
from serve.train.store import Invalid


def errors(spec, current=None, **limits):
    try:
        settings.check(spec, current, **limits)
    except Invalid as e:
        return e.errors
    return {}


class Check(unittest.TestCase):
    def test_the_defaults_are_those_of_before_and_every_setting_is_described(self):
        self.assertEqual(settings.DEFAULT_CONFIG, {
            "base": None, "rank": 16, "alpha": 16.0, "dropout": 0.0, "targets": ["attention", "gdn"], "lr": 1e-4, "warmup": 20,
            "schedule": "cosine", "batch_tokens": 4096, "grad_accum": 1, "max_len": 4096, "max_steps": 1000, "epochs": 3.0,
            "weight_decay": 0.01, "clip": 1.0, "seed": 42, "eval_every": 50, "save_every": 50,
            "early_stop": {"metric": "eval_loss", "patience": 5, "min_delta": 0.002}, "init_from": None, "expert_mode": "full"})
        for s in settings.SETTINGS:
            self.assertTrue(s["label"] and s["help"] and s["group"] in ("targets", "common", "advanced", "other"), s["key"])
        self.assertEqual(settings.nested(settings.flat(settings.DEFAULT_CONFIG)), settings.DEFAULT_CONFIG)

    def test_targets(self):
        for name in ("attention", "gdn", "shared_expert", "lm_head"):
            self.assertEqual(settings.check({"targets": [name]})["targets"], [name])
        self.assertEqual(settings.check({"targets": ["lm_head", "gdn", "gdn", "attention"]})["targets"], ["attention", "gdn", "lm_head"])
        for bad in ([], ["mlp"], "gdn", None, [["gdn"]], ["gdn", 1]):
            self.assertIn("targets", errors({"targets": bad}), bad)

    def test_every_range(self):
        wide = {"max_len": 256, "batch_tokens": 32768}          # so that only the range itself is asked about
        for s in settings.SETTINGS:
            if "min" not in s:
                continue
            key = s["key"]
            current = settings.nested({**settings.flat(settings.DEFAULT_CONFIG), **wide, **({"max_len": 128} if key == "batch_tokens" else {})})
            for good in (s["min"], s["max"]):
                self.assertEqual(settings.flat(settings.check({key: good}, current))[key], good, key)
            low = s["min"] - 1 if s["type"] == "int" else s["min"] - 1e-9
            for bad in (low, s["max"] + 1, "5", None, True, float("nan"), *([1.5] if s["type"] == "int" else [])):
                self.assertIn(key, errors({key: bad}, current), (key, bad))

    def test_the_other_keys(self):
        self.assertEqual(settings.check({"init_from": "v3", "base": "x"}, versions={"v3": None})["init_from"], "v3")
        got = errors({"init_from": "3", "base": 7, "schedule": "linear", "nonsense": 1, "early_stop.metric2": 1})
        self.assertEqual(set(got), {"init_from", "base", "schedule", "nonsense", "early_stop.metric2"})
        for bad in ([], None, {"metric": "loss"}):
            self.assertIn("early_stop", errors({"early_stop": bad}))

    def test_early_stop_changes_one_value_in_either_form(self):
        first = settings.check({"early_stop.patience": 2})
        self.assertEqual(first["early_stop"], {"metric": "eval_loss", "patience": 2, "min_delta": 0.002})
        self.assertEqual(settings.check({"early_stop": {"min_delta": 0.1}}, first)["early_stop"], {"metric": "eval_loss", "patience": 2, "min_delta": 0.1})

    def test_the_longest_example_fits_into_the_batch(self):
        self.assertIn("max_len", errors({"max_len": 8192}))
        self.assertIn("batch_tokens", errors({"batch_tokens": 2048}))
        self.assertEqual(errors({"batch_tokens": 2048, "max_len": 2048}), {})

    def test_a_stored_job_keeps_what_would_not_be_accepted_now(self):
        old = {**settings.DEFAULT_CONFIG, "max_len": 8192, "rank": 64}
        self.assertEqual(settings.check({**old, "init_from": "v1"}, old, rank_cap=32, versions={"v1": old}), {**old, "init_from": "v1"})
        self.assertIn("rank", errors({"rank": 40}, old, rank_cap=32))

    def test_a_run_from_a_version_has_its_targets_and_rank(self):
        versions = {"v1": {"rank": 8, "targets": ["gdn", "attention"], "alpha": 8}, "v2": None}
        job = {**settings.DEFAULT_CONFIG, "rank": 8, "init_from": "v1"}
        try_ = lambda spec, current=job: errors(spec, current, versions=versions)
        self.assertEqual(try_({"init_from": "v1"}), {})
        self.assertEqual(try_({"alpha": 32}), {})                               # only rescales
        got = try_({"rank": 16})
        self.assertEqual(set(got), {"rank"})
        self.assertIn("v1 was trained with rank 8: set rank to 8, or init_from to null", got["rank"])
        for wrong in (["attention"], ["attention", "gdn", "lm_head"]):
            got = try_({"targets": wrong})
            self.assertEqual(set(got), {"targets"})
            self.assertIn("v1 was trained with gdn, attention: set targets to exactly these", got["targets"])
        self.assertEqual(set(try_({"init_from": "v1", "targets": ["gdn"]}, settings.DEFAULT_CONFIG)), {"rank", "targets"})
        self.assertEqual(try_({"init_from": "v9"}), {"init_from": "there is no version v9"})
        self.assertEqual(errors({"init_from": "v1"}), {"init_from": "there is no version v1"})      # a new job has none
        self.assertEqual(try_({"init_from": None, "rank": 16, "targets": ["lm_head"]}), {})
        self.assertEqual(try_({"init_from": "v2", "rank": 64}), {})             # its report does not say
        self.assertEqual(set(try_({"lr": 1e-5}, {**job, "rank": 16})), {"rank"})       # saved before this check

    def test_what_the_engine_can_load(self):
        self.assertIn("rank", errors({"rank": 33}, rank_cap=32))
        self.assertEqual(errors({"rank": 32}, rank_cap=32), {})
        self.assertIn("targets", errors({"targets": ["lm_head"]}, head="multi"))
        self.assertEqual(errors({"targets": ["shared_expert"]}, head="multi"), {})


class Plan(unittest.TestCase):
    def plan(self, spec=None, data=None, tok_s=100.0, ran=0):
        return settings.plan(settings.check(spec), data if data is not None else {"train_tokens": 500_000}, tok_s, ran)

    def keys(self, *args, **kw):
        return [w["key"] for w in self.plan(*args, **kw)["warnings"]]

    def test_the_numbers_against_the_two_real_runs(self):
        for tokens, steps, seen in ((515457, 290, 1038180), (301767, 168, 608964)):
            got = self.plan({"epochs": 2, "max_len": 1536}, {"train_tokens": tokens})
            self.assertAlmostEqual(got["steps"], steps, delta=0.03 * steps)
            self.assertAlmostEqual(got["tokens"], seen, delta=0.03 * seen)
            self.assertEqual(got["seconds"], round(got["tokens"] / 100))

    def test_the_step_limit_and_what_is_not_known(self):
        got = self.plan({"max_steps": 10, "warmup": 0, "grad_accum": 2})
        self.assertEqual((got["steps"], got["tokens"]), (10, round(10 * 2 * 4096 * settings.BATCH_FILL)))
        got = self.plan(data={}, tok_s=None)
        self.assertEqual((got["steps"], got["tokens"], got["seconds"], got["warnings"]), (None, None, None, []))
        got = self.plan(tok_s=None)
        self.assertEqual((got["tok_s"], got["measured"], got["seconds"]), (settings.USUAL_TOK_S, False, round(got["tokens"] / settings.USUAL_TOK_S)))
        self.assertTrue(self.plan()["measured"])

    def test_warnings(self):
        self.assertEqual(self.keys(), [])
        self.assertEqual(self.keys(data={"train_tokens": 4000}), ["warmup", "eval_every"])       # one short run: 4 steps
        self.assertEqual(self.keys({"warmup": 5000}), ["warmup"])
        self.assertEqual(self.keys({"eval_every": 5000, "save_every": 5000}), ["eval_every", "save_every"])
        self.assertEqual(self.keys({"targets": ["lm_head"]}), ["targets", "lr"])                 # alone it learns slowly at the default rate
        self.assertEqual(self.keys({"targets": ["lm_head"], "lr": 2e-4}), ["targets"])
        self.assertEqual(self.keys({"targets": ["lm_head", "attention"]}), ["targets"])
        self.assertEqual(self.plan({"targets": ["lm_head", "attention"]})["parts"], ["Attention layers", "Output layer (lm_head)"])
        self.assertEqual(self.keys({"batch_tokens": 8192}), ["batch_tokens"])
        self.assertEqual(self.keys({"batch_tokens": 8192}, ran=8192), [])
        for had in (2048, 8192):
            self.assertEqual(self.keys(data={"train_tokens": 500_000, "max_len": had}), ["max_len"])


class Library:
    def __init__(self, cap, adapters):
        self.cap, self.adapters = cap, adapters

    def r_cap(self):
        return self.cap

    def registry(self):
        return {"adapters": self.adapters, "aliases": {"basalt": {"adapters": list(self.adapters)}}}


class Jobs(Base):
    def test_the_speed_is_only_of_the_present_trainer(self):
        ident = self.job()
        now = self.center._trainer()
        self.assertRegex(now, "[0-9a-f]{12}")
        for made_by, speed in ((None, None), ("0" * 12, None), (now, 210.0)):       # before it was recorded; another trainer; this one
            self.center.store.update(ident, progress={"tok_s": 210.0, **({"trainer": made_by} if made_by else {})})
            self.assertEqual(self.center._speed(), speed)
            self.assertEqual(self.center.defaults()["estimates"]["tok_s"], speed or settings.USUAL_TOK_S)

    def test_check_keeps_nothing_and_edit_keeps_only_what_changes(self):
        ident = self.job()
        path = f"/v1/train/jobs/{ident}"
        status, got = self.request("POST", path + "/check", {"config": {"targets": ["shared_expert", "lm_head"], "rank": 8}})
        self.assertEqual((status, got["config"]["rank"], got["config"]["max_steps"]), (200, 8, 4))
        self.assertEqual(got["plan"]["parts"], ["Shared experts", "Output layer (lm_head)"])
        self.assertIn("targets", [w["key"] for w in got["plan"]["warnings"]])
        self.assertEqual(self.get(ident)["config"]["rank"], 16)
        status, got = self.request("POST", path + "/check", {"config": {"rank": 0, "lr": 1}})
        self.assertEqual((status, set(got["errors"])), (400, {"rank", "lr"}))
        self.assertEqual(self.request("POST", path + "/check", {"rank": 1})[0], 400)
        self.assertEqual(self.request("POST", path + "/edit", {"config": {"targets": ["shared_expert"], "early_stop.patience": 1}})[0], 200)
        status, got = self.request("GET", path)
        self.assertEqual((got["config"]["targets"], got["config"]["early_stop"]["patience"], got["config"]["max_steps"]), (["shared_expert"], 1, 4))
        self.assertEqual(got["plan"]["parts"], ["Shared experts"])
        self.assertLessEqual(got["plan"]["steps"], 4)

    def test_the_trainer_gets_the_settings_and_the_version_says_them(self):
        ident = self.job(targets=["attention", "lm_head"], rank=4)
        self.center.act(ident, "start")
        self.wait_state(ident, "done")
        folder = self.center.store.folder(ident)
        config = json.loads((folder / "job.json").read_text())
        self.assertEqual((config["targets"], config["rank"], config["early_stop"]["patience"]), (["attention", "lm_head"], 4, 5))
        report = folder / "versions" / "v1" / "report.json"         # the real trainer writes its settings there
        report.write_text(json.dumps({**json.loads(report.read_text()), "config": {k: config[k] for k in ("targets", "rank", "batch_tokens")}}))
        self.center.edit(ident, {"config": {"rank": 32, "targets": ["gdn"]}})
        trained = self.center.detail(ident)["versions"][0]["trained"]
        self.assertEqual((trained["parts"], trained["config"]["rank"]), (["Attention layers", "Output layer (lm_head)"], 4))
        # going on from it: refused by both routes, and nothing is kept, until the job has its targets and rank again
        for verb in ("check", "edit"):
            status, got = self.request("POST", f"/v1/train/jobs/{ident}/{verb}", {"config": {"init_from": "v1"}})
            self.assertEqual((status, set(got["errors"])), (400, {"rank", "targets"}))
            self.assertIn("set rank to 4", got["error"]["message"])
        self.assertEqual(self.get(ident)["config"]["init_from"], None)
        self.center.edit(ident, {"config": {"init_from": "v1", "rank": 4, "targets": ["lm_head", "attention"], "alpha": 64}})
        self.assertEqual(self.get(ident)["config"]["init_from"], "v1")
        with self.assertRaises(Invalid):
            self.center.edit(ident, {"config": {"init_from": "v2"}})
        with self.assertRaises(Invalid):
            self.center.create({"name": "new", "config": {"init_from": "v1"}})

    def test_a_run_that_began_keeps_its_settings(self):
        type(self).fake, before = {"step_s": 0.2}, self.fake
        self.addCleanup(setattr, type(self), "fake", before)
        ident = self.job(max_steps=50)
        self.center.act(ident, "start")
        self.wait_step(ident)
        with self.assertRaises(Conflict):
            self.center.edit(ident, {"config": {"rank": 8}})
        self.center.act(ident, "pause")
        self.wait_state(ident, "paused")
        with mock.patch.object(self.center.runner, "last_user", self.center.clock() + 3600):       # resumed, but not yet its turn
            self.center.act(ident, "resume")
            with self.assertRaises(Conflict):
                self.center.edit(ident, {"config": {"rank": 8}})
        self.center.act(ident, "stop")

    def test_a_new_run_is_checked_again_before_the_engine_sleeps(self):
        ident = self.job(max_steps=2)
        self.center.act(ident, "start")
        self.wait_state(ident, "done")
        report = self.center.store.folder(ident) / "versions" / "v1" / "report.json"
        report.write_text(json.dumps({**json.loads(report.read_text()), "config": {"targets": ["gdn"], "rank": 8}}))
        slept, good = self.engine.sleeps, self.get(ident)["config"]
        # saved before the check, a version deleted since, a value that is no longer accepted
        for change, keys in (({"init_from": "v1"}, {"rank", "targets"}), ({"init_from": "v5"}, {"init_from"}), ({"max_len": 8192}, {"max_len"}),
                             ({"targets": ["old"]}, {"targets"})):
            self.center.store.update(ident, config={**good, **change})
            for verb in ("start", "queue"):
                status, got = self.request("POST", f"/v1/train/jobs/{ident}/{verb}", {})
                self.assertEqual((status, set(got["errors"])), (400, keys), (change, verb))
            self.assertEqual(self.request("POST", f"/v1/train/jobs/{ident}/check", {"config": {}})[0], 400)
        # paused before it ever ran: a resume begins a new run
        self.center.store.update(ident, state="paused", hold="user", run={"started": False}, config={**good, "init_from": "v5"})
        self.assertEqual(self.request("POST", f"/v1/train/jobs/{ident}/resume", {})[0], 400)
        self.assertEqual((self.get(ident)["state"], self.center.store.queue(), self.engine.sleeps), ("paused", [], slept))

    def test_a_paused_run_goes_on_without_the_check(self):
        type(self).fake, before = {"step_s": 0.05}, self.fake
        self.addCleanup(setattr, type(self), "fake", before)
        ident = self.job(max_steps=30)
        self.center.act(ident, "start")
        self.wait_step(ident)
        self.center.act(ident, "pause")
        self.wait_state(ident, "paused")
        self.center.store.update(ident, config={**self.get(ident)["config"], "init_from": "v5"})     # its version is gone: not needed any more
        self.assertEqual(self.request("POST", f"/v1/train/jobs/{ident}/resume", {})[0], 200)
        self.wait_state(ident, "running", "done")
        self.wait_state(ident, "done")

    def test_the_version_of_a_queued_run_stays(self):
        ident = self.job(max_steps=2)
        self.center.act(ident, "start")
        self.wait_state(ident, "done")
        self.center.edit(ident, {"config": {"init_from": "v1"}})
        with mock.patch.object(self.center.runner, "last_user", self.center.clock() + 3600):
            self.center.act(ident, "queue")
            with self.assertRaises(Conflict):
                self.center.version(ident, 1, "delete")
            self.center.act(ident, "unqueue")
            self.center.version(ident, 1, "delete")

    def test_the_engines_cap_with_the_base_models_adapters(self):
        lib = Library(96, {"multi": {"kind": "lora", "status": "live", "targets": "lm_head×1, q_proj×12", "rank": 16}})
        ident = self.job()
        with mock.patch.object(self.svc, "lora_library", lib, create=True), mock.patch.object(self.svc, "model", "basalt"):
            described = {s["key"]: s for s in self.center.defaults()["settings"]}
            self.assertEqual((described["rank"]["max"], settings.BY_KEY["rank"]["max"]), (32, 64))
            for bad in ({"rank": 33}, {"targets": ["lm_head"]}):
                with self.assertRaises(Invalid):
                    self.center.edit(ident, {"config": bad})
            self.center.edit(ident, {"config": {"rank": 32, "targets": ["shared_expert"]}})

    def test_defaults_describe_every_setting(self):
        status, got = self.request("GET", "/v1/train/defaults")
        self.assertEqual((status, [s["key"] for s in got["settings"]]), (200, [s["key"] for s in settings.SETTINGS]))
        self.assertEqual(got["config"]["base"], self.svc.model)
