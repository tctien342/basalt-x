"""A trained version in the real LoRA library (serve/engine/lora_trained.py), and the evaluation of a finished run
through it (serve/train/manager.py), with test_lora_library's stand-in engine. No GPU."""
import json
import threading
import unittest
from pathlib import Path

import numpy as np

from serve.engine import lora
from serve.tests import test_lora_library as T
from serve.tests import test_train as J


def version(folder: Path, text: str) -> Path:
    folder.mkdir(parents=True)
    (folder / "adapter_config.json").write_text(json.dumps({"peft_type": "LORA", "r": 2, "lora_alpha": 2}))
    (folder / "adapter_model.safetensors").write_text(text)
    return folder


class Library(unittest.TestCase):
    setUp, library, convert = T.Flows.setUp, T.Flows.library, T.Flows.convert

    def wait(self, op):
        self.lib.wait()
        self.assertEqual(op["state"], "done", op.get("error"))

    def test_add_update_and_roll_back(self):
        one, two = version(self.tmp / "v1", "one"), version(self.tmp / "v2", "two")
        self.wait(self.lib.add_trained("mine", one, job="t-1", version=1, about="films"))
        reg = self.lib.registry()
        entry = reg["adapters"]["mine"]
        self.assertEqual((entry["status"], entry["source"]["type"], entry["source"]["version"]), ("testing", "trained", 1))
        alias = next(n for n, a in reg["aliases"].items() if "mine" in a.get("adapters", []))
        self.assertTrue(reg["aliases"][alias]["hidden"] or reg["aliases"][alias]["status"] == "testing")
        self.assertEqual(self.fetched, [])                                      # nothing came from the hub
        with self.assertRaises(Exception):
            self.lib.add_trained("mine", one, job="t-1", version=1)
        self.wait(self.lib.add_trained("mine", two, job="t-1", version=2))
        self.assertEqual(self.lib.registry()["adapters"]["mine"]["source"]["version"], 2)
        self.wait(self.lib.add_trained("mine", one, job="t-1", version=1))       # the roll back
        self.assertEqual(self.lib.registry()["adapters"]["mine"]["source"]["version"], 1)
        with self.assertRaises(Exception):
            self.lib.add_trained("mine", two, job="t-2", version=2)             # another job's adapter

    def test_another_version_refreshes_what_the_library_says_it_changes(self):
        def convert(ad, geometry, cache):
            rank = 4 * int(str(ad.path).rsplit("-v", 1)[1])         # version N has rank 4N
            out = self.tmp / f"{ad.name}.bsltlora"
            out.write_bytes(lora.lora_bytes([lora.Module("q_proj", 0, 1.0, np.zeros((rank, 8), np.float32),
                                                         np.zeros((8, rank), np.float32))]))
            return out, True
        self.lib._convert = convert
        self.lib.writer = type("NoCard", (), {"about_of": lambda *a: self.fail("asked for a trained adapter's model card")})()
        for n, rank in ((1, 4), (2, 8), (1, 4)):
            self.wait(self.lib.add_trained("mine", version(self.tmp / f"v{n}-{rank}-{len(self.audited)}", str(n)),
                                           job="t-1", version=n))
            self.assertEqual(self.lib.registry()["adapters"]["mine"]["rank"], rank)

    def test_a_refused_audit_registers_nothing(self):
        self.verdict = {"ok": False, "errors": ["wrong shapes"]}
        op = self.lib.add_trained("mine", version(self.tmp / "v1", "one"), job="t-1", version=1)
        self.lib.wait()
        self.assertEqual(op["state"], "failed")
        self.assertIn("wrong shapes", op["error"])
        self.assertNotIn("mine", self.lib.registry()["adapters"])


class Evaluation(J.Base):
    def with_library(self):
        lib_case = Library("test_add_update_and_roll_back")
        lib_case.setUp()
        self.addCleanup(lib_case.doCleanups)
        self.svc.lora_library = lib_case.lib
        return lib_case.lib

    def stub(self, lib):
        def call(model, messages, cancel, **kw):
            schema = kw.get("schema")
            if schema and "winner" in schema.get("properties", {}):
                return {"content": json.dumps({"winner": "tie"})}
            return {"content": "an answer of " + model}
        self.center.call = call

    def test_a_finished_run_is_tested_and_the_passing_adapter_removed(self):
        lib = self.with_library()
        self.stub(lib)
        ident = self.job(base="fam-base")
        self.center.testset(ident, {"prompts": ["Name a film.", "Why is the sky blue?"]})
        self.center.act(ident, "start")
        job = self.wait_state(ident, "done")
        self.assertEqual(job["why"], "")
        report = self.center.report(ident, 1)
        self.assertEqual((report["judge"]["n"], report["judge"]["tie"]), (2, 2))
        self.assertEqual(len(report["samples"]), 2)
        self.assertTrue(report["regression"])
        self.assertEqual(report["eval_loss"], {"base": 2.0, "adapter": 1.0})
        self.assertNotIn(f"eval-{ident}", lib.registry()["adapters"])
        # published, it is the job's adapter, testing, and the page sees which version it holds
        self.center.edit(ident, {"about": "films. " * 200})      # longer than the library keeps: cut, not refused
        out = self.center.version(ident, 1, "publish")
        lib.wait()
        self.assertEqual(out["operation"]["kind"], "add")
        self.assertEqual(lib.operation["state"], "done", lib.operation.get("error"))
        self.assertLessEqual(len(lib.registry()["adapters"]["film-maker"]["about"]), 500)
        detail = self.center.detail(ident)
        self.assertEqual(detail["adapter"], "film-maker")
        self.assertEqual(detail["versions"][0]["adapter_state"], "testing")
        with self.assertRaises(J.Conflict):
            self.center.version(ident, 1, "delete")

    def test_a_request_during_the_evaluation_drops_it_and_it_goes_on(self):
        lib = self.with_library()
        self.stub(lib)
        answer, held = self.center.call, threading.Event()

        def call(model, messages, cancel, **kw):
            if not held.is_set():
                held.set()
                with self.center.runner.call(cancel):
                    self.assertTrue(cancel.wait(20))
                raise J.runner.Cancelled
            return answer(model, messages, cancel, **kw)
        self.center.call = call
        self.center.queue({"window": {"idle_min": 0.01}})
        ident = self.job(base="fam-base")
        self.center.testset(ident, {"prompts": ["Name a film."]})
        self.center.act(ident, "start")
        self.assertTrue(held.wait(20))
        self.assertEqual(self.chat()[0], 200)
        job = self.wait_state(ident, "done")
        self.assertEqual(self.center.report(ident, 1)["judge"]["n"], 1)
        self.assertEqual(job["why"], "")


if __name__ == "__main__":
    unittest.main()
