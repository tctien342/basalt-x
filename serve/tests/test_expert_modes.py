"""Expert modes (serve/expert_modes.py): the lists, the engine's copy of them, and a request's or an alias's choice on its way there."""
from __future__ import annotations

import json
import tempfile
import threading
import types
import unittest
from pathlib import Path

from serve import config, expert_modes
from serve.engine import flags, lora
from serve.engine.flags import quality_key


class FakeEngine:
    gen = 1
    places = 2

    def __init__(self):
        self.sets, self.said = [], []

    def expert_command(self, line, timeout=30.0):
        self.said.append(line)
        word = line.split()
        if len(word) == 1:
            return json.dumps({"sets": [{"digest": d} for d in self.sets]})
        if word[1] == "PREDICTOR":
            return "OK predictor"
        if word[1] == "DROP":
            self.sets.remove(word[2])
            return "OK dropped"
        if len(self.sets) >= self.places:
            raise ValueError("ADD: all 2 places are taken")
        assert expert_modes.digest_of(Path(word[3]).read_bytes()) == word[2]
        self.sets.append(word[2])
        return "OK set"


class ExpertModes(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.dir = Path(self.tmp.name) / "modes"
        self.dir.mkdir()
        self.engine = FakeEngine()
        self.lib = expert_modes.Library(self.dir, self.engine, Path(self.tmp.name) / "scratch", 2, 8)
        for i, name in enumerate(("code", "daily", "writing")):
            self.put(name, {"0": [0, 1, 2 + i], "1": [3, 4]})
        self.addCleanup(setattr, expert_modes, "LIBRARY", expert_modes.LIBRARY)
        expert_modes.LIBRARY = self.lib

    def put(self, name, layers):
        (self.dir / f"{name}.json").write_text(json.dumps({"name": name.title(), "about": "", "source": "x", "layers": layers}))

    def test_a_number_that_moves_and_adaptive_k(self):
        self.assertEqual(expert_modes.auto("auto-128-512"), (256, 128, 512))
        self.assertEqual(expert_modes.auto("auto-320-448"), (320, 320, 448))
        self.assertEqual(expert_modes.auto("auto-128-192"), (192, 128, 192))
        self.assertEqual(expert_modes.auto("auto-256"), (256, 0, 0))
        for bad in ("auto-096-512", "auto-130-512", "auto-256-256", "auto-512-128", "auto-128-544", "code", None, 7):
            self.assertIsNone(expert_modes.auto(bad), bad)
        self.assertEqual([expert_modes.adaptive_k(v) for v in (None, 0, 10, 16, "fast", "faster")], [None, 0, 10, 16, "fast", "faster"])
        for bad in (9, 17, 42, True, "16", "slow", 12.0, ["fast"]):
            with self.assertRaises(ValueError):
                expert_modes.adaptive_k(bad)
        self.assertEqual(lora.alias_defaults("a", {"adaptive_k": 16, "expert_mode": "auto-128-512"}), (("adaptive_k", 16), ("expert_mode", "auto-128-512")))
        with self.assertRaises(lora.AdapterError):
            lora.alias_defaults("a", {"adaptive_k": 9})
        self.assertEqual(flags.experts_key({"_experts": "keep256:128:512", "adaptive_k": 14}), " expkeep=256:128:512 adaptk=14")
        self.assertEqual(flags.experts_key({"adaptive_k": 0}), "")
        self.assertEqual([expert_modes.left_out(b) for b in (None, "0", "1", "6", "16", "32")], [[], [], ["adaptive_k"], ["quality_mode", "wide"], ["missed_q2"], ["expert_prior"]])      # the engine's left_slot
        self.assertEqual([flags.experts_key({"adaptive_k": k}) for k in ("fast", "faster")], [" adaptk=42", " adaptk=74"])
        self.assertEqual(lora.alias_defaults("a", {"adaptive_k": "fast"}), (("adaptive_k", "fast"),))

    def test_what_a_slot_shows_is_what_the_engine_said(self):
        expert_modes.LIBRARY = self.lib
        for mode, said, kept in (("auto-256", None, 256), ("auto-256", "256:0.00", 256), ("auto-256", "512:0.00", 512), ("auto-256", "0:7.10", 256),
                                 ("auto-256-512", None, 256), ("auto-256-512", "384:0.00", 384), ("auto-256-512", "512:0.00", 512)):
            self.assertEqual(expert_modes.shown(mode, None, said)["kept"], kept, (mode, said))      # 512: nothing was known of the prompt, all experts

    def test_a_list_for_the_reply_only(self):
        self.assertEqual([flags.experts_key({"_experts": "ab", "expert_reads": v}) for v in (None, "list", "full")], [" experts=ab", " experts=ab", " experts=ab expreads=0"])
        self.assertEqual(flags.experts_key({"_experts": "keep256", "expert_reads": "full"}), " expkeep=256")
        self.assertEqual(flags.experts_key({"expert_reads": "full"}), "")
        for good in (None, "list", "full"):
            config.checked_sampling({"expert_reads": good})
        for bad in ("all", "", 1, True, ["full"]):
            with self.assertRaisesRegex(ValueError, "^expert_reads: "):
                config.checked_sampling({"expert_reads": bad})
        self.assertEqual(lora.alias_defaults("a", {"expert_mode": "code", "expert_reads": "full"}), (("expert_mode", "code"), ("expert_reads", "full")))
        with self.assertRaisesRegex(lora.AdapterError, "expert_reads"):
            lora.alias_defaults("a", {"expert_reads": "all"})
        code = {"expert_mode": "code"}                          # a decision's answer is a row of the prompt
        self.assertEqual(expert_modes.for_decision(code)["_experts"], self.lib.digest("code"))
        self.assertEqual(expert_modes.for_decision({**code, "expert_reads": "list"})["_experts"], self.lib.digest("code"))
        self.assertNotIn("_experts", expert_modes.for_decision({**code, "expert_reads": "full"}))

    def test_missed_q2_on_the_wire_and_in_a_request(self):
        self.assertEqual([flags.experts_key({"missed_q2": v}) for v in (None, "off", "drafts", "all")], ["", "", " q2miss=1", " q2miss=2"])
        self.assertEqual([flags.experts_key({"missed_q2": v, "_q2_alone": True}) for v in ("off", "all")], ["", " q2miss=2 q2alone=1"])
        self.assertEqual(flags.experts_key({"_experts": "ab", "adaptive_k": 14, "missed_q2": "all"}), " experts=ab adaptk=14 q2miss=2")
        for good in (None, "off", "drafts", "all"):
            config.checked_sampling({"missed_q2": good})
        for bad in ("some", "", 1, True, ["all"]):
            with self.assertRaisesRegex(ValueError, "^missed_q2: "):
                config.checked_sampling({"missed_q2": bad})

    def test_expert_prior_in_a_request(self):
        self.assertEqual([flags.experts_key({"expert_prior": v}) for v in (None, "off", "light", "medium", "strong")], ["", "", " prior=1", " prior=2", " prior=3"])
        for good in (None, *flags.EXPERT_PRIOR):
            config.checked_sampling({"expert_prior": good})
        for bad in ("some", 1, True, ["light"]):
            with self.assertRaisesRegex(ValueError, "^expert_prior: "):
                config.checked_sampling({"expert_prior": bad})

    def test_prompt_mode_in_a_request(self):
        for good in (None, "quality", "performance"):
            config.checked_sampling({"prompt_mode": good})
        for bad in ("fast", True, ["performance"]):
            with self.assertRaisesRegex(ValueError, "^prompt_mode: "):
                config.checked_sampling({"prompt_mode": bad})

    def test_a_reply_with_missed_q2(self):
        from serve.tests.test_qwen_mini_tools import service
        svc, engine = service(["Hi.\n</think>\n\nHello."] * 3)

        def ask(sampling):
            ids, thinking, cap = svc.prepare([{"role": "user", "content": "q"}], None, {}, 64)
            list(svc.run(ids, thinking, None, cap, sampling, threading.Event()))
        raw = lambda sampling: list(svc.run_raw(svc.tok.encode("raw", parse_special=True), 8, sampling, threading.Event()))
        for run in (ask, raw):
            engine.info = {}
            with self.assertRaisesRegex(ValueError, "^missed_q2: "):
                run({"missed_q2": "all"})
            engine.info = {"missed_q2": 1}
            run({"missed_q2": "drafts"})
            self.assertEqual(engine.requests[-1][1]["missed_q2"], "drafts")

    def test_the_table_and_its_name(self):
        table = expert_modes.table_of({"layers": {"0": [0, 7], "1": [3]}}, 2, 8)
        self.assertEqual(list(table), [1, 0, 0, 0, 0, 0, 0, 1, 0, 0, 0, 1, 0, 0, 0, 0])
        self.assertEqual(expert_modes.digest_of(b"a"), "af63dc4c8601ec8c")       # FNV-1a 64 of "a"
        for bad in ({}, {"0": [1]}, {"0": [1], "1": [8]}, {"0": [1], "1": [1, 1]}, {"0": [1], "1": []}, {"0": [1], "1": [True]}):
            with self.assertRaises(ValueError):
                expert_modes.table_of({"layers": bad}, 2, 8)

    def test_a_broken_file_is_left_out_of_the_list_and_refused_by_name(self):
        self.put("broken", {"0": [1]})
        self.assertEqual([r["id"] for r in self.lib.rows()], ["code", "daily", "writing"])
        self.assertEqual(self.lib.rows()[0] | {"about": "", "source": ""}, {"id": "code", "name": "Code", "about": "", "source": "", "kept": 5, "of": 16, "fewest": 2, "most": 3})
        with self.assertRaises(ValueError):
            self.lib.digest("broken")
        for name in ("none", "../code", ""):
            with self.assertRaises(ValueError):
                self.lib.digest(name)
        self.assertIsNone(self.lib.digest("full"))

    def test_a_jobs_list_is_saved_replaced_and_removed(self):
        made = {"name": "Mine", "about": "", "source": "own data", "job": "t-1", "n_expert": 8, "layers": {"0": [0, 1], "1": [2]}}
        for bad in ({"layers": {"0": [0]}}, {"layers": {"0": [0], "1": [9]}}, {"n_expert": 512}, {"job": None}):
            with self.assertRaises(ValueError):
                self.lib.save("mine", {**made, **bad})
        for name in ("full", "auto-256", "Mine", "../x", "code"):               # code: a list that no job made
            with self.assertRaises(ValueError):
                self.lib.save(name, made)
        self.assertEqual(sorted(p.name for p in self.dir.iterdir()), ["code.json", "daily.json", "writing.json"])
        self.lib.save("mine", made)
        first = self.lib.digest("mine")
        self.lib.save("mine", {**made, "layers": {"0": [0, 3], "1": [2]}})
        self.assertNotEqual(self.lib.digest("mine"), first)
        self.lib.ready(self.lib.digest("mine"))
        with self.assertRaises(ValueError):
            self.lib.save("mine", {**made, "job": "t-2"})
        with self.assertRaisesRegex(ValueError, "the alias coder"):
            self.lib.remove("mine", ["the alias coder"])
        with self.assertRaises(ValueError):
            self.lib.remove("code", [])
        self.lib.remove("mine", [])
        with self.assertRaises(ValueError):
            self.lib.digest("mine")
        with self.assertRaises(KeyError):
            self.lib.remove("mine", [])

    def test_the_engine_gets_a_list_once_and_again_after_a_restart(self):
        d = self.lib.digest("code")
        self.lib.ready(d)
        self.lib.ready(d)
        self.assertEqual([x.split()[:2] for x in self.engine.said], [["EXPSET"], ["EXPSET", "ADD"]])
        self.engine.gen, self.engine.sets = 2, []
        self.lib.ready(d)
        self.assertEqual(self.engine.sets, [d])

    def test_a_full_engine_gives_up_the_list_used_longest_ago(self):
        a, b, c = (self.lib.digest(x) for x in ("code", "daily", "writing"))
        for d in (a, b, a, c):
            self.lib.ready(d)
        self.assertEqual(self.engine.sets, [a, c])

    def test_a_request_names_a_list_there_is(self):
        config.checked_sampling({"expert_mode": "code"})
        config.checked_sampling({"expert_mode": "full"})
        for bad in ("none", 3, ""):
            with self.assertRaises(ValueError):
                config.checked_sampling({"expert_mode": bad})
        expert_modes.LIBRARY = None
        with self.assertRaises(ValueError):
            config.checked_sampling({"expert_mode": "code"})

    def test_an_alias_has_one_by_default(self):
        self.assertEqual(lora.alias_defaults("a", {"expert_mode": "code"}), (("expert_mode", "code"),))
        for bad in ("Code!", 1, ""):
            with self.assertRaises(lora.AdapterError):
                lora.alias_defaults("a", {"expert_mode": bad})

    def test_the_wire_key(self):
        self.assertEqual(quality_key({"_experts": "0123456789abcdef"}), " experts=0123456789abcdef")
        self.assertEqual(quality_key({}), "")

    def test_a_reply_runs_with_it_and_a_client_cannot_name_a_digest(self):
        from serve.tests.test_qwen_mini_tools import service
        svc, engine = service(["Hi.\n</think>\n\nHello."] * 3)
        engine.expert_command = self.engine.expert_command
        self.lib.engine, engine.gen = engine, 1

        def ask(sampling):
            ids, thinking, cap = svc.prepare([{"role": "user", "content": "q"}], None, {}, 64)
            list(svc.run(ids, thinking, None, cap, sampling, threading.Event()))
            return engine.requests[-1][1].get("_experts")
        self.assertEqual(ask({"expert_mode": "code"}), self.lib.digest("code"))
        self.assertEqual(self.engine.sets, [self.lib.digest("code")])
        self.assertIsNone(ask({"_experts": "0123456789abcdef"}))
        self.assertIsNone(ask({"expert_mode": "full"}))
        ids = svc.tok.encode("raw", parse_special=True)
        list(svc.run_raw(ids, 8, {"expert_mode": "daily"}, threading.Event()))
        self.assertEqual(engine.requests[-1][1].get("_experts"), self.lib.digest("daily"))

    def test_the_server_makes_it_from_the_model(self):
        from serve import server
        (self.dir.parent / "expert-modes").mkdir()
        geo = lora.Geometry(n_embd=8, n_vocab=8, n_layers=2, attn_every=2, v_heads=1, k_heads=1, head=8, n_expert=8)
        server.expert_modes_of(types.SimpleNamespace(models_dir=self.dir.parent), self.engine, self.dir.parent / "s", geo)
        lib = expert_modes.LIBRARY
        self.assertEqual((lib.layers, lib.experts, lib.dir.name), (2, 8, "expert-modes"))

    def test_auto_needs_the_predictor_and_gives_it_to_the_engine_once(self):
        with self.assertRaises(ValueError):
            self.lib.digest("auto-256")
        (self.dir / expert_modes.PREDICTOR).write_bytes(b"x")
        self.lib.experts = 512
        self.assertEqual([r["id"] for r in self.lib.rows()][:4], ["auto-128-512", "auto-384", "auto-256", "auto-192"])
        d = self.lib.digest("auto-256")
        self.assertEqual(quality_key({"_experts": d}), " expkeep=256")
        self.lib.ready(d)
        self.lib.ready(self.lib.digest("auto-192"))
        self.assertEqual([x for x in self.engine.said if "PREDICTOR" in x], [f"EXPSET PREDICTOR {self.dir / expert_modes.PREDICTOR}"])
        self.engine.gen = 2
        self.lib.ready(d)
        self.assertEqual(sum("PREDICTOR" in x for x in self.engine.said), 2)
        self.assertNotIn("_experts", expert_modes.for_decision({"expert_mode": "auto-256"}))
        self.assertFalse(expert_modes.listed("auto-256"))
        self.assertNotIn("auto-256", [c["value"] for c in expert_modes.choices()])

    def test_a_training_job_names_one_there_is(self):
        from serve.train import settings
        self.assertEqual(settings.check({"expert_mode": "code"})["expert_mode"], "code")
        self.assertEqual(settings.check({})["expert_mode"], "full")
        with self.assertRaises(settings.Invalid):
            settings.check({"expert_mode": "none"})
        self.assertEqual([c["value"] for c in expert_modes.choices()], ["full", "code", "daily", "writing"])


if __name__ == "__main__":
    unittest.main()
