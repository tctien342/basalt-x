"""An alias's `defaults` in the config: sampling fields and the thinking level a request of that alias leaves out.
No GPU, weights or engine."""
import unittest
from pathlib import Path

from serve.engine import lora
from serve.engine.process import ProcessEngine
from serve.frontend import ChatTemplate
from serve.service import Service
from serve.util.text import ByteTokenizer

CYBER = {"temperature": 0.7, "top_p": 0.8, "top_k": 20, "presence_penalty": 1.5, "reasoning_effort": "none"}
PLAN = lora.parse_plan({"cyber": {"kind": "lora", "path": "c"}},
                       {"q": [], "q-cyber": {"adapters": ["cyber"], "defaults": CYBER}})
INFO = {"rope_context_profiles": 1, "rope_ctx": "262144,524288", "lora": "cyber:r"}


class Config(unittest.TestCase):
    def test_every_variant_of_the_alias_carries_its_defaults(self):
        v = lora.variants(PLAN, INFO, {"cyber": True}, False)
        for name in ("q-cyber", "q-cyber-512k", "q-cyber:looped"):
            self.assertEqual(dict(v[name].defaults), CYBER, name)
        for name in ("q", "q-512k"):
            self.assertEqual(v[name].defaults, (), name)

    def test_malformed_defaults_are_refused(self):
        for bad in ({"temperature": "hot"}, {"temperature": True}, {"seed": 1}, {"reasoning_effort": "lots"}, {"quality_mode": "fast"}, {"quality_mode": "balance"},
                    {"expert_prior": "some"}, {"expert_prior": 1}, {"missed_q2": "some"}, {"missed_q2": True}, {"missed_q2": ["all"]}, {"prompt_mode": "fast"}, {"prompt_mode": True}, {"layer_runs": 0}, {"layer_runs": True}, {"layer_runs": "2"}, {"layer_runs": None}, [1]):
            with self.assertRaises(lora.AdapterError, msg=bad):
                lora.parse_plan({}, {"q": {"adapters": [], "defaults": bad}})


class Request(unittest.TestCase):
    def service(self):
        e = ProcessEngine.__new__(ProcessEngine)
        e.info, e.max_context = dict(INFO), 524288
        template = ChatTemplate.from_file(Path(__file__).resolve().parents[1] / "chat_template.jinja")
        svc = Service(e, ByteTokenizer(), template, model_name="q", sampling_defaults={"temperature": 1.0, "top_p": 0.95})
        svc.lora_plan, svc.lora_kv = PLAN, {"cyber": True}
        svc.reasoning_effort = "high"
        return svc

    def test_the_alias_defaults_replace_the_models_and_the_request_wins(self):
        svc = self.service()
        svc.request_ctx.model = "q-cyber-512k"
        self.assertEqual(svc.with_defaults({}), {k: v for k, v in CYBER.items() if k != "reasoning_effort"})
        self.assertEqual(svc.with_defaults({"temperature": 0.2, "top_k": None})["temperature"], 0.2)
        self.assertEqual(svc.with_defaults({"temperature": 0.2, "top_k": None})["top_k"], 20)
        self.assertNotIn("presence_penalty", svc.with_defaults({"temperature": 0}))      # greedy: no default penalty
        self.assertEqual(svc.thinking_kwargs({}), {"enable_thinking": False})
        self.assertEqual(svc.thinking_kwargs({"reasoning_effort": "low"}), {"reasoning_effort": "low"})

    def test_other_aliases_keep_the_models_defaults(self):
        svc = self.service()
        svc.request_ctx.model = "q"
        self.assertEqual(svc.with_defaults({}), {"temperature": 1.0, "top_p": 0.95})
        self.assertEqual(svc.thinking_kwargs({}), {"reasoning_effort": "high"})

    def test_the_quality_mode_is_the_requests_then_the_aliass_then_the_engines(self):
        svc = self.service()
        svc.lora_plan = lora.parse_plan({}, {"q": [], "q-fast": {"adapters": [], "defaults": {"quality_mode": "performance"}}})
        mode = lambda req: svc.quality_mode(svc.with_defaults(req))
        svc.request_ctx.model = "q-fast"
        self.assertIsNone(mode({}))                             # an engine without modes names none
        svc.engine.info["modes"] = 1
        self.assertEqual([mode({}), mode({"quality_mode": "quality"})], ["performance", "quality"])
        self.assertIn("qmode=2", svc.engine.sampling_keys(svc.with_defaults({})))
        svc.request_ctx.model = "q"
        self.assertEqual(mode({}), "quality")
        svc.engine_settings.stored["quality-mode"] = 2
        self.assertEqual(mode({}), "performance")
        self.assertNotIn("qmode", svc.engine.sampling_keys(svc.with_defaults({})))      # the engine applies its own setting

    def test_expert_prior_is_the_requests_then_the_aliass(self):
        svc = self.service()
        svc.lora_plan = lora.parse_plan({}, {"q": [], "q-near": {"adapters": [], "defaults": {"expert_prior": "medium"}}})
        wire = lambda req: svc.engine.sampling_keys(svc.with_defaults(req))
        svc.request_ctx.model = "q-near"
        self.assertIn(" prior=2", wire({}))
        self.assertIn(" prior=3", wire({"expert_prior": "strong"}))
        self.assertNotIn("prior", wire({"expert_prior": "off"}))
        svc.request_ctx.model = "q"
        self.assertNotIn("prior", wire({}))

    def test_layer_runs_follow_the_engine_that_runs(self):
        from serve.engine.process_batch import match_words
        svc = self.service()
        svc.lora_plan = lora.parse_plan({}, {"q": [], "q-short": {"adapters": [], "defaults": {"layer_runs": 2}}})
        wire = lambda req: svc.engine.sampling_keys(svc.for_engine(svc.with_defaults(req), req))
        svc.request_ctx.model = "q-short"
        svc.engine.info.update(runs=3)
        self.assertIn(" runs=2", wire({}))
        self.assertIn(" runs=1", wire({"layer_runs": 1}))
        self.assertNotIn("runs=", wire({"layer_runs": 3}))                                          # all there are: the same conversation as without
        self.assertIn(" runs=2", match_words(svc.for_engine(svc.with_defaults({}), {}), ""))
        with self.assertRaisesRegex(ValueError, "3 times at the most"):
            wire({"layer_runs": 4})
        svc.engine.info.pop("runs")                                                                 # another model: the alias's is off, a request's own refused
        self.assertNotIn("runs=", wire({}))
        with self.assertRaisesRegex(ValueError, "no repeated layers"):
            wire({"layer_runs": 2})
        svc.request_ctx.model = "q"
        svc.engine.info.update(runs=3)
        self.assertNotIn("runs=", wire({}))

    def test_expert_prior_goes_with_every_other_setting(self):
        from itertools import product

        from serve.engine.process_batch import match_words
        svc = self.service()
        svc.engine.info.update(modes=1, missed_q2=1)
        digests = {None: "", "ab": " experts=ab", "keep256:128:512": " expkeep=256:128:512"}                     # all experts, a list, Auto
        kinds = {None: "", 16: " adaptk=16", "fast": " adaptk=42", "faster": " adaptk=74"}
        for (digest, listed), (k, adapt), mode, copies, adapters in product(digests.items(), kinds.items(), (None, "performance"), ("off", "all"), ([], ["cyber"])):
            others = {key: v for key, v in (("adaptive_k", k), ("quality_mode", mode), ("missed_q2", copies if copies != "off" else None)) if v is not None}
            lines = {}
            for prior in (None, "off", "light", "medium", "strong"):
                defaults = {**others, **({"expert_prior": prior} if prior else {})}
                svc.lora_plan = lora.parse_plan({"cyber": {"kind": "lora", "path": "c"}}, {"q": [], "q-x": {"adapters": adapters, "defaults": defaults}})
                svc.request_ctx.model = "q-x"
                sampling = {**svc.missed_q2(svc.with_defaults({}), {}), **({"_experts": digest} if digest else {})}
                lines[prior] = svc.engine.sampling_keys(sampling)
                self.assertTrue(match_words(sampling, " lora=1").startswith(" lora=1"))
                self.assertEqual(" prior=" in match_words(sampling, ""), prior not in (None, "off"))
                self.assertEqual(lora.variants(svc.lora_plan, svc.engine.info, {"cyber": True}, False)["q-x"].adapters, tuple(adapters))
            plain = (" qmode=2" if mode else "") + listed + adapt + (" q2miss=2" if copies == "all" else "")
            self.assertTrue(lines[None].endswith(plain) and "prior" not in lines[None], lines[None])              # as before there was a prior
            self.assertEqual(lines["off"], lines[None])
            for n, prior in enumerate(("light", "medium", "strong"), 1):
                self.assertEqual(lines[prior].replace(f" prior={n}", ""), lines[None])
                self.assertEqual(lines[prior].count(" prior="), 1)

    def test_expert_reads_is_the_requests_then_the_aliass(self):
        svc = self.service()
        svc.lora_plan = lora.parse_plan({}, {"q": [], "q-all": {"adapters": [], "defaults": {"expert_reads": "full"}}})
        wire = lambda req: svc.engine.sampling_keys({**svc.with_defaults(req), "_experts": "ab"})
        svc.request_ctx.model = "q-all"
        self.assertIn(" experts=ab expreads=0", wire({}))
        self.assertNotIn("expreads", wire({"expert_reads": "list"}))
        svc.request_ctx.model = "q"
        self.assertNotIn("expreads", wire({"temperature": 0.5}))
        self.assertIn(" experts=ab expreads=0", wire({"expert_reads": "full"}))

    def test_missed_q2_is_the_requests_then_the_aliass_and_needs_the_copies(self):
        svc = self.service()
        svc.lora_plan = lora.parse_plan({}, {"q": [], "q-fast": {"adapters": [], "defaults": {"missed_q2": "all"}}})
        wire = lambda req: svc.engine.sampling_keys(svc.missed_q2(svc.with_defaults(req), req))
        svc.request_ctx.model = "q-fast"
        self.assertNotIn("q2miss", wire({}))                    # an engine without the copies: the alias's is off
        for own in ("drafts", "all"):
            with self.assertRaisesRegex(ValueError, "^missed_q2: "):
                wire({"missed_q2": own})
        self.assertNotIn("q2miss", wire({"missed_q2": "off"}))
        svc.engine.info["missed_q2"] = 1
        self.assertIn(" q2miss=2", wire({}))
        self.assertIn(" q2miss=1", wire({"missed_q2": "drafts"}))
        self.assertNotIn("q2miss", wire({"missed_q2": "off"}))
        svc.request_ctx.model = "q"
        self.assertNotIn("q2miss", wire({}))

    def test_prompt_mode_is_the_requests_then_the_aliass_and_needs_the_copies(self):
        svc = self.service()
        svc.lora_plan = lora.parse_plan({}, {"q": [], "q-fast": {"adapters": [], "defaults": {"prompt_mode": "performance", "missed_q2": "all"}}})
        wire = lambda req: svc.engine.sampling_keys(svc.missed_q2(svc.with_defaults(req), req))
        svc.request_ctx.model = "q-fast"
        self.assertNotIn("pmode", wire({}))                     # an engine without the copies: the alias's is off
        with self.assertRaisesRegex(ValueError, "^prompt_mode: "):
            wire({"prompt_mode": "performance"})
        self.assertNotIn("pmode", wire({"prompt_mode": "quality"}))
        svc.engine.info["missed_q2"] = 1
        self.assertIn(" q2miss=2 pmode=1", wire({}))
        self.assertNotIn("pmode", wire({"prompt_mode": "quality"}))
        self.assertNotIn("qmode", wire({}))                     # how the reply is written stays its own setting
        svc.request_ctx.model = "q"
        self.assertNotIn("pmode", wire({}))
        self.assertIn(" pmode=1", wire({"prompt_mode": "performance"}))


if __name__ == "__main__":
    unittest.main()
