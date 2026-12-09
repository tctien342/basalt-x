"""`-512k` aliases in the bridge: the variants an engine reporting INFO rope_context_profiles=1 serves, the engine word
(`rope=True`) a request of one sends, and the context each profile may reach (INFO rope_ctx). No GPU, weights or engine."""
import unittest
from pathlib import Path

from serve.engine import lora
from serve.engine.process import ProcessEngine, info_facts
from serve.frontend import ChatTemplate
from serve.service import Service
from serve.util.text import ByteTokenizer

PLAN = lora.parse_plan(
    {"ucen": {"kind": "ucen"}, "multilingual": {"kind": "lora", "path": "m"}},
    {"q-base": [], "q-uncen": ["ucen"], "q-multi": ["multilingual"], "q": {"adapters": [], "hidden": True}})
KV = {"multilingual": False}
INFO = {"rope_context_profiles": 1, "rope_ctx": "262144,524288", "ucen": 1, "lora": "multilingual:r"}


class Variants(unittest.TestCase):
    def test_every_listed_alias_has_a_long_variant_when_the_engine_runs_profiles(self):
        v = lora.variants(PLAN, INFO, KV, True)
        self.assertEqual(set(v), {"q-base", "q-uncen", "q-multi", "q", "q-base:looped", "q-uncen:looped", "q-multi:looped",
                                  "q-base-512k", "q-uncen-512k", "q-multi-512k",
                                  "q-base-512k:looped", "q-uncen-512k:looped", "q-multi-512k:looped"})      # hidden: neither looped nor long
        for name in ("q-base", "q-uncen", "q-multi"):
            plain, long = v[name], v[name + lora.LONG]
            self.assertIsNone(long.refused)
            self.assertEqual((long.adapters, long.ucen, long.lora, long.kv, long.hidden),
                             (plain.adapters, plain.ucen, plain.lora, plain.kv, False))
            self.assertEqual((plain.rope, long.rope, long.loop), (0, 1, 0))

    def test_without_profiles_long_names_are_hidden_plain_aliases(self):
        for info in ({"ucen": 1}, {"ucen": 1, "rope_context_profiles": 0}, {}):
            v = lora.variants(PLAN, info, KV, True)
            self.assertIsNone(v["q-multi"].refused)
            for name in ("q-base", "q-uncen", "q-multi"):
                for suffix in (lora.LONG, lora.LONG + lora.LOOPED):
                    plain, compat = v[name + suffix.replace(lora.LONG, "")], v[name + suffix]
                    self.assertEqual((compat.adapters, compat.ucen, compat.lora, compat.kv, compat.refused, compat.loop),
                                     (plain.adapters, plain.ucen, plain.lora, plain.kv, plain.refused, plain.loop), info)
                    self.assertEqual((compat.hidden, compat.rope), (True, 0))    # unlisted, the plain alias's RoPE
        self.assertNotIn("q-512k", lora.variants(PLAN, {}, KV, True))          # a hidden alias gets no compat name either
        self.assertEqual({n for n, x in lora.variants(PLAN, {}, KV, True).items() if not x.hidden},
                         {"q-base", "q-uncen", "q-multi", "q-base:looped", "q-uncen:looped", "q-multi:looped"})

    def test_before_the_engine_reports_the_start_flag_decides(self):
        self.assertIsNone(lora.variants(PLAN, {}, KV, True, 0, True)["q-multi-512k"].refused)
        self.assertEqual(lora.variants(PLAN, {"ucen": 1}, KV, True, 0, True)["q-multi-512k"].rope, 0)   # it reported none: compat

    def test_an_alias_the_engine_cannot_serve_cannot_be_long_either(self):
        v = lora.variants(PLAN, {**INFO, "lora": "other:r"}, KV, True)
        self.assertIn("not loaded", v["q-multi-512k"].refused)
        self.assertTrue(lora.rope_info(INFO))
        self.assertEqual([lora.rope_info(i) for i in ({}, {"rope_context_profiles": 0}, {"rope_context_profiles": "1"})],
                         [False] * 3)


class Context(unittest.TestCase):
    def engine(self, info, ctx=524288):
        e = ProcessEngine.__new__(ProcessEngine)
        e.info, e.max_context = dict(info), ctx
        return e

    def test_info_line(self):
        facts = info_facts("INFO rope_context_profiles=1 rope_ctx=262144,524288")
        self.assertEqual(facts, {"rope_context_profiles": 1, "rope_ctx": "262144,524288"})

    def test_each_profile_reaches_its_cells(self):
        e = self.engine(INFO)
        self.assertTrue(e.rope_profiles)
        self.assertEqual((e.context_for(False), e.context_for(True)), (262144, 524288))
        self.assertEqual(self.engine(INFO, 400000).context_for(True), 400000)     # never past the engine's own

    def test_without_profiles_the_context_is_the_engines(self):
        e = self.engine({})
        self.assertFalse(e.rope_profiles)
        self.assertEqual((e.context_for(False), e.context_for(True)), (524288, 524288))
        self.assertEqual(self.engine(INFO, 0).context_for(True), 0)               # not started: nothing to cap


class Request(unittest.TestCase):
    def test_the_engine_words_and_context_of_an_alias(self):
        e = ProcessEngine.__new__(ProcessEngine)
        e.info, e.max_context = dict(INFO), 524288
        template = ChatTemplate.from_file(Path(__file__).resolve().parents[1] / "chat_template.jinja")
        svc = Service(e, ByteTokenizer(), template, model_name="q-base")
        svc.lora_plan, svc.lora_kv = PLAN, KV
        for name, words, ctx in (("q-base", {}, 262144), ("q-base-512k", {"rope": True}, 524288),
                                 ("q-uncen-512k", {"ucen": True, "rope": True}, 524288), ("q-uncen", {"ucen": True}, 262144)):
            with self.subTest(name=name):
                svc.request_ctx.model = name
                self.assertEqual(svc.request_adapter(), words)
                self.assertEqual(svc.request_context(), ctx)


if __name__ == "__main__":
    unittest.main()
