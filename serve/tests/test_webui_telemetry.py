"""Web status fields sourced from the bridge and fake encoder replies; no GPU or weights."""
import threading
import unittest
from unittest.mock import patch

from serve.engine.mock import MockEngine
from serve.engine.process import info_facts
from serve.engine.vision import AutoVision
from serve.models.qwen4 import Qwen4
from serve.service import Service
from serve.tests.test_qwen4_max_thinking import Tok
from serve.tests.test_vision_cache import Eng, SVE


class AliasEngine(MockEngine):
    ucen_artifact = "fake"

    def generate(self, *args, ucen=False, **kwargs):
        yield from super().generate(*args, **kwargs)


class WebUITelemetry(unittest.TestCase):
    def service(self, vision=None):
        tok = Tok()
        model = Qwen4()
        return Service(AliasEngine(tok, "Four.", max_context=4096), tok, model.template(""),
                       model_name="qwen4", dialect=model, vision=vision)

    def test_pool_from_native_info_not_logical_context(self):
        svc = self.service()
        self.assertNotIn("kv_pool", svc.metrics())
        svc.engine.info = info_facts("INFO kv_pool_free_cells=2097088 kv_pool_total_cells=2097152\n")
        self.assertEqual(svc.metrics()["kv_pool"], {"used_cells": 64, "free_cells": 2097088, "total_cells": 2097152})
        svc.engine.info.update(info_facts("INFO kv_pool_free_cells=2097152 kv_pool_total_cells=2097152\n"))
        self.assertEqual(svc.metrics()["kv_pool"]["used_cells"], 0)
        svc.engine.info.update(info_facts("INFO kv_pool_free_cells=2097153\n"))
        self.assertNotIn("kv_pool", svc.metrics())

    def test_finished_and_active_identity(self):
        svc = self.service()
        for alias, effort in (("qwen4-ucen", "max"), ("qwen4", "xhigh")):
            with self.subTest(alias=alias, effort=effort):
                svc.request_ctx.model = alias
                ids, thinking, cap = svc.prepare([{"role": "user", "content": "2+2?"}], [],
                                                 {"reasoning_effort": effort}, 32)
                with self.subTest(scope="live"):
                    gen = svc.run(ids, thinking, [], cap, {}, threading.Event())
                    next(gen)
                    slot = svc.slot_table()[0][0]
                    self.assertEqual((slot["model"], slot["n_ctx"], slot["reasoning_effort"]), (alias, 4096, effort))
                    list(gen)
                record = svc.metrics()["requests"][0]
                self.assertEqual((record["model"], record["n_ctx"], record["reasoning_effort"]), (alias, 4096, effort))

    def test_slot_uses_only_dispatch_from_its_request_snapshot(self):
        svc = self.service()
        ids, thinking, cap = svc.prepare([{"role": "user", "content": "Test"}], [], {"enable_thinking": False}, 32)
        gen = svc.run(ids, thinking, [], cap, {}, threading.Event())
        self.addCleanup(gen.close)
        next(gen)
        started = svc.slot_table()[0][0]["started"]
        dispatch = {"decode_mode": "SGEN", "native_slot": 0, "dispatch_at": started}
        with patch.object(svc.engine, "dispatch_of", return_value=dispatch, create=True):
            row = svc.slot_table()[0][0]
            self.assertEqual((row["decode_mode"], row["native_slot"]), ("SGEN", 0))
            self.assertNotIn("dispatch_at", row)
            for at, slot in ((started - 1, 0), (started + 100, 0), (started, 1)):
                dispatch.update(dispatch_at=at, native_slot=slot)
                self.assertNotIn("decode_mode", svc.slot_table()[0][0])

    def test_auto_vision_reports_work_and_cache_without_leaking_into_text(self):
        vision = AutoVision({"vision_bin": "basalt-vision", "model": "test"}, start=False)
        self.addCleanup(vision.close)
        vision.attach(Eng())
        vision.read = lambda images, _access: [im.encode() for im in images]

        def cpu(img, out):
            out.write_bytes(SVE)
            return "OK 7 2 2 11"

        vision.cpu._enc = cpu
        svc = self.service(vision)
        self.assertEqual(svc.metrics()["vision_policy"], "auto")
        images = [{"role": "user", "content": [{"type": "image", "source": "im"}]}]
        text = [{"role": "user", "content": "Text"}]
        ids = svc.tok.encode("Prompt.")
        # Isolate routing from image tokenization, which this byte tokenizer does not implement.
        with patch.object(svc, "encode_prompt", return_value=ids), patch.object(svc, "_expand_images", return_value=ids):
            for messages, on_cpu, wanted, ms in ((images, True, "cpu", 11), (images, True, "cache", None),
                                                 (images, False, "gpu", 5), (text, False, None, None)):
                with self.subTest(route=wanted), patch.object(vision, "on_cpu", return_value=on_cpu):
                    prepared, thinking, cap = svc.prepare(messages, [], {"enable_thinking": False}, 16)
                    list(svc.run(prepared, thinking, [], cap, {}, threading.Event()))
                    row = svc.metrics()["requests"][0]
                    self.assertEqual((row["vision_route"], row["vision_encode_ms"]), (wanted, ms))
                    self.assertEqual(row["reasoning_effort"], "off")
