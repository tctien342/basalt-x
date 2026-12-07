"""The batch engine's loop causes go through the normal bridge close/stop path."""
import threading
import unittest

from serve.api.openai import openai_chunks, openai_collect
from serve.engine.mock import MockEngine
from serve.engine.process import ProcessEngine
from serve.models.qwen4 import Qwen4
from serve.service import Service
from serve.util.text import ByteTokenizer, IM_END


class Tok(ByteTokenizer):
    SPECIALS = ByteTokenizer.SPECIALS + ["<think>", "</think>", "<tool_call>", "</tool_call>"]


class ScriptEngine(MockEngine):
    def __init__(self, tok, cause):
        super().__init__(tok, "x", max_context=4096)
        self.info = {"continuous": 1}
        self.cause = cause
        self.passes = []

    def generate(self, ids, max_new, sampling, cancel, embeddings=None, session=None):
        self.passes.append((self.tok.decode(ids), ProcessEngine.sampling_keys(sampling)))
        cause = self.cause if len(self.passes) == 1 and " loop_mode=2" in self.passes[0][1] else None
        text = "Example again. " if cause else "17" + IM_END
        yield from self.tok.encode(text, parse_special=True)
        self.last = {"finish": "stop", "loop_guard": cause}


class Qwen4LoopGuard(unittest.TestCase):
    def run_chat(self, cause, *, thinking=False, request=None, mode="full"):
        tok, dialect = Tok(), Qwen4()
        engine = ScriptEngine(tok, cause)
        svc = Service(engine, tok, dialect.template(""), dialect=dialect)
        svc.loop_guard_mode = mode
        ids = tok.encode("Prompt", parse_special=False)
        body = openai_collect(openai_chunks(svc, request or {}, ids, thinking, [], 24, threading.Event()))
        return body, engine.passes

    def test_thinking_close_continues_into_answer(self):
        body, passes = self.run_chat("loop_close", thinking=True)
        self.assertEqual(len(passes), 2)
        self.assertIn("loop_phase=1", passes[0][1])
        self.assertIn("loop_phase=0", passes[1][1])
        self.assertTrue(passes[1][0].endswith("Example again. </think>"))
        choice = body["choices"][0]
        self.assertEqual(choice["message"]["content"], "17")
        self.assertEqual(choice["finish_reason"], "stop")
        self.assertNotIn("loop_guard", body["usage"])

    def test_answer_termination_is_normal_stop_with_usage(self):
        body, passes = self.run_chat("loop_stop")
        self.assertEqual(len(passes), 1)
        self.assertEqual(body["choices"][0]["finish_reason"], "stop")
        self.assertEqual(body["usage"]["loop_guard"], "terminated")

    def test_request_can_lower_but_never_raise_mode_or_spoof_wire(self):
        for mode, request, expected in (
            ("full", {"loop_guard": "observe"}, "loop_mode=1"),
            ("observe", {"loop_guard": "full"}, "loop_mode=1"),
            ("off", {"loop_guard": "full", "_loop_guard_wire": [2, 0, 1, 2]}, None),
            ("full", {"repeat_ok": True}, None),
        ):
            with self.subTest(mode=mode, request=request):
                body, passes = self.run_chat("loop_stop", mode=mode, request=request)
                self.assertNotIn("loop_guard", body["usage"])
                if expected:
                    self.assertIn(expected, passes[0][1])
                else:
                    self.assertNotIn("loop_mode=", passes[0][1])


if __name__ == "__main__":
    unittest.main()
