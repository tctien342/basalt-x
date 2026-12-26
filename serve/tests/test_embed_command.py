"""ProcessEngine.embed: the EMB line out, the `EMB OK` / `EV` block in (a scripted line queue), the engine's refusal, a timeout."""
from __future__ import annotations

import base64
import queue
import struct
import threading
import unittest
from types import SimpleNamespace

from serve.engine.errors import EngineDied
from serve.engine.process import ProcessEngine, decode_embedding


def ev(i, vec):
    return f"EV {i} " + base64.b64encode(struct.pack(f"<{len(vec)}f", *vec)).decode()


class Script:
    def __init__(self, script):
        self.script, self.commands = list(script), []

    def get(self, timeout=0.0):
        if not self.script:
            raise queue.Empty
        return self.script.pop(0)


class EmbedCase(unittest.TestCase):
    def _engine(self, script, info=None):
        lines = Script(script)
        eng = ProcessEngine.__new__(ProcessEngine)
        eng.lines, eng.ended, eng.silent_note, eng.batch, eng.stopped = lines, False, None, 0, []
        eng.info = info or {}
        eng.proc = SimpleNamespace(poll=lambda: None,
                                   stdin=SimpleNamespace(write=lines.commands.append, flush=lambda: None, close=lambda: None),
                                   terminate=lambda: None, kill=lambda: eng.stopped.append("kill"),
                                   wait=lambda timeout=None: eng.stopped.append("wait"))
        eng.wlock = threading.Lock()
        return eng, lines

    def test_two_texts_round_trip(self):
        eng, lines = self._engine(["EMB OK 2 3 48 last 5 12.5 abcd\n", ev(0, [1.0, 0.0, 0.0]) + "\n", ev(1, [0.0, -0.5, 0.25]) + "\n"])
        out = eng.embed([[1, 2, 3], [4, 5]])
        self.assertEqual(out, [[1.0, 0.0, 0.0], [0.0, -0.5, 0.25]])
        self.assertEqual(lines.commands, ["EMB layer=0 pool=last 1 2 3 ; 4 5\n"])

    def test_layer_and_pool_keys(self):
        eng, lines = self._engine(["EMB OK 1 1 20 mean 2 1.0 abcd\n", ev(0, [1.0]) + "\n"])
        eng.embed([[7, 8]], layer=20, pool="mean")
        self.assertEqual(lines.commands, ["EMB layer=20 pool=mean 7 8\n"])
        eng, lines = self._engine(["EMB OK 1 1 16 mean 2 1.0 abcd\n", ev(0, [1.0]) + "\n"])
        eng.embed([[7, 8]], layer=16, pool="mean", performance=True)
        self.assertEqual(lines.commands, ["EMB layer=16 pool=mean pmode=1 7 8\n"])

    def test_the_engines_refusal_is_a_value_error(self):
        eng, _ = self._engine(["ERR EMB: a text of more than 256 tokens\n"])
        with self.assertRaisesRegex(ValueError, "more than 256"):
            eng.embed([[1] * 300])
        self.assertFalse(eng.ended)

    def test_no_reply_retires_the_engine(self):
        eng, _ = self._engine([])
        with self.assertRaises(EngineDied):
            eng.embed([[1]], timeout=0.01)
        self.assertTrue(eng.ended)

    def test_bad_arguments_never_reach_the_engine(self):
        eng, lines = self._engine([])
        for texts, pool in (([], "last"), ([[]], "last"), ([[1]], "max")):
            with self.assertRaises(ValueError):
                eng.embed(texts, pool=pool)
        self.assertEqual(lines.commands, [])

    def test_wrong_size_vector_is_refused(self):
        with self.assertRaises(ValueError):
            decode_embedding(base64.b64encode(b"\0" * 7).decode(), 2)

    def test_info_and_model_id(self):
        eng, _ = self._engine([], info={"embed": "4,256,2560,48,a1b2c3d4e5f60718"})
        self.assertEqual(eng.embed_info(), {"batch": 4, "cap": 256, "dim": 2560, "layers": 48, "model_tag": "a1b2c3d4e5f60718"})
        self.assertEqual(eng.embed_model_id(), "a1b2c3d4e5f60718:last:48:v1")
        self.assertEqual(eng.embed_model_id(20, "mean"), "a1b2c3d4e5f60718:mean:20:v1")
        eng2, _ = self._engine([])
        self.assertIsNone(eng2.embed_info())
        with self.assertRaises(ValueError):
            eng2.embed_model_id()


if __name__ == "__main__":
    unittest.main()
