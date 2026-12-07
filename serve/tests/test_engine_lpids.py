"""The engine protocol's `lpids=` and `mark=` keys as the bridge sends them (GEN / GENT / PROMPT / PROMPTI / BGEN), and the
mock engine's behaviour for them.

Fake engines behind the real ProcessEngine record the lines they receive: test_text_prompt's (solo GEN / GENT) and
test_parallel's batch engine (PROMPT / PROMPTI / GEN / BGEN by handle) with its stdin teed to a file."""
from __future__ import annotations

import subprocess
import sys
import tempfile
import threading
import unittest
from pathlib import Path
from unittest import mock

from serve.api import logprobs
from serve.engine.mock import MockEngine
from serve.engine.process import ProcessEngine, mark_tokens
from serve.prompt import PromptText
from serve.tests.test_parallel import FAKE_BATCH
from serve.tests.test_text_prompt import FAKE as FAKE_SOLO
from serve.util.text import ByteTokenizer

TEE = r'''
import sys
_real, _path = sys.stdin.buffer, sys.argv[sys.argv.index("--rawlog") + 1]
class _Tee:
    def readline(self):
        raw = _real.readline()
        open(_path, "ab").write(raw)
        return raw
    def read(self, n):
        raw = _real.read(n)
        open(_path, "ab").write(raw)
        return raw
sys.stdin = type("Stdin", (), {"buffer": _Tee()})()
'''


class Keys(unittest.TestCase):
    def test_lpids_key(self):
        self.assertEqual(ProcessEngine.sampling_keys({logprobs.LPIDS_KEY: [7, 3, 12]}), " lpids=7,3,12")
        self.assertEqual(ProcessEngine.sampling_keys({}), "")
        self.assertEqual(logprobs.lpids_key(None), "")
        self.assertEqual(logprobs.lpids_key(range(512)).count(","), 511)
        for bad in ([], [1, 1], [-1], [True], ["3"], list(range(513))):
            with self.assertRaises(ValueError, msg=bad):
                logprobs.lpids_key(bad)

    def test_the_p_line_with_lpids_alternatives_parses_in_the_sent_order(self):
        parsed = logprobs.parse_line("5 -0.1 9:-3.5 5:-0.1 2:-7.25".split())
        self.assertEqual(parsed, (5, -0.1, [(9, -3.5), (5, -0.1), (2, -7.25)]))
        self.assertEqual(logprobs.token(5, parsed).lp, (-0.1, [(9, -3.5), (5, -0.1), (2, -7.25)]))

    def test_wread_key(self):
        self.assertEqual(ProcessEngine.sampling_keys({logprobs.WREAD_KEY: 0}), " wread=0")
        for none in ({}, {logprobs.WREAD_KEY: 1}, {logprobs.WREAD_KEY: False}, {logprobs.WREAD_KEY: None}):
            self.assertEqual(ProcessEngine.sampling_keys(none), "")
        self.assertEqual(ProcessEngine.sampling_keys({logprobs.LPIDS_KEY: [3], logprobs.WREAD_KEY: 0}), " lpids=3 wread=0")

    def test_mark_value(self):
        self.assertEqual(ProcessEngine.mark_value({logprobs.MARK_KEY: 5}), 5)
        for none in (None, {}, {logprobs.MARK_KEY: 0}, {logprobs.MARK_KEY: -2}, {logprobs.MARK_KEY: True},
                     {logprobs.MARK_KEY: "4"}):
            self.assertIsNone(ProcessEngine.mark_value(none))

    def test_a_byte_offset_is_the_token_index_it_falls_at(self):
        text = PromptText(ByteTokenizer(), "héllo <|im_end|>world", cuts=[7])      # one id per byte (é: two), the special one id
        self.assertEqual(mark_tokens(text, 7), 7)                                   # bytes 0..7 are h é(2) l l o ' '
        self.assertEqual(mark_tokens(PromptText(ByteTokenizer(), "ab<|im_end|>cd", cuts=[2]), 2), 2)
        self.assertEqual(mark_tokens(PromptText(ByteTokenizer(), "ab<|im_end|>cd", cuts=[12]), 12), 3)   # the special is one id
        with self.assertRaises(ValueError):
            mark_tokens(text, 2)                                                    # inside é
        with self.assertRaises(ValueError):
            mark_tokens(text, len(text.body.encode()))                              # nothing after it


class SoloLines(unittest.TestCase):
    def engine(self, d: str, text_prompt: bool):
        script = Path(d) / "fake_engine.py"
        script.write_text(FAKE_SOLO, encoding="utf-8")
        seen = Path(d) / "seen.bin"
        real = subprocess.Popen
        with mock.patch.object(subprocess, "Popen", lambda cmd, **kw: real(
                [sys.executable, str(script), "1" if text_prompt else "0", str(seen), *cmd[1:]], **kw)):
            engine = ProcessEngine("basalt", [])
        self.addCleanup(engine.close)
        return engine, seen

    def test_gent_carries_lpids_and_the_byte_mark_beside_the_cuts(self):
        prompt = PromptText(ByteTokenizer(), "hello world", cuts=[6])
        with tempfile.TemporaryDirectory() as d:
            engine, seen = self.engine(d, True)
            list(engine.generate(prompt, 1, {logprobs.LPIDS_KEY: [4, 2], logprobs.MARK_KEY: 6}, threading.Event()))
            raw = seen.read_bytes()
        self.assertEqual(raw, b"GENT 1 lpids=4,2 mark=6 11 cut=6\nhello world|")

    def test_turn_and_keep_keys(self):
        self.assertEqual(ProcessEngine.sampling_keys({logprobs.TURN_KEY: 0}), " turn=0")
        self.assertEqual(ProcessEngine.sampling_keys({logprobs.KEEP_KEY: 0}), " keep=0")
        for none in ({logprobs.TURN_KEY: 1}, {logprobs.KEEP_KEY: False}, {logprobs.TURN_KEY: None, logprobs.KEEP_KEY: None}):
            self.assertEqual(ProcessEngine.sampling_keys(none), "")
        self.assertEqual(ProcessEngine.sampling_keys({logprobs.LPIDS_KEY: [3], logprobs.WREAD_KEY: 0, logprobs.TURN_KEY: 0,
                                                      logprobs.KEEP_KEY: 0}), " lpids=3 wread=0 turn=0 keep=0")

    def test_gent_carries_turn_and_keep_with_the_mark(self):
        with tempfile.TemporaryDirectory() as d:
            engine, seen = self.engine(d, True)
            list(engine.generate(PromptText(ByteTokenizer(), "hello world", cuts=[6]), 1,
                                 {logprobs.MARK_KEY: 6, logprobs.TURN_KEY: 0, logprobs.KEEP_KEY: 0}, threading.Event()))
            raw = seen.read_bytes()
        self.assertEqual(raw, b"GENT 1 turn=0 keep=0 mark=6 11 cut=6\nhello world|")

    def test_gent_and_gen_carry_wread(self):
        with tempfile.TemporaryDirectory() as d:
            engine, seen = self.engine(d, True)
            list(engine.generate(PromptText(ByteTokenizer(), "hello"), 1, {logprobs.WREAD_KEY: 0}, threading.Event()))
            list(engine.generate([5, 6], 1, {logprobs.WREAD_KEY: 0}, threading.Event()))
            raw = seen.read_bytes()
        self.assertEqual(raw, b"GENT 1 wread=0 5\nhello|GEN 1 wread=0 5,6\n|")

    def test_gen_by_ids_carries_the_token_index(self):
        with tempfile.TemporaryDirectory() as d:
            engine, seen = self.engine(d, True)
            list(engine.generate([5, 6, 7, 8], 1, {logprobs.LPIDS_KEY: [4], logprobs.MARK_KEY: 2}, threading.Event()))
            raw = seen.read_bytes()
        self.assertEqual(raw, b"GEN 1 lpids=4 mark=2 5,6,7,8\n|")

    def test_text_resolved_to_ids_turns_the_byte_offset_into_a_token_index(self):
        prompt = PromptText(ByteTokenizer(), "héllo world", cuts=[7])
        with tempfile.TemporaryDirectory() as d:
            engine, seen = self.engine(d, False)      # an engine that takes only ids
            list(engine.generate(prompt, 1, {logprobs.MARK_KEY: 7}, threading.Event()))
            raw = seen.read_bytes().decode()
        self.assertTrue(raw.startswith("GEN 1 mark=7 "), raw)


class BatchLines(unittest.TestCase):
    def engine(self, d: str):
        script = Path(d) / "fake_engine.py"
        script.write_text(TEE + FAKE_BATCH, encoding="utf-8")
        self.raw = Path(d) / "raw.bin"
        real = subprocess.Popen
        extra = ["--max-running", "2", "--fit", "2", "--rawlog", str(self.raw), "--log", str(Path(d) / "requests.log")]
        with mock.patch.object(subprocess, "Popen", lambda cmd, **kw: real([sys.executable, str(script), *cmd[1:]], **kw)):
            engine = ProcessEngine("basalt", extra)
        return engine

    def lines(self) -> list[str]:
        return self.raw.read_bytes().decode("utf-8", "replace").split("\n")

    def test_prompt_holds_the_mark_and_the_gen_lines_only_name_the_handle(self):
        prompt = PromptText(ByteTokenizer(), "hello world", cuts=[6])
        with tempfile.TemporaryDirectory() as d:
            engine = self.engine(d)
            list(engine.generate(prompt, 3, {logprobs.LPIDS_KEY: [4, 2], logprobs.MARK_KEY: 6}, threading.Event()))
            engine.unload()        # inside the directory: the fake engine still writes its files there
            lines = self.lines()
        self.assertIn("PROMPT 11 cut=6 mark=6", lines)
        gen = [l for l in lines if l.startswith(("GEN ", "BGEN ", "SGEN "))]
        self.assertEqual(len(gen), 1)
        self.assertIn(" lpids=4,2 ", gen[0])
        self.assertNotIn("mark=", gen[0])      # the handle carries it: a byte offset on the GEN line would read as a token index

    def test_prompti_holds_the_token_index(self):
        with tempfile.TemporaryDirectory() as d:
            engine = self.engine(d)
            list(engine.generate([5, 6, 7, 8, 9], 1, {logprobs.LPIDS_KEY: [4], logprobs.MARK_KEY: 3}, threading.Event()))
            engine.unload()        # inside the directory: the fake engine still writes its files there
            lines = self.lines()
        self.assertIn("PROMPTI mark=3 5,6,7,8,9", lines)
        gen = [l for l in lines if l.startswith(("GEN ", "BGEN ", "SGEN "))]
        self.assertEqual(len(gen), 1)
        self.assertTrue(gen[0].startswith("BGEN "), gen[0])     # max_new 1 never runs solo
        self.assertIn(" lpids=4 ", gen[0])
        self.assertNotIn("mark=", gen[0])

    def test_the_gen_lines_of_the_batch_path_carry_wread(self):
        with tempfile.TemporaryDirectory() as d:
            engine = self.engine(d)
            list(engine.generate([5, 6, 7], 1, {logprobs.WREAD_KEY: 0}, threading.Event()))     # max_new 1: BGEN
            list(engine.generate([5, 6, 7], 3, {logprobs.WREAD_KEY: 0}, threading.Event()))     # alone: GEN
            engine.unload()
            lines = self.lines()
        gen = [l for l in lines if l.startswith(("GEN ", "BGEN ", "SGEN "))]
        self.assertEqual(len(gen), 2)
        for l in gen:
            self.assertIn(" wread=0 ", l)

    def test_no_mark_no_word(self):
        with tempfile.TemporaryDirectory() as d:
            engine = self.engine(d)
            list(engine.generate([5, 6, 7], 1, {}, threading.Event()))
            engine.unload()        # inside the directory: the fake engine still writes its files there
            lines = self.lines()
        self.assertIn("PROMPTI 5,6,7", lines)


class Mock(unittest.TestCase):
    def test_lpids_come_back_as_the_p_line_in_the_asked_order(self):
        eng = MockEngine(ByteTokenizer(), "ab")
        got = list(eng.generate([1, 2, 3], 2, {logprobs.LPIDS_KEY: [9, 4, 7]}, threading.Event()))
        self.assertEqual(got, [ord("a"), ord("b")])
        self.assertEqual(got[0].lp, (-0.1, [(9, -0.5), (4, -1.0), (7, -1.5)]))
        plain = list(eng.generate([1, 2, 3], 1, {}, threading.Event()))
        self.assertIsNone(getattr(plain[0], "lp", None))

    def test_wread_is_accepted(self):
        eng = MockEngine(ByteTokenizer(), "a")
        list(eng.generate([1, 2], 1, {logprobs.WREAD_KEY: 0}, threading.Event()))
        list(eng.generate([1, 2], 1, {}, threading.Event()))
        self.assertEqual(eng.wread, [0, None])

    def test_a_marked_prefix_is_kept_and_a_later_prompt_reuses_it(self):
        eng = MockEngine(ByteTokenizer(), "a")
        list(eng.generate([1, 2, 3, 4], 1, {logprobs.MARK_KEY: 2}, threading.Event()))
        list(eng.generate([1, 2, 9, 9, 9], 1, {}, threading.Event()))     # shares 2 tokens with the mark
        list(eng.generate([1, 2, 3, 7], 1, {}, threading.Event()))
        list(eng.generate([8, 8], 1, {}, threading.Event()))
        self.assertEqual(eng.reused, [0, 2, 2, 0])
        self.assertEqual(eng.checkpoints, [(1, 2)])

    def test_the_mark_of_a_text_prompt_is_a_byte_offset(self):
        eng = MockEngine(ByteTokenizer(), "a")
        text = "héllo world"
        list(eng.generate(PromptText(ByteTokenizer(), text, cuts=[7]), 1, {logprobs.MARK_KEY: 7}, threading.Event()))
        self.assertEqual(eng.checkpoints, [tuple(text.encode()[:7])])


if __name__ == "__main__":
    unittest.main()
