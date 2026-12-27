"""The engine's tokenizer library gives the reference tokenizer's ids, bytes and text (skipped where it is not built)."""
import json
import random
import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "tools"))
sys.path.insert(0, str(ROOT))

from serve.server import tokenizer_of  # noqa: E402
from serve.tests.test_detok import random_text, synthetic_tokenizer  # noqa: E402
from serve.util import native_tokenizer as nt  # noqa: E402
from serve.util.text import Detokenizer, control_literals  # noqa: E402


@unittest.skipUnless(nt.LIBRARY.exists(), "bin/libbasalt_tokenizer.so is not built")
class NativeTokenizer(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.ref = r = synthetic_tokenizer()
        merges = "\n".join(f"{a} {b}" for a, b in r.ranks)
        cls.files = {"vocab.json": json.dumps(r.ids).encode(), "merges.txt": merges.encode(), "token_type.json": json.dumps(r.token_types).encode()}
        cls.tok = nt.native_tokenizer(cls.files, "qwen35")

    def test_the_server_takes_it_for_a_rule_it_knows(self):
        self.assertIsInstance(tokenizer_of(self.files), nt.NativeTokenizer)
        self.assertIsNone(nt.native_tokenizer(self.files, "hy_v4"))

    def test_same_ids_with_literals_plain_spans_and_cuts(self):
        rng = random.Random(7)
        for _ in range(400):
            text = "".join(rng.choice([random_text(rng, 12), "<|im_end|>", "<think>", "đất 陶瓷 🏺", "\n\n"]) for _ in range(rng.randrange(1, 6)))
            at = sorted(rng.randrange(len(text) + 1) for _ in range(4))
            plain, cuts, special = [(at[0], at[1])], at[2:], rng.random() < 0.5
            self.assertEqual(self.tok.encode(text, special, plain, cuts), self.ref.encode(text, special, plain, cuts), (text, at))
            self.assertEqual(self.tok.encode(text, parse_special=special), self.ref.encode(text, parse_special=special))
        self.assertEqual(self.tok.encode(""), [])

    def test_same_bytes_and_streamed_text(self):
        self.assertEqual([self.tok.token_bytes(i) for i in range(self.tok.size)], [self.ref.token_bytes(i) for i in range(len(self.ref.tokens))])
        for i in (-1, self.tok.size):
            self.assertRaises(IndexError, self.tok.token_bytes, i)
        ids = self.ref.encode("Người thợ 陶瓷 🏺 làm gốm\n" * 5)
        a, b = Detokenizer(self.tok), Detokenizer(self.ref)
        self.assertEqual([a.push(t) for t in ids], [b.push(t) for t in ids])
        self.assertEqual(control_literals(self.tok), control_literals(self.ref))
        self.assertEqual(self.tok.special_tokens, self.ref.special_tokens)

    def test_a_malformed_table_says_what_is_wrong(self):
        with self.assertRaisesRegex(ValueError, "vocab.json"):
            nt.native_tokenizer({**self.files, "vocab.json": b"[]"}, "qwen35")


if __name__ == "__main__":
    unittest.main()
