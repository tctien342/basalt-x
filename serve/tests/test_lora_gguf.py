"""serve/engine/lora_gguf.py: a GGUF LoRA read as data and written as a PEFT directory the bridge converter accepts."""
import json
import struct
import tempfile
import unittest
from pathlib import Path

import numpy as np

from serve.engine import lora, lora_gguf

G = lora.Geometry(n_embd=8, n_vocab=12, n_layers=4, attn_every=4, v_heads=4, k_heads=2, head=2)
QK, V = 2 * G.k_heads * G.head, G.v_heads * G.head


def gstr(s: str) -> bytes:
    raw = s.encode()
    return struct.pack("<Q", len(raw)) + raw


def write_gguf(path: Path, tensors: dict, kv: dict | None = None, ftype: int = 0, align: int = 32) -> Path:
    """A GGUF v3 file: `kv` {key: ("str"|"f32"|"u32", value)}, tensors {name: ndarray (numpy shape; dims are written reversed)}."""
    kv = {"general.type": ("str", "adapter"), "adapter.type": ("str", "lora"), "adapter.lora.alpha": ("f32", 4.0),
          "general.architecture": ("str", "qwen4"), **(kv or {})}
    kv = {k: tv for k, tv in kv.items() if tv is not None}
    head = b"GGUF" + struct.pack("<IQQ", 3, len(tensors), len(kv))
    for k, (t, v) in kv.items():
        head += gstr(k)
        head += struct.pack("<I", 8) + gstr(v) if t == "str" else struct.pack("<If", 6, v) if t == "f32" else struct.pack("<II", 4, v)
    body, infos = b"", b""
    for name, a in tensors.items():
        raw = np.ascontiguousarray(a, dtype={0: "<f4", 1: "<f2"}[ftype]).tobytes()
        body += b"\0" * (-len(body) % align)
        infos += gstr(name) + struct.pack("<I", a.ndim) + b"".join(struct.pack("<Q", d) for d in reversed(a.shape))
        infos += struct.pack("<IQ", ftype, len(body))
        body += raw
    head += infos
    head += b"\0" * (-len(head) % align)
    path.write_bytes(head + body)
    return path


class Reader(unittest.TestCase):
    def setUp(self):
        self.tmp = Path(self.enterContext(tempfile.TemporaryDirectory()))
        self.rng = np.random.default_rng(5)

    def test_reads_metadata_and_tensors(self):
        a = self.rng.standard_normal((2, 8)).astype(np.float32)
        p = write_gguf(self.tmp / "x.gguf", {"output.weight.lora_a": a}, {"general.name": ("str", "demo")})
        g = lora_gguf.read_gguf(p)
        self.assertEqual(g["kv"]["general.name"], "demo")
        self.assertEqual(g["tensors"]["output.weight.lora_a"]["dims"], [8, 2])
        np.testing.assert_array_equal(lora_gguf.tensor_f32(p, g, "output.weight.lora_a"), a)

    def test_f16_is_read_exactly(self):
        a = self.rng.standard_normal((2, 8)).astype(np.float16)
        p = write_gguf(self.tmp / "x.gguf", {"output.weight.lora_a": a.astype(np.float32)}, ftype=1)
        g = lora_gguf.read_gguf(p)
        np.testing.assert_array_equal(lora_gguf.tensor_f32(p, g, "output.weight.lora_a"), a.astype(np.float32))

    def test_malformed_files_are_refused(self):
        good = write_gguf(self.tmp / "g.gguf", {"output.weight.lora_a": np.zeros((2, 8), np.float32)}).read_bytes()
        cases = {"magic": b"GGUX" + good[4:], "version": good[:4] + struct.pack("<I", 9) + good[8:], "truncated": good[:-8],
                 "short": good[:10]}
        for why, data in cases.items():
            (self.tmp / "b.gguf").write_bytes(data)
            with self.subTest(why), self.assertRaises(lora_gguf.GgufError):
                lora_gguf.read_gguf(self.tmp / "b.gguf")
        # a quantized tensor type is not an adapter this converter reads
        bad = bytearray(write_gguf(self.tmp / "q.gguf", {"output.weight.lora_a": np.zeros((2, 8), np.float32)}).read_bytes())
        i = bad.index(b"output.weight.lora_a") + len(b"output.weight.lora_a") + 4 + 16
        struct.pack_into("<I", bad, i, 8)                      # Q8_0
        (self.tmp / "q.gguf").write_bytes(bytes(bad))
        with self.assertRaisesRegex(lora_gguf.GgufError, "ggml type 8"):
            lora_gguf.read_gguf(self.tmp / "q.gguf")


class Convert(unittest.TestCase):
    """GGUF -> PEFT -> peft_modules equals the dense delta the GGUF holds (the pack's order), to 1e-6."""

    def setUp(self):
        self.tmp = Path(self.enterContext(tempfile.TemporaryDirectory()))
        self.rng = np.random.default_rng(11)

    def pair(self, n_in, n_out, r=2):
        return (self.rng.standard_normal((r, n_in)).astype(np.float32), self.rng.standard_normal((n_out, r)).astype(np.float32))

    def test_roundtrip_equals_the_dense_delta_reference(self):
        shapes = {"blk.0.attn_qkv": (8, QK + V), "blk.0.attn_gate": (8, V), "blk.1.attn_gate": (8, V), "blk.2.ssm_out": (V, 8),
                  "blk.3.attn_q": (8, 16), "blk.3.attn_k": (8, 4), "blk.3.attn_v": (8, 4), "blk.3.attn_output": (16, 8),
                  "blk.1.ffn_down_shexp": (6, 8), "blk.0.ssm_alpha": (8, G.v_heads), "blk.1.ssm_beta": (8, G.v_heads), "blk.2.ffn_gate_shexp": (8, 6), "blk.2.ffn_up_shexp": (8, 6), "output": (G.n_embd, G.n_vocab)}
        tensors, dense = {}, {}
        for stem, (n_in, n_out) in shapes.items():
            a, b = self.pair(n_in, n_out)
            tensors[f"{stem}.weight.lora_a"], tensors[f"{stem}.weight.lora_b"] = a, b
            dense[stem] = b.astype(np.float64) @ a.astype(np.float64)
        src = write_gguf(self.tmp / "ad.gguf", tensors, {"adapter.lora.alpha": ("f32", 6.0)})
        info = lora_gguf.convert(src, self.tmp / "peft", G)
        self.assertEqual((info["r"], info["alpha"], info["rslora"], info["modules"]), (2, 6.0, False, len(shapes)))
        modules = lora.peft_modules(self.tmp / "peft", 1.0, G)
        self.assertEqual(len(modules), len(shapes))
        stems = {("lm_head", -1): "output"}
        for stem in shapes:
            if stem != "output":
                n, name = stem.split(".")[1], stem.split(".")[2]
                stems[({"attn_q": "q_proj", "attn_k": "k_proj", "attn_v": "v_proj", "attn_output": "o_proj", "attn_qkv": "in_proj_qkv",
                        "attn_gate": "in_proj_z", "ssm_out": "out_proj", "ssm_alpha": "in_proj_a", "ssm_beta": "in_proj_b", "ffn_down_shexp": "shared_expert.down_proj",
                        "ffn_gate_shexp": "shared_expert.gate_proj", "ffn_up_shexp": "shared_expert.up_proj"}[name], int(n))] = stem
        for m in modules:
            with self.subTest(kind=m.kind, layer=m.layer):
                self.assertAlmostEqual(m.scale, 6.0 / 2)
                want = dense[stems[(m.kind, m.layer)]] * m.scale
                got = m.scale * (m.b.astype(np.float64) @ m.a.astype(np.float64))
                np.testing.assert_allclose(got, want, rtol=0, atol=1e-6)

    def test_f16_gguf_roundtrips_and_builds_the_engine_file(self):
        a, b = self.pair(G.n_embd, G.n_vocab, r=3)
        a, b = a.astype(np.float16), b.astype(np.float16)
        src = write_gguf(self.tmp / "h.gguf", {"output.weight.lora_a": a.astype(np.float32), "output.weight.lora_b": b.astype(np.float32)},
                         {"adapter.lora.alpha": ("f32", 3.0)}, ftype=1)
        lora_gguf.convert(src, self.tmp / "p", G)
        path, kv = lora.converted(lora.Adapter("h", "lora", str(self.tmp / "p")), G, self.tmp / "cache")
        self.assertFalse(kv)
        self.assertEqual(path.read_bytes()[:8], b"BSLTLORA")

    def test_rslora_scale(self):
        a, b = self.pair(G.n_embd, G.n_vocab, r=4)
        src = write_gguf(self.tmp / "r.gguf", {"output.weight.lora_a": a, "output.weight.lora_b": b}, {"adapter.lora.alpha": ("f32", 8.0)})
        lora_gguf.convert(src, self.tmp / "p", G, rslora=True)
        self.assertTrue(json.loads((self.tmp / "p" / "adapter_config.json").read_text())["use_rslora"])
        self.assertAlmostEqual(lora.peft_modules(self.tmp / "p", 1.0, G)[0].scale, 8 / 2)       # alpha / sqrt(4)

    def test_a_gguf_without_alpha_has_scale_one(self):
        a, b = self.pair(G.n_embd, G.n_vocab, r=4)
        for i, kv in enumerate(({"adapter.lora.alpha": None}, {"adapter.lora.alpha": ("f32", 0.0)})):
            src = write_gguf(self.tmp / f"n{i}.gguf", {"output.weight.lora_a": a, "output.weight.lora_b": b}, kv)
            info = lora_gguf.convert(src, self.tmp / f"p{i}", G, rslora=True)
            self.assertTrue(info["alpha_missing"])
            self.assertFalse(info["rslora"])
            self.assertAlmostEqual(lora.peft_modules(self.tmp / f"p{i}", 1.0, G)[0].scale, 1.0)

    def test_what_does_not_map_cleanly_is_refused_with_the_reason(self):
        a, b = self.pair(8, 8)
        ok = {"blk.3.attn_q.weight.lora_a": a, "blk.3.attn_q.weight.lora_b": self.pair(8, 16)[1]}
        cases = [("expert", {"blk.0.ffn_down_exps.weight.lora_a": a, "blk.0.ffn_down_exps.weight.lora_b": b}, {}, "no engine kind"),
                 ("embedding", {"token_embd.weight.lora_a": a, "token_embd.weight.lora_b": b}, {}, "not a LoRA tensor"),
                 ("unpaired", {"blk.3.attn_q.weight.lora_a": a}, {}, "both"),
                 ("alpha", ok, {"adapter.lora.alpha": ("f32", -2.0)}, "alpha"),
                 ("type", ok, {"adapter.type": ("str", "control_vector")}, "not lora"),
                 ("merged", ok, {"general.type": ("str", "model")}, "not an adapter"),
                 ("rank", {"blk.3.attn_q.weight.lora_a": a, "blk.3.attn_q.weight.lora_b": np.zeros((16, 3), np.float32)}, {}, "share a rank"),
                 ("mixed", {**ok, "blk.3.attn_k.weight.lora_a": self.pair(8, 4, r=3)[0],
                            "blk.3.attn_k.weight.lora_b": self.pair(8, 4, r=3)[1]}, {}, "mixed ranks"),
                 ("nonfinite", {"blk.3.attn_q.weight.lora_a": a * np.inf, "blk.3.attn_q.weight.lora_b": self.pair(8, 16)[1]}, {}, "non-finite"),
                 ("gdn width", {"blk.0.attn_gate.weight.lora_a": a, "blk.0.attn_gate.weight.lora_b": self.pair(8, 7)[1]}, {}, "7 rows")]
        for i, (why, tensors, kv, rx) in enumerate(cases):
            src = write_gguf(self.tmp / f"{i}.gguf", tensors, kv)
            with self.subTest(why), self.assertRaisesRegex(lora_gguf.GgufError, rx):
                lora_gguf.convert(src, self.tmp / f"out{i}", G)

    def test_gdn_needs_the_geometry(self):
        a, b = self.pair(8, V)
        src = write_gguf(self.tmp / "g.gguf", {"blk.0.attn_gate.weight.lora_a": a, "blk.0.attn_gate.weight.lora_b": b})
        with self.assertRaisesRegex(lora_gguf.GgufError, "geometry"):
            lora_gguf.convert(src, self.tmp / "o", None)

    def test_destination_must_be_new(self):
        a, b = self.pair(G.n_embd, G.n_vocab)
        src = write_gguf(self.tmp / "g.gguf", {"output.weight.lora_a": a, "output.weight.lora_b": b})
        (self.tmp / "d").mkdir()
        (self.tmp / "d" / "keep").write_text("x")
        with self.assertRaisesRegex(lora_gguf.GgufError, "empty directory"):
            lora_gguf.convert(src, self.tmp / "d", G)

    def test_unpermute_inverts_the_forward_permutation(self):
        for kind, (n_in, n_out) in {"in_proj_qkv": (8, QK + V), "in_proj_z": (8, V), "out_proj": (V, 8), "in_proj_b": (8, G.v_heads)}.items():
            a, b = self.pair(n_in, n_out)
            fa, fb = lora.gdn_permute(kind, a, b, G)
            ra, rb = lora_gguf.gdn_unpermute(kind, fa, fb, G)
            with self.subTest(kind):
                np.testing.assert_array_equal(ra, a)
                np.testing.assert_array_equal(rb, b)


if __name__ == "__main__":
    unittest.main()
