"""LoRA adapters in the bridge: the config's adapters/aliases, PEFT to the engine's file (names, the GDN order, scales,
refusals) against a NumPy reference, the aliases an engine serves, and the wire key. No GPU or weights."""
import hashlib
import json
import math
import struct
import tempfile
import unittest
from unittest import mock
from pathlib import Path

import numpy as np

from serve.engine import lora, lora_seats

G = lora.Geometry(n_embd=8, n_vocab=12, n_layers=4, attn_every=4, v_heads=4, k_heads=2, head=2)
PFX = "base_model.model.model.language_model.layers"


def bf16_exact(rng, shape, scale=1.0):
    """Random values a BF16 holds exactly, so the file's weights compare bitwise."""
    return lora.read_bf16(lora.to_bf16(rng.standard_normal(shape).astype(np.float32) * scale), shape)


def write_peft(where: Path, tensors: dict, r=2, alpha=4, **cfg) -> Path:
    where.mkdir(parents=True, exist_ok=True)
    (where / "adapter_config.json").write_text(json.dumps({"peft_type": "LORA", "r": r, "lora_alpha": alpha, **cfg}))
    header, body = {}, b""
    for name, a in tensors.items():
        raw = np.ascontiguousarray(a, dtype="<f4").tobytes()
        header[name] = {"dtype": "F32", "shape": list(a.shape), "data_offsets": [len(body), len(body) + len(raw)]}
        body += raw
    h = json.dumps(header).encode()
    (where / "adapter_model.safetensors").write_bytes(struct.pack("<Q", len(h)) + h + body)
    return where


def read_file(data: bytes) -> list[tuple]:
    """The engine's LoRA file, as lora_file.hpp reads it: (kind, layer, scale, A, B) per module."""
    assert data[:8] == b"BSLTLORA"
    version, count = struct.unpack_from("<II", data, 8)
    assert version == 1
    at, out = 16, []
    for _ in range(count):
        kind, layer, rank, n_in, n_out, scale = struct.unpack_from("<IiIIIf", data, at)
        at += 24
        a = lora.read_bf16(np.frombuffer(data, "<u2", rank * n_in, at), (rank, n_in))
        at += 2 * rank * n_in
        b = lora.read_bf16(np.frombuffer(data, "<u2", n_out * rank, at), (n_out, rank))
        at += 2 * n_out * rank
        out.append((kind, layer, scale, a, b))
    assert at == len(data)
    return out


class Config(unittest.TestCase):
    def test_adapters_and_aliases(self):
        plan = lora.parse_plan({"u": {"kind": "ucen"}, "m": {"kind": "lora", "path": "m", "strength": 0.5},
                                "w": {"kind": "lora", "path": "/abs/w"}},
                               {"base": [], "multi": ["m"], "both": ["u", "w", "m"],
                                "old": {"adapters": ["u"], "hidden": True}}, Path("/cfg"))
        self.assertEqual([a.name for a in plan.loras], ["m", "w"])       # mask bits in declared order
        self.assertEqual(plan.adapters["m"].path, "/cfg/m")
        self.assertEqual(plan.adapters["w"].path, "/abs/w")
        self.assertEqual(plan.adapters["m"].strength, 0.5)
        self.assertEqual(plan.ucen.name, "u")
        self.assertTrue(plan.aliases["old"].hidden)
        self.assertEqual(plan.aliases["both"].adapters, ("u", "w", "m"))

    def test_refusals(self):
        bad = [({"x": {"kind": "merge"}}, {"a": []}, "kind"),
               ({"x": {"kind": "lora"}}, {"a": []}, "path"),
               ({"x": {"kind": "lora", "path": "p", "strength": "1"}}, {"a": []}, "strength"),
               ({"x": {"kind": "lora", "path": "p", "scale": 2}}, {"a": []}, "object of"),
               ({"u": {"kind": "ucen"}, "v": {"kind": "ucen"}}, {"a": []}, "at most one ucen"),
               ({}, {"a": ["nope"]}, "no adapter"),
               ({"x": {"kind": "lora", "path": "p"}}, {"a": ["x", "x"]}, "twice"),
               ({}, {"bad name": []}, "name"),
               ({}, {}, "non-empty"),
               ({}, {"a": {"adapters": [], "hidden": "yes"}}, "hidden")]
        for adapters, aliases, why in bad:
            with self.subTest(why=why), self.assertRaisesRegex(lora.AdapterError, why):
                lora.parse_plan(adapters, aliases)

    def test_alias_weights(self):
        plan = lora.parse_plan({"m": {"kind": "lora", "path": "m"}, "w": {"kind": "lora", "path": "w"}},
                               {"a": {"adapters": ["m", "w"], "weights": {"m": 1.5, "w": 0.0}},
                                "b": ["m"], "plain": {"adapters": ["m"], "weights": {"m": 1.0}}})
        self.assertEqual(plan.aliases["a"].weights, (("m", 1.5), ("w", 0.0)))
        self.assertEqual(plan.aliases["b"].weights, ())
        self.assertEqual(plan.aliases["plain"].weights, ())
        info = {"lora": "m:r,w:r"}
        vs = lora.variants(plan, info, {"m": True, "w": True}, False)
        self.assertEqual(vs["a"].lweights, ((0, 1.5), (1, 0.0)))
        self.assertEqual(lora.lweights_word(vs["a"].lweights), " lweights=0:1.5,1:0.0")
        self.assertEqual(vs["b"].lweights, ())
        self.assertEqual(lora.lweights_word(vs["b"].lweights), "")
        for bad in ({"m": 4.1}, {"m": -0.1}, {"m": float("nan")}, {"m": True}, {"x": 1.0}):
            with self.subTest(weights=bad), self.assertRaises(lora.AdapterError):
                lora.parse_plan({"m": {"kind": "lora", "path": "m"}},
                                {"a": {"adapters": ["m"], "weights": bad}})
        with self.assertRaisesRegex(lora.AdapterError, "ucen adapter has no weight"):
            lora.parse_plan({"u": {"kind": "ucen"}}, {"a": {"adapters": ["u"], "weights": {"u": 1.5}}})

    def test_config_file_entry(self):
        from serve.config import load_config_file, build_parser
        with tempfile.TemporaryDirectory() as tmp:
            cfg = Path(tmp) / "serve.json"
            cfg.write_text(json.dumps({"version": 2, "models": [{
                "model": "m.basalt", "alias": "fam-base",
                "adapters": {"ml": {"kind": "lora", "path": "loras/ml"}},
                "aliases": {"fam-base": [], "fam-multi": ["ml"]}}]}))
            entry = load_config_file(str(cfg), build_parser()).models[0]
            self.assertEqual(entry.lora.adapters["ml"].path, str(Path(tmp).resolve() / "loras/ml"))
            self.assertNotIn("--adapters", entry.own_words + entry.shared_words)
            cfg.write_text(json.dumps({"version": 2, "models": [{"model": "m.basalt", "aliases": {"a": ["x"]}}]}))
            with self.assertRaisesRegex(ValueError, r"models\[0\]\.aliases\.a: no adapter"):
                load_config_file(str(cfg), build_parser())


class Convert(unittest.TestCase):
    def setUp(self):
        self.tmp = Path(self.enterContext(tempfile.TemporaryDirectory()))
        self.rng = np.random.default_rng(3)

    def ab(self, n_in, n_out, r=2):
        return bf16_exact(self.rng, (r, n_in)), bf16_exact(self.rng, (n_out, r))

    def test_modules_match_the_dense_delta_in_the_packs_order(self):
        qk, v = 2 * G.k_heads * G.head, G.v_heads * G.head
        shapes = {(0, "linear_attn.in_proj_qkv"): (8, qk + v), (0, "linear_attn.in_proj_z"): (8, v),
                  (1, "linear_attn.in_proj_z"): (8, v), (0, "linear_attn.in_proj_a"): (8, G.v_heads),
                  (1, "linear_attn.in_proj_b"): (8, G.v_heads),
                  (2, "linear_attn.out_proj"): (v, 8), (3, "self_attn.q_proj"): (8, 16),
                  (3, "self_attn.o_proj"): (16, 8), (1, "mlp.shared_expert.down_proj"): (6, 8)}
        tensors, dense = {}, {}
        for (layer, mod), (n_in, n_out) in shapes.items():
            a, b = self.ab(n_in, n_out)
            tensors[f"{PFX}.{layer}.{mod}.lora_A.weight"] = a
            tensors[f"{PFX}.{layer}.{mod}.lora_B.weight"] = b
            dense[(mod.split(".", 1)[1], layer)] = b.astype(np.float64) @ a
        a, b = self.ab(G.n_embd, G.n_vocab)
        tensors["base_model.model.lm_head.lora_A.weight"], tensors["base_model.model.lm_head.lora_B.weight"] = a, b
        dense[("lm_head", -1)] = b.astype(np.float64) @ a
        src = write_peft(self.tmp / "ad", tensors, r=2, alpha=4)
        modules = read_file(lora.lora_bytes(lora.peft_modules(src, 0.5, G)))
        self.assertEqual(len(modules), len(dense))
        names = {v: k for k, v in lora.KIND.items()}
        src_v = lora.gdn_block_source(G.v_heads, G.k_heads)
        np.testing.assert_array_equal(src_v, [0, 2, 1, 3])     # (key head k, ratio r) as r * k_heads + k
        for kind, layer, scale, fa, fb in modules:
            mod = names[kind]
            with self.subTest(mod=mod, layer=layer):
                self.assertAlmostEqual(scale, 4 / 2 * 0.5)    # alpha / r x strength
                want = dense[(mod, layer)]
                if mod == "in_proj_qkv":                       # the value heads' rows reordered, q and k kept
                    want = want[np.r_[np.arange(qk), qk + (src_v[:, None] * G.head + np.arange(G.head)).reshape(-1)]]
                elif mod == "in_proj_z":
                    want = want[(src_v[:, None] * G.head + np.arange(G.head)).reshape(-1)]
                elif mod in ("in_proj_a", "in_proj_b"):        # one row per value head, reordered the same way
                    want = want[src_v]
                elif mod == "out_proj":                        # its input columns are the value heads
                    want = want[:, (src_v[:, None] * G.head + np.arange(G.head)).reshape(-1)]
                np.testing.assert_allclose(fb.astype(np.float64) @ fa, want, rtol=0, atol=1e-12)

    def test_rank_and_alpha_patterns(self):
        """PEFT's rank_pattern / alpha_pattern: a key equal to the module name or a dot-bounded suffix of it (the longest wins) sets that
        module's r and alpha; the scale is alpha / r (alpha / sqrt(r) with rsLoRA) times the strength, per module."""
        t, shapes = {}, {("self_attn.q_proj", 3): (8, 16, 2), ("self_attn.o_proj", 3): (16, 8, 3), ("mlp.shared_expert.up_proj", 1): (8, 6, 4),
                         ("mlp.shared_expert.down_proj", 1): (6, 8, 2)}
        for (mod, layer), (n_in, n_out, r) in shapes.items():
            a, b = self.ab(n_in, n_out, r)
            t[f"{PFX}.{layer}.{mod}.lora_A.weight"], t[f"{PFX}.{layer}.{mod}.lora_B.weight"] = a, b
        cfg = {"rank_pattern": {"o_proj": 3, "up_proj": 4, "layers.1.mlp.shared_expert.up_proj": 4},     # r is 2 for the others
               "alpha_pattern": {"o_proj": 9, "shared_expert.up_proj": 5, "up_proj": 7, "layers.1.mlp.shared_expert.down_proj": 1.5}}
        for rs in (False, True):
            src = write_peft(self.tmp / f"pat{rs}", t, r=2, alpha=4, use_rslora=rs, **cfg)
            got = {(m.kind, m.layer): m for m in lora.peft_modules(src, 0.5, G)}
            div = (lambda r: math.sqrt(r)) if rs else (lambda r: r)
            want = {("q_proj", 3): 4 / div(2), ("o_proj", 3): 9 / div(3), ("up_proj", 1): 5 / div(4),   # the longer suffix key wins over "up_proj"
                    ("down_proj", 1): 1.5 / div(2)}
            self.assertEqual(len(got), 4)
            for (kind, layer), scale in want.items():
                kind = {"q_proj": "q_proj", "o_proj": "o_proj", "up_proj": "shared_expert.up_proj", "down_proj": "shared_expert.down_proj"}[kind]
                with self.subTest(kind=kind, rslora=rs):
                    self.assertAlmostEqual(got[(kind, layer)].scale, scale * 0.5)
        up = got[("shared_expert.up_proj", 1)]
        self.assertEqual(up.a.shape[0], 4)
        # a pattern whose rank is not the tensors' rank is refused by name
        src = write_peft(self.tmp / "patbad", t, r=2, alpha=4, rank_pattern={"o_proj": 2, "up_proj": 4})
        with self.assertRaisesRegex(lora.AdapterError, "o_proj of layer 3: rank 3/3, the config says 2"):
            lora.peft_modules(src, 1.0, G)

    def test_rank_cap_is_the_engines(self):
        """The engine's kMaxRank is 256 (qwen4exp lora_file.hpp): a rank 256 head module converts, 257 is refused."""
        a, b = self.ab(G.n_embd, G.n_vocab, r=256)
        names = {"base_model.model.lm_head.lora_A.weight": a, "base_model.model.lm_head.lora_B.weight": b}
        self.assertEqual(lora.MAX_RANK, 256)
        self.assertEqual(len(lora.peft_modules(write_peft(self.tmp / "r256", names, r=256, alpha=256), 1.0, G)), 1)
        with self.assertRaisesRegex(lora.AdapterError, r"r must be 1\.\.256"):
            lora.peft_modules(write_peft(self.tmp / "r257", names, r=257, alpha=257), 1.0, G)

    def test_head_only_adapter_from_a_bf16_file(self):
        a, b = self.ab(G.n_embd, G.n_vocab, r=3)
        src = write_peft(self.tmp / "ml", {"base_model.model.lm_head.lora_A.weight": a,
                                           "base_model.model.lm_head.lora_B.weight": b}, r=3, alpha=3)
        path, kv = lora.converted(lora.Adapter("ml", "lora", str(src), 2.0), G, self.tmp / "cache")
        self.assertFalse(kv)
        ((kind, layer, scale, fa, fb),) = read_file(path.read_bytes())
        self.assertEqual((kind, layer, scale), (0, -1, 2.0))
        h = self.rng.standard_normal(G.n_embd)
        np.testing.assert_allclose(scale * (fb @ (fa @ h)), 2.0 * (b @ (a @ h)), rtol=1e-6)

    def test_rslora_scale(self):
        a, b = self.ab(G.n_embd, G.n_vocab, r=4)
        src = write_peft(self.tmp / "rs", {"base_model.model.lm_head.lora_A.weight": a,
                                           "base_model.model.lm_head.lora_B.weight": b}, r=4, alpha=8, use_rslora=True)
        self.assertAlmostEqual(lora.peft_modules(src, 1.0, G)[0].scale, 8 / 2)

    def test_unsupported_targets_and_settings(self):
        a, b = self.ab(8, 8)
        cases = [({f"{PFX}.0.mlp.experts.3.down_proj.lora_A.weight": a,
                   f"{PFX}.0.mlp.experts.3.down_proj.lora_B.weight": b}, {}, "cannot apply LoRA to"),
                 ({f"{PFX}.0.mlp.gate.lora_A.weight": a, f"{PFX}.0.mlp.gate.lora_B.weight": b}, {}, "cannot apply"),
                 ({f"{PFX}.0.mlp.q_proj.lora_A.weight": a, f"{PFX}.0.mlp.q_proj.lora_B.weight": b}, {}, "cannot apply"),
                 ({f"{PFX}.0.self_attn.q_proj.lora_A.weight": a,
                   f"{PFX}.0.self_attn.q_proj.lora_B.weight": b}, {}, "layer 0 has no q_proj"),
                 ({f"{PFX}.9.mlp.shared_expert.up_proj.lora_A.weight": a,
                   f"{PFX}.9.mlp.shared_expert.up_proj.lora_B.weight": b}, {}, "4 layers"),
                 ({f"{PFX}.0.mlp.shared_expert.up_proj.lora_A.weight": a}, {}, "both"),
                 ({f"{PFX}.0.mlp.shared_expert.up_proj.lora_A.weight": a,
                   f"{PFX}.0.mlp.shared_expert.up_proj.lora_B.weight": b}, {"use_dora": True}, "use_dora"),
                 ({f"{PFX}.0.mlp.shared_expert.up_proj.lora_A.weight": a,
                   f"{PFX}.0.mlp.shared_expert.up_proj.lora_B.weight": b}, {"modules_to_save": ["lm_head"]}, "modules_to_save"),
                 ({f"{PFX}.0.mlp.shared_expert.up_proj.lora_A.weight": a,
                   f"{PFX}.0.mlp.shared_expert.up_proj.lora_B.weight": b * np.inf}, {}, "non-finite"),
                 ({"base_model.model.lm_head.lora_A.weight": a, "base_model.model.lm_head.lora_B.weight": b}, {},
                  "the head is 12 x 8"),
                 ({f"{PFX}.1.linear_attn.in_proj_b.lora_A.weight": a,
                   f"{PFX}.1.linear_attn.in_proj_b.lora_B.weight": b}, {}, "8 rows"),           # b has 8 rows, the model has 4 value heads
                 ({f"{PFX}.0.mlp.shared_expert.up_proj.lora_A.weight": a,
                   f"{PFX}.0.mlp.shared_expert.up_proj.lora_B.weight": b}, {"rank_pattern": {"up_proj": 999}}, "rank_pattern"),
                 ({f"{PFX}.0.mlp.shared_expert.up_proj.lora_A.weight": a,
                   f"{PFX}.0.mlp.shared_expert.up_proj.lora_B.weight": b}, {"alpha_pattern": ["up_proj"]}, "alpha_pattern")]
        for i, (tensors, cfg, why) in enumerate(cases):
            with self.subTest(why=why), self.assertRaisesRegex(lora.AdapterError, why):
                lora.peft_modules(write_peft(self.tmp / f"bad{i}", tensors, **cfg), 1.0, G)

    def test_cache_key_follows_inputs(self):
        a, b = self.ab(G.n_embd, G.n_vocab)
        src = write_peft(self.tmp / "ml", {"base_model.model.lm_head.lora_A.weight": a,
                                           "base_model.model.lm_head.lora_B.weight": b})
        one, _ = lora.converted(lora.Adapter("ml", "lora", str(src)), G, self.tmp / "c")
        again, _ = lora.converted(lora.Adapter("ml", "lora", str(src)), G, self.tmp / "c")
        stronger, _ = lora.converted(lora.Adapter("ml", "lora", str(src), 0.5), G, self.tmp / "c")
        self.assertEqual(one, again)
        self.assertNotEqual(one, stronger)

    def test_files_that_have_not_changed_are_not_read_again(self):
        tables = {"base_model.model.lm_head.lora_A.weight": self.ab(G.n_embd, G.n_vocab)[0],
                  "base_model.model.lm_head.lora_B.weight": self.ab(G.n_embd, G.n_vocab)[1]}
        src = write_peft(self.tmp / "ml", tables)
        ad = lora.Adapter("ml", "lora", str(src))
        one, _ = lora.converted(ad, G, self.tmp / "c")
        with mock.patch.object(lora.hashlib, "sha256") as sha:
            sha.side_effect = lambda *a: mock.MagicMock(update=mock.Mock(side_effect=AssertionError("read again")))
            self.assertEqual(lora.converted(ad, G, self.tmp / "c")[0], one)
        tables["base_model.model.lm_head.lora_B.weight"] = tables["base_model.model.lm_head.lora_B.weight"] * 2
        write_peft(self.tmp / "ml", tables)
        self.assertNotEqual(lora.converted(ad, G, self.tmp / "c")[0], one)



class OtherModelTest(unittest.TestCase):
    """Flash-Next and Agnes-3.1-Pro have one shape and other layers: only the base's name tells their adapters apart."""

    def test_an_adapter_of_the_other_model_is_refused(self):
        here = {n: lora.Geometry(n_embd=8, n_vocab=12, n_layers=n, attn_every=4, v_heads=4, k_heads=2, head=2) for n in (4, 48, 56)}
        fn, agnes = "Qwen/Qwen3.8-Flash-Next", "Agnes-AI/Agnes-3.1-Pro"
        for base, layers, fits in ((fn, 48, True), (fn, 56, False), ("unsloth/qwen3.8-flash-next-FP8", 56, False), (agnes, 56, True), (agnes, 48, False),
                                   (fn, 4, True), ("My own adapter", 56, True), (None, 56, True)):
            with self.subTest(base=base, layers=layers):
                if fits:
                    lora.check_base(Path("a"), {"base_model_name_or_path": base}, here[layers])
                else:
                    with self.assertRaisesRegex(lora.AdapterError, rf"made for {base} \(\d+ layers\), the model here has {layers}"):
                        lora.check_base(Path("a"), {"base_model_name_or_path": base}, here[layers])

    def test_reading_the_adapter_says_so(self):
        with tempfile.TemporaryDirectory() as tmp:
            src = write_peft(Path(tmp) / "fn", {}, base_model_name_or_path="Qwen/Qwen3.8-Flash-Next")
            with self.assertRaisesRegex(lora.AdapterError, "the model here has 56"):
                lora.peft_modules(src, 1.0, lora.Geometry(n_embd=8, n_vocab=12, n_layers=56, attn_every=4, v_heads=4, k_heads=2, head=2))


class Bits8(unittest.TestCase):
    """8-bit tables: the file's version 3 (lora_file.hpp), its sizes, cache names and the error they cost."""
    WIDE = lora.Geometry(n_embd=64, n_vocab=96, n_layers=4, attn_every=4, v_heads=4, k_heads=2, head=2)

    def setUp(self):
        self.tmp = Path(tempfile.mkdtemp())
        rng = np.random.default_rng(7)
        self.t = {f"{PFX}.3.self_attn.q_proj.lora_A.weight": rng.standard_normal((3, 64)) * np.arange(1, 4)[:, None],
                  f"{PFX}.3.self_attn.q_proj.lora_B.weight": rng.standard_normal((5, 3)) * np.arange(1, 6)[:, None],
                  "base_model.model.lm_head.lora_A.weight": rng.standard_normal((3, 64)),
                  "base_model.model.lm_head.lora_B.weight": rng.standard_normal((96, 3))}
        self.t = {k: v.astype(np.float32) for k, v in self.t.items()}
        self.src = write_peft(self.tmp / "a", self.t, r=3, alpha=3)

    @staticmethod
    def dequant(data: bytes):
        """(kind, layer, A, B) of each module of a version 3 file, dequantized."""
        assert data[:8] == b"BSLTLORA"
        version, count = struct.unpack_from("<II", data, 8)
        assert version == 3
        at, out = 16, []
        for _ in range(count):
            kind, layer, rank, n_in, n_out, _ = struct.unpack_from("<IiIIIf", data, at)
            at += 24
            b_at = at + lora.pad16(rank * n_in + rank * (n_in // 32) * 2)
            bs_at = b_at + lora.pad16(n_out * rank)
            a = np.frombuffer(data, "i1", rank * n_in, at).reshape(rank, n_in // 32, 32)
            d = np.frombuffer(data, "<f2", rank * (n_in // 32), at + rank * n_in).reshape(rank, -1, 1)
            b = np.frombuffer(data, "i1", n_out * rank, b_at).reshape(n_out, rank)
            bd = np.frombuffer(data, "<f4", n_out, bs_at)
            out.append((kind, layer, (a * d.astype(np.float32)).reshape(rank, n_in), b * bd[:, None]))
            at += lora.q8_bytes(rank, n_in, n_out)
        assert at == len(data)
        return out

    def test_round_trip_sizes_and_seats(self):
        path, kv = lora.converted(lora.Adapter("a", "lora", str(self.src), bits=8), self.WIDE, self.tmp / "c")
        data = path.read_bytes()
        got = self.dequant(data)
        self.assertEqual([(k, l) for k, l, _, _ in got], [(0, -1), (1, 3)])
        self.assertTrue(kv)
        for kind, _, a, b in got:
            stem = "base_model.model.lm_head" if kind == 0 else f"{PFX}.3.self_attn.q_proj"
            src_a, src_b = lora.q8_balance(self.t[stem + ".lora_A.weight"], self.t[stem + ".lora_B.weight"])
            step = np.abs(src_a.reshape(3, 2, 32)).max(-1).repeat(32, 1) / 127
            self.assertTrue((np.abs(a - src_a) <= 0.51 * step).all())
            self.assertTrue((np.abs(b - src_b) <= 0.51 * np.abs(src_b).max(1, keepdims=True) / 127).all())
        modules = lora.peft_modules(self.src, 1.0, self.WIDE)
        for m in modules:
            m.bits = 8
        self.assertEqual(len(data), 16 + sum(m.nbytes for m in modules))
        self.assertEqual(lora.q8_bytes(3, 64, 96), 208 + 288 + 384)
        self.assertEqual(lora_seats.file_modules(str(path)), [(0, -1, 3), (1, 3, 3)])

    def test_a_small_a_keeps_its_precision(self):
        rng = np.random.default_rng(1)
        a, b = (rng.standard_normal((3, 64)) * 1e-6).astype(np.float32), rng.standard_normal((5, 3)).astype(np.float32)
        big, small = lora.q8_balance(a, b)
        self.assertTrue(64 <= np.abs(big).max() < 128)
        np.testing.assert_array_equal(small @ big, b @ a)        # (a power of two moves no bit of the product)
        self.assertLess(lora.q8_error(a, b), 0.02)                # (f16 scales of 1e-8 would lose whole blocks)

    def test_sixteen_bits_and_the_cache_names(self):
        cache = self.tmp / "c"
        p16, _ = lora.converted(lora.Adapter("a", "lora", str(self.src)), self.WIDE, cache)
        h = hashlib.sha256(f"{lora.CONVERTER_VERSION}|{self.WIDE.key()}|1.0|".encode())      # the name of today's cached files
        h.update((self.src / "adapter_config.json").read_bytes() + (self.src / "adapter_model.safetensors").read_bytes())
        self.assertEqual(p16.name, f"a-{h.hexdigest()[:24]}.bsltlora")
        self.assertEqual(struct.unpack_from("<I", p16.read_bytes(), 8), (1,))
        p8, _ = lora.converted(lora.Adapter("a", "lora", str(self.src), bits=8), self.WIDE, cache)
        self.assertNotEqual(p8.name, p16.name)
        self.assertEqual(lora_seats.file_modules(str(p8)), lora_seats.file_modules(str(p16)))
        self.assertLess(p8.stat().st_size, p16.stat().st_size)    # (rank 3: the row scales are most of B's saving)

    def test_quant_error_is_the_dense_one(self):
        got = lora.quant_error(lora.Adapter("a", "lora", str(self.src), bits=8), self.WIDE)
        path, _ = lora.converted(lora.Adapter("a", "lora", str(self.src), bits=8), self.WIDE, self.tmp / "c")
        dense = []
        for kind, _, a, b in self.dequant(path.read_bytes()):
            stem = "base_model.model.lm_head" if kind == 0 else f"{PFX}.3.self_attn.q_proj"
            want = self.t[stem + ".lora_B.weight"].astype(np.float64) @ self.t[stem + ".lora_A.weight"]
            dense.append(np.linalg.norm(b.astype(np.float64) @ a - want) / np.linalg.norm(want))
        self.assertEqual(got["modules"], 2)
        self.assertAlmostEqual(got["max"], max(dense), places=6)
        self.assertAlmostEqual(got["median"], float(np.median(dense)), places=6)
        self.assertEqual((got["bytes16"], got["bytes8"]), (2 * 3 * (64 + 96 + 64 + 5), lora.q8_bytes(3, 64, 96) + lora.q8_bytes(3, 64, 5)))
        self.assertTrue(0 < got["max"] < 0.05)

    def test_bits_of_the_plan_and_a_width_the_blocks_do_not_divide(self):
        plan = lora.parse_plan({"m": {"kind": "lora", "path": "m", "bits": 8}, "w": {"kind": "lora", "path": "w"}}, {"a": ["m", "w"]})
        self.assertEqual([a.bits for a in plan.loras], [8, 16])
        for bad in (4, "8", 8.0, True):
            with self.subTest(bits=bad), self.assertRaisesRegex(lora.AdapterError, "bits"):
                lora.parse_plan({"m": {"kind": "lora", "path": "m", "bits": bad}}, {"a": []})
        with self.assertRaisesRegex(lora.AdapterError, "bits"):
            lora.parse_plan({"u": {"kind": "ucen", "bits": 8}}, {"a": []})
        src = write_peft(self.tmp / "n", {f"{PFX}.3.self_attn.q_proj.lora_A.weight": np.ones((2, 8)),
                                          f"{PFX}.3.self_attn.q_proj.lora_B.weight": np.ones((4, 2))})
        with self.assertRaisesRegex(lora.AdapterError, "multiple of 32"):
            lora.converted(lora.Adapter("n", "lora", str(src), bits=8), G, self.tmp / "c")
        self.assertFalse(list((self.tmp / "c").glob("*")))


class Variants(unittest.TestCase):
    plan = lora.parse_plan(
        {"ucen": {"kind": "ucen"}, "multilingual": {"kind": "lora", "path": "m"},
         "pi-agent": {"kind": "lora", "path": "p"}, "antislop": {"kind": "lora", "path": "a"}},
        {"f-base": [], "f-uncen": ["ucen"], "f-multi": ["multilingual"], "f-uncen-multi": ["ucen", "multilingual"],
         "f-agent": ["pi-agent", "multilingual"], "f-uncen-writer": ["ucen", "antislop", "multilingual"],
         "f": {"adapters": [], "hidden": True}})
    kv = {"multilingual": False, "pi-agent": True, "antislop": True}

    def test_masks_profiles_and_what_is_served(self):
        info = {"ucen": 1, "lora": "multilingual:r,pi-agent:-,antislop:-"}
        v = lora.variants(self.plan, info, self.kv, True)
        self.assertEqual({n for n, x in v.items() if x.refused is None},
                         {"f-base", "f-uncen", "f-multi", "f-uncen-multi", "f"})
        self.assertEqual((v["f-uncen-multi"].ucen, v["f-uncen-multi"].lora), (True, 0b001))
        self.assertEqual(v["f-agent"].lora, 0b011)
        self.assertEqual(v["f-uncen-writer"].lora, 0b101)
        self.assertIn("not run", v["f-agent"].refused)
        # the conversation profile: a head adapter shares base's (and ucen's) K/V, a layer adapter does not
        self.assertEqual(v["f-multi"].kv, v["f-base"].kv)
        self.assertEqual(v["f-uncen-multi"].kv, v["f-uncen"].kv)
        self.assertEqual(v["f-agent"].kv, ("pi-agent",))
        self.assertEqual(v["f-uncen-writer"].kv, ("antislop", "ucen"))

    def test_before_the_engine_reports_and_without_adapters(self):
        v = lora.variants(self.plan, {}, self.kv, True)          # not loaded yet: every one (the engine refuses to start
        self.assertIsNone(v["f-uncen-multi"].refused)           # on an adapter it cannot run)
        self.assertIsNone(v["f-agent"].refused)
        v = lora.variants(self.plan, {"ucen": 1, "lora": "pi-agent:r"}, self.kv, True)
        self.assertIn("not loaded", v["f-multi"].refused)
        v = lora.variants(self.plan, {"lora": "multilingual:r"}, self.kv, False)
        self.assertIn("ucen", v["f-uncen"].refused)
        self.assertEqual(lora.lora_info({"lora": "a:r,b:-"}), {"a": True, "b": False})



class Wire(unittest.TestCase):
    """HTTP to the pipe with the stock fake worker: listing, routing, the `lora=` key and the refusal."""

    def test_aliases_over_http(self):
        import sys
        import urllib.error
        import urllib.request
        from unittest.mock import patch
        from serve.engine.process import ProcessEngine
        from serve.frontend import ChatTemplate
        from serve.handler import serve
        from serve.service import Service
        from serve.tests.test_ucen_bridge import WORKER
        from serve.util.text import ByteTokenizer
        worker = WORKER.replace('    print("INFO ucen=1", flush=True)\n', '    print("INFO ucen=1", flush=True)\n'
                                '    print("INFO lora=multilingual:r,pi-agent:-,antislop:-", flush=True)\n').replace(
            '        if ucen:\n            toks[0] = ord("U")',
            '        log.write("LORA " + next((w[5:] for w in f[1:-1] if w.startswith("lora=")), "0") + "\\n"); '
            'log.flush()\n        if ucen:\n            toks[0] = ord("U")')
        self.assertIn("LORA", worker)
        tmp = Path(self.enterContext(tempfile.TemporaryDirectory()))
        script = tmp / "worker.py"
        script.write_text(f"#!{sys.executable}\n" + worker, encoding="utf-8")
        script.chmod(0o700)
        log = tmp / "wire.log"
        engine = ProcessEngine(str(script), ["--max-running", "2", "--log", str(log), "--continuous", "--share-head",
                                             "--multi", "1", "--ucen-artifact", str(tmp / "u")])
        self.addCleanup(engine.unload)
        template = ChatTemplate.from_file(Path(__file__).resolve().parents[1] / "chat_template.jinja")
        svc = Service(engine, ByteTokenizer(), template, model_name="f-base")
        svc.lora_plan, svc.lora_kv = Variants.plan, Variants.kv
        with patch("serve.router.Router.start_telemetry"):
            httpd = serve(svc, port=0)
        self.addCleanup(httpd.server_close)
        self.addCleanup(httpd.shutdown)
        url = f"http://127.0.0.1:{httpd.server_address[1]}/v1"

        def complete(name):
            req = urllib.request.Request(url + "/completions", headers={"Content-Type": "application/json"},
                                         data=json.dumps({"model": name, "max_tokens": 8, "prompt": "hi"}).encode())
            with urllib.request.urlopen(req, timeout=10) as response:
                result = json.load(response)
            self.assertEqual(result["model"], name)
            return result["choices"][0]["text"], log.read_text().split("\n")[-2]

        with urllib.request.urlopen(url + "/models", timeout=10) as response:
            rows = {row["id"]: row for row in json.load(response)["data"]}
        self.assertEqual(set(rows), {"f-base", "f-uncen", "f-multi", "f-uncen-multi"})   # hidden and refused: not listed
        self.assertEqual(rows["f-uncen-multi"]["adapters"], ["ucen", "multilingual"])
        for name, ucen, mask in (("f-base", False, "0"), ("f-multi", False, "1"), ("f-uncen", True, "0"),
                                 ("f-uncen-multi", True, "1"), ("f", False, "0")):
            with self.subTest(name=name):
                text, wire = complete(name)
                self.assertEqual(text.startswith("U"), ucen)
                self.assertEqual(wire, f"LORA {mask}")
        for name in ("f-agent", "f-uncen-writer"):
            with self.subTest(name=name), self.assertRaises(urllib.error.HTTPError) as failure:
                complete(name)
            body = json.load(failure.exception)
            failure.exception.close()
            self.assertEqual(failure.exception.code, 400)
            self.assertEqual(body["error"]["code"], "model_not_available")
            self.assertIn("not available on this server yet", body["error"]["message"])


if __name__ == "__main__":
    unittest.main()
