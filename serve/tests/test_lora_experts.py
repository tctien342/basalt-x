"""Routed-expert LoRA (PEFT ParamWrapper over the fused experts): the converter's kind 14/15 modules (BSLTLORA version 2) against a NumPy
reference, the interleaved B layout, the refusals, the cache and the audit. A tiny synthetic model: no GPU, no weights."""
import json
import struct
import tempfile
import unittest
from pathlib import Path

import numpy as np

from serve.engine import lora, lora_audit as A, lora_experts as X
from serve.tests.test_lora import bf16_exact, write_peft

E, R, H, I = 4, 2, 64, 32
G = lora.Geometry(n_embd=H, n_vocab=12, n_layers=4, attn_every=4, v_heads=4, k_heads=2, head=2, n_expert=E, n_ff_exp=I)
PFX = "base_model.model.model.language_model.layers"
GU, DN = "experts.gate_up_proj", "experts.down_proj"
PARAMS = ["mlp.experts.gate_up_proj", "mlp.experts.down_proj"]
DIMS = {GU: (H, 2 * I), DN: (I, H)}                 # (in, out)


def stack(a_e, b_e, interleaved=True):
    """PEFT's tensors of per-expert A_e [r, in] and B_e [out, r]: A rows e*r + k; B columns k*E + e (blocked: e*r + k)."""
    a = np.concatenate(a_e, axis=0)
    b = np.zeros((b_e[0].shape[0], R * E), np.float32)
    for e, be in enumerate(b_e):
        for k in range(R):
            b[:, k * E + e if interleaved else e * R + k] = be[:, k]
    return a, b


def adapter_tensors(rng, layers=(0, 1), interleaved=True, scale=0.05):
    """{name: tensor} of both expert parameters on `layers`, and {(kind, layer): (A_e list, B_e list)} they were built from."""
    tensors, parts = {}, {}
    for layer in layers:
        for kind, wrap in ((GU, "base_layer."), (DN, "")):
            n_in, n_out = DIMS[kind]
            a_e = [(rng.standard_normal((R, n_in)) * scale).astype(np.float32) for _ in range(E)]
            b_e = [(rng.standard_normal((n_out, R)) * scale).astype(np.float32) for _ in range(E)]
            a, b = stack(a_e, b_e, interleaved)
            tensors[f"{PFX}.{layer}.mlp.experts.{wrap}lora_A.weight"] = a
            tensors[f"{PFX}.{layer}.mlp.experts.{wrap}lora_B.weight"] = b
            parts[(kind, layer)] = (a_e, b_e)
    return tensors, parts


def read_file(data: bytes):
    """The engine file as lora_file.hpp's reader takes version 2: [(kind, layer, rank, n_in, n_out, scale, payload)]; an expert module's payload
    is [(A [r, in], B [out, r])] per expert, dequantised as the format says (A: int8 x f16 per 32 inputs; B: int8 x f32 per row)."""
    assert data[:8] == b"BSLTLORA"
    version, count = struct.unpack_from("<II", data, 8)
    at, out = 16, []
    for _ in range(count):
        kind, layer, rank, n_in, n_out, scale = struct.unpack_from("<IiIIIf", data, at)
        at += 24
        if kind < 14:
            a = lora.read_bf16(np.frombuffer(data, "<u2", rank * n_in, at), (rank, n_in))
            at += 2 * rank * n_in
            b = lora.read_bf16(np.frombuffer(data, "<u2", n_out * rank, at), (n_out, rank))
            at += 2 * n_out * rank
            out.append((kind, layer, rank, n_in, n_out, scale, (a, b)))
            continue
        (n_expert,) = struct.unpack_from("<I", data, at)
        at += 4
        recs = []
        for _ in range(n_expert):
            qa = np.frombuffer(data, np.int8, rank * n_in, at).reshape(rank, n_in)
            at += rank * n_in
            da = np.frombuffer(data, "<f2", rank * n_in // 32, at).reshape(rank, n_in // 32).astype(np.float32)
            at += 2 * rank * n_in // 32
            qb = np.frombuffer(data, np.int8, n_out * rank, at).reshape(n_out, rank)
            at += n_out * rank
            db = np.frombuffer(data, "<f4", n_out, at)
            at += 4 * n_out
            recs.append((qa.astype(np.float32) * np.repeat(da, 32, axis=1), qb.astype(np.float32) * db[:, None]))
        out.append((kind, layer, rank, n_in, n_out, scale, recs))
    assert at == len(data), (at, len(data))
    return version, out


def rel(x, y):
    return np.linalg.norm(x - y) / np.linalg.norm(y)


class Convert(unittest.TestCase):
    def setUp(self):
        self.tmp = Path(self.enterContext(tempfile.TemporaryDirectory()))
        self.rng = np.random.default_rng(5)

    def peft(self, tensors, name="ad", **cfg):
        return write_peft(self.tmp / name, tensors, r=R, alpha=2 * R, target_parameters=PARAMS, **cfg)

    def test_experts_match_s_b_a_within_q8(self):
        tensors, parts = adapter_tensors(self.rng)
        data = lora.lora_bytes(lora.peft_modules(self.peft(tensors), 0.5, G))
        version, mods = read_file(data)
        self.assertEqual(version, 2)
        self.assertEqual([(m[0], m[1]) for m in mods], [(14, 0), (15, 0), (14, 1), (15, 1)])     # layer order, gate_up then down
        for kind, layer, rank, n_in, n_out, scale, recs in mods:
            name = GU if kind == 14 else DN
            with self.subTest(kind=name, layer=layer):
                self.assertEqual((rank, n_in, n_out), (R, *DIMS[name]))
                self.assertAlmostEqual(scale, 4 / 2 * 0.5)                       # alpha / r x strength, in the module header
                self.assertEqual(len(recs), E)
                a_e, b_e = parts[(name, layer)]
                for e, (a, b) in enumerate(recs):
                    want = b_e[e].astype(np.float64) @ a_e[e]
                    self.assertLess(rel(b @ a, want), 0.02, (e, rel(b @ a, want)))     # Q8: about 0.5 %
        self.assertEqual(len(data), 16 + sum(m.nbytes for m in lora.peft_modules(self.peft(tensors), 0.5, G)))

    def test_record_sizes(self):
        for kind, n_in, n_out, rank, want in ((GU, 2048, 1024, 16, 55296), (DN, 512, 2048, 16, 49664)):
            m = X.ExpertModule(kind, 0, 2.0, rank, n_in, n_out, 256, None, "a", "b")
            self.assertEqual((m.record_bytes, m.record_bytes % 256), (want, 0))

    def test_b_is_read_interleaved_not_blocked(self):
        tensors, parts = adapter_tensors(self.rng, layers=(0,), interleaved=False)         # the experts' B stored blocked (e*r + k)
        _, mods = read_file(lora.lora_bytes(lora.peft_modules(self.peft(tensors), 1.0, G)))
        a, b = mods[0][6][1]
        a_e, b_e = parts[(GU, 0)]
        # read as PEFT does (interleaved), blocked data is another delta: the converter must not match the blocked reading
        self.assertGreater(rel(b @ a, b_e[1].astype(np.float64) @ a_e[1]), 0.5)
        tensors, parts = adapter_tensors(self.rng, layers=(0,), interleaved=True)
        _, mods = read_file(lora.lora_bytes(lora.peft_modules(self.peft(tensors, "ad2"), 1.0, G)))
        a, b = mods[0][6][1]
        a_e, b_e = parts[(GU, 0)]
        self.assertLess(rel(b @ a, b_e[1].astype(np.float64) @ a_e[1]), 0.02)

    def test_zero_b_expert_is_an_exact_zero_delta(self):
        tensors, _ = adapter_tensors(self.rng, layers=(0,))
        name = f"{PFX}.0.mlp.experts.base_layer.lora_B.weight"
        tensors[name][:, 2::E] = 0.0                                                      # expert 2: every k*E + 2 column
        _, mods = read_file(lora.lora_bytes(lora.peft_modules(self.peft(tensors), 1.0, G)))
        a, b = mods[0][6][2]
        self.assertEqual(float(np.abs(b @ a).max()), 0.0)
        self.assertGreater(float(np.abs(mods[0][6][1][1] @ mods[0][6][1][0]).max()), 0.0)

    def test_dense_and_expert_modules_in_one_file(self):
        tensors, _ = adapter_tensors(self.rng, layers=(1,))
        shared = f"{PFX}.1.mlp.shared_expert.down_proj"
        tensors[shared + ".lora_A.weight"], tensors[shared + ".lora_B.weight"] = bf16_exact(self.rng, (R, 6)), bf16_exact(self.rng, (H, R))
        mods = read_file(lora.lora_bytes(lora.peft_modules(self.peft(tensors), 1.0, G)))[1]
        self.assertEqual([(m[0], m[1]) for m in mods], [(12, 1), (14, 1), (15, 1)])
        np.testing.assert_array_equal(mods[0][6][0], tensors[shared + ".lora_A.weight"])      # the dense module is as ever (BF16)

    def test_a_file_without_experts_stays_version_1(self):
        a, b = bf16_exact(self.rng, (R, H)), bf16_exact(self.rng, (G.n_vocab, R))
        src = write_peft(self.tmp / "head", {"base_model.model.lm_head.lora_A.weight": a, "base_model.model.lm_head.lora_B.weight": b}, r=R, alpha=4)
        data = lora.lora_bytes(lora.peft_modules(src, 1.0, G))
        self.assertEqual(struct.unpack_from("<II", data, 8), (1, 1))
        self.assertEqual(len(data), 16 + 24 + 2 * (R * H + G.n_vocab * R))

    def test_target_parameters_order_decides_which_wrapper_is_which(self):
        tensors, parts = adapter_tensors(self.rng, layers=(0,))
        swapped = {n.replace(".experts.base_layer.", ".experts.TMP.").replace(".experts.lora_", ".experts.base_layer.lora_")
                   .replace(".experts.TMP.", ".experts."): t for n, t in tensors.items()}     # down is now the inner wrapper: PEFT lists it first
        src = write_peft(self.tmp / "sw", swapped, r=R, alpha=2 * R, target_parameters=PARAMS[::-1])
        mods = read_file(lora.lora_bytes(lora.peft_modules(src, 1.0, G)))[1]
        self.assertEqual([m[0] for m in mods], [14, 15])
        a, b = mods[0][6][3]
        a_e, b_e = parts[(GU, 0)]
        self.assertLess(rel(b @ a, b_e[3].astype(np.float64) @ a_e[3]), 0.02)

    def test_refusals(self):
        tensors, _ = adapter_tensors(self.rng, layers=(0,))
        cannot = "a target this engine cannot apply"
        for i, (why, cfg) in enumerate((("no target_parameters", {}),
                                        ("another parameter", {"target_parameters": PARAMS + ["mlp.experts.other_proj"]}),
                                        ("a duplicate", {"target_parameters": [PARAMS[0], PARAMS[0]]}),
                                        ("not a list", {"target_parameters": "mlp.experts.gate_up_proj"}))):
            with self.subTest(why=why), self.assertRaisesRegex(lora.AdapterError, cannot):
                lora.peft_modules(write_peft(self.tmp / f"r{i}", tensors, r=R, alpha=4, **cfg), 1.0, G)
        with self.assertRaisesRegex(lora.AdapterError, "no routed experts"):
            lora.peft_modules(self.peft(tensors, "g0"), 1.0, lora.Geometry(H, 12, 4, 4, 4, 2, 2))
        with self.assertRaisesRegex(lora.AdapterError, "6 experts of rank 2"):
            lora.peft_modules(self.peft(tensors, "g1"), 1.0, lora.Geometry(H, 12, 4, 4, 4, 2, 2, 6, I))
        tensors[f"{PFX}.0.mlp.experts.lora_A.weight"] = tensors[f"{PFX}.0.mlp.experts.lora_A.weight"][:, :16]
        with self.assertRaisesRegex(lora.AdapterError, "expected"):
            lora.peft_modules(self.peft(tensors, "g3"), 1.0, G)
        tensors, _ = adapter_tensors(self.rng, layers=(0,))
        del tensors[f"{PFX}.0.mlp.experts.lora_B.weight"]
        with self.assertRaisesRegex(lora.AdapterError, "lora_A and lora_B both"):
            lora.peft_modules(self.peft(tensors, "g4"), 1.0, G)
        tensors, _ = adapter_tensors(self.rng, layers=(5,))
        with self.assertRaisesRegex(lora.AdapterError, "4 layers"):
            lora.peft_modules(self.peft(tensors, "g5"), 1.0, G)

    def test_one_parameter_and_an_input_width_that_is_not_a_block(self):
        a_e = [(self.rng.standard_normal((R, 48)) * 0.05).astype(np.float32) for _ in range(E)]
        b_e = [(self.rng.standard_normal((2 * I, R)) * 0.05).astype(np.float32) for _ in range(E)]
        a, b = stack(a_e, b_e)
        src = write_peft(self.tmp / "one", {f"{PFX}.0.mlp.experts.lora_A.weight": a, f"{PFX}.0.mlp.experts.lora_B.weight": b},
                         r=R, alpha=4, target_parameters=PARAMS[:1])                  # one parameter: the plain `experts.lora_*` names
        with self.assertRaisesRegex(lora.AdapterError, "multiple of 32"):
            lora.peft_modules(src, 1.0, lora.Geometry(48, 12, 4, 4, 4, 2, 2, E, I))

    def test_non_finite_weight_is_refused_when_the_file_is_made(self):
        tensors, _ = adapter_tensors(self.rng, layers=(0,))
        tensors[f"{PFX}.0.mlp.experts.lora_A.weight"][3, 5] = np.nan
        mods = lora.peft_modules(self.peft(tensors), 1.0, G)
        with self.assertRaisesRegex(lora.AdapterError, "non-finite"):
            lora.lora_bytes(mods)
        ad = lora.Adapter("film", "lora", str(self.tmp / "ad"), 1.0)
        with self.assertRaisesRegex(lora.AdapterError, "non-finite"):
            lora.converted(ad, G, self.tmp / "cache")
        self.assertEqual(sorted(p.name for p in (self.tmp / "cache").iterdir()), [])         # nothing half-written is left

    def test_converted_streams_the_same_file_and_caches_it(self):
        tensors, _ = adapter_tensors(self.rng)
        self.peft(tensors)
        ad = lora.Adapter("film", "lora", str(self.tmp / "ad"), 0.5)
        out, kv = lora.converted(ad, G, self.tmp / "cache")
        self.assertTrue(kv)
        self.assertEqual(out.read_bytes(), lora.lora_bytes(lora.peft_modules(self.tmp / "ad", 0.5, G)))
        self.assertEqual(lora.converted(ad, G, self.tmp / "cache"), (out, kv))
        self.assertEqual(len(list((self.tmp / "cache").iterdir())), 2)

    def test_rslora_scale(self):
        tensors, _ = adapter_tensors(self.rng, layers=(0,))
        mods = lora.peft_modules(self.peft(tensors, "rs", use_rslora=True), 1.0, G)
        self.assertAlmostEqual(mods[0].scale, 4 / np.sqrt(2), places=5)


class Audit(unittest.TestCase):
    def setUp(self):
        self.tmp = Path(self.enterContext(tempfile.TemporaryDirectory()))
        self.rng = np.random.default_rng(9)
        kv = {"general.architecture": "m", "m.embedding_length": H, "m.block_count": 4, "m.ssm.time_step_rank": 4, "m.ssm.group_count": 2,
              "m.ssm.state_size": 2, "m.expert_count": E, "m.expert_feed_forward_length": I}
        self.pack = A.Pack(self.tmp / "pack.bin", meta={"gguf_kv": kv, "tensors": {"output.weight": {"shape": [12, H]}}})

    def adapter(self, name="a", layers=(0, 1), tensors=None, **cfg):
        t = adapter_tensors(self.rng, layers)[0] if tensors is None else tensors
        return write_peft(self.tmp / name, t, r=R, alpha=2 * R, target_parameters=PARAMS, base_model_name_or_path="Qwen/Qwen4-35B-A3B", **cfg)

    def test_a_good_adapter_passes_with_its_expert_section(self):
        v = A.audit(self.adapter(), self.pack, license="apache-2.0")
        self.assertEqual(v["errors"], [])
        self.assertTrue(v["ok"])
        self.assertEqual(v["targets"]["kinds"], {GU: 2, DN: 2})
        self.assertEqual(v["experts"]["modules"], 4)
        for kind in (GU, DN):
            k = v["experts"]["kinds"][kind]
            self.assertEqual((k["layers"], k["experts"], k["zero_b"]), (2, 2 * E, 0))
            self.assertGreater(k["median"], 0)
        self.assertEqual(v["experts"]["base_norms"], False)
        self.assertTrue(any("without the base experts' norms" in w for w in v["warnings"]))
        self.assertTrue(v["engine"]["runnable"] and v["engine"]["kv_affecting"])
        self.assertEqual(v["engine"]["bytes"], len(lora.lora_bytes(lora.peft_modules(self.tmp / "a", 1.0, G))))
        self.assertEqual(v["tensor_ranks"], [R])

    def test_norm_is_the_dense_delta_norm(self):
        tensors, parts = adapter_tensors(self.rng, layers=(0,))
        v = A.audit(self.adapter("n", tensors=tensors), self.pack)
        a_e, b_e = parts[(GU, 0)]
        norms = [2.0 * np.linalg.norm(b_e[e].astype(np.float64) @ a_e[e]) for e in range(E)]          # s = alpha / r = 2
        k = v["experts"]["kinds"][GU]
        self.assertAlmostEqual(k["max"], max(norms), places=5)
        self.assertEqual(k["max_at"], [0, int(np.argmax(norms))])
        self.assertAlmostEqual(k["median"], float(np.median(norms)), places=5)

    def test_zero_b_experts_are_counted(self):
        tensors, _ = adapter_tensors(self.rng, layers=(0,))
        tensors[f"{PFX}.0.mlp.experts.lora_B.weight"][:, 1::E] = 0.0
        tensors[f"{PFX}.0.mlp.experts.lora_B.weight"][:, 3::E] = 0.0
        v = A.audit(self.adapter("z", tensors=tensors), self.pack)
        self.assertEqual(v["experts"]["kinds"][DN]["zero_b"], 2)
        self.assertEqual(v["experts"]["kinds"][GU]["zero_b"], 0)

    def test_without_a_pack_only_the_files_are_checked(self):
        v = A.audit(self.adapter("np"), None)
        self.assertTrue(v["ok"], v["errors"])
        self.assertFalse(v["experts"]["geometry_checked"])

    def test_wrong_shapes_and_non_finite_weights_are_errors(self):
        tensors, _ = adapter_tensors(self.rng, layers=(0,))
        kv = dict(self.pack.meta["gguf_kv"], **{"m.expert_count": E + 2})
        other = A.Pack(self.tmp / "p2.bin", meta={**self.pack.meta, "gguf_kv": kv})
        v = A.audit(self.adapter("s", tensors=tensors), other)
        self.assertTrue(any("expert module(s) with the wrong shape" in e for e in v["errors"]), v["errors"])
        tensors[f"{PFX}.0.mlp.experts.base_layer.lora_B.weight"][4, 7] = np.inf
        v = A.audit(self.adapter("f", tensors=tensors), self.pack)
        self.assertTrue(any("non-finite" in e and "gate_up" in e for e in v["errors"]), v["errors"])
        self.assertFalse(v["ok"])

    def test_other_target_parameters_and_unnamed_expert_tensors_are_refused(self):
        tensors, _ = adapter_tensors(self.rng, layers=(0,))
        d = write_peft(self.tmp / "o", tensors, r=R, alpha=2 * R, target_parameters=PARAMS + ["mlp.experts.other_proj"])
        v = A.audit(d, self.pack)
        self.assertTrue(any("config target_parameters is set" in e for e in v["errors"]))
        self.assertTrue(any("not lora_A/lora_B of an engine target" in e or "cannot run" in e for e in v["errors"]))
        d = write_peft(self.tmp / "n", tensors, r=R, alpha=2 * R)
        self.assertFalse(A.audit(d, self.pack)["ok"])

    def test_the_layer_median_outlier_is_flagged(self):
        tensors, _ = adapter_tensors(self.rng, layers=(0, 1, 2))
        tensors[f"{PFX}.2.mlp.experts.lora_A.weight"] *= 20.0
        v = A.audit(self.adapter("o", tensors=tensors), self.pack)
        self.assertEqual([(f["kind"], f["layer"]) for f in v["experts"]["flagged"]], [(DN, 2)])
        self.assertTrue(any("expert layer(s)" in w for w in v["warnings"]))


if __name__ == "__main__":
    unittest.main()
