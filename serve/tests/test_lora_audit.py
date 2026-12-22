"""serve/engine/lora_audit.py: the verdict on a downloaded adapter, and the checked fetch of its data files."""
import hashlib
import json
import math
import struct
import tempfile
import unittest
from pathlib import Path

import numpy as np

from serve.engine import lora, lora_audit as A

G = lora.Geometry(n_embd=8, n_vocab=12, n_layers=4, attn_every=4, v_heads=4, k_heads=2, head=2)
PFX = "base_model.model.model.language_model.layers"
QK, V = 2 * G.k_heads * G.head, G.v_heads * G.head
# (out, in) of each module's weight in this synthetic model, by the ggml name the pack uses
DIMS = {"attn_q": (16, 8), "attn_k": (4, 8), "attn_v": (4, 8), "attn_output": (8, 16), "attn_qkv": (QK + V, 8), "attn_gate": (V, 8),
        "ssm_out": (8, V), "ffn_gate_shexp": (6, 8), "ffn_up_shexp": (6, 8), "ffn_down_shexp": (8, 6)}
PEFT = {"attn_q": "self_attn.q_proj", "attn_k": "self_attn.k_proj", "attn_v": "self_attn.v_proj", "attn_output": "self_attn.o_proj",
        "attn_qkv": "linear_attn.in_proj_qkv", "attn_gate": "linear_attn.in_proj_z", "ssm_out": "linear_attn.out_proj",
        "ffn_gate_shexp": "mlp.shared_expert.gate_proj", "ffn_up_shexp": "mlp.shared_expert.up_proj",
        "ffn_down_shexp": "mlp.shared_expert.down_proj"}


def write_st(path: Path, tensors: dict, dtype="F32", metadata=None, gap=0, trailing=b"", dup=False) -> None:
    header, body = {} if metadata is None else {"__metadata__": metadata}, b""
    for name, a in tensors.items():
        raw = np.ascontiguousarray(a, dtype="<f4").tobytes()
        body += b"\0" * gap
        header[name] = {"dtype": dtype, "shape": list(a.shape), "data_offsets": [len(body), len(body) + len(raw)]}
        body += raw
    h = json.dumps(header).encode()
    if dup:
        name = next(iter(tensors))
        h = h[:-1] + b"," + json.dumps(name).encode() + b":" + json.dumps(header[name]).encode() + b"}"
    path.write_bytes(struct.pack("<Q", len(h)) + h + body + trailing)


def write_adapter(where: Path, tensors: dict, r=2, alpha=4, targets=("q_proj", "k_proj", "v_proj", "o_proj", "in_proj_qkv", "in_proj_z",
                                                                  "out_proj", "gate_proj", "up_proj", "down_proj"), **cfg) -> Path:
    where.mkdir(parents=True, exist_ok=True)
    (where / "adapter_config.json").write_text(json.dumps({"peft_type": "LORA", "r": r, "lora_alpha": alpha, "target_modules": targets if isinstance(targets, str) else list(targets),
                                                           "base_model_name_or_path": "Qwen/Qwen4-35B-A3B", **cfg}))
    write_st(where / "adapter_model.safetensors", tensors, metadata={"format": "pt"})
    return where


def make_pack(where: Path, rng) -> A.Pack:
    """A tiny model file: F32 weights for every module of every layer, and the meta the audit reads."""
    tensors, blob = {}, b""
    for layer in range(G.n_layers):
        full = layer % G.attn_every == G.attn_every - 1
        for name, (o, i) in DIMS.items():
            if (name in ("attn_q", "attn_k", "attn_v", "attn_output")) != full and name not in ("ffn_gate_shexp", "ffn_up_shexp", "ffn_down_shexp"):
                continue
            w = rng.standard_normal((o, i)).astype(np.float32)
            tensors[f"blk.{layer}.{name}.weight"] = {"shape": [i, o], "type": "F32", "bytes": w.nbytes, "offset": len(blob)}
            blob += w.tobytes()
    w = rng.standard_normal((G.n_vocab, G.n_embd)).astype(np.float32)
    tensors["output.weight"] = {"shape": [G.n_embd, G.n_vocab], "type": "F32", "bytes": w.nbytes, "offset": len(blob)}
    blob += w.tobytes()
    (where / "pack.bin").write_bytes(blob)
    kv = {"general.architecture": "q", "q.embedding_length": G.n_embd, "q.block_count": G.n_layers, "q.full_attention_interval": 4,
          "q.ssm.time_step_rank": G.v_heads, "q.ssm.group_count": G.k_heads, "q.ssm.state_size": G.head}
    return A.Pack(where / "pack.bin", cache=where / "norms.json", meta={"gguf_kv": kv, "tensors": tensors})


class Base(unittest.TestCase):
    def setUp(self):
        self.tmp = Path(self.enterContext(tempfile.TemporaryDirectory()))
        self.rng = np.random.default_rng(7)
        self.pack = make_pack(self.tmp, self.rng)

    def adapter_tensors(self, layers=(0, 1, 2, 3), r=2, kinds=None):
        t = {}
        for layer in layers:
            full = layer % 4 == 3
            for name in kinds or DIMS:
                if name not in ("ffn_gate_shexp", "ffn_up_shexp", "ffn_down_shexp") and (name in ("attn_q", "attn_k", "attn_v", "attn_output")) != full:
                    continue
                o, i = DIMS[name]
                t[f"{PFX}.{layer}.{PEFT[name]}.lora_A.weight"] = self.rng.standard_normal((r, i)).astype(np.float32) * 0.1
                t[f"{PFX}.{layer}.{PEFT[name]}.lora_B.weight"] = self.rng.standard_normal((o, r)).astype(np.float32) * 0.1
        return t

    def audit(self, name, tensors, **kw):
        cfg = {k: kw.pop(k) for k in list(kw) if k not in ("license", "strength")}
        d = write_adapter(self.tmp / name, tensors, **cfg)
        return A.audit(d, self.pack, **kw)


class Verdict(Base):
    def test_a_clean_adapter_passes_with_norms_and_engine_bytes(self):
        t = self.adapter_tensors()
        v = self.audit("ok", t, license="apache-2.0")
        self.assertTrue(v["ok"], v["errors"])
        self.assertEqual(v["errors"], [])
        self.assertTrue(v["header"]["layout_ok"])
        self.assertEqual(v["header"]["metadata"], {"format": "pt"})
        self.assertEqual((v["config"]["r"], v["config"]["alpha"], v["config"]["scale"]), (2, 4, 2.0))
        self.assertEqual(v["license"], "apache-2.0")
        self.assertFalse(v["fp8_trained"])
        self.assertTrue(v["finite"] and v["shapes_ok"] and v["geometry_checked"])
        self.assertTrue(v["engine"]["runnable"])
        mods = lora.peft_modules(self.tmp / "ok", 1.0, G)
        self.assertEqual(v["engine"]["bytes"], len(lora.lora_bytes(mods)))
        self.assertEqual(v["engine"]["modules"], len(mods))
        self.assertTrue(v["engine"]["kv_affecting"])
        # one ratio, by hand: ||s B A||_F / ||W||_F of layer 3 q_proj
        a = t[f"{PFX}.3.self_attn.q_proj.lora_A.weight"].astype(np.float64)
        b = t[f"{PFX}.3.self_attn.q_proj.lora_B.weight"].astype(np.float64)
        w = np.fromfile(self.tmp / "pack.bin", dtype="<f4", count=16 * 8, offset=self.pack.tensors["blk.3.attn_q.weight"]["offset"])
        want = 2.0 * np.linalg.norm(b @ a) / np.linalg.norm(w.astype(np.float64))
        kinds = v["norms"]["kinds"]["q_proj"]
        self.assertAlmostEqual(kinds["median"], want, places=6)
        self.assertEqual(kinds["n"], 1)
        self.assertEqual(v["norms"]["flagged"], [])

    def test_no_license_and_fp8_base_are_noted(self):
        v = self.audit("fp8", self.adapter_tensors(), base_model_name_or_path="Qwen/Qwen4-35B-A3B-FP8")
        self.assertTrue(v["ok"])
        self.assertTrue(v["fp8_trained"])
        self.assertTrue(any("FP8" in w for w in v["warnings"]))
        self.assertTrue(any("no license" in w for w in v["warnings"]))

    def test_another_models_adapter_is_named_first_when_refused(self):
        fn = "Qwen/Qwen3.8-Flash-Next"
        t = self.adapter_tensors()
        key = next(k for k in t if k.endswith("lora_A.weight"))
        t[key] = t[key][:, :-1]                                             # Qwen4's widths are not this model's
        write_adapter(self.tmp / "other", t)
        v = A.audit(self.tmp / "other", self.pack, expected_base=fn)
        self.assertFalse(v["ok"])
        self.assertEqual(v["errors"][0], f"this adapter is for Qwen/Qwen4-35B-A3B; the model here is {fn}")
        for base in ("Qwen/Qwen4-35B-A3B-FP8", "/content/work/train"):       # the model's own copy, a training path: not named
            write_adapter(self.tmp / "own", t, base_model_name_or_path=base)
            errors = A.audit(self.tmp / "own", self.pack, expected_base="Qwen/Qwen4-35B-A3B")["errors"]
            self.assertFalse(any("this adapter is for" in e for e in errors), errors)

    def test_outlier_module_is_flagged_above_three_times_the_median(self):
        t = self.adapter_tensors(layers=(0, 1, 2), kinds=["attn_gate"])
        # three in_proj_z modules; make layer 2's delta 12x larger than the others
        t[f"{PFX}.2.linear_attn.in_proj_z.lora_B.weight"] *= 12
        # more modules of the kind so the median is the typical one
        v = self.audit("out", t)
        flagged = v["norms"]["flagged"]
        self.assertEqual([(f["kind"], f["layer"]) for f in flagged], [("in_proj_z", 2)])
        self.assertGreater(flagged[0]["over_median"], 3)
        self.assertTrue(any("median" in w for w in v["warnings"]))
        self.assertTrue(v["ok"])        # an outlier is a flag for the registry, not a structural fault

    def test_rslora_scale(self):
        v = self.audit("rs", self.adapter_tensors(kinds=["ffn_up_shexp"]), r=2, alpha=8, use_rslora=True)
        self.assertEqual(v["config"]["scale"], 8 / math.sqrt(2))
        self.assertTrue(v["config"]["rslora"])
        v = self.audit("rs2", self.adapter_tensors(kinds=["ffn_up_shexp"]), r=2, alpha=8, strength=0.5)
        self.assertEqual(v["config"]["scale"], 2.0)

    def test_rank_above_the_cap(self):
        d = write_adapter(self.tmp / "big", self.adapter_tensors(r=4, kinds=["ffn_up_shexp"]), r=4, alpha=4)
        v = A.audit(d, self.pack, rank_cap=2)
        self.assertFalse(v["ok"])
        self.assertFalse(v["rank_ok"])
        self.assertTrue(any("rank 4" in e for e in v["errors"]))

    def test_forbidden_config_keys(self):
        t = self.adapter_tensors(kinds=["ffn_up_shexp"])
        for key, val in {"use_dora": True, "modules_to_save": ["lm_head"], "trainable_token_indices": [1, 2], "bias": "all", "layers_to_transform": [1], "target_parameters": ["x"],
                         "alora_invocation_tokens": [5]}.items():
            with self.subTest(key):
                v = self.audit("c_" + key, t, **{key: val})
                self.assertFalse(v["ok"])
                self.assertTrue(any(key in e for e in v["errors"]), v["errors"])

    def test_extras_embeddings_and_full_weights_are_refused(self):
        t = self.adapter_tensors(kinds=["ffn_up_shexp"])
        for name in ("base_model.model.model.embed_tokens.weight", "base_model.model.lm_head.weight",
                     f"{PFX}.0.mlp.shared_expert.up_proj.lora_magnitude_vector", f"{PFX}.0.mlp.experts.3.down_proj.lora_A.weight",
                     f"{PFX}.0.input_layernorm.weight"):
            with self.subTest(name):
                v = A.audit(write_adapter(self.tmp / ("e" + hashlib.md5(name.encode()).hexdigest()[:6]), {**t, name: np.zeros((2, 8), np.float32)}), self.pack)
                self.assertFalse(v["ok"])
                self.assertTrue(any("not lora_A/lora_B" in e for e in v["errors"]), v["errors"])

    def test_header_layout_faults(self):
        t = self.adapter_tensors(kinds=["ffn_up_shexp"])
        cases = {"gap": dict(gap=8), "trailing": dict(trailing=b"xxxx"), "dup": dict(dup=True)}
        for why, kw in cases.items():
            with self.subTest(why):
                d = write_adapter(self.tmp / why, t)
                write_st(d / "adapter_model.safetensors", t, metadata={"format": "pt"}, **kw)
                v = A.audit(d, self.pack)
                self.assertFalse(v["ok"])
                self.assertFalse(v["header"]["layout_ok"] if v["header"] else False)
        d = write_adapter(self.tmp / "dtype", t)
        write_st(d / "adapter_model.safetensors", t, dtype="I64")
        self.assertFalse(A.audit(d, self.pack)["ok"])
        d = write_adapter(self.tmp / "meta", t)
        write_st(d / "adapter_model.safetensors", t, metadata={"format": "pt", "x": "y"})
        self.assertTrue(any("__metadata__" in e for e in A.audit(d, self.pack)["errors"]))

    def test_shape_not_the_models_and_not_finite(self):
        t = self.adapter_tensors(kinds=["ffn_up_shexp"])
        bad = dict(t)
        k = f"{PFX}.0.mlp.shared_expert.up_proj.lora_B.weight"
        bad[k] = np.zeros((7, 2), np.float32)
        v = self.audit("shape", bad)
        self.assertFalse(v["ok"])
        self.assertTrue(any("wrong shape" in e for e in v["errors"]))
        nan = dict(t)
        nan[k] = t[k] * np.nan
        v = self.audit("nan", nan)
        self.assertFalse(v["ok"])
        self.assertFalse(v["finite"])

    def test_list_targets_match_by_name_or_dotted_suffix_only(self):
        t = self.adapter_tensors(layers=(0,), kinds=["ffn_up_shexp"])
        key = "model.language_model.layers.0.mlp.shared_expert.up_proj"
        for targets, ok in (([key], True), (["up_proj"], True), (["shared_expert.up_proj"], True), (["mlp.shared_expert.up_proj", "x"], True),
                            (["proj"], False), (["_proj"], False), (["down_proj"], False), (["model.layers.0.mlp.shared_expert.up_proj"], False),
                            (["language_model.layers.0.mlp.shared_expert.up_proj"], True)):
            with self.subTest(targets=targets):
                v = self.audit("l" + str(abs(hash(str(targets)))), t, targets=targets)
                self.assertEqual(v["ok"], ok, v["errors"])
        v = self.audit("lq", t, targets=[key, "model.language_model.layers.1.mlp.shared_expert.up_proj"])
        self.assertTrue(v["ok"], v["errors"])
        self.assertTrue(any("without tensors" in w for w in v["warnings"]))

    def test_string_target_is_one_fullmatch_regex(self):
        t = self.adapter_tensors(layers=(0, 3), kinds=["ffn_up_shexp", "attn_q"])
        for rx, ok in ((r".*language_model\.layers\.\d+\.(self_attn\.[qkvo]_proj|mlp\.shared_expert\.\w+_proj)", True),
                       (r".*\.(q_proj|up_proj)", True), (r"model\.language_model\.layers\.\d+\.(self_attn\.q_proj|mlp\.shared_expert\.up_proj)", True),
                       (r"q_proj|up_proj", False),                     # a string is NOT a suffix list: fullmatch of the whole key
                       (r".*language_model\.layers\.\d+\.self_attn\.[qkvo]_proj", False), (r"layers\.\d+.*", False), ("(", False)):
            with self.subTest(rx=rx):
                v = self.audit("r" + str(abs(hash(rx))), t, targets=rx)
                self.assertEqual(v["ok"], ok, v["errors"])

    def test_rank_pattern_and_alpha_pattern_are_read_not_refused(self):
        t = self.adapter_tensors(layers=(0,), kinds=["ffn_up_shexp", "ffn_down_shexp"], r=2)
        k = f"{PFX}.0.mlp.shared_expert.down_proj"
        t[k + ".lora_A.weight"] = np.zeros((3, 6), np.float32) + 0.01
        t[k + ".lora_B.weight"] = np.zeros((8, 3), np.float32) + 0.01
        v = self.audit("rp", t, rank_pattern={"down_proj": 3}, alpha_pattern={"down_proj": 6}, targets=("up_proj", "down_proj"))
        self.assertTrue(v["ok"], v["errors"])
        self.assertEqual(v["engine"]["bytes"], len(lora.lora_bytes(lora.peft_modules(self.tmp / "rp", 1.0, G))))
        v = self.audit("rp2", t, targets=("up_proj", "down_proj"))
        self.assertTrue(any("unlike the config" in e for e in v["errors"]))
        self.assertTrue(any("rank_pattern" in w for w in self.audit("rp3", t, rank_pattern={"down_proj": 3}, targets=("up_proj", "down_proj"))["warnings"]))

    def test_gate_input_targets_are_runnable(self):
        t = self.adapter_tensors(layers=(0,), kinds=["attn_gate"])
        t[f"{PFX}.0.linear_attn.in_proj_a.lora_A.weight"] = np.zeros((2, 8), np.float32)
        t[f"{PFX}.0.linear_attn.in_proj_a.lora_B.weight"] = np.zeros((4, 2), np.float32)
        v = self.audit("ab", t, targets=("in_proj_z", "in_proj_a"))
        self.assertTrue(v["ok"], v["errors"])
        self.assertTrue(v["engine"]["runnable"])
        self.assertEqual(v["engine"]["kinds"], {"in_proj_a": 1, "in_proj_z": 1})
        self.assertEqual(v["engine"]["bytes"], len(lora.lora_bytes(lora.peft_modules(self.tmp / "ab", 1.0, G))))

    def test_a_target_no_engine_kind_exists_for(self):
        t = self.adapter_tensors(layers=(0,), kinds=["ffn_up_shexp"])
        t["base_model.model.model.language_model.hyper_connection_mixer.input_mix_weight_up.lora_A.weight"] = np.zeros((2, 8), np.float32)
        t["base_model.model.model.language_model.hyper_connection_mixer.input_mix_weight_up.lora_B.weight"] = np.zeros((8, 2), np.float32)
        v = self.audit("hc", t, targets=("up_proj", "input_mix_weight_up"))
        self.assertFalse(v["ok"])
        self.assertTrue(any("not lora_A/lora_B of an engine target" in e for e in v["errors"]))

    def test_without_a_pack_only_the_files_are_checked(self):
        d = write_adapter(self.tmp / "nopack", self.adapter_tensors(kinds=["ffn_up_shexp"]))
        v = A.audit(d)
        self.assertTrue(v["ok"])
        self.assertIsNone(v["norms"])
        self.assertFalse(v["engine"]["checked"])
        self.assertFalse(v["geometry_checked"])


class BaseNorm(unittest.TestCase):
    def test_q8_0_and_plain_types_stream_to_the_dense_norm(self):
        rng = np.random.default_rng(1)
        d = np.float16(0.05)
        q = rng.integers(-127, 128, size=(6, 32), dtype=np.int8)
        raw = b"".join(np.array([d]).tobytes() + q[i].tobytes() for i in range(6))
        with tempfile.TemporaryDirectory() as td:
            p = Path(td) / "p.bin"
            p.write_bytes(b"\0" * 5 + raw)
            t = {"shape": [32, 6], "type": "Q8_0", "bytes": len(raw), "offset": 0}
            self.assertAlmostEqual(A.base_norm(p, 5, t), float(np.linalg.norm(q.astype(np.float64) * float(d))), places=6)
            f = rng.standard_normal(40).astype(np.float32)
            p.write_bytes(f.tobytes())
            self.assertAlmostEqual(A.base_norm(p, 0, {"shape": [8, 5], "type": "F32", "bytes": 160, "offset": 0}), float(np.linalg.norm(f.astype(np.float64))), places=5)
            with self.assertRaises(ValueError):
                A.base_norm(p, 0, {"shape": [8, 5], "type": "Q5_K", "bytes": 160, "offset": 0})

    def test_q6_k_matches_the_reference_dequantisation(self):
        rng = np.random.default_rng(2)
        blocks = rng.integers(0, 256, size=(3, 210), dtype=np.uint8)
        blocks[:, 208:210] = np.frombuffer(np.array([0.01, 0.02, 0.03], np.float16).tobytes(), np.uint8).reshape(3, 2)
        ref = _q6k_reference(blocks.reshape(-1))
        with tempfile.TemporaryDirectory() as td:
            p = Path(td) / "p.bin"
            p.write_bytes(blocks.tobytes())
            got = A.base_norm(p, 0, {"shape": [256, 3], "type": "Q6_K", "bytes": 630, "offset": 0})
        self.assertAlmostEqual(got, float(np.linalg.norm(ref.astype(np.float64))), places=3)


def _q6k_reference(raw):
    """ggml's dequantize_row_q6_K, written straight from the format."""
    out = []
    for blk in raw.reshape(-1, 210):
        ql, qh, sc = blk[:128], blk[128:192], blk[192:208].view(np.int8)
        d = float(blk[208:210].copy().view(np.float16)[0])
        y = np.zeros(256, np.float32)
        for n in range(2):
            qlh, qhh, sch = ql[64 * n:64 * n + 64], qh[32 * n:32 * n + 32], sc[8 * n:8 * n + 8]
            for l in range(32):
                i = l // 16
                q1 = int((qlh[l] & 0xF) | (((qhh[l] >> 0) & 3) << 4)) - 32
                q2 = int((qlh[l + 32] & 0xF) | (((qhh[l] >> 2) & 3) << 4)) - 32
                q3 = int((qlh[l] >> 4) | (((qhh[l] >> 4) & 3) << 4)) - 32
                q4 = int((qlh[l + 32] >> 4) | (((qhh[l] >> 6) & 3) << 4)) - 32
                y[128 * n + l] = d * sch[i] * q1
                y[128 * n + l + 32] = d * sch[i + 2] * q2
                y[128 * n + l + 64] = d * sch[i + 4] * q3
                y[128 * n + l + 96] = d * sch[i + 6] * q4
        out.append(y)
    return np.concatenate(out)


SHA = "a" * 40


class Fetch(unittest.TestCase):
    def setUp(self):
        self.tmp = Path(self.enterContext(tempfile.TemporaryDirectory()))
        self.cfg = b'{"r": 2}'
        self.big = b"S" * 3000
        self.tree = {"adapter_config.json": {"size": len(self.cfg), "oid": self.blob(self.cfg), "lfs": None},
                     "sub/adapter_model.safetensors": {"size": len(self.big), "oid": "x", "lfs": hashlib.sha256(self.big).hexdigest()},
                     "x.gguf": {"size": 3, "oid": "x", "lfs": hashlib.sha256(b"abc").hexdigest()},
                     "tokenizer.json": {"size": 1, "oid": "x", "lfs": None}}
        self.urls = []

    @staticmethod
    def blob(data: bytes) -> str:
        return hashlib.sha1(b"blob %d\0" % len(data) + data).hexdigest()

    def get(self, url, out, byte_range=None):
        self.urls.append(url)
        data = {"adapter_config.json": self.cfg, "adapter_model.safetensors": self.big, "x.gguf": b"abc"}[url.rsplit("/", 1)[-1]]
        out.write_bytes(data)

    def test_downloads_at_the_sha_and_verifies_both_kinds_of_checksum(self):
        res = A.fetch("o/r", SHA, ["adapter_config.json", "sub/adapter_model.safetensors", "x.gguf"], self.tmp / "d", tree=self.tree, get=self.get)
        self.assertEqual(sorted(p.name for p in (self.tmp / "d").iterdir()), ["adapter_config.json", "adapter_model.safetensors", "x.gguf"])
        self.assertEqual(res["sub/adapter_model.safetensors"]["sha256"], hashlib.sha256(self.big).hexdigest())
        self.assertEqual(res["adapter_config.json"]["verified"], "git-blob")
        self.assertEqual(res["x.gguf"]["verified"], "lfs-sha256")
        self.assertTrue(all(f"/resolve/{SHA}/" in u for u in self.urls))

    def test_refuses_names_that_are_not_data_files(self):
        for bad in ("tokenizer.json", "chat_template.jinja", "model.py", "weights.bin", "x.pt", "tokenizer_config.json", "../adapter_config.json",
                    "/etc/passwd", "a b/adapter_config.json", "optimizer.safetensors", "model.safetensors", ".gguf", "frozen_tables.json"):
            with self.subTest(bad), self.assertRaises(A.AuditError):
                A.fetch("o/r", SHA, [bad], self.tmp / "n", tree=self.tree, get=self.get)
        self.assertFalse((self.tmp / "n").exists())

    def test_refuses_a_revision_that_is_not_a_full_sha_and_a_bad_repo(self):
        for sha in ("main", "abc1234", SHA[:-1], "A" * 40, ""):
            with self.subTest(sha), self.assertRaises(A.AuditError):
                A.fetch("o/r", sha, ["adapter_config.json"], self.tmp / "s", tree=self.tree, get=self.get)
        for repo in ("o", "o/r/x", "o/r?x=1", "../r"):
            with self.subTest(repo), self.assertRaises(A.AuditError):
                A.fetch(repo, SHA, ["adapter_config.json"], self.tmp / "s", tree=self.tree, get=self.get)

    def test_checksum_mismatch_leaves_nothing_behind(self):
        self.tree["sub/adapter_model.safetensors"]["lfs"] = "0" * 64
        with self.assertRaisesRegex(A.AuditError, "checksum"):
            A.fetch("o/r", SHA, ["sub/adapter_model.safetensors"], self.tmp / "d", tree=self.tree, get=self.get)
        self.assertEqual(list((self.tmp / "d").iterdir()), [])

    def test_size_limit_unknown_file_and_dest(self):
        with self.assertRaisesRegex(A.AuditError, "limit"):
            A.fetch("o/r", SHA, ["sub/adapter_model.safetensors"], self.tmp / "a", tree=self.tree, get=self.get, max_bytes=100)
        with self.assertRaisesRegex(A.AuditError, "not in"):
            A.fetch("o/r", SHA, ["other/adapter_config.json"], self.tmp / "b", tree=self.tree, get=self.get)
        (self.tmp / "full").mkdir()
        (self.tmp / "full" / "x").write_text("1")
        with self.assertRaisesRegex(A.AuditError, "empty directory"):
            A.fetch("o/r", SHA, ["adapter_config.json"], self.tmp / "full", tree=self.tree, get=self.get)
        del self.tree["x.gguf"]["lfs"]
        self.tree["x.gguf"]["lfs"] = None
        with self.assertRaisesRegex(A.AuditError, "LFS"):
            A.fetch("o/r", SHA, ["x.gguf"], self.tmp / "c", tree=self.tree, get=self.get)

    def test_header_range_fetch(self):
        hdr = json.dumps({"__metadata__": {"format": "pt"}, "t": {"dtype": "F32", "shape": [1, 2], "data_offsets": [0, 8]}}).encode()
        data = struct.pack("<Q", len(hdr)) + hdr + b"\0" * 8
        calls = []

        def get(url, out, byte_range=None):
            calls.append(byte_range)
            out.write_bytes(data[byte_range[0]:byte_range[1] + 1])
        res = A.fetch_header("o/r", SHA, "lora-peft/adapter_model.safetensors", self.tmp / "h", get=get)
        self.assertEqual(res["tensors"], {"t": {"dtype": "F32", "shape": [1, 2]}})
        self.assertEqual(calls, [(0, 7), (8, 7 + len(hdr))])
        with self.assertRaises(A.AuditError):
            A.fetch_header("o/r", SHA, "x.gguf", self.tmp / "h", get=get)


if __name__ == "__main__":
    unittest.main()
