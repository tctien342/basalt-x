"""Looped Flash-Next (v3 checkpoint -> engine file version 2, loop LoRA files) and the NumPy reference's version 2 semantics.
A synthetic checkpoint of the real geometry (random values, 70 M floats); no downloads, no GPU."""
import json
import struct
import tempfile
import unittest
from pathlib import Path

import numpy as np

from serve.engine import loop, lora
from serve.tests.test_lora import read_file
from tools.looped import loop_ref

GEO = lora.Geometry(n_embd=2560, n_vocab=1000, n_layers=48, attn_every=4, v_heads=48, k_heads=16, head=128)
SLOTS = 7


def widen(a):
    return (a.astype(np.uint32) << 16).view(np.float32)


def ckpt_json(**over):
    cfg = {"mode": "gated_workspace", "core_start": 16, "core_end": 32, "num_passes": 2, "max_passes": 8, "mixer_rank": 128,
           "entry_rank": 128, "lora_rank": 16, "lora_alpha": 32.0, "coda_lora_rank": 16, "coda_lora_layers": 8,
           "lora_moe_router": True, "router_lora_rank": 16, "per_pass_conditioning": True, "loop_cd_omega": 0.0}
    cfg.update(over)
    return {"version": 3, "loop_config": cfg}


def synthetic_tensors(seed=1, slots=SLOTS):
    rng = np.random.default_rng(seed)
    t = {}
    for name, shape in loop._fn_spec(slots).items():
        if name.endswith("norm_s.weight") or name.endswith("norm_a.weight") or name.endswith("norm.weight"):
            a = 1.0 + 0.02 * rng.standard_normal(shape)
        elif name.endswith(("_base", "gamma", "delta_kappa", "_pass", "_rem")) and "lora" not in name:
            a = 0.01 * rng.standard_normal(shape)
        elif name.endswith(("pass_delta", "rem_delta")):
            a = 0.005 * rng.standard_normal(shape)
        elif name.endswith(("lora_a", "mix_a", "entry_a")):
            a = 0.03 * rng.standard_normal(shape)
        else:
            a = 0.01 * rng.standard_normal(shape)
        t[name] = a.astype(np.float32)
    return t


def write_ckpt(where: Path, t: dict, meta=None, extra=True) -> Path:
    where.mkdir(parents=True, exist_ok=True)
    t = dict(t)
    if extra:
        t["dflash_bridges.layer_25.proj_a"] = np.ones((64, 2560), np.float32)
    header, pos = {}, 0
    for name, a in t.items():
        header[name] = {"dtype": "F32", "shape": list(a.shape), "data_offsets": [pos, pos + a.nbytes]}
        pos += a.nbytes
    h = json.dumps(header).encode()
    path = where / "ckpt_final.safetensors"
    with open(path, "wb") as f:
        f.write(struct.pack("<Q", len(h)) + h)
        for a in t.values():
            f.write(np.ascontiguousarray(a, dtype="<f4").tobytes())
    (where / "ckpt_final.json").write_text(json.dumps(ckpt_json() if meta is None else meta))
    return path


def fold_port(t, T, p, name_pass, name_rem, base):
    """stage_from_ckpt's sum, float32, left to right."""
    n = t[name_pass].shape[0]
    pi, ri = max(0, min(p - 1, n - 1)), max(0, min(T - 1 - p, n - 1))
    return t[base].astype(np.float32) + t[name_pass][pi].astype(np.float32) + t[name_rem][ri].astype(np.float32)


class Converter(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tmp = tempfile.TemporaryDirectory()
        cls.root = Path(cls.tmp.name)
        cls.t = synthetic_tensors()
        cls.ckpt = write_ckpt(cls.root / "ck", cls.t)

    @classmethod
    def tearDownClass(cls):
        cls.tmp.cleanup()

    def files(self, T, cache="cache", ckpt=None):
        return loop.fn_files(str(ckpt or self.ckpt), T, GEO, str(self.root / cache))

    def test_engine_file_folds_the_checkpoint_like_stage_from_ckpt(self):
        t = self.t
        for T in (2, 3):
            eng, _ = self.files(T)
            raw = Path(eng).read_bytes()
            self.assertEqual(struct.unpack("<Q", raw[-8:])[0], len(raw))
            self.assertEqual(struct.unpack_from("<I", raw, 8)[0], 2)                       # version
            L = loop.read_engine_file(eng)
            self.assertEqual((L["version"], L["semantics"], L["passes"], L["core_start"], L["core_end"], L["hc"], L["n_embd"]),
                             (2, 2, T, 16, 32, 4, 2560))
            self.assertEqual((L["rank_entry"], L["rank_mix"], L["mixer_layers"], L["omega"]), (128, 128, list(range(16, 32)), 0.0))
            # the norm weights are used as stored (not 1 + weight)
            np.testing.assert_array_equal(L["norm_s"], t["workspace_entry.norm_s.weight"])
            np.testing.assert_array_equal(L["norm_a"], t["workspace_entry.norm_a.weight"])
            np.testing.assert_array_equal(L["entry_a"], widen(lora.to_bf16(t["workspace_entry.entry_a"].T)))
            np.testing.assert_array_equal(L["entry_b"], widen(lora.to_bf16(t["workspace_entry.entry_b"].T)))
            self.assertEqual(L["entry_a"].shape, (2 * 4 * 2560, 128))
            for p in range(1, T):
                gs = fold_port(t, T, p, "workspace_entry.g_state_pass", "workspace_entry.g_state_rem", "workspace_entry.g_state_base")
                gm = fold_port(t, T, p, "workspace_entry.g_mix_pass", "workspace_entry.g_mix_rem", "workspace_entry.g_mix_base")
                np.testing.assert_array_equal(L["gs"][p - 1], np.tanh(gs))
                np.testing.assert_array_equal(L["gm"][p - 1], gm)                          # no tanh
            for i, m in enumerate(range(16, 32)):
                q, lm = f"core_steps.{i}.mixer.", L["mixers"][m]
                np.testing.assert_array_equal(lm["norm"], t[q + "norm.weight"])
                np.testing.assert_array_equal(lm["mix_a"], widen(lora.to_bf16(t[q + "mix_a"].T)))
                np.testing.assert_array_equal(lm["mix_b"], widen(lora.to_bf16(t[q + "mix_b"].T)))
                for p in range(1, T):
                    np.testing.assert_array_equal(lm["gamma"][p - 1], fold_port(t, T, p, q + "gamma_pass", q + "gamma_rem", q + "gamma"))
                    dk = fold_port(t, T, p, q + "dkappa_pass", q + "dkappa_rem", q + "delta_kappa")
                    np.testing.assert_array_equal(lm["opd"][p - 1], np.float32(1.0) + dk)

    def test_a_file_of_three_passes_holds_two_as_well(self):
        """Above 2 passes the file carries every depth: the part for 2 is the 2-pass file's, gates and adapters, bit for bit."""
        two, two_lora = self.files(2)
        three, three_lora = self.files(3)
        own, part = loop.read_engine_file(two), loop.read_engine_file(three, 2)
        self.assertEqual((own["passes"], part["passes"], part["gs"].shape), (2, 2, (1, 10240)))
        for k in ("norm_s", "norm_a", "entry_a", "entry_b", "gs", "gm"):
            np.testing.assert_array_equal(own[k], part[k])
        for m in own["mixers"]:
            for k, a in own["mixers"][m].items():
                np.testing.assert_array_equal(a, part["mixers"][m][k])
        self.assertEqual(list(three_lora), ["pass1", "pass2", "d2-pass1", "coda"])
        for a, b in (("pass1", "d2-pass1"), ("coda", "coda")):
            self.assertEqual(Path(two_lora[a]).read_bytes(), Path(three_lora[b]).read_bytes())
        self.assertNotEqual(Path(two_lora["pass1"]).read_bytes(), Path(three_lora["pass1"]).read_bytes())
        self.assertFalse(np.array_equal(own["gs"][0], loop.read_engine_file(three)["gs"][0]))   # the gates depend on the depth
        with self.assertRaisesRegex(ValueError, "no gates of 3"):
            loop.read_engine_file(two, 3)
        raw = Path(three).read_bytes()
        self.assertEqual(struct.unpack_from("<3I", raw, 8 + 9 * 4 + 16 * 4 + 4), (2, 1, 0))

    def test_pass_and_rem_indices(self):
        """Pass p of T reads pass_delta[p - 1] and rem_delta[T - 1 - p]: T=3 pass 1 uses rem slot 1, pass 2 rem slot 0."""
        t = {k: v.copy() for k, v in self.t.items()}
        n = "workspace_entry.g_mix_"
        for k in ("pass", "rem"):
            t[n + k][:] = 0
        t[n + "base"][:] = 0
        t[n + "pass"][0, 0], t[n + "pass"][1, 0] = 1.0, 2.0
        t[n + "rem"][0, 0], t[n + "rem"][1, 0] = 10.0, 20.0
        gm3 = loop.fn_fold(t, 3)["gm"][:, 0]
        np.testing.assert_array_equal(gm3, [1.0 + 20.0, 2.0 + 10.0])
        np.testing.assert_array_equal(loop.fn_fold(t, 2)["gm"][:, 0], [1.0 + 10.0])
        np.testing.assert_array_equal(loop.fn_fold(t, 8)["gm"].shape, (7, 10240))       # slots clamp past the end

    def test_layout_is_aligned_with_zero_padding(self):
        eng, _ = self.files(2)
        raw = Path(eng).read_bytes()
        pos = 8 + 9 * 4 + 16 * 4 + 16
        for key, kind, shape in loop._layout(2, loop.FN_MIXER_LAYERS, 2560):
            pad = -pos % 64
            self.assertEqual(raw[pos:pos + pad], b"\0" * pad)
            pos += pad + int(np.prod(shape)) * (4 if kind == "f4" else 2)
        self.assertEqual(pos + 8, len(raw))
        self.assertEqual(struct.unpack_from("<4I", raw, 8 + 9 * 4 + 16 * 4), (0, 2, 0, 0))   # omega 0.0, semantics 2

    def test_cache_and_refusals(self):
        a = self.files(2)
        self.assertEqual(a, self.files(2))
        self.assertNotEqual(a[0], self.files(3)[0])
        mtime = Path(a[0]).stat().st_mtime_ns
        self.files(2)
        self.assertEqual(mtime, Path(a[0]).stat().st_mtime_ns)               # reused, not rewritten
        for bad in (1, 9):
            with self.assertRaisesRegex(ValueError, "passes"):
                self.files(bad)
        # json refusals (a copy of the checkpoint beside another json)
        for name, meta, why in (("omega", ckpt_json(loop_cd_omega=0.2), "loop_cd_omega"),
                                ("core", ckpt_json(core_start=12), "core_start"),
                                ("mode", ckpt_json(mode="residual_refine"), "mode"),
                                ("rank", ckpt_json(lora_rank=8), "lora_rank"),
                                ("alpha", ckpt_json(lora_alpha=0), "lora_alpha"),
                                ("maxp", ckpt_json(max_passes=2), "at most 2")):
            d = self.root / f"bad-{name}"
            d.mkdir()
            (d / "ckpt_final.safetensors").symlink_to(self.ckpt)
            (d / "ckpt_final.json").write_text(json.dumps(meta))
            with self.assertRaisesRegex(ValueError, why):
                self.files(2 if name != "maxp" else 3, ckpt=d / "ckpt_final.safetensors")
        d = self.root / "bad-ver"
        d.mkdir()
        (d / "ckpt_final.safetensors").symlink_to(self.ckpt)
        (d / "ckpt_final.json").write_text(json.dumps({**ckpt_json(), "version": 2}))
        with self.assertRaisesRegex(ValueError, "version 3"):
            self.files(2, ckpt=d / "ckpt_final.safetensors")
        with self.assertRaisesRegex(ValueError, "model is"):
            loop.fn_files(str(self.ckpt), 2, lora.Geometry(2048, 1000, 40, 4, 32, 16, 128), str(self.root / "cache"))

    def test_tensor_refusals(self):
        t = dict(self.t)
        gone = t.pop("core_steps.5.mixer.gamma_rem")
        with self.assertRaisesRegex(ValueError, "missing tensor core_steps.5.mixer.gamma_rem"):
            loop._fn_arrays(write_ckpt(self.root / "miss", t))
        t["core_steps.5.mixer.gamma_rem"] = gone
        t["core_steps.0.mixer.surprise"] = gone
        with self.assertRaisesRegex(ValueError, "unexpected tensor core_steps.0.mixer.surprise"):
            loop._fn_arrays(write_ckpt(self.root / "extra", t))
        del t["core_steps.0.mixer.surprise"]
        t["workspace_entry.entry_b"] = t["workspace_entry.entry_b"][:, :64]
        with self.assertRaisesRegex(ValueError, "workspace_entry.entry_b"):
            loop._fn_arrays(write_ckpt(self.root / "shape", t))
        t = dict(self.t)
        t["workspace_entry.g_mix_base"] = t["workspace_entry.g_mix_base"].copy()
        t["workspace_entry.g_mix_base"][3] = np.nan
        with self.assertRaisesRegex(ValueError, "non-finite"):
            loop._fn_arrays(write_ckpt(self.root / "nan", t))

    def test_read_engine_file_refuses_damage(self):
        eng = Path(self.files(2)[0])
        raw = eng.read_bytes()
        bad = self.root / "damage.bsltloop"
        for name, data in (("trunc", raw[:-100]), ("semantics", raw[:112] + struct.pack("<I", 1) + raw[116:]),
                           ("version", raw[:8] + struct.pack("<I", 3) + raw[12:])):
            bad.write_bytes(data)
            with self.assertRaises(ValueError, msg=name):
                loop.read_engine_file(bad)

    def test_lora_files(self):
        t = self.t
        _, files = self.files(3)
        self.assertEqual(sorted(files), ["coda", "d2-pass1", "pass1", "pass2"])
        scale = 32.0 / 16
        for name in ("pass1", "pass2", "coda"):
            mods = read_file(Path(files[name]).read_bytes())
            kinds = {}
            for kind, layer, sc, a, b in mods:
                self.assertEqual(sc, 1.0)
                kinds.setdefault(layer, []).append(kind)
            if name == "coda":
                self.assertEqual(sorted(kinds), list(range(32, 40)))
                self.assertEqual(len(mods), 6 * 9 + 2 * 8)
            else:
                self.assertEqual(sorted(kinds), list(range(16, 32)))
                self.assertEqual(len(mods), 12 * 9 + 4 * 8)
            for layer, ks in kinds.items():
                full = layer % 4 == 3
                self.assertEqual(sorted(ks), sorted([1, 2, 3, 4, 10, 11, 12, 13] if full else [5, 6, 7, 8, 9, 10, 11, 12, 13]))
        # q_proj of core step 3 (layer 19), pass 2 of T = 3 (p_idx 1, rem_idx 0), against fold_lora_pair's arithmetic
        by = {(k, lay): (a, b) for k, lay, sc, a, b in read_file(Path(files["pass2"]).read_bytes())}
        pfx = "core_steps.3.layer.self_attn.q_proj"
        gate = np.float32(1.0) + t[pfx + ".pass_delta"][1] + t[pfx + ".rem_delta"][0]
        b_eff = t[pfx + ".lora_b"] * (gate * np.float32(scale))[None, :]
        a, b = by[(1, 19)]
        np.testing.assert_array_equal(a, widen(lora.to_bf16(t[pfx + ".lora_a"])))
        np.testing.assert_array_equal(b, widen(lora.to_bf16(b_eff)))
        # the router of layer 16 at pass 1 (p_idx 0, rem_idx 1)
        by1 = {(k, lay): (a, b) for k, lay, sc, a, b in read_file(Path(files["pass1"]).read_bytes())}
        pfx = "core_steps.0.layer.mlp.gate"
        gate = np.float32(1.0) + t[pfx + ".pass_delta"][0] + t[pfx + ".rem_delta"][1]
        a, b = by1[(13, 16)]
        self.assertEqual((a.shape, b.shape), ((16, 2560), (512, 16)))
        np.testing.assert_array_equal(b, widen(lora.to_bf16(t[pfx + ".lora_b"] * (gate * np.float32(scale))[None, :])))
        # coda: no gate, only alpha / rank (a power of two here: B rounds as the file's scale would)
        byc = {(k, lay): (a, b) for k, lay, sc, a, b in read_file(Path(files["coda"]).read_bytes())}
        pfx = "coda.3.self_attn.o_proj"
        np.testing.assert_array_equal(byc[(4, 35)][1], widen(lora.to_bf16(t[pfx + ".lora_b"] * np.float32(scale))))

    def test_gdn_value_heads_are_permuted_like_a_peft_adapter(self):
        """HF value head k*3 + r lives at slot r*16 + k (rows of qkv's V block, z, a, b; columns of out_proj's A)."""
        rng = np.random.default_rng(5)
        r = 3
        qk, vh = 2 * 16 * 128, 48 * 128
        slot_of = {k * 3 + rr: rr * 16 + k for k in range(16) for rr in range(3)}
        # in_proj_z: 48 heads x 128 rows
        b = rng.standard_normal((vh, r)).astype(np.float32)
        a = rng.standard_normal((r, 2560)).astype(np.float32)
        a2, bz = lora.gdn_permute("in_proj_z", a, b, GEO)
        np.testing.assert_array_equal(a2, a)
        for hf, slot in slot_of.items():
            np.testing.assert_array_equal(bz[slot * 128:(slot + 1) * 128], b[hf * 128:(hf + 1) * 128])
        # in_proj_qkv: q and k rows untouched, the V block as z
        b = rng.standard_normal((qk + vh, r)).astype(np.float32)
        _, bq = lora.gdn_permute("in_proj_qkv", a, b, GEO)
        np.testing.assert_array_equal(bq[:qk], b[:qk])
        for hf, slot in slot_of.items():
            np.testing.assert_array_equal(bq[qk + slot * 128:qk + (slot + 1) * 128], b[qk + hf * 128:qk + (hf + 1) * 128])
        # in_proj_a / in_proj_b: one row per head
        for kind in ("in_proj_a", "in_proj_b"):
            b = rng.standard_normal((48, r)).astype(np.float32)
            _, bp = lora.gdn_permute(kind, a, b, GEO)
            for hf, slot in slot_of.items():
                np.testing.assert_array_equal(bp[slot], b[hf])
        # out_proj: the input columns
        a = rng.standard_normal((r, vh)).astype(np.float32)
        b = rng.standard_normal((2560, r)).astype(np.float32)
        ao, bo = lora.gdn_permute("out_proj", a, b, GEO)
        np.testing.assert_array_equal(bo, b)
        for hf, slot in slot_of.items():
            np.testing.assert_array_equal(ao[:, slot * 128:(slot + 1) * 128], a[:, hf * 128:(hf + 1) * 128])
        # not a GDN kind: untouched; a wrong width is refused
        q = rng.standard_normal((12288, r)).astype(np.float32)
        self.assertIs(lora.gdn_permute("q_proj", a, q, GEO)[1], q)
        with self.assertRaises(lora.AdapterError):
            lora.gdn_permute("in_proj_a", a, rng.standard_normal((32, r)).astype(np.float32), GEO)

    def test_loop_files_apply_the_permutation_to_a_and_b(self):
        """The file's in_proj_a of layer 16 (pass 1, T = 2) is the folded B with its rows at the pack's slots."""
        _, files = self.files(2)
        got = {(k, lay): (a, b) for k, lay, sc, a, b in read_file(Path(files["pass1"]).read_bytes())}
        t, pfx = self.t, "core_steps.0.layer.linear_attn.in_proj_a"
        gate = np.float32(1.0) + t[pfx + ".pass_delta"][0] + t[pfx + ".rem_delta"][0]
        b_hf = widen(lora.to_bf16(t[pfx + ".lora_b"] * (gate * np.float32(2.0))[None, :]))
        b = got[(7, 16)][1]
        for k in range(16):
            for r in range(3):
                np.testing.assert_array_equal(b[r * 16 + k], b_hf[k * 3 + r])

    def test_peft_path_is_unchanged(self):
        """a PEFT adapter still cannot name in_proj_a/b or a router, and its kinds are the old table."""
        self.assertEqual(lora.KIND["shared_expert.down_proj"], 12)
        self.assertNotIn("router", lora.KIND)
        self.assertEqual(lora.LOOP_KIND["router"], 13)
        self.assertEqual({k: v for k, v in lora.LOOP_KIND.items() if k != "router"}, lora.KIND)


class Reference(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tmp = tempfile.TemporaryDirectory()
        cls.root = Path(cls.tmp.name)
        cls.t = synthetic_tensors(2)
        cls.ckpt = write_ckpt(cls.root / "ck", cls.t)
        cls.engine, _ = loop.fn_files(str(cls.ckpt), 2, GEO, str(cls.root / "cache"))
        cls.L = loop.read_engine_file(cls.engine)
        rng = np.random.default_rng(3)
        cls.anchor, cls.s_prev, cls.x = (rng.normal(0, 1.0, (3, 4, 2560)) for _ in range(3))

    @classmethod
    def tearDownClass(cls):
        cls.tmp.cleanup()

    def test_entry_semantics(self):
        L = self.L
        zero = {**L, "gs": np.zeros_like(L["gs"]), "gm": np.zeros_like(L["gm"])}
        np.testing.assert_array_equal(loop_ref.entry(zero, 1, self.anchor, self.s_prev), self.anchor)
        # gm = 0: s_hat = norm_s(s_prev) * rms(anchor), not rescaled by rms(norm_s(s_prev))
        only = {**L, "gm": np.zeros_like(L["gm"])}
        ns = loop_ref.norm(self.s_prev, L["norm_s"].reshape(4, 2560))
        want = self.anchor + L["gs"][0].reshape(4, 2560) * (ns * loop_ref.rms(self.anchor) - self.anchor)
        np.testing.assert_allclose(loop_ref.entry(only, 1, self.anchor, self.s_prev), want, rtol=1e-12)
        # gs = 0: gm * ((cat[ns, na] @ A) @ B) with no rms_match; recompute it without the helpers
        only = {**L, "gs": np.zeros_like(L["gs"])}
        na = loop_ref.norm(self.anchor, L["norm_a"].reshape(4, 2560))
        cat = np.concatenate([ns.reshape(3, -1), na.reshape(3, -1)], axis=1)
        delta = ((cat @ L["entry_a"].astype(np.float64)) @ L["entry_b"].astype(np.float64)).reshape(3, 4, 2560)
        want = self.anchor + L["gm"][0].reshape(4, 2560) * delta
        np.testing.assert_allclose(loop_ref.entry(only, 1, self.anchor, self.s_prev), want, rtol=1e-12)
        self.assertFalse(np.allclose(loop_ref.rms(delta), loop_ref.rms(self.anchor), rtol=0.5))   # not rms-matched

    def test_mixer_semantics(self):
        m = self.L["mixers"]
        ident = {**self.L, "mixers": {k: {**v, "opd": np.ones_like(v["opd"]), "gamma": np.zeros_like(v["gamma"])} for k, v in m.items()}}
        for lid in (16, 31):
            np.testing.assert_array_equal(loop_ref.mixer(ident, 1, lid, self.x, self.s_prev), self.x)
        only = {**self.L, "mixers": {20: {**m[20], "opd": np.zeros_like(m[20]["opd"])}}}
        out = loop_ref.mixer(only, 1, 20, self.x, self.s_prev)
        u = loop_ref.norm(self.s_prev, m[20]["norm"].reshape(4, 2560)).reshape(3, -1)
        delta = ((u @ m[20]["mix_a"].astype(np.float64)) @ m[20]["mix_b"].astype(np.float64)).reshape(3, 4, 2560)
        np.testing.assert_allclose(out, m[20]["gamma"][0].reshape(4, 2560) * delta, rtol=1e-12)

    def test_fixture_layout(self):
        raw = loop_ref.fixture_bytes(self.L, b"\x02" * 32)
        self.assertEqual(raw[:8], b"BSLTLFIX")
        self.assertEqual(struct.unpack_from("<3I", raw, 8), (2, 2, 3))
        self.assertEqual(raw[20:52], b"\x02" * 32)
        pos = 52
        for T in loop_ref.CASES:
            self.assertEqual(struct.unpack_from("<I", raw, pos)[0], T)
            pos += 4 + 4 * 18 * (T * 4 * 2560 + T * 2560 + T * 4)         # anchor, s_prev, x16..x31
            pos += 4 * T * 4 * 2560 * (1 + 16)                             # entry, 16 mixers (one extra pass)
        self.assertEqual(pos, len(raw))
        self.assertEqual(raw, loop_ref.fixture_bytes(self.L, b"\x02" * 32))

    def test_reference_matches_the_transcription_of_layers_py(self):
        """The converter's folding and layout against a numpy port of stage_from_ckpt / forward on the raw checkpoint,
        with the BF16-stored weights; and the BF16 storage error against FP32 weights is small (not zero)."""
        res = loop_ref.fn_check(str(self.ckpt), 2, tokens=2)
        self.assertLess(res["folding"], 1e-5)
        self.assertGreater(res["storage_delta"], 1e-5)
        self.assertLess(res["storage_delta"], 1e-2)
        self.assertLess(res["storage_out"], 1e-3)


if __name__ == "__main__":
    unittest.main()
