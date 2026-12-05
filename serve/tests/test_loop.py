"""Looped-Qwen4 loop weights: the MLX sidecar to the engine's loop file (folding, refusals, cache) and the NumPy reference's
identities. A synthetic sidecar of the real geometry (random values); no downloads, no GPU."""
import contextlib
import io
import json
import struct
import tempfile
import unittest
from pathlib import Path

import numpy as np

from serve.engine import loop
from tools.looped import loop_ref

ROW = (4, 2048)


def bf16_bits(rng, shape, scale):
    """Random BF16 values (as raw bits), small enough to keep the low-rank products tame."""
    u = np.ascontiguousarray(rng.standard_normal(shape).astype(np.float32) * scale).view(np.uint32)
    return ((u + 0x7FFF + ((u >> 16) & 1)) >> 16).astype("<u2")


def sidecar_tensors(depth, seed=1):
    """The sidecar's tensors by name -> (dtype, array: f32, or BF16 as u16 bits), folded copies consistent with the raw ones."""
    rng = np.random.default_rng(seed)
    t = {}
    for name, (dtype, shape) in loop._sidecar_spec(depth).items():
        if dtype == "BF16":
            t[name] = ("BF16", bf16_bits(rng, shape, 0.02))
        elif name.endswith((".norm_s.weight", ".norm_a.weight", ".norm.weight")):
            t[name] = ("F32", (0.1 * rng.standard_normal(shape)).astype(np.float32))
        elif name.endswith("one_plus_dkappa"):                           # gates at the published magnitudes
            t[name] = ("F32", (1.0 + 0.003 * rng.standard_normal(shape)).astype(np.float32))
        else:
            t[name] = ("F32", (0.01 * rng.standard_normal(shape)).astype(np.float32))
    for p in range(1, depth):
        t[f"pass.{p}.workspace_entry.gm_tanh"] = ("F32", np.tanh(t[f"pass.{p}.workspace_entry.gm"][1]).astype(np.float32))
        for m in loop.MIXER_LAYERS:
            g, o = t[f"pass.{p}.mixer.{m}.gamma"][1], t[f"pass.{p}.mixer.{m}.one_plus_dkappa"][1]
            t[f"pass.{p}.mixer.{m}.gamma_tanh"] = ("F32", np.tanh(g).astype(np.float32))
            t[f"pass.{p}.mixer.{m}.one_plus_dkappa_tanh"] = ("F32", (1.0 + np.tanh(o - 1.0)).astype(np.float32))
    return t


def sidecar_json(depth):
    return {"format": "mlx_serve_looped_qwen4_exp_v1", "num_passes": depth, "core_start": 12, "core_end": 28, "hc_count": 4,
            "hidden_size": 2048, "mixer_layers": [15, 19, 23, 27], "mixer_source": "core_exit", "s_hat_mode": "rms_match",
            "delta_rms_match": True, "sushi_compat": False, "loop_cd_omega": 0.0, "loop_cd_ref": "first",
            "loop_cd_rms_mode": "per_stream", "dtype": "bfloat16"}


def write_sidecar(where: Path, depth, tensors=None, meta=None, seed=1):
    where.mkdir(parents=True, exist_ok=True)
    tensors = sidecar_tensors(depth, seed) if tensors is None else tensors
    (where / "loop_adapter_mlx.json").write_text(json.dumps(sidecar_json(depth) if meta is None else meta))
    header, body = {}, b""
    for name, (dtype, a) in tensors.items():
        raw = np.ascontiguousarray(a, dtype="<u2" if dtype == "BF16" else "<f4").tobytes()
        header[name] = {"dtype": dtype, "shape": list(a.shape), "data_offsets": [len(body), len(body) + len(raw)]}
        body += raw
    h = json.dumps(header).encode()
    (where / "loop_adapter_mlx.safetensors").write_bytes(struct.pack("<Q", len(h)) + h + body)
    return where


def widen(a):
    return (a.astype(np.uint32) << 16).view(np.float32)


class Converter(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tmp = tempfile.TemporaryDirectory()
        cls.root = Path(cls.tmp.name)
        cls.tensors = {d: sidecar_tensors(d) for d in (2, 3)}
        cls.src = {d: write_sidecar(cls.root / f"t{d}", d, cls.tensors[d]) for d in (2, 3)}

    @classmethod
    def tearDownClass(cls):
        cls.tmp.cleanup()

    def convert(self, src, depth, cache=None):
        return loop.engine_file(str(src), depth, str(cache or self.root / "cache"))

    def test_round_trip_folds_the_sidecar(self):
        for depth in (2, 3):
            path = Path(self.convert(self.src[depth], depth))
            self.assertEqual(path.parent, self.root / "cache" / "loop")
            raw = path.read_bytes()
            self.assertEqual(raw[:8], b"BSLTLOOP")
            self.assertEqual(struct.unpack("<Q", raw[-8:])[0], len(raw))
            L = loop.read_engine_file(path)
            t = self.tensors[depth]
            f = lambda name: t[name][1]  # noqa: E731
            self.assertEqual((L["passes"], L["core_start"], L["core_end"], L["hc"], L["n_embd"]), (depth, 12, 28, 4, 2048))
            self.assertEqual((L["rank_entry"], L["rank_mix"], L["mixer_layers"]), (128, 128, [15, 19, 23, 27]))
            self.assertAlmostEqual(L["omega"], {2: 0.20, 3: 0.15}[depth], places=6)
            np.testing.assert_array_equal(L["norm_s"], 1.0 + f("workspace_entry.norm_s.weight").reshape(-1))
            np.testing.assert_array_equal(L["norm_a"], 1.0 + f("workspace_entry.norm_a.weight").reshape(-1))
            np.testing.assert_array_equal(L["entry_a"], widen(f("workspace_entry.entry_a_t")))
            np.testing.assert_array_equal(L["entry_b"], widen(f("workspace_entry.entry_b_t")))
            self.assertEqual(L["gs"].shape, (depth - 1, 8192))
            for p in range(1, depth):
                np.testing.assert_array_equal(L["gs"][p - 1], f(f"pass.{p}.workspace_entry.gs_tanh").reshape(-1))
                np.testing.assert_array_equal(L["gm"][p - 1], f(f"pass.{p}.workspace_entry.gm_tanh").reshape(-1))
            for m in loop.MIXER_LAYERS:
                lm = L["mixers"][m]
                np.testing.assert_array_equal(lm["norm"], 1.0 + f(f"mixer.{m}.norm.weight").reshape(-1))
                np.testing.assert_array_equal(lm["mix_a"], widen(f(f"mixer.{m}.mix_a_t")))
                np.testing.assert_array_equal(lm["mix_b"], widen(f(f"mixer.{m}.mix_b_t")))
                for p in range(1, depth):
                    np.testing.assert_array_equal(lm["gamma"][p - 1], f(f"pass.{p}.mixer.{m}.gamma_tanh").reshape(-1))
                    np.testing.assert_array_equal(lm["opd"][p - 1], f(f"pass.{p}.mixer.{m}.one_plus_dkappa_tanh").reshape(-1))

    def test_arrays_are_64_byte_aligned_and_padding_is_zero(self):
        raw = Path(self.convert(self.src[2], 2)).read_bytes()
        head = 8 + 9 * 4 + 4 * 4 + 16
        pos = head
        for key, kind, shape in loop._layout(2):
            pad = -pos % 64
            self.assertEqual(raw[pos:pos + pad], b"\0" * pad)
            pos += pad + int(np.prod(shape)) * (4 if kind == "f4" else 2)
        self.assertEqual(pos + 8, len(raw))
        self.assertEqual(raw[head - 16 + 4:head], b"\0" * 12)   # reserved

    def test_cache_is_reused_and_keyed_by_inputs(self):
        cache = self.root / "reuse"
        a = Path(self.convert(self.src[2], 2, cache))
        before = a.stat()
        self.assertEqual(self.convert(self.src[2], 2, cache), str(a))
        after = a.stat()
        self.assertEqual((before.st_ino, before.st_mtime_ns), (after.st_ino, after.st_mtime_ns))
        # a different sidecar or depth is a different file
        other = write_sidecar(self.root / "other", 2, seed=7)
        self.assertNotEqual(self.convert(other, 2, cache), str(a))
        self.assertNotEqual(self.convert(self.src[3], 3, cache), str(a))
        # a truncated cached file is rebuilt, not trusted
        a.write_bytes(a.read_bytes()[:-100])
        self.assertEqual(self.convert(self.src[2], 2, cache), str(a))
        loop.read_engine_file(a)
        self.assertEqual(len(list((cache / "loop").glob("*.tmp"))), 0)

    def refused(self, reason, depth=2, tensors=None, meta=None, ask=None):
        where = write_sidecar(self.root / f"bad-{abs(hash(reason))}", depth, tensors, meta)
        with self.assertRaisesRegex(ValueError, reason):
            self.convert(where, ask or depth, self.root / "bad-cache")
        self.assertFalse((self.root / "bad-cache" / "loop").exists())

    def test_refusals(self):
        t3 = self.tensors[3]
        self.refused("3 passes, 2 requested", depth=3, ask=2)               # sidecar of 3 asked as 2
        self.refused("published loops are 2 and 3", depth=2, ask=4)
        self.refused("num_passes|passes", depth=2, meta={**sidecar_json(2), "num_passes": 3})
        for key, bad in (("core_start", 11), ("core_end", 29), ("hc_count", 2), ("hidden_size", 1024), ("s_hat_mode", "mul_ref_rms"),
                         ("delta_rms_match", False), ("mixer_source", "prelude"), ("sushi_compat", True),
                         ("loop_cd_ref", "prev"), ("loop_cd_rms_mode", "global")):
            self.refused(key, meta={**sidecar_json(2), key: bad})
        self.refused("mixer_layers", meta={**sidecar_json(2), "mixer_layers": [15, 19, 23]})
        self.refused("mixer_layers", meta={**sidecar_json(2), "mixer_layers": [15, 19, 23, 26]})
        # tensors: the mixer set, extras, LoRA pairs, wrong type or shape, non-finite
        t = dict(self.tensors[2])
        del t["mixer.27.mix_a_t"]
        self.refused("missing tensor mixer.27.mix_a_t", tensors=t)
        t = dict(self.tensors[2])
        t["mixer.7.mix_a_t"] = t["mixer.15.mix_a_t"]
        self.refused("unexpected tensor mixer.7.mix_a_t", tensors=t)
        t = dict(self.tensors[2])
        t["pass.2.workspace_entry.gs_tanh"] = t["pass.1.workspace_entry.gs_tanh"]
        self.refused("unexpected tensor pass.2", tensors=t)               # a 3-pass gate in a 2-pass sidecar
        self.refused("missing tensor pass.2", depth=3, tensors=self.tensors[2])      # a 2-pass file called 3 passes
        t = dict(self.tensors[2])
        t["layers.3.linear_attn.in_proj_qkv.a_t"] = ("BF16", bf16_bits(np.random.default_rng(0), (16, 4), 1.0))
        self.refused("LoRA", tensors=t)
        t = dict(self.tensors[2])
        t["workspace_entry.entry_a_t"] = ("F32", np.zeros((16384, 128), np.float32))
        self.refused("entry_a_t is F32", tensors=t)
        t = dict(self.tensors[2])
        t["mixer.19.mix_b_t"] = ("BF16", bf16_bits(np.random.default_rng(0), (64, 8192), 1.0))
        self.refused("mixer.19.mix_b_t is BF16\\[64, 8192\\]", tensors=t)
        t = dict(self.tensors[2])
        bad = t["workspace_entry.norm_s.weight"][1].copy()
        bad[1, 5] = np.nan
        t["workspace_entry.norm_s.weight"] = ("F32", bad)
        self.refused("norm_s.weight has non-finite", tensors=t)
        t = dict(self.tensors[2])
        bad = t["mixer.23.mix_a_t"][1].copy()
        bad[3, 3] = 0x7FC0                                                # a BF16 NaN
        t["mixer.23.mix_a_t"] = ("BF16", bad)
        self.refused("mixer.23.mix_a_t has non-finite", tensors=t)
        t = dict(self.tensors[2])
        bad = t["pass.1.mixer.15.gamma_tanh"][1].copy()
        bad[0, 0] = np.inf
        t["pass.1.mixer.15.gamma_tanh"] = ("F32", bad)
        self.refused("gamma_tanh has non-finite", tensors=t)

    def test_refuses_a_malformed_safetensors(self):
        where = write_sidecar(self.root / "trail", 2, self.tensors[2])
        path = where / "loop_adapter_mlx.safetensors"
        path.write_bytes(path.read_bytes() + b"\0")
        with self.assertRaisesRegex(ValueError, "trailing bytes"):
            self.convert(where, 2, self.root / "bad-cache")
        path.write_bytes(path.read_bytes()[:-5])
        with self.assertRaisesRegex(ValueError, "bad shape or offsets"):
            self.convert(where, 2, self.root / "bad-cache")
        path.write_bytes(b"\xff" * 8 + b"{}")
        with self.assertRaisesRegex(ValueError, "bad header length"):
            self.convert(where, 2, self.root / "bad-cache")
        with self.assertRaisesRegex(ValueError, "No such file"):
            self.convert(self.root / "absent", 2, self.root / "bad-cache")

    def test_read_engine_file_refuses_damage(self):
        raw = bytearray(Path(self.convert(self.src[2], 2)).read_bytes())
        for name, data in (("magic", b"XXXXXXXX" + bytes(raw[8:])), ("truncated", bytes(raw[:-9])),
                           ("grown", bytes(raw) + b"\0" * 8)):
            p = self.root / f"damaged-{name}.bsltloop"
            p.write_bytes(data)
            with self.assertRaises(ValueError, msg=name):
                loop.read_engine_file(p)


class Reference(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tmp = tempfile.TemporaryDirectory()
        cls.root = Path(cls.tmp.name)
        cls.sidecar = write_sidecar(cls.root / "t2", 2)
        cls.L = loop.read_engine_file(loop.engine_file(str(cls.sidecar), 2, str(cls.root / "cache")))
        rng = np.random.default_rng(3)
        cls.anchor, cls.s_prev, cls.x = (rng.normal(0, 1.0, (3, 4, 2048)) for _ in range(3))

    @classmethod
    def tearDownClass(cls):
        cls.tmp.cleanup()

    def test_flush(self):
        R = np.random.default_rng(0).normal(size=(2, 4, 8))
        bo = np.random.default_rng(1).normal(size=(2, 8))
        np.testing.assert_array_equal(loop_ref.flush(R, np.zeros((2, 8)), np.ones((2, 4))), R)
        out = loop_ref.flush(R, bo, np.zeros((2, 4)))                      # 2*sigmoid(0) = 1
        np.testing.assert_allclose(out, R + bo[:, None, :], rtol=1e-15)
        inj = np.array([[4.0, -4.0, 0.0, 8.0]] * 2)
        out = loop_ref.flush(R, bo, inj)
        for c in range(4):
            np.testing.assert_allclose(out[:, c] - R[:, c], bo * 2 / (1 + np.exp(-inj[0, c] / 4)), rtol=1e-12)

    def test_entry_without_gates_is_the_anchor(self):
        L = {**self.L, "gs": np.zeros_like(self.L["gs"]), "gm": np.zeros_like(self.L["gm"])}
        np.testing.assert_array_equal(loop_ref.entry(L, 1, self.anchor, self.s_prev), self.anchor)
        full = loop_ref.entry(self.L, 1, self.anchor, self.s_prev)
        self.assertFalse(np.array_equal(full, self.anchor))
        self.assertTrue(np.isfinite(full).all())

    def test_entry_shat_term_alone(self):
        """gm = 0: anchor + gs*(rms_match(norm(s), anchor) - anchor), and s_hat has the anchor's per-stream rms."""
        L = {**self.L, "gm": np.zeros_like(self.L["gm"])}
        ns = loop_ref.norm(self.s_prev, L["norm_s"].reshape(4, 2048))
        s_hat = loop_ref.rms_match(ns, self.anchor)
        np.testing.assert_allclose(loop_ref.rms(s_hat), loop_ref.rms(self.anchor), rtol=1e-4)
        want = self.anchor + L["gs"][0].reshape(4, 2048) * (s_hat - self.anchor)
        np.testing.assert_allclose(loop_ref.entry(L, 1, self.anchor, self.s_prev), want, rtol=1e-12)

    def test_mixer_identity_and_gamma(self):
        m = self.L["mixers"]
        ident = {**self.L, "mixers": {k: {**v, "opd": np.ones_like(v["opd"]), "gamma": np.zeros_like(v["gamma"])} for k, v in m.items()}}
        np.testing.assert_array_equal(loop_ref.mixer(ident, 1, 15, self.x, self.s_prev), self.x)
        out = loop_ref.mixer(self.L, 1, 19, self.x, self.s_prev)
        self.assertFalse(np.array_equal(out, self.x))
        # the delta term alone has x's per-stream rms (rms_match), scaled by gamma
        only = {**self.L, "mixers": {19: {**m[19], "opd": np.zeros_like(m[19]["opd"])}}}
        d = loop_ref.mixer(only, 1, 19, self.x, self.s_prev) / m[19]["gamma"][0].reshape(4, 2048)
        np.testing.assert_allclose(loop_ref.rms(d), loop_ref.rms(self.x), rtol=1e-4)   # eps in the rms

    def test_loop_cd(self):
        res, s0 = self.anchor, self.s_prev
        np.testing.assert_array_equal(loop_ref.loop_cd(self.L, res, s0, omega=0.0), res)
        np.testing.assert_allclose(loop_ref.loop_cd(self.L, res, res), res, rtol=1e-12)   # nothing to extrapolate
        out = loop_ref.loop_cd(self.L, res, s0)                                           # file omega 0.20
        np.testing.assert_allclose(loop_ref.rms(out), loop_ref.rms(res), rtol=1e-4)
        np.testing.assert_allclose(out, loop_ref.loop_cd(self.L, res, s0, omega=float(self.L["omega"])), rtol=0)

    def test_bf16_rounding(self):
        a = np.array([1.0, 1.0 + 2.0 ** -8, 1.0 + 3 * 2.0 ** -8, -1.00390625])
        # 1+2^-8 is a tie between 1 and 1+2^-7: even -> 1; 1+3*2^-8 ties up to 1+2^-6 (mantissa odd below it)
        np.testing.assert_array_equal(loop_ref.bf16(a), [1.0, 1.0, 1.0 + 2.0 ** -6, -1.0])

    def test_fixture_layout(self):
        raw = loop_ref.fixture_bytes(self.L, b"\x01" * 32)
        self.assertEqual(raw[:8], b"BSLTLFIX")
        self.assertEqual(struct.unpack_from("<3I", raw, 8), (1, 2, 3))
        self.assertEqual(raw[20:52], b"\x01" * 32)
        pos = 52
        for T in loop_ref.CASES:
            self.assertEqual(struct.unpack_from("<I", raw, pos)[0], T)
            pos += 4 + 4 * 8 * (T * 4 * 2048 + T * 2048 + T * 4)         # 8 pending inputs
            pos += 4 * T * 4 * 2048 * (1 + 4 + 1)                         # entry, 4 mixers, loop_cd (one extra pass)
        self.assertEqual(pos, len(raw))
        self.assertEqual(raw, loop_ref.fixture_bytes(self.L, b"\x01" * 32))   # deterministic

    def test_reference_matches_the_transcription_of_loop_py(self):
        with contextlib.redirect_stdout(io.StringIO()):
            worst = loop_ref.check(str(self.sidecar), 2)
        self.assertLess(worst, 1e-3)   # bf16 rounding flips; 5e-7 with the rounding off


if __name__ == "__main__":
    unittest.main()
