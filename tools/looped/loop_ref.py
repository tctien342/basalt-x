"""NumPy reference for the Looped-Qwen4 and Looped-Flash-Next loop ops, and the fixtures the GPU parity tests read.

The engine file's version selects the semantics (`L["version"]`): 1 = Qwen4 (MLX sidecar), 2 = Flash-Next (FN v3 checkpoint,
see the docstring of `serve/engine/loop.py`: FP32 low-rank math with BF16-stored A/B, no rms_match, GroupedStandardRMSNorm with the
weight as stored, 16 mixers). Version 1:

Float64 math on the engine file's arrays (`serve.engine.loop.read_engine_file`); the low-rank products round their
input, the rank-128 intermediate and their output to bfloat16 (round to nearest even) exactly as MLX does for
`(x.astype(bf16) @ a_t) @ b_t`. A state is `[T, 4, 2048]` (stream-major rows); every norm and rms is per stream row, eps = 1e-6.

    PYTHONPATH=. python3 tools/looped/loop_ref.py fixture ENGINE_FILE OUT.bin   # the GPU parity fixture
    PYTHONPATH=. python3 tools/looped/loop_ref.py check SIDECAR_DIR DEPTH       # reference vs a transcription of loop.py
    PYTHONPATH=. python3 tools/looped/loop_ref.py fn CKPT PASSES OUT_DIR [--pack PACK] [--name NAME]
        # FN v3: the engine file, the LoRA files and the fixture of a checkpoint (OUT_DIR/engine, OUT_DIR/fixtures)
    PYTHONPATH=. python3 tools/looped/loop_ref.py fn-check CKPT PASSES         # reference vs a transcription of layers.py, and the BF16 storage error

Run from the repository root (it imports `serve.engine.loop`).

FIXTURE layout (`loop_fixture_t{2,3}.bin`, little-endian; arrays are float32, C order):

    char magic[8] = "BSLTLFIX"; u32 version = 1; u32 passes; u32 n_cases; u8 engine_sha256[32] (the loop file's)
    per case (T = 1, 2, 8 in this order):
      u32 T
      inputs, each in the engine's PENDING form: R [T,4,2048], bo [T,2048], inj [T,4]; true state = R + bo * 2*sigmoid(inj/4)
        in this order: anchor, s_prev, s0, res, x15, x19, x23, x27
        (anchor, s_prev: entry inputs; x<L>: the in-flight state entering mixer L, s_prev its source; s0, res: LoopCD inputs)
      outputs (flushed state, [T,4,2048]; the loop ops write R with bo = 0):
        entry_out[p] for p = 1..passes-1                       entry(p, anchor, s_prev)
        mixer_out[p][L] for p = 1..passes-1, L in 15,19,23,27  mixer(p, L, x<L>, s_prev)   (pass-major)
        loop_cd_out                                            loop_cd(res, s0, omega from the engine file)

FN FIXTURE layout (version 2: `loop_fixture_fn_t{P}.bin`, little-endian; arrays float32, C order; P = the engine file's passes):

    char magic[8] = "BSLTLFIX"; u32 version = 2; u32 passes; u32 n_cases; u8 engine_sha256[32] (the loop file's)
    per case (token counts T = 1, 2, 8 in this order):
      u32 T
      inputs, each in the PENDING form: R [T,4,2560], bo [T,2560], inj [T,4]; true state = R + bo * 2*sigmoid(inj/4)
        in this order: anchor, s_prev, x16, x17, ..., x31   (anchor, s_prev: the entry inputs; x<L>: the state entering the mixer
        before core layer L, s_prev its source: the previous pass's output, the same for every mixer)
      outputs (flushed state, [T,4,2560]; the engine's ops write R with bo = 0):
        entry_out[p] for p = 1..passes-1                          entry(p, anchor, s_prev)
        mixer_out[p][L] for p = 1..passes-1, L in 16..31          mixer(p, L, x<L>, s_prev)   (pass-major)
      no LoopCD (omega 0).
The expected values are FP64 math on the engine file's arrays (A and B as the kernels hold them: BF16 widened), with no rounding of the
input, the rank-128 intermediate or the output.
"""
from __future__ import annotations

import argparse
import hashlib
import struct
import sys
from pathlib import Path

import numpy as np

EPS = 1e-6
CASES = (1, 2, 8)
MAGIC = b"BSLTLFIX"
INPUTS = ("anchor", "s_prev", "s0", "res", "x15", "x19", "x23", "x27")


def bf16(a) -> np.ndarray:
    """Round to bfloat16 (via float32, nearest even); returned as float64."""
    u = np.ascontiguousarray(a, dtype=np.float32).view(np.uint32)
    u = ((u + 0x7FFF + ((u >> 16) & 1)) & 0xFFFF0000).astype(np.uint32)
    return u.view(np.float32).astype(np.float64)


def flush(R, bo, inj):
    """True state from the pending write: R[c][i] + bo[i] * 2*sigmoid(inj[c]/4); R [T,4,D], bo [T,D], inj [T,4]."""
    R, bo, inj = (np.asarray(a, dtype=np.float64) for a in (R, bo, inj))
    return R + bo[:, None, :] * (2.0 / (1.0 + np.exp(-inj / 4.0)))[:, :, None]


def rms(v):
    return np.sqrt(np.mean(v * v, axis=-1, keepdims=True) + EPS)


def norm(v, w):
    """v / rms(v) * w, per stream row; w is the file's (version 1: `1 + weight`; version 2: the weight as stored)."""
    return v / rms(v) * w


def rms_match(src, ref):
    return src * rms(ref) / rms(src)


def lowrank_fp(x, a, b):
    """(x @ a) @ b with no rounding (FP32 kernels vs this FP64 math); a and b are the engine file's (BF16-widened) arrays."""
    return (np.asarray(x, dtype=np.float64) @ a.astype(np.float64)) @ b.astype(np.float64)


def lowrank(x, a, b):
    """(bf16(x) @ a) @ b with the rank-r intermediate and the result rounded to bf16, as MLX; x [T,K]."""
    return bf16(bf16(bf16(x) @ a.astype(np.float64)) @ b.astype(np.float64))


def entry_delta(L, anchor, s_prev):
    """Version 2: the entry's low-rank message `(cat[norm_s(s_prev), norm_a(anchor)] @ A) @ B` and the normed state `ns`."""
    hc, d = L["hc"], L["n_embd"]
    T = anchor.shape[0]
    ns = norm(s_prev, L["norm_s"].reshape(hc, d))
    na = norm(anchor, L["norm_a"].reshape(hc, d))
    cat = np.concatenate([ns.reshape(T, -1), na.reshape(T, -1)], axis=1)
    return ns, lowrank_fp(cat, L["entry_a"], L["entry_b"]).reshape(T, hc, d)


def mixer_delta(L, lid, s_prev):
    """Version 2: the mixer's low-rank message `(norm(s_prev) @ A) @ B`."""
    hc, d = L["hc"], L["n_embd"]
    T = s_prev.shape[0]
    m = L["mixers"][lid]
    u = norm(s_prev, m["norm"].reshape(hc, d)).reshape(T, -1)
    return lowrank_fp(u, m["mix_a"], m["mix_b"]).reshape(T, hc, d)


def entry(L, p, anchor, s_prev):
    """Workspace entry of pass p (1..): anchor + gs*(s_hat - anchor) + gm*rms_match(delta, anchor). States are true (flushed).
    Version 2: s_hat = norm_s(s_prev) * rms(anchor) and no rms_match on the delta."""
    hc, d = L["hc"], L["n_embd"]
    if L.get("version", 1) == 2:
        ns, delta = entry_delta(L, anchor, s_prev)
        gs, gm = L["gs"][p - 1].reshape(hc, d), L["gm"][p - 1].reshape(hc, d)
        return anchor + gs * (ns * rms(anchor) - anchor) + gm * delta
    T = anchor.shape[0]
    ns = norm(s_prev, L["norm_s"].reshape(hc, d))
    na = norm(anchor, L["norm_a"].reshape(hc, d))
    s_hat = rms_match(ns, anchor)
    delta = lowrank(np.concatenate([ns.reshape(T, -1), na.reshape(T, -1)], axis=1), L["entry_a"], L["entry_b"]).reshape(T, hc, d)
    delta = rms_match(delta, anchor)
    gs, gm = L["gs"][p - 1].reshape(hc, d), L["gm"][p - 1].reshape(hc, d)
    return anchor + gs * (s_hat - anchor) + gm * delta


def mixer(L, p, lid, x, s_prev):
    """Cross-pass mixer at layer lid, pass p: opd*x + gamma*rms_match(lowrank(norm(s_prev)), x); version 2 without the rms_match."""
    hc, d = L["hc"], L["n_embd"]
    T = x.shape[0]
    m = L["mixers"][lid]
    if L.get("version", 1) == 2:
        return m["opd"][p - 1].reshape(hc, d) * x + m["gamma"][p - 1].reshape(hc, d) * mixer_delta(L, lid, s_prev)
    u = norm(s_prev, m["norm"].reshape(hc, d)).reshape(T, -1)
    delta = rms_match(lowrank(u, m["mix_a"], m["mix_b"]).reshape(T, hc, d), x)
    return m["opd"][p - 1].reshape(hc, d) * x + m["gamma"][p - 1].reshape(hc, d) * delta


def loop_cd(L, res, s0, omega=None):
    """LoopCD from the first pass, per stream: rms_match(res + w*(res - s0), res); w=0 returns res."""
    w = float(L["omega"] if omega is None else omega)
    if w == 0.0:
        return res
    return rms_match(res + w * (res - s0), res)


# ---- fixture ----

def pending(rng, T, hc=4, d=2048):
    return (rng.normal(0.0, 0.5, (T, hc, d)).astype(np.float32), rng.normal(0.0, 0.5, (T, d)).astype(np.float32),
            rng.normal(0.0, 1.0, (T, hc)).astype(np.float32))


def fixture_bytes(L: dict, engine_sha256: bytes) -> bytes:
    if L.get("version", 1) == 2:
        return fixture_bytes_fn(L, engine_sha256)
    P = L["passes"]
    out = [MAGIC, struct.pack("<3I", 1, P, len(CASES)), engine_sha256]
    arr = lambda a: np.ascontiguousarray(a, dtype="<f4").tobytes()  # noqa: E731
    for T in CASES:
        rng = np.random.default_rng(20261205 + T)
        pend = {name: pending(rng, T, L["hc"], L["n_embd"]) for name in INPUTS}
        out.append(struct.pack("<I", T))
        for name in INPUTS:
            out += [arr(a) for a in pend[name]]
        true = {name: flush(*pend[name]) for name in INPUTS}
        for p in range(1, P):
            out.append(arr(entry(L, p, true["anchor"], true["s_prev"])))
        for p in range(1, P):
            for lid in L["mixer_layers"]:
                out.append(arr(mixer(L, p, lid, true[f"x{lid}"], true["s_prev"])))
        out.append(arr(loop_cd(L, true["res"], true["s0"])))
    return b"".join(out)


# ---- cross-validation against a direct transcription of loop.py (float32, MLX order of operations) ----

def _transcribed(sc: dict, depth: int, states: dict):
    """loop.py's LoopSidecar.entry / mixer / loop_cd (delta_rms_match, rms_match s_hat, per_stream, folded gates) in float32
    numpy on the raw sidecar tensors (`name -> float32`, BF16 widened). Returns (entry_outs, mixer_outs, loop_cd_out)."""
    f32 = np.float32
    hc, d = 4, 2048

    def b16(a):
        return bf16(a).astype(f32)

    def nrm(x4, w):
        inv = f32(1.0) / np.sqrt(np.mean(x4 * x4, axis=-1, keepdims=True) + f32(EPS))
        return x4 * inv * (f32(1.0) + w.astype(f32))

    def rmm(src, ref):
        s = np.sqrt(np.mean(src * src, axis=-1, keepdims=True) + f32(EPS))
        r = np.sqrt(np.mean(ref * ref, axis=-1, keepdims=True) + f32(EPS))
        return src * (r / s)

    def lr(x, a_t, b_t):
        return b16(b16(b16(x) @ a_t.astype(f32)) @ b_t.astype(f32))

    anchor, s_prev = states["anchor"].astype(f32), states["s_prev"].astype(f32)
    T = anchor.shape[0]
    ent, mix = {}, {}
    for p in range(1, depth):
        ns, na = nrm(s_prev, sc["workspace_entry.norm_s.weight"]), nrm(anchor, sc["workspace_entry.norm_a.weight"])
        s_hat = rmm(ns, anchor)
        cat = np.concatenate([ns.reshape(T, -1), na.reshape(T, -1)], axis=-1)
        delta = lr(cat, sc["workspace_entry.entry_a_t"], sc["workspace_entry.entry_b_t"]).reshape(T, hc, d)
        gs, gm = sc[f"pass.{p}.workspace_entry.gs_tanh"], sc[f"pass.{p}.workspace_entry.gm_tanh"]
        delta = rmm(delta, anchor)
        ent[p] = anchor + gs * (s_hat - anchor) + gm * delta
        for lid in (15, 19, 23, 27):
            x4 = states[f"x{lid}"].astype(f32)
            u = nrm(s_prev, sc[f"mixer.{lid}.norm.weight"]).reshape(T, -1)
            dl = lr(u, sc[f"mixer.{lid}.mix_a_t"], sc[f"mixer.{lid}.mix_b_t"]).reshape(T, hc, d)
            dl = rmm(dl, x4)
            mix[(p, lid)] = (sc[f"pass.{p}.mixer.{lid}.one_plus_dkappa_tanh"] * x4
                             + sc[f"pass.{p}.mixer.{lid}.gamma_tanh"] * dl)
    res, s0 = states["res"].astype(f32), states["s0"].astype(f32)
    omega = {2: f32(0.20), 3: f32(0.15)}[depth]
    return ent, mix, rmm(res + omega * (res - s0), res)


def check(sidecar_dir: str, depth: int) -> float:
    """Reference (engine file, float64) vs the transcription (sidecar tensors, float32): the worst error per op, relative to
    the op's output rms. Returns the worst of them."""
    import tempfile

    from serve.engine import loop

    src = Path(sidecar_dir)
    with tempfile.TemporaryDirectory() as cache:
        L = loop.read_engine_file(loop.engine_file(str(src), depth, cache))
    raw = loop._read_safetensors(src / "loop_adapter_mlx.safetensors")
    sc = {k: (loop._bf16_f32(a) if dt == "BF16" else a.astype(np.float32)) for k, (dt, a) in raw.items()}
    worst = 0.0
    for T in CASES:
        rng = np.random.default_rng(20261205 + T)
        pend = {name: pending(rng, T) for name in INPUTS}
        true = {name: flush(*pend[name]) for name in INPUTS}
        ent, mix, cd = _transcribed(sc, depth, {k: v.astype(np.float32) for k, v in true.items()})
        pairs = [(f"entry p{p}", entry(L, p, true["anchor"], true["s_prev"]), ent[p]) for p in range(1, depth)]
        pairs += [(f"mixer p{p} L{lid}", mixer(L, p, lid, true[f"x{lid}"], true["s_prev"]), mix[(p, lid)])
                  for p in range(1, depth) for lid in L["mixer_layers"]]
        pairs.append(("loop_cd", loop_cd(L, true["res"], true["s0"]), cd))
        for name, ref, tr in pairs:
            err = float(np.abs(ref - tr.astype(np.float64)).max() / np.sqrt(np.mean(ref * ref)))
            worst = max(worst, err)
            print(f"T={T} {name:16s} max|ref - transcription| / rms(ref) = {err:.2e}")
    print(f"worst {worst:.2e}")
    return worst


# ---- Flash-Next (version 2) ----

def fn_inputs(L: dict) -> tuple[str, ...]:
    return ("anchor", "s_prev") + tuple(f"x{lid}" for lid in L["mixer_layers"])


def fixture_bytes_fn(L: dict, engine_sha256: bytes) -> bytes:
    P = L["passes"]
    names = fn_inputs(L)
    out = [MAGIC, struct.pack("<3I", 2, P, len(CASES)), engine_sha256]
    arr = lambda a: np.ascontiguousarray(a, dtype="<f4").tobytes()  # noqa: E731
    for T in CASES:
        rng = np.random.default_rng(20261209 + T)
        pend = {name: pending(rng, T, L["hc"], L["n_embd"]) for name in names}
        out.append(struct.pack("<I", T))
        for name in names:
            out += [arr(a) for a in pend[name]]
        true = {name: flush(*pend[name]) for name in names}
        for p in range(1, P):
            out.append(arr(entry(L, p, true["anchor"], true["s_prev"])))
        for p in range(1, P):
            for lid in L["mixer_layers"]:
                out.append(arr(mixer(L, p, lid, true[f"x{lid}"], true["s_prev"])))
    return b"".join(out)


def fn_engine_dict(t: dict, passes: int) -> dict:
    """The version 2 engine file's data with the low-rank weights NOT rounded to BF16 (float32 as the checkpoint): the same folding
    (`loop.fn_fold`), for measuring what the BF16 storage costs."""
    from serve.engine import loop

    f = loop.fn_fold(t, passes)
    ws = "workspace_entry."
    L = {"version": 2, "semantics": 2, "passes": passes, "hc": 4, "n_embd": loop.FN_N_EMBD, "omega": 0.0,
         "mixer_layers": list(loop.FN_MIXER_LAYERS), "norm_s": t[ws + "norm_s.weight"], "norm_a": t[ws + "norm_a.weight"],
         "entry_a": t[ws + "entry_a"].T, "entry_b": t[ws + "entry_b"].T, "gs": f["gs"], "gm": f["gm"], "mixers": {}}
    for i, m in enumerate(loop.FN_MIXER_LAYERS):
        q = f"core_steps.{i}.mixer."
        L["mixers"][m] = {"norm": t[q + "norm.weight"], "mix_a": t[q + "mix_a"].T, "mix_b": t[q + "mix_b"].T, **f["mixers"][m]}
    return L


def _fn_transcribed(t: dict, T: int, states: dict):
    """layers.py's HCPreFoldedWorkspaceEntry / HCPreFoldedCrossPassMixer (`stage_from_ckpt` + `forward`) in float32 numpy on the raw checkpoint
    tensors, T passes (p_idx = p - 1, rem_idx = T - 1 - p), with A and B rounded to BF16 as the engine stores them. Returns (entry_outs {p}, mixer_outs {(p, layer)})."""
    f32 = np.float32
    hc, d = 4, t["workspace_entry.g_state_base"].shape[0] // 4
    rb = lambda a: bf16(a).astype(f32)  # noqa: E731
    clamp = lambda i, n: max(0, min(int(i), n - 1))  # noqa: E731

    def gnorm(x, w):                                  # GroupedStandardRMSNorm.forward
        n = x.shape[0]
        g = x.reshape(n, hc, d)
        return (g * (f32(1.0) / np.sqrt(np.mean(g * g, axis=-1, keepdims=True) + f32(1e-6)))).reshape(n, -1) * w.astype(f32)

    def stream_rms(x):                                # rms_per_stream
        g = x.reshape(x.shape[0], hc, d)
        return np.broadcast_to(np.sqrt(np.mean(g * g, axis=-1, keepdims=True) + f32(1e-6)), g.shape).reshape(x.shape)

    anchor, s_prev = (states[k].astype(f32).reshape(states[k].shape[0], -1) for k in ("anchor", "s_prev"))
    ent, mix = {}, {}
    for p in range(1, T):
        pi_, ri_ = p - 1, T - 1 - p
        ws = "workspace_entry."
        n_slots = t[ws + "g_state_pass"].shape[0]
        pi, ri = clamp(pi_, n_slots), clamp(ri_, n_slots)
        gs = t[ws + "g_state_base"].astype(f32).copy()
        gm = t[ws + "g_mix_base"].astype(f32).copy()
        gs = gs + t[ws + "g_state_pass"][pi].astype(f32) + t[ws + "g_state_rem"][ri].astype(f32)
        gm = gm + t[ws + "g_mix_pass"][pi].astype(f32) + t[ws + "g_mix_rem"][ri].astype(f32)
        gs_eff, gm_eff = np.tanh(gs), gm
        ns, na = gnorm(s_prev, t[ws + "norm_s.weight"]), gnorm(anchor, t[ws + "norm_a.weight"])
        s_hat = ns * stream_rms(anchor)
        delta = (np.concatenate([ns, na], axis=-1) @ rb(t[ws + "entry_a"]).T) @ rb(t[ws + "entry_b"]).T
        ent[p] = anchor + gs_eff * (s_hat - anchor) + gm_eff * delta
        for i in range(16):
            pfx = f"core_steps.{i}.mixer."
            g = t[pfx + "gamma"].astype(f32).copy()
            dk = t[pfx + "delta_kappa"].astype(f32).copy()
            n_s = t[pfx + "gamma_pass"].shape[0]
            pi, ri = clamp(pi_, n_s), clamp(ri_, n_s)
            g = g + t[pfx + "gamma_pass"][pi].astype(f32) + t[pfx + "gamma_rem"][ri].astype(f32)
            dk = dk + t[pfx + "dkappa_pass"][pi].astype(f32) + t[pfx + "dkappa_rem"][ri].astype(f32)
            u = gnorm(s_prev, t[pfx + "norm.weight"])
            dl = (u @ rb(t[pfx + "mix_a"]).T) @ rb(t[pfx + "mix_b"]).T
            xf = states[f"x{16 + i}"].astype(f32).reshape(anchor.shape[0], -1)
            mix[(p, 16 + i)] = xf + dk * xf + g * dl
    return ent, mix


def _rel(a, b) -> float:
    """||a - b|| / ||b|| (float64)."""
    a, b = np.asarray(a, dtype=np.float64), np.asarray(b, dtype=np.float64)
    return float(np.linalg.norm(a - b) / np.linalg.norm(b))


def fn_check(ckpt: str, passes: int, tokens: int = 4) -> dict:
    """Reference on the engine file (FP64, BF16-stored A/B) vs a float32 transcription of layers.py on the raw checkpoint with the same
    BF16 weights (checks the converter's folding and layout), and vs the same reference with the FP32 weights (what the BF16 storage
    costs). Relative L2 errors, worst over passes, mixers and cases, per kind of random state: `folding` (transcription vs reference),
    `storage_out` (entry / mixer outputs, BF16 vs FP32 weights), `storage_delta` (their low-rank messages)."""
    import tempfile

    from serve.engine import loop

    src = Path(ckpt)
    t = loop._fn_arrays(src)
    with tempfile.TemporaryDirectory() as tmp:
        eng = Path(tmp) / "loop.bsltloop"
        eng.write_bytes(loop.fn_engine_bytes(t, passes))
        L = loop.read_engine_file(eng)
    L32 = fn_engine_dict(t, passes)
    rng = np.random.default_rng(20261209)
    out = {"folding": 0.0, "storage_out": 0.0, "storage_delta": 0.0, "by": {}}
    for label, mk in STATE_KINDS.items():
        states = {name: mk(rng, tokens) for name in fn_inputs(L)}
        f32s = {k: v.astype(np.float32) for k, v in states.items()}
        tb, mb = _fn_transcribed(t, passes, f32s)
        worst = {"folding": 0.0, "storage_out": 0.0, "storage_delta": 0.0}
        for p in range(1, passes):
            ref = entry(L, p, states["anchor"], states["s_prev"])
            ref32 = entry(L32, p, states["anchor"], states["s_prev"])
            worst["folding"] = max(worst["folding"], _rel(tb[p].reshape(ref.shape), ref))
            worst["storage_out"] = max(worst["storage_out"], _rel(ref, ref32))
            worst["storage_delta"] = max(worst["storage_delta"], _rel(entry_delta(L, states["anchor"], states["s_prev"])[1],
                                                                       entry_delta(L32, states["anchor"], states["s_prev"])[1]))
            for lid in L["mixer_layers"]:
                x = states[f"x{lid}"]
                ref = mixer(L, p, lid, x, states["s_prev"])
                ref32 = mixer(L32, p, lid, x, states["s_prev"])
                worst["folding"] = max(worst["folding"], _rel(mb[(p, lid)].reshape(ref.shape), ref))
                worst["storage_out"] = max(worst["storage_out"], _rel(ref, ref32))
                worst["storage_delta"] = max(worst["storage_delta"], _rel(mixer_delta(L, lid, states["s_prev"]),
                                                                          mixer_delta(L32, lid, states["s_prev"])))
        out["by"][label] = worst
        for k, v in worst.items():
            out[k] = max(out[k], v)
    return out


def _gauss(rng, n):
    return rng.normal(0.0, 1.0, (n, 4, 2560))


def _channels(rng, n):          # a per-channel scale (log-normal, sigma 1), as real hidden states have
    return rng.normal(0.0, 1.0, (n, 4, 2560)) * np.exp(rng.normal(0.0, 1.0, (1, 4, 2560)))


def _outliers(rng, n):          # unit noise plus 8 massive channels per stream (x 60)
    x = rng.normal(0.0, 1.0, (n, 4, 2560))
    x[:, :, rng.choice(2560, 8, replace=False)] *= 60.0
    return x


STATE_KINDS = {"gaussian": _gauss, "channel-scaled": _channels, "outlier-channels": _outliers}


def fn_convert(ckpt: str, passes: int, out_dir: str, pack: str | None, name: str | None) -> None:
    """The FN files of a checkpoint under `out_dir`: engine/NAME-t{P}.bsltloop, engine/NAME-t{P}-{pass1,..,coda}.bsltlora and
    fixtures/loop_fixture_fn_t{P}-NAME.bin; prints their sizes and sha256."""
    import json
    import shutil
    import tempfile

    from serve.engine import loop, lora
    from serve.engine.modelfile import ModelFile

    src = Path(ckpt)
    name = name or src.parent.name
    if pack:
        geo = lora.Geometry.from_meta(json.loads(ModelFile(pack).read("meta")))
    else:
        geo = lora.Geometry(loop.FN_N_EMBD, 248320, loop.FN_N_LAYERS, loop.FN_ATTN_EVERY, loop.FN_V_HEADS, loop.FN_K_HEADS, loop.FN_HEAD)
    out = Path(out_dir)
    (out / "engine").mkdir(parents=True, exist_ok=True)
    (out / "fixtures").mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory() as cache:
        eng, loras = loop.fn_files(str(src), passes, geo, cache)
        files = {out / "engine" / f"{name}-t{passes}.bsltloop": eng}
        files.update({out / "engine" / f"{name}-t{passes}-{k}.bsltlora": v for k, v in loras.items()})
        for dst, srcf in files.items():
            shutil.copyfile(srcf, dst)
    fx = out / "fixtures" / f"loop_fixture_fn_t{passes}-{name}.bin"
    eng_path = next(iter(files))
    fx.write_bytes(fixture_bytes(loop.read_engine_file(eng_path), hashlib.sha256(eng_path.read_bytes()).digest()))
    for path in [*files, fx]:
        print(f"{path}: {path.stat().st_size} bytes sha256 {hashlib.sha256(path.read_bytes()).hexdigest()}")


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    fx = sub.add_parser("fixture", help="write the GPU parity fixture for an engine loop file")
    fx.add_argument("engine_file")
    fx.add_argument("out")
    ck = sub.add_parser("check", help="reference vs a direct transcription of loop.py on a sidecar directory")
    ck.add_argument("sidecar_dir")
    ck.add_argument("depth", type=int)
    fn = sub.add_parser("fn", help="the engine file, LoRA files and fixture of a Flash-Next v3 checkpoint")
    fn.add_argument("ckpt")
    fn.add_argument("passes", type=int)
    fn.add_argument("out_dir")
    fn.add_argument("--pack", help="the model pack (its meta gives the geometry); default: the Flash-Next geometry")
    fn.add_argument("--name", help="file name stem (default: the checkpoint's directory name)")
    fc = sub.add_parser("fn-check", help="reference vs a transcription of layers.py on a checkpoint; the BF16 storage error")
    fc.add_argument("ckpt")
    fc.add_argument("passes", type=int)
    a = ap.parse_args(argv)
    if a.cmd == "fn":
        fn_convert(a.ckpt, a.passes, a.out_dir, a.pack, a.name)
        return 0
    if a.cmd == "fn-check":
        res = fn_check(a.ckpt, a.passes)
        for label, w in res["by"].items():
            print(f"{label:17s} " + "  ".join(f"{k} {v:.2e}" for k, v in w.items()))
        print("worst " + "  ".join(f"{k} {res[k]:.2e}" for k in ("folding", "storage_out", "storage_delta")))
        return 0
    if a.cmd == "check":
        check(a.sidecar_dir, a.depth)
        return 0
    from serve.engine import loop

    path = Path(a.engine_file)
    data = fixture_bytes(loop.read_engine_file(path), hashlib.sha256(path.read_bytes()).digest())
    Path(a.out).write_bytes(data)
    print(f"{a.out}: {len(data)} bytes sha256 {hashlib.sha256(data).hexdigest()}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
