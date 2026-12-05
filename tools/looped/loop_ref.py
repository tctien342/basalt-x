"""NumPy reference for the Looped-Qwen4 loop ops, and the fixture the GPU parity test reads.

Float64 math on the engine file's arrays (`serve.engine.loop.read_engine_file`); the low-rank products round their
input, the rank-128 intermediate and their output to bfloat16 (round to nearest even) exactly as MLX does for
`(x.astype(bf16) @ a_t) @ b_t`. A state is `[T, 4, 2048]` (stream-major rows); every norm and rms is per stream row, eps = 1e-6.

    PYTHONPATH=. python3 tools/looped/loop_ref.py fixture ENGINE_FILE OUT.bin   # the GPU parity fixture
    PYTHONPATH=. python3 tools/looped/loop_ref.py check SIDECAR_DIR DEPTH       # reference vs a transcription of loop.py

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
    """v / rms(v) * w, per stream row; w is the file's `1 + weight`."""
    return v / rms(v) * w


def rms_match(src, ref):
    return src * rms(ref) / rms(src)


def lowrank(x, a, b):
    """(bf16(x) @ a) @ b with the rank-r intermediate and the result rounded to bf16, as MLX; x [T,K]."""
    return bf16(bf16(bf16(x) @ a.astype(np.float64)) @ b.astype(np.float64))


def entry(L, p, anchor, s_prev):
    """Workspace entry of pass p (1..): anchor + gs*(s_hat - anchor) + gm*rms_match(delta, anchor). States are true (flushed)."""
    hc, d = L["hc"], L["n_embd"]
    T = anchor.shape[0]
    ns = norm(s_prev, L["norm_s"].reshape(hc, d))
    na = norm(anchor, L["norm_a"].reshape(hc, d))
    s_hat = rms_match(ns, anchor)
    delta = lowrank(np.concatenate([ns.reshape(T, -1), na.reshape(T, -1)], axis=1), L["entry_a"], L["entry_b"]).reshape(T, hc, d)
    delta = rms_match(delta, anchor)
    gs, gm = L["gs"][p - 1].reshape(hc, d), L["gm"][p - 1].reshape(hc, d)
    return anchor + gs * (s_hat - anchor) + gm * delta


def mixer(L, p, lid, x, s_prev):
    """Cross-pass mixer at layer lid, pass p: opd*x + gamma*rms_match(lowrank(norm(s_prev)), x)."""
    hc, d = L["hc"], L["n_embd"]
    T = x.shape[0]
    m = L["mixers"][lid]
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


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    fx = sub.add_parser("fixture", help="write the GPU parity fixture for an engine loop file")
    fx.add_argument("engine_file")
    fx.add_argument("out")
    ck = sub.add_parser("check", help="reference vs a direct transcription of loop.py on a sidecar directory")
    ck.add_argument("sidecar_dir")
    ck.add_argument("depth", type=int)
    a = ap.parse_args(argv)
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
