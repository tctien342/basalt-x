"""Looped-Qwen4 loop weights: the published MLX sidecar to the engine's loop file (`.bsltloop`).

The sidecar is a pair `loop_adapter_mlx.json` + `loop_adapter_mlx.safetensors` (netprojects/Looped-Qwen4, MLX
`default_t2` / `default_t3`; the weights are Jason Titus's, MIT). It is read as data (header, JSON, raw tensors; no code)
and checked against the one geometry the engine runs: core layers [12, 28), 4 hyper-connection streams, width 2048,
cross-pass mixers at layers 15/19/23/27, `rms_match` entry and mixer deltas, the core's exit state as the mixer source, no
LoRA pairs. Anything else is refused with a ValueError naming the reason.

The engine file holds the values the graph uses directly (layout in the order written; every array 64-byte aligned from
the start of the file, zero padded; little-endian):

    char magic[8] = "BSLTLOOP"; u32 version = 1; u32 passes; u32 core_start; u32 core_end; u32 hc; u32 n_embd;
    u32 rank_entry; u32 rank_mix; u32 n_mixers; u32 mixer_layer[n_mixers]; f32 omega; u32 reserved[3] = 0
    norm_s f32[hc*n_embd] = 1 + norm_s.weight      norm_a f32[hc*n_embd] = 1 + norm_a.weight
    entry_a bf16[2*hc*n_embd][rank_entry]          entry_b bf16[rank_entry][hc*n_embd]
    gs f32[passes-1][hc*n_embd] (gs_tanh)          gm f32[passes-1][hc*n_embd] (gm_tanh)
    per mixer, in mixer_layer order: norm f32[hc*n_embd] = 1 + norm.weight; mix_a bf16[hc*n_embd][rank_mix];
        mix_b bf16[rank_mix][hc*n_embd]; gamma f32[passes-1][hc*n_embd] (gamma_tanh);
        opd f32[passes-1][hc*n_embd] (one_plus_dkappa_tanh)
    u64 file size, directly after the last array (the file's last 8 bytes)

A state is stream-major: `hc*n_embd` is 4 rows of 2048. The published folded gate copies (`*_tanh`) are used as stored;
the raw copies are not read. `omega` is the LoopCD default for the pass count (the publisher's: 0.20 at 2 passes, 0.15 at
3; the GGUF's `loop.info` stores the same).

VERSION 2 (Looped Qwen3.8-Flash-Next, the v3 `gated_workspace` checkpoint `ckpt_final.safetensors` + its json; `fn_engine_file`)
has the same header fields and array order, with the FN geometry and one more header word:

    version = 2; core 16..32; hc 4; n_embd 2560; rank_entry = rank_mix = 128; n_mixers 16; mixer_layer[16] = 16..31;
    omega (loop_cd_omega of the json, 0.0: a non-zero one is refused); reserved[0] = semantics = 2, reserved[2] = 0
    reserved[1] = 1 above 2 passes: gs, gm, gamma and opd hold the rows of every depth T = 2..passes one after another (pass p of T: row
        (T-1)(T-2)/2 + p - 1), so that one engine runs replies of any of them; the folds differ by depth, the matrices and norms do not

`semantics` 2 is the reference's `HCPreFoldedWorkspaceEntry` / `HCPreFoldedCrossPassMixer` (layers.py), all math in FP32:
    norms: GroupedStandardRMSNorm, per stream row v / sqrt(mean(v*v) + 1e-6) * weight, the weight AS STORED in the file
        (the checkpoint's norm weights are ~1.0, 0.95..1.03, so the reference multiplies by the weight: it is not `1 + weight`)
    entry (pass p >= 1):  ns = norm_s(s_prev); na = norm_a(anchor); s_hat = ns * rms_stream(anchor)   (no division by rms(ns))
        delta = (cat[ns, na] @ A) @ B                                                                  (no rms_match)
        out = anchor + gs * (s_hat - anchor) + gm * delta
    mixer i (before core layer 16 + i, pass p >= 1):  u = norm(m_prev); delta = (u @ A) @ B; out = opd * x + gamma * delta
        m_prev = the previous pass's output (pass 0's core exit for p = 1), the same for all 16 mixers of a pass
    low-rank products: FP32 input, intermediate and output (no bf16 rounding); A and B are STORED as BF16 (VRAM) and widen exactly.
Pass p = 1..T-1 folds, as stage_from_ckpt does (p_idx = p - 1, rem_idx = T - 1 - p, each clamped to the checkpoint's slot count):
    gs = tanh(g_state_base + g_state_pass[p_idx] + g_state_rem[rem_idx])      gm = g_mix_base + g_mix_pass[p_idx] + g_mix_rem[rem_idx]
    gamma = gamma + gamma_pass[p_idx] + gamma_rem[rem_idx]                   opd = 1 + (delta_kappa + dkappa_pass[p_idx] + dkappa_rem[rem_idx])
    (float32, left to right; no tanh on gm, gamma, opd.) Arrays: norm_s, norm_a f32[hc*n]; entry_a bf16[2*hc*n][128] = entry_a^T,
    entry_b bf16[128][hc*n] = entry_b^T; gs, gm f32[T-1][hc*n]; per mixer (layer 16 + i): norm f32[hc*n], mix_a bf16[hc*n][128] = mix_a^T,
    mix_b bf16[128][hc*n] = mix_b^T, gamma, opd f32[T-1][hc*n]. 64-byte aligned, u64 size trailer, as version 1.

The loop's LoRA pairs (rank 16, alpha 32) are written as BSLTLORA files by `fn_lora_modules` / `fn_files`: `pass{p}` for p = 1..T-1, for
each lesser depth k `d{k}-pass{p}` (the same folded for T = k)
(the core layers' pairs at their PHYSICAL layer 16 + i with B_eff = B * (alpha/rank) * (1 + pass_delta[p_idx] + rem_delta[rem_idx])
per rank column, the reference's `fold_lora_pair`) and `coda` (layers 32 + j, B_eff = B * (alpha/rank)). The whole scale is in B_eff
(BF16, round to nearest even, exactly the reference's bf16 weights) and the file's `scale` field is 1.0. Kinds: q/k/v/o, in_proj_qkv/z/a/b,
out_proj, shared_expert gate/up/down and the router `mlp.gate` (kind 13); the GDN value heads are permuted as for a PEFT adapter.

RAPID (Adaptive-Looped-Qwen4, `rapid_engine_bytes`): the sidecar pair `loop_sidecar.json` (version 3, `loop_config`) +
`loop_sidecar.safetensors` (rapid-mlx, warm-started from the MLX sidecar above; the per-token exit by the hc syndrome is the
engine's --exp loop_exit, not in the file). Same geometry and maths as version 1, written as a VERSION 1 file, with these
differences in what is stored (reference: vllm PreFoldedFourStreamEntry / PreFoldedGroupedCrossPassMixer.load_from_ckpt):
    norms: the full weight (~1.0) AS STORED (the old sidecar stored the zero-centred w and the file held 1 + w; the vllm
        reference's own `1 + w` on these weights is cancelled by the rms_match that follows every norm, to <= 0.2% per channel)
    matrices: entry_a [128][2*hc*n], entry_b [hc*n][128], mix_a [128][hc*n], mix_b [hc*n][128] are transposed exactly (BF16 bits)
    gates, pass p = 1..T-1 (p_idx = p - 1, rem_idx = T - 1 - p, each clamped to min(slots - 1, max_trained_slot = T_max - 2)):
        gs = tanh(g_state_base + g_state_pass[p_idx] + g_state_rem[rem_idx])     gm = tanh(g_mix_base + g_mix_pass + g_mix_rem)
        gamma = tanh(gamma + gamma_pass + gamma_rem)                            opd = 1 + tanh(delta_kappa + dkappa_pass + dkappa_rem)
        (float32, summed left to right; tanh on all four because delta_rms_match is true)
    omega 0.0 (the json's loop_cd_omega; LoopCD with omega 0 is the identity)

The file is cached by the hash of its inputs, the pass count and CONVERTER_VERSION; a cached file is reused when its
header, size and trailer are intact.
"""
from __future__ import annotations

import hashlib
import json
import os
import struct
from pathlib import Path

import numpy as np

from serve.engine import lora

CONVERTER_VERSION = 2           # bump when the conversion changes: the cache key includes it
FORMAT_VERSION = 1              # the Qwen4 MLX sidecar's file
FN_FORMAT_VERSION = 2           # the Flash-Next v3 checkpoint's file
MAGIC = b"BSLTLOOP"
ALIGN = 64
HEADER_MAX = 64 << 20           # a safetensors header larger than this is refused unread

CORE_START, CORE_END = 12, 28
HC, N_EMBD = 4, 2048
RANK_ENTRY = RANK_MIX = 128
MIXER_LAYERS = (15, 19, 23, 27)
OMEGA = {2: 0.20, 3: 0.15}      # LoopCD defaults by pass count

# the sidecar's json: every key the engine's maths depends on, with the one value it supports
JSON_REQUIRED = {"core_start": CORE_START, "core_end": CORE_END, "hc_count": HC, "hidden_size": N_EMBD,
                 "mixer_source": "core_exit", "s_hat_mode": "rms_match", "delta_rms_match": True,
                 "sushi_compat": False, "loop_cd_ref": "first", "loop_cd_rms_mode": "per_stream"}

# Flash-Next (version 2)
FN_CORE_START, FN_CORE_END = 16, 32
FN_N_EMBD = 2560
FN_MIXER_LAYERS = tuple(range(FN_CORE_START, FN_CORE_END))
FN_MAX_PASSES = 8
FN_SEMANTICS = 2
FN_LORA_RANK = 16
FN_CODA_LAYERS = 8              # layers 32..39
FN_N_LAYERS, FN_ATTN_EVERY = 48, 4
FN_V_HEADS, FN_K_HEADS, FN_HEAD = 48, 16, 128
FN_Q_OUT, FN_KV_OUT, FN_O_IN = 12288, 512, 6144       # full attention: q (with its gate), k = v rows, o input
FN_EXPERTS, FN_SHARED = 512, 640                        # router rows, shared expert width
# the json's loop_config: every key the maths depends on, with the one value it supports (hc_count and hidden_size are
# absent from the first checkpoint's json; the ranks must be 16 where present)
FN_JSON_REQUIRED = {"core_start": FN_CORE_START, "core_end": FN_CORE_END, "mode": "gated_workspace", "mixer_rank": 128,
                    "entry_rank": 128, "lora_rank": FN_LORA_RANK, "coda_lora_layers": FN_CODA_LAYERS,
                    "per_pass_conditioning": True, "lora_moe_router": True}
FN_JSON_OPTIONAL = {"hc_count": HC, "hidden_size": FN_N_EMBD, "router_lora_rank": FN_LORA_RANK,
                    "coda_lora_rank": FN_LORA_RANK, "coda_router_lora_rank": FN_LORA_RANK}

# what each file version holds: core range, width, mixer layers, accepted pass counts
VERSIONS = {FORMAT_VERSION: (CORE_START, CORE_END, N_EMBD, MIXER_LAYERS),
            FN_FORMAT_VERSION: (FN_CORE_START, FN_CORE_END, FN_N_EMBD, FN_MIXER_LAYERS)}

DTYPES = {"F32": np.dtype("<f4"), "BF16": np.dtype("<u2")}


def _sidecar_spec(passes: int) -> dict[str, tuple[str, tuple[int, ...]]]:
    """The exact tensors of a sidecar for this pass count: name -> (dtype, shape)."""
    row = (HC, N_EMBD)
    spec = {"workspace_entry.norm_s.weight": ("F32", row), "workspace_entry.norm_a.weight": ("F32", row),
            "workspace_entry.entry_a_t": ("BF16", (2 * HC * N_EMBD, RANK_ENTRY)),
            "workspace_entry.entry_b_t": ("BF16", (RANK_ENTRY, HC * N_EMBD))}
    for m in MIXER_LAYERS:
        spec[f"mixer.{m}.norm.weight"] = ("F32", row)
        spec[f"mixer.{m}.mix_a_t"] = ("BF16", (HC * N_EMBD, RANK_MIX))
        spec[f"mixer.{m}.mix_b_t"] = ("BF16", (RANK_MIX, HC * N_EMBD))
    for p in range(1, passes):
        for k in ("gm", "gm_tanh", "gs_tanh"):
            spec[f"pass.{p}.workspace_entry.{k}"] = ("F32", row)
        for m in MIXER_LAYERS:
            for k in ("gamma", "gamma_tanh", "one_plus_dkappa", "one_plus_dkappa_tanh"):
                spec[f"pass.{p}.mixer.{m}.{k}"] = ("F32", row)
    return spec


def _read_safetensors(path: Path) -> dict[str, tuple[str, np.ndarray]]:
    """Every tensor of a .safetensors file as (dtype name, little-endian array of its raw type: f32, or BF16 as u16)."""
    with open(path, "rb") as f:
        raw = f.read(8)
        if len(raw) != 8:
            raise ValueError(f"{path.name}: not a safetensors file")
        (hlen,) = struct.unpack("<Q", raw)
        if hlen < 2 or hlen > HEADER_MAX:
            raise ValueError(f"{path.name}: bad header length")
        try:
            header = json.loads(f.read(hlen))
        except (UnicodeDecodeError, json.JSONDecodeError):
            raise ValueError(f"{path.name}: unreadable header") from None
        body = f.read()
    if not isinstance(header, dict):
        raise ValueError(f"{path.name}: unreadable header")
    header.pop("__metadata__", None)
    out, spans = {}, []
    for name, t in header.items():
        try:
            dtype, shape, (lo, hi) = t["dtype"], [int(x) for x in t["shape"]], t["data_offsets"]
            dt = DTYPES[dtype]
        except (KeyError, TypeError, ValueError):
            raise ValueError(f"{path.name}: {name}: unsupported dtype or entry") from None
        count = int(np.prod(shape))
        if min(shape, default=0) < 1 or not (0 <= lo <= hi <= len(body)) or hi - lo != dt.itemsize * count:
            raise ValueError(f"{path.name}: {name}: bad shape or offsets")
        spans.append((lo, hi))
        out[name] = (dtype, np.frombuffer(body, dtype=dt, count=count, offset=lo).reshape(shape))
    pos = 0
    for lo, hi in sorted(spans):
        if lo != pos:
            raise ValueError(f"{path.name}: tensor data is not contiguous")
        pos = hi
    if pos != len(body):
        raise ValueError(f"{path.name}: {len(body) - pos} trailing bytes after the tensor data")
    return out


def _bf16_f32(u: np.ndarray) -> np.ndarray:
    """BF16 bits as float32."""
    return (np.asarray(u).astype(np.uint32) << 16).view(np.float32).reshape(u.shape)


def _check_json(meta: object, depth: int) -> None:
    if not isinstance(meta, dict):
        raise ValueError("loop_adapter_mlx.json: not an object")
    if meta.get("num_passes") != depth:
        raise ValueError(f"sidecar has {meta.get('num_passes')!r} passes, {depth} requested")
    for key, want in JSON_REQUIRED.items():
        if meta.get(key) != want or type(meta.get(key)) is not type(want):
            raise ValueError(f"sidecar {key} is {meta.get(key)!r}, the engine runs {want!r}")
    if meta.get("mixer_layers") != list(MIXER_LAYERS):
        raise ValueError(f"sidecar mixer_layers is {meta.get('mixer_layers')!r}, the engine runs {list(MIXER_LAYERS)}")


def _arrays(src: Path, depth: int):
    """The checked sidecar's tensors: f32 arrays, BF16 ones as their raw u16 bits."""
    if depth not in OMEGA:
        raise ValueError(f"depth {depth}: the published loops are 2 and 3 passes")
    try:
        meta = json.loads((src / "loop_adapter_mlx.json").read_text())
    except (OSError, ValueError) as e:
        raise ValueError(f"loop_adapter_mlx.json: {e}") from None
    _check_json(meta, depth)
    t = _read_safetensors(src / "loop_adapter_mlx.safetensors")
    lora = sorted(k for k in t if k.endswith((".a_t", ".b_t")) and "layers." in k)
    if lora:
        raise ValueError(f"sidecar has {len(lora)} LoRA tensors ({lora[0]}...); only zero-LoRA sidecars are supported")
    spec = _sidecar_spec(depth)
    missing, extra = sorted(set(spec) - set(t)), sorted(set(t) - set(spec))
    if missing:
        raise ValueError(f"sidecar is missing tensor {missing[0]} ({len(missing)} missing)")
    if extra:
        raise ValueError(f"sidecar has unexpected tensor {extra[0]} ({len(extra)} unexpected)")
    out = {}
    for name, (dtype, shape) in spec.items():
        got_dtype, a = t[name]
        if got_dtype != dtype or tuple(a.shape) != shape:
            raise ValueError(f"sidecar tensor {name} is {got_dtype}{list(a.shape)}, expected {dtype}{list(shape)}")
        f = _bf16_f32(a) if dtype == "BF16" else a.astype(np.float32)
        if not np.isfinite(f).all():
            raise ValueError(f"sidecar tensor {name} has non-finite values")
        out[name] = a if dtype == "BF16" else f
    return out


# ---- the engine file ----

def _layout(passes: int, mixers: tuple[int, ...] = MIXER_LAYERS, n_embd: int = N_EMBD, every_depth: bool = False):
    """The arrays of the engine file in order: (key, dtype, shape); mixer arrays are keyed (layer, name)."""
    hd, g = HC * n_embd, passes * (passes - 1) // 2 if every_depth else passes - 1
    seq = [("norm_s", "f4", (hd,)), ("norm_a", "f4", (hd,)), ("entry_a", "bf16", (2 * hd, RANK_ENTRY)),
           ("entry_b", "bf16", (RANK_ENTRY, hd)), ("gs", "f4", (g, hd)), ("gm", "f4", (g, hd))]
    for m in mixers:
        seq += [((m, "norm"), "f4", (hd,)), ((m, "mix_a"), "bf16", (hd, RANK_MIX)), ((m, "mix_b"), "bf16", (RANK_MIX, hd)),
                ((m, "gamma"), "f4", (g, hd)), ((m, "opd"), "f4", (g, hd))]
    return seq


def _header(passes: int, omega: float, version: int = FORMAT_VERSION) -> bytes:
    c0, c1, n_embd, mixers = VERSIONS[version]
    n = len(mixers)
    fn = version == FN_FORMAT_VERSION
    reserved = (FN_SEMANTICS if fn else 0, int(fn and passes > 2), 0)
    return (MAGIC + struct.pack("<9I", version, passes, c0, c1, HC, n_embd, RANK_ENTRY, RANK_MIX, n)
            + struct.pack(f"<{n}I", *mixers) + struct.pack("<f3I", omega, *reserved))


def _pad(buf: bytearray) -> None:
    buf.extend(b"\0" * (-len(buf) % ALIGN))


def _write(head: bytes, data: dict, layout) -> bytes:
    buf = bytearray(head)
    for key, kind, shape in layout:
        _pad(buf)
        a = data[key]
        if tuple(a.shape) != shape:
            raise ValueError(f"internal: {key} is {a.shape}, layout wants {shape}")
        buf += np.ascontiguousarray(a, dtype="<f4" if kind == "f4" else "<u2").tobytes()
    buf += struct.pack("<Q", len(buf) + 8)
    return bytes(buf)


def engine_bytes(sidecar: dict[str, np.ndarray], passes: int) -> bytes:
    """The engine's loop file for a checked sidecar (`_arrays`)."""
    g = range(1, passes)
    data = {"norm_s": 1.0 + sidecar["workspace_entry.norm_s.weight"].reshape(-1),
            "norm_a": 1.0 + sidecar["workspace_entry.norm_a.weight"].reshape(-1),
            "entry_a": sidecar["workspace_entry.entry_a_t"], "entry_b": sidecar["workspace_entry.entry_b_t"],
            "gs": np.stack([sidecar[f"pass.{p}.workspace_entry.gs_tanh"].reshape(-1) for p in g]),
            "gm": np.stack([sidecar[f"pass.{p}.workspace_entry.gm_tanh"].reshape(-1) for p in g])}
    for m in MIXER_LAYERS:
        data[(m, "norm")] = 1.0 + sidecar[f"mixer.{m}.norm.weight"].reshape(-1)
        data[(m, "mix_a")], data[(m, "mix_b")] = sidecar[f"mixer.{m}.mix_a_t"], sidecar[f"mixer.{m}.mix_b_t"]
        data[(m, "gamma")] = np.stack([sidecar[f"pass.{p}.mixer.{m}.gamma_tanh"].reshape(-1) for p in g])
        data[(m, "opd")] = np.stack([sidecar[f"pass.{p}.mixer.{m}.one_plus_dkappa_tanh"].reshape(-1) for p in g])
    return _write(_header(passes, OMEGA[passes]), data, _layout(passes))


def read_engine_file(path, depth: int | None = None) -> dict:
    """The engine file (version 1 or 2) as data, of a file of every depth the gates of `depth` (None: its passes, and always
    `passes` in the result): header fields, `omega`, `version`, `semantics` (1 for version 1) and float32
    arrays (BF16 widened exactly) shaped as laid out: norm_s, norm_a [hc*n_embd]; entry_a [2*hc*n_embd, rank],
    entry_b [rank, hc*n_embd]; gs, gm [passes-1, hc*n_embd]; mixers: {layer: {norm, mix_a, mix_b, gamma, opd}}.
    ValueError for anything malformed."""
    raw = Path(path).read_bytes()
    name = Path(path).name
    n_fixed = 8 + 9 * 4
    if len(raw) < n_fixed + 8 or raw[:8] != MAGIC:
        raise ValueError(f"{name}: not a loop file")
    version, passes, c0, c1, hc, n_embd, r_entry, r_mix, n_mix = struct.unpack_from("<9I", raw, 8)
    if version not in VERSIONS:
        raise ValueError(f"{name}: loop file version {version}")
    want_c0, want_c1, want_n, want_mixers = VERSIONS[version]
    fn = version == FN_FORMAT_VERSION
    if (c0, c1, hc, n_embd, r_entry, r_mix) != (want_c0, want_c1, HC, want_n, RANK_ENTRY, RANK_MIX) \
            or not (2 <= passes <= FN_MAX_PASSES if fn else passes in OMEGA):
        raise ValueError(f"{name}: unsupported geometry")
    if n_mix != len(want_mixers) or len(raw) < n_fixed + 4 * n_mix + 16 + 8:
        raise ValueError(f"{name}: {n_mix} mixers")
    mixers = struct.unpack_from(f"<{n_mix}I", raw, n_fixed)
    omega, *reserved = struct.unpack_from("<f3I", raw, n_fixed + 4 * n_mix)
    every = fn and reserved[1] == 1
    if mixers != want_mixers or reserved != [FN_SEMANTICS if fn else 0, int(every), 0]:
        raise ValueError(f"{name}: unsupported mixer set or semantics")
    depth = passes if depth is None else depth
    if depth != passes and not (every and 2 <= depth < passes):
        raise ValueError(f"{name}: no gates of {depth} passes")
    rows = slice((depth - 1) * (depth - 2) // 2, depth * (depth - 1) // 2) if every else slice(None)
    if struct.unpack_from("<Q", raw, len(raw) - 8)[0] != len(raw):
        raise ValueError(f"{name}: size check failed (truncated or padded)")
    out: dict = {"version": version, "semantics": FN_SEMANTICS if fn else 1, "passes": depth, "core_start": c0, "core_end": c1,
                 "hc": hc, "n_embd": n_embd, "rank_entry": r_entry, "rank_mix": r_mix, "mixer_layers": list(mixers),
                 "omega": omega, "mixers": {}}
    pos = n_fixed + 4 * n_mix + 16
    for key, kind, shape in _layout(passes, mixers, n_embd, every):
        pos += -pos % ALIGN
        n = int(np.prod(shape))
        size = n * (4 if kind == "f4" else 2)
        if pos + size > len(raw) - 8:
            raise ValueError(f"{name}: file ends inside an array")
        a = np.frombuffer(raw, dtype="<f4" if kind == "f4" else "<u2", count=n, offset=pos).reshape(shape)
        a = a.copy() if kind == "f4" else _bf16_f32(a)
        if (key[1] if isinstance(key, tuple) else key) in ("gs", "gm", "gamma", "opd"):
            a = a[rows]
        if isinstance(key, tuple):
            out["mixers"].setdefault(key[0], {})[key[1]] = a
        else:
            out[key] = a
        pos += size
    if pos != len(raw) - 8:
        raise ValueError(f"{name}: {len(raw) - 8 - pos} unread bytes")
    return out


def _intact(path: Path, header: bytes) -> bool:
    try:
        size = path.stat().st_size
        with open(path, "rb") as f:
            head = f.read(len(header))
            f.seek(size - 8)
            (total,) = struct.unpack("<Q", f.read(8))
        return head == header and total == size
    except (OSError, struct.error):
        return False


def engine_file(src_dir: str, depth: int, cache_dir: str) -> str:
    """The engine's loop file for the sidecar in `src_dir` at `depth` passes, converted once under `cache_dir/loop/` and
    named by the hash of its inputs; returns its path. ValueError (naming the reason) for a sidecar the engine cannot run."""
    src = Path(src_dir)
    if depth not in OMEGA:
        raise ValueError(f"depth {depth}: the published loops are 2 and 3 passes")
    h = hashlib.sha256(f"{CONVERTER_VERSION}|{depth}|{OMEGA[depth]!r}|".encode())
    for part in ("loop_adapter_mlx.json", "loop_adapter_mlx.safetensors"):
        try:
            with open(src / part, "rb") as f:
                for chunk in iter(lambda: f.read(1 << 22), b""):
                    h.update(chunk)
        except OSError as e:
            raise ValueError(f"loop sidecar {part}: {e}") from None
    out = Path(cache_dir) / "loop" / f"loop-t{depth}-{h.hexdigest()[:24]}.bsltloop"
    if _intact(out, _header(depth, OMEGA[depth])):
        return str(out)
    data = engine_bytes(_arrays(src, depth), depth)
    out.parent.mkdir(parents=True, exist_ok=True)
    tmp = out.with_suffix(out.suffix + f".{os.getpid()}.tmp")
    tmp.write_bytes(data)
    os.replace(tmp, out)
    return str(out)


# ---- RAPID: the Adaptive-Looped-Qwen4 sidecar (loop_sidecar.json + loop_sidecar.safetensors), written as version 1 ----

RAPID_JSON = "loop_sidecar.json"
RAPID_TENSORS = "loop_sidecar.safetensors"
# the json's loop_config: every key the maths depends on, with the one value it supports
RAPID_JSON_REQUIRED = {"mode": "gated_workspace", "core_start": CORE_START, "core_end": CORE_END, "hc_count": HC,
                       "hidden_size": N_EMBD, "entry_rank": RANK_ENTRY, "mixer_rank": RANK_MIX, "lora_rank": 0,
                       "coda_lora_rank": 0, "coda_lora_layers": 0, "per_pass_conditioning": True, "delta_rms_match": True,
                       "loop_cd_omega": 0.0, "loop_cd_ref": "first", "loop_cd_rms_mode": "per_stream",
                       "mixer_source": "core_exit", "s_hat_mode": "rms_match"}


def is_rapid(src_dir) -> bool:
    """Whether `src_dir` holds an Adaptive-Looped sidecar (its json)."""
    return (Path(src_dir) / RAPID_JSON).is_file()


def _rapid_json(src: Path, passes: int) -> int:
    """The checked json; returns T_max (the trained pass count)."""
    try:
        meta = json.loads((src / RAPID_JSON).read_text())
    except (OSError, ValueError) as e:
        raise ValueError(f"{RAPID_JSON}: {e}") from None
    cfg = meta.get("loop_config") if isinstance(meta, dict) else None
    if not isinstance(cfg, dict) or meta.get("version") != 3:
        raise ValueError(f"{RAPID_JSON}: not a version 3 sidecar with a loop_config")
    for key, want in RAPID_JSON_REQUIRED.items():
        if cfg.get(key) != want or type(cfg.get(key)) is not type(want):
            raise ValueError(f"sidecar {key} is {cfg.get(key)!r}, the engine runs {want!r}")
    if cfg.get("mixer_layers") != list(MIXER_LAYERS):
        raise ValueError(f"sidecar mixer_layers is {cfg.get('mixer_layers')!r}, the engine runs {list(MIXER_LAYERS)}")
    t_max = meta.get("T_max")
    if type(t_max) is not int or t_max not in OMEGA or not 2 <= passes <= t_max:
        raise ValueError(f"sidecar T_max {t_max!r}: {passes} passes requested (2..T_max, T_max 2 or 3)")
    return t_max


def _rapid_spec(slots: int) -> dict[str, tuple[str, tuple[int, ...]]]:
    """The exact tensors of an Adaptive-Looped sidecar with `slots` per-pass rows: name -> (dtype, shape)."""
    row, hd = (HC, N_EMBD), HC * N_EMBD
    ws = "workspace_entry."
    spec = {ws + "norm_s.weight": ("F32", row), ws + "norm_a.weight": ("F32", row),
            ws + "entry_a": ("BF16", (RANK_ENTRY, 2 * hd)), ws + "entry_b": ("BF16", (hd, RANK_ENTRY))}
    for g in ("g_state", "g_mix"):
        spec.update({f"{ws}{g}_base": ("F32", row), f"{ws}{g}_pass": ("F32", (slots, *row)), f"{ws}{g}_rem": ("F32", (slots, *row))})
    for m in MIXER_LAYERS:
        q = f"cross_pass_mixers.{m}."
        spec.update({q + "norm.weight": ("F32", row), q + "mix_a": ("BF16", (RANK_MIX, hd)), q + "mix_b": ("BF16", (hd, RANK_MIX))})
        for g, gp, gr in (("gamma", "gamma_pass", "gamma_rem"), ("delta_kappa", "dkappa_pass", "dkappa_rem")):
            spec.update({q + g: ("F32", row), q + gp: ("F32", (slots, *row)), q + gr: ("F32", (slots, *row))})
    return spec


def _rapid_arrays(src: Path) -> dict[str, np.ndarray]:
    """The checked sidecar's tensors: f32 arrays, BF16 ones as their raw u16 bits."""
    t = _read_safetensors(src / RAPID_TENSORS)
    try:
        slots = int(t["workspace_entry.g_state_pass"][1].shape[0])
    except KeyError:
        raise ValueError(f"{RAPID_TENSORS}: no workspace_entry.g_state_pass") from None
    spec = _rapid_spec(slots)
    missing, extra = sorted(set(spec) - set(t)), sorted(set(t) - set(spec))
    if missing:
        raise ValueError(f"sidecar is missing tensor {missing[0]} ({len(missing)} missing)")
    if extra:
        raise ValueError(f"sidecar has unexpected tensor {extra[0]} ({len(extra)} unexpected)")
    out = {}
    for name, (dtype, shape) in spec.items():
        got_dtype, a = t[name]
        if got_dtype != dtype or tuple(a.shape) != shape:
            raise ValueError(f"sidecar tensor {name} is {got_dtype}{list(a.shape)}, expected {dtype}{list(shape)}")
        if not np.isfinite(_bf16_f32(a) if dtype == "BF16" else a).all():
            raise ValueError(f"sidecar tensor {name} has non-finite values")
        out[name] = a
    return out


def rapid_fold(t: dict[str, np.ndarray], passes: int, t_max: int) -> dict:
    """The folded gates of passes 1..T-1 (load_from_ckpt, float32, summed left to right, then tanh): gs, gm [T-1, hc*n] and per
    mixer layer gamma and opd (= 1 + tanh(delta_kappa total))."""
    f = np.float32
    ws = "workspace_entry."
    slots = t[ws + "g_state_pass"].shape[0]
    cap = min(slots - 1, t_max - 2)

    def fold(base, per_pass, rem, pi, ri):
        return np.tanh(t[base].astype(f) + t[per_pass][pi].astype(f) + t[rem][ri].astype(f)).reshape(-1)

    gs, gm = [], []
    mix = {m: {"gamma": [], "opd": []} for m in MIXER_LAYERS}
    for p in range(1, passes):
        pi, ri = max(0, min(p - 1, cap)), max(0, min(passes - 1 - p, cap))
        gs.append(fold(ws + "g_state_base", ws + "g_state_pass", ws + "g_state_rem", pi, ri))
        gm.append(fold(ws + "g_mix_base", ws + "g_mix_pass", ws + "g_mix_rem", pi, ri))
        for m in MIXER_LAYERS:
            q = f"cross_pass_mixers.{m}."
            mix[m]["gamma"].append(fold(q + "gamma", q + "gamma_pass", q + "gamma_rem", pi, ri))
            mix[m]["opd"].append(f(1.0) + fold(q + "delta_kappa", q + "dkappa_pass", q + "dkappa_rem", pi, ri))
    return {"gs": np.stack(gs), "gm": np.stack(gm),
            "mixers": {m: {k: np.stack(v) for k, v in d.items()} for m, d in mix.items()}}


def rapid_engine_bytes(t: dict[str, np.ndarray], passes: int, t_max: int) -> bytes:
    """The version 1 loop file for a checked Adaptive-Looped sidecar (`_rapid_arrays`)."""
    folded = rapid_fold(t, passes, t_max)
    ws = "workspace_entry."
    data = {"norm_s": t[ws + "norm_s.weight"].reshape(-1), "norm_a": t[ws + "norm_a.weight"].reshape(-1),
            "entry_a": t[ws + "entry_a"].T, "entry_b": t[ws + "entry_b"].T, "gs": folded["gs"], "gm": folded["gm"]}
    for m in MIXER_LAYERS:
        q = f"cross_pass_mixers.{m}."
        data[(m, "norm")] = t[q + "norm.weight"].reshape(-1)
        data[(m, "mix_a")], data[(m, "mix_b")] = t[q + "mix_a"].T, t[q + "mix_b"].T
        data[(m, "gamma")], data[(m, "opd")] = folded["mixers"][m]["gamma"], folded["mixers"][m]["opd"]
    return _write(_header(passes, 0.0), data, _layout(passes))


def rapid_engine_file(src_dir: str, depth: int, cache_dir: str) -> str:
    """The engine's loop file for the Adaptive-Looped sidecar in `src_dir` at `depth` passes, converted once under
    `cache_dir/loop/` and named by the hash of its inputs; returns its path. ValueError for a sidecar the engine cannot run."""
    src = Path(src_dir)
    t_max = _rapid_json(src, depth)
    h = hashlib.sha256(f"{CONVERTER_VERSION}|rapid|{depth}|".encode())
    for part in (RAPID_JSON, RAPID_TENSORS):
        try:
            with open(src / part, "rb") as f:
                for chunk in iter(lambda: f.read(1 << 22), b""):
                    h.update(chunk)
        except OSError as e:
            raise ValueError(f"loop sidecar {part}: {e}") from None
    out = Path(cache_dir) / "loop" / f"loop-rapid-t{depth}-{h.hexdigest()[:24]}.bsltloop"
    if _intact(out, _header(depth, 0.0)):
        return str(out)
    data = rapid_engine_bytes(_rapid_arrays(src), depth, t_max)
    out.parent.mkdir(parents=True, exist_ok=True)
    tmp = out.with_suffix(out.suffix + f".{os.getpid()}.tmp")
    tmp.write_bytes(data)
    os.replace(tmp, out)
    return str(out)


# ---- Flash-Next, version 2: the v3 `gated_workspace` checkpoint ----

def _fn_json(path: Path, passes: int) -> tuple[float, float]:
    """The checkpoint json's `loop_config` checked against the one geometry the engine runs; returns (lora_alpha, omega)."""
    try:
        meta = json.loads(path.read_text())
        cfg = meta["loop_config"]
    except (OSError, ValueError, KeyError, TypeError) as e:
        raise ValueError(f"{path.name}: {e!r}") from None
    if not isinstance(cfg, dict) or meta.get("version") != 3:
        raise ValueError(f"{path.name}: not a version 3 loop checkpoint")
    for key, want in FN_JSON_REQUIRED.items():
        if cfg.get(key) != want or type(cfg.get(key)) is not type(want):
            raise ValueError(f"{path.name}: loop_config.{key} is {cfg.get(key)!r}, the engine runs {want!r}")
    for key, want in FN_JSON_OPTIONAL.items():
        if key in cfg and (cfg[key] != want or type(cfg[key]) is not type(want)):
            raise ValueError(f"{path.name}: loop_config.{key} is {cfg[key]!r}, the engine runs {want!r}")
    alpha, omega = cfg.get("lora_alpha"), cfg.get("loop_cd_omega", 0.0)
    if isinstance(alpha, bool) or not isinstance(alpha, (int, float)) or not alpha > 0:
        raise ValueError(f"{path.name}: loop_config.lora_alpha is {alpha!r}")
    if isinstance(omega, bool) or not isinstance(omega, (int, float)) or omega != 0:
        raise ValueError(f"{path.name}: loop_config.loop_cd_omega is {omega!r}; only 0 (no LoopCD) is implemented")
    top = cfg.get("max_passes")
    if isinstance(top, int) and not isinstance(top, bool) and passes > top:
        raise ValueError(f"{path.name}: {passes} passes, the checkpoint is trained for at most {top}")
    return float(alpha), float(omega)


def _fn_module_dims(layer: int) -> dict[str, tuple[str, int, int]]:
    """The LoRA targets of one FN layer: path -> (the engine's module kind, input width, output width)."""
    n, vh = FN_N_EMBD, FN_V_HEADS * FN_HEAD
    if layer % FN_ATTN_EVERY == FN_ATTN_EVERY - 1:
        att = {"self_attn.q_proj": ("q_proj", n, FN_Q_OUT), "self_attn.k_proj": ("k_proj", n, FN_KV_OUT),
               "self_attn.v_proj": ("v_proj", n, FN_KV_OUT), "self_attn.o_proj": ("o_proj", FN_O_IN, n)}
    else:
        att = {"linear_attn.in_proj_qkv": ("in_proj_qkv", n, 2 * FN_K_HEADS * FN_HEAD + vh),
               "linear_attn.in_proj_z": ("in_proj_z", n, vh), "linear_attn.in_proj_a": ("in_proj_a", n, FN_V_HEADS),
               "linear_attn.in_proj_b": ("in_proj_b", n, FN_V_HEADS), "linear_attn.out_proj": ("out_proj", vh, n)}
    return {**att, "mlp.gate": ("router", n, FN_EXPERTS),
            "mlp.shared_expert.gate_proj": ("shared_expert.gate_proj", n, FN_SHARED),
            "mlp.shared_expert.up_proj": ("shared_expert.up_proj", n, FN_SHARED),
            "mlp.shared_expert.down_proj": ("shared_expert.down_proj", FN_SHARED, n)}


def _fn_spec(slots: int) -> dict[str, tuple[int, ...]]:
    """The exact tensors of a v3 checkpoint (without its dflash_bridges): name -> shape, all F32."""
    hd, r = HC * FN_N_EMBD, FN_LORA_RANK
    spec = {"workspace_entry.norm_s.weight": (hd,), "workspace_entry.norm_a.weight": (hd,),
            "workspace_entry.entry_a": (RANK_ENTRY, 2 * hd), "workspace_entry.entry_b": (hd, RANK_ENTRY)}
    for k in ("g_state", "g_mix"):
        spec[f"workspace_entry.{k}_base"] = (hd,)
        spec[f"workspace_entry.{k}_pass"] = spec[f"workspace_entry.{k}_rem"] = (slots, hd)
    for i in range(FN_CORE_END - FN_CORE_START):
        pfx = f"core_steps.{i}.mixer."
        spec.update({pfx + "norm.weight": (hd,), pfx + "mix_a": (RANK_MIX, hd), pfx + "mix_b": (hd, RANK_MIX),
                     pfx + "gamma": (hd,), pfx + "delta_kappa": (hd,)})
        for k in ("gamma_pass", "gamma_rem", "dkappa_pass", "dkappa_rem"):
            spec[pfx + k] = (slots, hd)
        for path, (_, n_in, n_out) in _fn_module_dims(FN_CORE_START + i).items():
            q = f"core_steps.{i}.layer.{path}."
            spec.update({q + "lora_a": (r, n_in), q + "lora_b": (n_out, r), q + "pass_delta": (slots, r), q + "rem_delta": (slots, r)})
    for j in range(FN_CODA_LAYERS):
        for path, (_, n_in, n_out) in _fn_module_dims(FN_CORE_END + j).items():
            spec.update({f"coda.{j}.{path}.lora_a": (r, n_in), f"coda.{j}.{path}.lora_b": (n_out, r)})
    return spec


def _fn_arrays(src: Path) -> dict[str, np.ndarray]:
    """The checked checkpoint's tensors as float32 (its dflash_bridges are not read into the result)."""
    t = _read_safetensors(src)
    t = {k: v for k, v in t.items() if not k.startswith("dflash_bridges.")}
    try:
        slots = t["workspace_entry.g_state_pass"][1].shape[0]
    except KeyError:
        raise ValueError(f"{src.name}: no workspace_entry.g_state_pass") from None
    spec = _fn_spec(slots)
    missing, extra = sorted(set(spec) - set(t)), sorted(set(t) - set(spec))
    if missing:
        raise ValueError(f"{src.name}: missing tensor {missing[0]} ({len(missing)} missing)")
    if extra:
        raise ValueError(f"{src.name}: unexpected tensor {extra[0]} ({len(extra)} unexpected)")
    out = {}
    for name, shape in spec.items():
        dtype, a = t[name]
        if dtype != "F32" or tuple(a.shape) != shape:
            raise ValueError(f"{src.name}: tensor {name} is {dtype}{list(a.shape)}, expected F32{list(shape)}")
        if not np.isfinite(a).all():
            raise ValueError(f"{src.name}: tensor {name} has non-finite values")
        out[name] = a
    return out


def _clamp_slot(idx: int, n_slots: int) -> int:
    """The reference's `_clamp_slot` (no max_slot): a pass or remaining-pass index past the checkpoint's rows uses the last."""
    return max(0, min(int(idx), n_slots - 1))


def fn_fold(t: dict[str, np.ndarray], passes: int) -> dict:
    """The folded gates of passes 1..T-1 (stage_from_ckpt, float32, summed left to right): gs [T-1, hc*n] (tanh), gm, and per
    mixer layer gamma, opd (= 1 + delta_kappa total). No tanh on gm, gamma or opd."""
    f = np.float32
    ws = "workspace_entry."
    slots = t[ws + "g_state_pass"].shape[0]
    gs, gm = [], []
    mix = {m: {"gamma": [], "opd": []} for m in FN_MIXER_LAYERS}
    for p in range(1, passes):
        pi, ri = _clamp_slot(p - 1, slots), _clamp_slot(passes - 1 - p, slots)
        gs.append(np.tanh(t[ws + "g_state_base"].astype(f) + t[ws + "g_state_pass"][pi].astype(f) + t[ws + "g_state_rem"][ri].astype(f)))
        gm.append(t[ws + "g_mix_base"].astype(f) + t[ws + "g_mix_pass"][pi].astype(f) + t[ws + "g_mix_rem"][ri].astype(f))
        for i, m in enumerate(FN_MIXER_LAYERS):
            q = f"core_steps.{i}.mixer."
            mix[m]["gamma"].append(t[q + "gamma"].astype(f) + t[q + "gamma_pass"][pi].astype(f) + t[q + "gamma_rem"][ri].astype(f))
            dk = t[q + "delta_kappa"].astype(f) + t[q + "dkappa_pass"][pi].astype(f) + t[q + "dkappa_rem"][ri].astype(f)
            mix[m]["opd"].append(f(1.0) + dk)
    return {"gs": np.stack(gs), "gm": np.stack(gm),
            "mixers": {m: {k: np.stack(v) for k, v in d.items()} for m, d in mix.items()}}


def fn_engine_bytes(t: dict[str, np.ndarray], passes: int, omega: float = 0.0) -> bytes:
    """The version 2 loop file for a checked checkpoint (`_fn_arrays`)."""
    if not 2 <= passes <= FN_MAX_PASSES:
        raise ValueError(f"{passes} passes: 2..{FN_MAX_PASSES}")
    folds = [fn_fold(t, d) for d in range(2, passes + 1)]     # every depth's gates, one after another
    ws = "workspace_entry."
    data = {"norm_s": t[ws + "norm_s.weight"], "norm_a": t[ws + "norm_a.weight"],
            "entry_a": lora.to_bf16(t[ws + "entry_a"].T), "entry_b": lora.to_bf16(t[ws + "entry_b"].T),
            "gs": np.concatenate([f["gs"] for f in folds]), "gm": np.concatenate([f["gm"] for f in folds])}
    for i, m in enumerate(FN_MIXER_LAYERS):
        q = f"core_steps.{i}.mixer."
        data[(m, "norm")] = t[q + "norm.weight"]
        data[(m, "mix_a")], data[(m, "mix_b")] = lora.to_bf16(t[q + "mix_a"].T), lora.to_bf16(t[q + "mix_b"].T)
        for k in ("gamma", "opd"):
            data[(m, k)] = np.concatenate([f["mixers"][m][k] for f in folds])
    return _write(_header(passes, omega, FN_FORMAT_VERSION), data, _layout(passes, FN_MIXER_LAYERS, FN_N_EMBD, passes > 2))


def fn_lora_names(passes: int) -> dict[str, tuple[int, int]]:
    """The hidden adapters of an engine of at most `passes` passes, in the engine's order: {name: (depth, pass)}; the coda is pass 0."""
    return {**{f"pass{p}": (passes, p) for p in range(1, passes)},
            **{f"d{d}-pass{p}": (d, p) for d in range(2, passes) for p in range(1, d)}, "coda": (passes, 0)}


def _fn_geometry(geo: "lora.Geometry") -> None:
    want = (FN_N_EMBD, FN_N_LAYERS, FN_ATTN_EVERY, FN_V_HEADS, FN_K_HEADS, FN_HEAD)
    if (geo.n_embd, geo.n_layers, geo.attn_every, geo.v_heads, geo.k_heads, geo.head) != want:
        raise ValueError(f"the model is {geo.key()}; the loop LoRAs are for n_embd/layers/attn_every/v/k/head {want}")


def fn_lora_modules(t: dict[str, np.ndarray], passes: int, alpha: float, geo: "lora.Geometry") -> dict[str, list]:
    """The loop's LoRA pairs as engine modules, {name of `fn_lora_names`: [...]}, at physical layers.
    B carries the whole scale (alpha/rank, and for a pass 1 + pass_delta[p_idx] + rem_delta[rem_idx] per rank column, as
    fold_lora_pair); the module scale is 1.0. The GDN value heads are in the pack's order (lora.gdn_permute)."""
    _fn_geometry(geo)
    f = np.float32
    slots = t["workspace_entry.g_state_pass"].shape[0]
    scale = alpha / FN_LORA_RANK

    def module(path: str, layer: int, pfx: str, gate: np.ndarray | None) -> "lora.Module":
        kind = _fn_module_dims(layer)[path][0]
        a, b = t[f"{pfx}.{path}.lora_a"].astype(f), t[f"{pfx}.{path}.lora_b"].astype(f)
        g = np.ones(FN_LORA_RANK, dtype=f) if gate is None else gate(f"{pfx}.{path}")
        a, b = lora.gdn_permute(kind, a, b * (g * f(scale))[None, :], geo) if kind in lora.GDN_KINDS else (a, b * (g * f(scale))[None, :])
        return lora.Module(kind, layer, 1.0, a, b)

    def order(mods):
        return sorted(mods, key=lambda m: (m.layer, lora.LOOP_KIND[m.kind]))

    out = {}
    for name, (d, p) in fn_lora_names(passes).items():
        if p == 0:
            out[name] = order([module(path, FN_CORE_END + j, f"coda.{j}", None)
                               for j in range(FN_CODA_LAYERS) for path in _fn_module_dims(FN_CORE_END + j)])
            continue
        pi, ri = _clamp_slot(p - 1, slots), _clamp_slot(d - 1 - p, slots)
        gate = lambda base, pi=pi, ri=ri: f(1.0) + t[base + ".pass_delta"][pi].astype(f) + t[base + ".rem_delta"][ri].astype(f)  # noqa: E731
        out[name] = order([module(path, FN_CORE_START + i, f"core_steps.{i}.layer", gate)
                           for i in range(FN_CORE_END - FN_CORE_START) for path in _fn_module_dims(FN_CORE_START + i)])
    return out


def fn_files(ckpt: str, passes: int, geo: "lora.Geometry", cache_dir: str) -> tuple[str, dict[str, str]]:
    """The engine's files for the checkpoint `ckpt` (`.safetensors`, its json beside it) at up to `passes` passes, converted once
    under `cache_dir/loop/` and named by the hash of their inputs: the version 2 loop file, and one BSLTLORA file per name of
    `fn_lora_names`. Returns (loop file path, {name: lora file path}). ValueError (naming the reason) for a
    checkpoint the engine cannot run."""
    src = Path(ckpt)
    if not 2 <= passes <= FN_MAX_PASSES:
        raise ValueError(f"{passes} passes: 2..{FN_MAX_PASSES}")
    _fn_geometry(geo)
    js = src.with_suffix(".json")
    h = hashlib.sha256(f"{CONVERTER_VERSION}|fn|{passes}|{geo.key()}|{'every depth|' if passes > 2 else ''}".encode())
    for part in (js, src):
        try:
            with open(part, "rb") as f:
                for chunk in iter(lambda: f.read(1 << 22), b""):
                    h.update(chunk)
        except OSError as e:
            raise ValueError(f"loop checkpoint {part.name}: {e}") from None
    key = h.hexdigest()[:24]
    base = Path(cache_dir) / "loop"
    engine = base / f"loop-fn-t{passes}-{key}.bsltloop"
    loras = {name: base / f"lora-fn-t{passes}-{key}-{name}.bsltlora" for name in fn_lora_names(passes)}
    alpha, omega = _fn_json(js, passes)
    if _intact(engine, _header(passes, omega, FN_FORMAT_VERSION)) and all(p.is_file() for p in loras.values()):
        return str(engine), {k: str(v) for k, v in loras.items()}
    t = _fn_arrays(src)
    base.mkdir(parents=True, exist_ok=True)
    mods = fn_lora_modules(t, passes, alpha, geo)
    blobs = {engine: fn_engine_bytes(t, passes, omega), **{loras[k]: lora.lora_bytes(m) for k, m in mods.items()}}
    for path, data in blobs.items():
        tmp = path.with_suffix(path.suffix + f".{os.getpid()}.tmp")
        tmp.write_bytes(data)
        os.replace(tmp, path)
    return str(engine), {k: str(v) for k, v in loras.items()}
