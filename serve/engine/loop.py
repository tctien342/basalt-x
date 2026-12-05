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

CONVERTER_VERSION = 1           # bump when the conversion changes: the cache key includes it
FORMAT_VERSION = 1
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

def _layout(passes: int, mixers: tuple[int, ...] = MIXER_LAYERS):
    """The arrays of the engine file in order: (key, dtype, shape); mixer arrays are keyed (layer, name)."""
    hd, g = HC * N_EMBD, passes - 1
    seq = [("norm_s", "f4", (hd,)), ("norm_a", "f4", (hd,)), ("entry_a", "bf16", (2 * hd, RANK_ENTRY)),
           ("entry_b", "bf16", (RANK_ENTRY, hd)), ("gs", "f4", (g, hd)), ("gm", "f4", (g, hd))]
    for m in mixers:
        seq += [((m, "norm"), "f4", (hd,)), ((m, "mix_a"), "bf16", (hd, RANK_MIX)), ((m, "mix_b"), "bf16", (RANK_MIX, hd)),
                ((m, "gamma"), "f4", (g, hd)), ((m, "opd"), "f4", (g, hd))]
    return seq


def _header(passes: int, omega: float) -> bytes:
    n = len(MIXER_LAYERS)
    return (MAGIC + struct.pack("<9I", FORMAT_VERSION, passes, CORE_START, CORE_END, HC, N_EMBD, RANK_ENTRY, RANK_MIX, n)
            + struct.pack(f"<{n}I", *MIXER_LAYERS) + struct.pack("<f3I", omega, 0, 0, 0))


def _pad(buf: bytearray) -> None:
    buf.extend(b"\0" * (-len(buf) % ALIGN))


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
    buf = bytearray(_header(passes, OMEGA[passes]))
    for key, kind, shape in _layout(passes):
        _pad(buf)
        a = data[key]
        if tuple(a.shape) != shape:
            raise ValueError(f"internal: {key} is {a.shape}, layout wants {shape}")
        buf += np.ascontiguousarray(a, dtype="<f4" if kind == "f4" else "<u2").tobytes()
    buf += struct.pack("<Q", len(buf) + 8)
    return bytes(buf)


def read_engine_file(path) -> dict:
    """The engine file as data: header fields, `omega`, and float32 arrays (BF16 widened exactly) shaped as laid out:
    norm_s, norm_a [hc*n_embd]; entry_a [2*hc*n_embd, rank], entry_b [rank, hc*n_embd]; gs, gm [passes-1, hc*n_embd];
    mixers: {layer: {norm, mix_a, mix_b, gamma, opd}}. ValueError for anything malformed."""
    raw = Path(path).read_bytes()
    n_fixed = 8 + 9 * 4
    if len(raw) < n_fixed + 8 or raw[:8] != MAGIC:
        raise ValueError(f"{Path(path).name}: not a loop file")
    version, passes, c0, c1, hc, n_embd, r_entry, r_mix, n_mix = struct.unpack_from("<9I", raw, 8)
    if version != FORMAT_VERSION:
        raise ValueError(f"{Path(path).name}: loop file version {version}")
    if (c0, c1, hc, n_embd, r_entry, r_mix) != (CORE_START, CORE_END, HC, N_EMBD, RANK_ENTRY, RANK_MIX) or passes not in OMEGA:
        raise ValueError(f"{Path(path).name}: unsupported geometry")
    if n_mix != len(MIXER_LAYERS):
        raise ValueError(f"{Path(path).name}: {n_mix} mixers")
    mixers = struct.unpack_from(f"<{n_mix}I", raw, n_fixed)
    omega, *reserved = struct.unpack_from("<f3I", raw, n_fixed + 4 * n_mix)
    if mixers != MIXER_LAYERS or any(reserved):
        raise ValueError(f"{Path(path).name}: unsupported mixer set")
    if struct.unpack_from("<Q", raw, len(raw) - 8)[0] != len(raw):
        raise ValueError(f"{Path(path).name}: size check failed (truncated or padded)")
    out: dict = {"passes": passes, "core_start": c0, "core_end": c1, "hc": hc, "n_embd": n_embd, "rank_entry": r_entry,
                 "rank_mix": r_mix, "mixer_layers": list(mixers), "omega": omega, "mixers": {}}
    pos = n_fixed + 4 * n_mix + 16
    for key, kind, shape in _layout(passes, mixers):
        pos += -pos % ALIGN
        n = int(np.prod(shape))
        size = n * (4 if kind == "f4" else 2)
        if pos + size > len(raw) - 8:
            raise ValueError(f"{Path(path).name}: file ends inside an array")
        a = np.frombuffer(raw, dtype="<f4" if kind == "f4" else "<u2", count=n, offset=pos).reshape(shape)
        a = a.copy() if kind == "f4" else _bf16_f32(a)
        if isinstance(key, tuple):
            out["mixers"].setdefault(key[0], {})[key[1]] = a
        else:
            out[key] = a
        pos += size
    if pos != len(raw) - 8:
        raise ValueError(f"{Path(path).name}: {len(raw) - 8 - pos} unread bytes")
    return out


def _intact(path: Path, passes: int) -> bool:
    try:
        size = path.stat().st_size
        with open(path, "rb") as f:
            head = f.read(len(_header(passes, OMEGA[passes])))
            f.seek(size - 8)
            (total,) = struct.unpack("<Q", f.read(8))
        return head == _header(passes, OMEGA[passes]) and total == size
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
    if _intact(out, depth):
        return str(out)
    data = engine_bytes(_arrays(src, depth), depth)
    out.parent.mkdir(parents=True, exist_ok=True)
    tmp = out.with_suffix(out.suffix + f".{os.getpid()}.tmp")
    tmp.write_bytes(data)
    os.replace(tmp, out)
    return str(out)
