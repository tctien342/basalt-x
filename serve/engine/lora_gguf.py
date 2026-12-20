"""A GGUF LoRA adapter (llama.cpp's `convert_lora_to_gguf` output) as a PEFT directory the bridge converter accepts.

`convert(src, dest, geometry)` reads the GGUF as data (its own reader: header, metadata, tensor table, F32/F16/BF16 tensors; nothing is
executed and no `gguf` package is needed) and writes `dest/adapter_config.json` + `dest/adapter_model.safetensors` (F32), so that
`serve.engine.lora.peft_modules(dest, ...)` gives the same modules, and the same dense deltas, as the GGUF holds.

Naming (llama.cpp): `blk.N.attn_q.weight.lora_a` / `.lora_b`, `output.weight.lora_a`. A is ne [in, r] (numpy [r, in]) and B is ne [r, out]
(numpy [out, r]). The scale is `adapter.lora.alpha` / r, as llama.cpp applies it. `rslora=True` makes it alpha / sqrt(r) for a GGUF whose alpha was written raw;
the KoCocoa rsLoRA GGUF is not one: its weights carry the rsLoRA scale already (alpha = r), and `rslora=False` reproduces its PEFT twin to F16 rounding (3e-4).
A GGUF holds the GDN value heads in the GGUF order, which is the pack's order; the PEFT directory is in the checkpoint's order (as
`peft_modules` expects, and re-applies the pack order), so the value-head permutation is undone here. A tensor that does not map cleanly
(a norm, an expert, an embedding, mixed ranks, a missing alpha, another dtype) raises GgufError with the reason: that adapter is `testing`, not served.
"""
from __future__ import annotations

import json
import math
import os
import re
import struct
from pathlib import Path

import numpy as np

from serve.engine import lora as L

MAGIC = b"GGUF"
VT = {0: "<B", 1: "<b", 2: "<H", 3: "<h", 4: "<I", 5: "<i", 6: "<f", 7: "<?", 10: "<Q", 11: "<q", 12: "<d"}
STRING, ARRAY = 8, 9
GGML_TYPE = {0: ("F32", np.dtype("<f4")), 1: ("F16", np.dtype("<f2")), 30: ("BF16", np.dtype("<u2"))}
MAX_STRING = 1 << 20
MAX_ARRAY = 1 << 24
MAX_TENSORS = 1 << 16
MAX_KV = 1 << 16
# llama.cpp tensor names -> PEFT module paths under `layers.N.`
BLOCK = {"attn_q": "self_attn.q_proj", "attn_k": "self_attn.k_proj", "attn_v": "self_attn.v_proj", "attn_output": "self_attn.o_proj",
         "attn_qkv": "linear_attn.in_proj_qkv", "attn_gate": "linear_attn.in_proj_z", "ssm_alpha": "linear_attn.in_proj_a",
         "ssm_beta": "linear_attn.in_proj_b", "ssm_out": "linear_attn.out_proj", "ffn_gate_shexp": "mlp.shared_expert.gate_proj",
         "ffn_up_shexp": "mlp.shared_expert.up_proj", "ffn_down_shexp": "mlp.shared_expert.down_proj"}
NAME = re.compile(r"(?:blk\.(?P<layer>\d+)\.(?P<blk>[a-z0-9_]+)|(?P<head>output))\.weight\.lora_(?P<ab>[ab])")
PEFT_PREFIX = "base_model.model.model.language_model."


class GgufError(ValueError):
    """A GGUF that is not a LoRA adapter this converter maps cleanly; the message says why."""


class _Reader:
    def __init__(self, f, size: int):
        self.f, self.size = f, size

    def take(self, n: int) -> bytes:
        if n < 0 or self.f.tell() + n > self.size:
            raise GgufError("truncated file")
        return self.f.read(n)

    def unpack(self, fmt: str):
        return struct.unpack(fmt, self.take(struct.calcsize(fmt)))[0]

    def string(self) -> str:
        n = self.unpack("<Q")
        if n > MAX_STRING:
            raise GgufError("string too long")
        try:
            return self.take(n).decode("utf-8")
        except UnicodeDecodeError:
            raise GgufError("a string is not UTF-8") from None

    def value(self, t: int):
        if t == STRING:
            return self.string()
        if t == ARRAY:
            et, n = self.unpack("<I"), self.unpack("<Q")
            if n > MAX_ARRAY or et == ARRAY:
                raise GgufError("array too long or nested")
            if et in VT:
                raw = self.take(n * struct.calcsize(VT[et]))
                return list(struct.unpack(f"<{n}{VT[et][1]}", raw)) if n <= 64 else f"<{n} values>"
            vals = [self.value(et) for _ in range(n)]
            return vals if n <= 64 else f"<{n} values>"
        if t not in VT:
            raise GgufError(f"metadata type {t}")
        return self.unpack(VT[t])


def read_gguf(path) -> dict:
    """{version, kv, tensors: {name: {dims, type, offset}}, data_start, size} of a GGUF file, read as data; GgufError for anything malformed."""
    path = Path(path)
    size = os.path.getsize(path)
    with open(path, "rb") as f:
        rd = _Reader(f, size)
        if rd.take(4) != MAGIC:
            raise GgufError("not a GGUF file")
        version = rd.unpack("<I")
        if version not in (2, 3):
            raise GgufError(f"GGUF version {version}")
        n_tensors, n_kv = rd.unpack("<Q"), rd.unpack("<Q")
        if n_tensors > MAX_TENSORS or n_kv > MAX_KV:
            raise GgufError("implausible tensor or metadata count")
        kv = {}
        for _ in range(n_kv):
            key = rd.string()
            if key in kv:
                raise GgufError(f"duplicate metadata key {key}")
            kv[key] = rd.value(rd.unpack("<I"))
        tensors = {}
        for _ in range(n_tensors):
            name = rd.string()
            nd = rd.unpack("<I")
            if not 1 <= nd <= 4:
                raise GgufError(f"{name}: {nd} dimensions")
            dims = [rd.unpack("<Q") for _ in range(nd)]
            typ, off = rd.unpack("<I"), rd.unpack("<Q")
            if name in tensors:
                raise GgufError(f"duplicate tensor {name}")
            tensors[name] = {"dims": dims, "type": typ, "offset": off}
        align = kv.get("general.alignment", 32)
        if not isinstance(align, int) or align < 1 or align & (align - 1):
            raise GgufError("bad general.alignment")
        start = (f.tell() + align - 1) // align * align
    for name, t in tensors.items():
        if t["type"] not in GGML_TYPE:
            raise GgufError(f"{name}: ggml type {t['type']} (only F32, F16 and BF16 adapters are read)")
        nbytes = math.prod(t["dims"]) * GGML_TYPE[t["type"]][1].itemsize
        if t["offset"] % align or start + t["offset"] + nbytes > size:
            raise GgufError(f"{name}: offset or size outside the file")
        t["nbytes"] = nbytes
    return {"version": version, "kv": kv, "tensors": tensors, "data_start": start, "size": size}


def tensor_f32(path, g: dict, name: str) -> np.ndarray:
    """One tensor of a GGUF read by `read_gguf`, as float32 with numpy's shape (the GGUF dims reversed)."""
    t = g["tensors"][name]
    kind, dt = GGML_TYPE[t["type"]]
    with open(path, "rb") as f:
        f.seek(g["data_start"] + t["offset"])
        raw = f.read(t["nbytes"])
    a = np.frombuffer(raw, dtype=dt).reshape(list(reversed(t["dims"])))
    return L.read_bf16(a, a.shape) if kind == "BF16" else a.astype(np.float32)


def gdn_unpermute(kind: str, a: np.ndarray, b: np.ndarray, g: L.Geometry) -> tuple[np.ndarray, np.ndarray]:
    """Undo `lora.gdn_permute`: a GGUF module (the pack's value-head order) in the checkpoint's order."""
    if kind not in ("in_proj_qkv", "in_proj_z", "in_proj_a", "in_proj_b", "out_proj"):
        return a, b
    # the same shape rules and the same index arrays as the forward permutation, inverted
    L.gdn_permute(kind, np.zeros(a.shape, np.int8), np.zeros(b.shape, np.int8), g)   # AdapterError for a width that is not the geometry's
    if kind == "out_proj":
        idx = np.argsort(L.gdn_index(a.shape[1], 0, g))
        return a[:, idx], b
    first = 2 * g.k_heads * g.head if kind == "in_proj_qkv" else 0
    idx = np.argsort(L.gdn_index(b.shape[0], first, g, head=1 if kind in ("in_proj_a", "in_proj_b") else None))
    return a, b[idx]


def _safetensors(path: Path, tensors: dict[str, np.ndarray]) -> None:
    header, pos = {"__metadata__": {"format": "pt"}}, 0
    for name, t in tensors.items():
        header[name] = {"dtype": "F32", "shape": list(t.shape), "data_offsets": [pos, pos + t.size * 4]}
        pos += t.size * 4
    raw = json.dumps(header, separators=(",", ":")).encode()
    raw += b" " * (-len(raw) % 8)
    tmp = path.with_suffix(f".{os.getpid()}.tmp")
    with open(tmp, "wb") as f:
        f.write(struct.pack("<Q", len(raw)) + raw)
        for t in tensors.values():
            f.write(np.ascontiguousarray(t, dtype="<f4").tobytes())
    os.replace(tmp, path)


def convert(src, dest, geometry: L.Geometry | None = None, *, rslora: bool = False) -> dict:
    """Write the PEFT directory `dest` (absent or empty) for the GGUF LoRA `src`; returns {r, alpha, rslora, modules, targets, base_model}.
    `geometry`: the model's (needed for any GDN module, whose value heads are reordered). `rslora`: the adapter was trained with rsLoRA."""
    src, dest = Path(src), Path(dest)
    g = read_gguf(src)
    kv = g["kv"]
    if kv.get("general.type") not in (None, "adapter"):
        raise GgufError(f"general.type is {kv.get('general.type')!r}, not an adapter (a merged model?)")
    if kv.get("adapter.type") != "lora":
        raise GgufError(f"adapter.type is {kv.get('adapter.type')!r}, not lora")
    alpha, alpha_missing = kv.get("adapter.lora.alpha"), False
    if alpha is None or alpha == 0:
        alpha_missing = True        # llama.cpp: no alpha (0) means the scale is the user's multiplier alone, i.e. alpha / r = 1
    elif isinstance(alpha, bool) or not isinstance(alpha, (int, float)) or not math.isfinite(alpha) or alpha < 0:
        raise GgufError("adapter.lora.alpha is not a positive number")
    pairs: dict[tuple[str, int], dict[str, str]] = {}
    for name in g["tensors"]:
        m = NAME.fullmatch(name)
        if m is None:
            raise GgufError(f"{name}: not a LoRA tensor of a target this engine maps")
        if m["head"]:
            key = ("lm_head", -1)
        elif m["blk"] in BLOCK:
            key = (BLOCK[m["blk"]], int(m["layer"]))
        else:
            raise GgufError(f"{name}: no engine kind for {m['blk']}")
        if m["ab"] in pairs.setdefault(key, {}):
            raise GgufError(f"{name}: twice")
        pairs[key][m["ab"]] = name
    if not pairs:
        raise GgufError("no LoRA tensors")
    out: dict[str, np.ndarray] = {}
    ranks = set()
    for (mod, layer), ab in sorted(pairs.items(), key=lambda kv: (kv[0][1], kv[0][0])):
        where = "output" if layer < 0 else f"blk.{layer} {mod}"
        if set(ab) != {"a", "b"}:
            raise GgufError(f"{where}: lora_a and lora_b both")
        a, b = tensor_f32(src, g, ab["a"]), tensor_f32(src, g, ab["b"])
        if a.ndim != 2 or b.ndim != 2 or a.shape[0] != b.shape[1]:
            raise GgufError(f"{where}: A{list(a.shape)} and B{list(b.shape)} do not share a rank")
        if not (np.isfinite(a).all() and np.isfinite(b).all()):
            raise GgufError(f"{where}: a non-finite weight")
        ranks.add(a.shape[0])
        kind = mod.split(".")[1] if mod.startswith("linear_attn.") else None
        if kind is not None:
            if geometry is None:
                raise GgufError(f"{where}: the model's geometry is needed to restore the GDN value-head order")
            try:
                a, b = gdn_unpermute(kind, a, b, geometry)
            except L.AdapterError as e:
                raise GgufError(f"{where}: {e}") from None
        stem = "lm_head" if layer < 0 else f"layers.{layer}.{mod}"
        out[f"{PEFT_PREFIX}{stem}.lora_A.weight"] = a
        out[f"{PEFT_PREFIX}{stem}.lora_B.weight"] = b
    if len(ranks) != 1:
        raise GgufError(f"mixed ranks {sorted(ranks)}: one r per adapter")
    r = ranks.pop()
    if alpha_missing:
        alpha, rslora = float(r), False       # scale 1
    base = next((kv[k] for k in ("general.base_model.0.repo_url", "general.base_model.0.name") if isinstance(kv.get(k), str)), None)
    targets = sorted({k.split(PEFT_PREFIX, 1)[1].rsplit(".lora_", 1)[0] for k in out})
    cfg = {"peft_type": "LORA", "task_type": "CAUSAL_LM", "r": r, "lora_alpha": alpha, "use_rslora": bool(rslora), "lora_dropout": 0.0, "bias": "none",
           "target_modules": ["model.language_model." + t for t in targets], "base_model_name_or_path": base,
           "converted_from": {"format": "gguf", "file": src.name, "alpha_key": "adapter.lora.alpha", "alpha_missing": alpha_missing}}
    if dest.exists() and (not dest.is_dir() or any(dest.iterdir())):
        raise GgufError(f"{dest} exists and is not an empty directory")
    dest.mkdir(parents=True, exist_ok=True)
    _safetensors(dest / "adapter_model.safetensors", out)
    (dest / "adapter_config.json").write_text(json.dumps(cfg, indent=1) + "\n", encoding="utf-8")
    return {"r": r, "alpha": alpha, "rslora": bool(rslora), "alpha_missing": alpha_missing, "modules": len(out) // 2, "targets": targets,
            "base_model": base}
