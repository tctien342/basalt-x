"""Audit of a downloaded LoRA adapter, and the safe fetch of its data files (numpy/json/struct/hashlib only; nothing is ever executed).

`audit(adir, pack=...)` reads `adapter_config.json` + `adapter_model.safetensors` of one directory as data and returns a structured verdict
(a plain dict): the safetensors header layout, the tensor names against the config's targets, forbidden keys and extras, shapes against the
model's geometry, finiteness, ||s*B*A||_F / ||W||_F per module against the kind's median (flag > 3x), whether this engine runs the targets
(`lora.peft_modules` accepts them), the rank against the cap, the rsLoRA scale, the base model and whether it was trained on an FP8 base,
and the license it was given. `ok` is true when `errors` is empty; `warnings` are for the registry notes.

`fetch(repo, sha, files, dest)` downloads only data files of a repository at a FULL 40-hex revision (`resolve/<sha>/<path>`, curl) into a new
empty directory, and checks every file against the HF API tree of that revision (LFS sha256, else the git blob id). It refuses any file name that
is not `adapter_config.json`, `adapter_model.safetensors` or an explicitly named `*.gguf`.
"""
from __future__ import annotations

import hashlib
import json
import math
import os
import re
import struct
import subprocess
import urllib.parse
from pathlib import Path

import numpy as np

from serve.engine import lora as L
from serve.engine import lora_experts as X
from serve import hf

AUDIT_VERSION = 1
HF = "https://huggingface.co"
SHA40 = re.compile(r"[0-9a-f]{40}")
OUTLIER = 3.0                   # a module whose ratio is above this many times its kind's median is flagged
DT = {"F32": 4, "F16": 2, "BF16": 2}
FETCH_JSON = ("adapter_config.json",)
FETCH_SAFETENSORS = ("adapter_model.safetensors",)
FETCH_PACKS = (".plepatch", ".pleo")            # knowledge packs (serve/engine/ple_packs.py)
FETCH_MAX_BYTES = 2 << 30
PATH_OK = re.compile(r"[A-Za-z0-9._-]+(?:/[A-Za-z0-9._-]+)*")
# config keys that make an adapter something this engine does not run (a named refusal each), and keys worth a note
FORBIDDEN_CONFIG = ("use_dora", "fan_in_fan_out", "modules_to_save", "layers_to_transform",
                    "trainable_token_indices", "alora_invocation_tokens", "layer_replication", "target_parameters", "loftq_config",
                    "use_qalora", "megatron_config")
# the engine's kinds as the pack names their weights (ggml names), and the PEFT module path of each
GGML = {"q_proj": "attn_q", "k_proj": "attn_k", "v_proj": "attn_v", "o_proj": "attn_output", "in_proj_qkv": "attn_qkv",
        "in_proj_z": "attn_gate", "in_proj_a": "ssm_alpha", "in_proj_b": "ssm_beta", "out_proj": "ssm_out",
        "shared_expert.gate_proj": "ffn_gate_shexp", "shared_expert.up_proj": "ffn_up_shexp", "shared_expert.down_proj": "ffn_down_shexp"}


class AuditError(ValueError):
    """A refused fetch, or a file the audit cannot read at all."""


# ---------------------------------------------------------------- safetensors header

def _no_dupes(pairs):
    d = {}
    for k, v in pairs:
        if k in d:
            raise ValueError(f"duplicate key {k!r}")
        d[k] = v
    return d


def st_header(path: Path) -> dict:
    """The layout of a safetensors file, read as data: {size, header_bytes, metadata, tensors: {name: {dtype, shape, lo, hi}}, problems: [...]}.
    `problems` names every layout fault (offsets not contiguous, bytes != dtype x shape, trailing bytes, unknown dtype, duplicate names)."""
    size = os.path.getsize(path)
    out = {"size": size, "header_bytes": 0, "metadata": None, "tensors": {}, "problems": []}
    with open(path, "rb") as f:
        raw = f.read(8)
        if len(raw) != 8:
            out["problems"].append("not a safetensors file (shorter than 8 bytes)")
            return out
        (n,) = struct.unpack("<Q", raw)
        if n < 2 or n > L.HEADER_MAX or 8 + n > size:
            out["problems"].append(f"bad header length {n}")
            return out
        out["header_bytes"] = n
        try:
            hdr = json.loads(f.read(n), object_pairs_hook=_no_dupes)
        except (UnicodeDecodeError, ValueError) as e:
            out["problems"].append(f"unreadable header: {e}")
            return out
    if not isinstance(hdr, dict):
        out["problems"].append("header is not an object")
        return out
    meta = hdr.pop("__metadata__", None)
    out["metadata"] = meta
    if meta is not None and (not isinstance(meta, dict) or set(meta) - {"format"} or meta.get("format", "pt") != "pt"):
        out["problems"].append(f"unexpected __metadata__ {json.dumps(meta)[:120]}")
    spans = []
    for name, t in hdr.items():
        try:
            dtype, shape, (lo, hi) = t["dtype"], [int(x) for x in t["shape"]], t["data_offsets"]
            lo, hi = int(lo), int(hi)
        except (KeyError, TypeError, ValueError):
            out["problems"].append(f"{name}: unreadable entry")
            continue
        if dtype not in DT:
            out["problems"].append(f"{name}: dtype {dtype}")
        elif hi - lo != DT[dtype] * math.prod(shape):
            out["problems"].append(f"{name}: {hi - lo} bytes for {dtype} {shape}")
        out["tensors"][name] = {"dtype": dtype, "shape": shape, "lo": lo, "hi": hi}
        spans.append((lo, hi, name))
    pos = 0
    for lo, hi, name in sorted(spans):
        if lo != pos:
            out["problems"].append(f"{name}: offset {lo}, expected {pos} (gap or overlap)")
        pos = max(pos, hi)
    if 8 + n + pos != size:
        out["problems"].append(f"{size - 8 - n - pos} trailing or missing bytes")
    return out


def st_read(path: Path, header: dict, name: str) -> np.ndarray:
    """One tensor of a file whose layout `st_header` found sound, as float32."""
    t = header["tensors"][name]
    with open(path, "rb") as f:
        f.seek(8 + header["header_bytes"] + t["lo"])
        raw = f.read(t["hi"] - t["lo"])
    dt = L.DTYPES[t["dtype"]]
    a = np.frombuffer(raw, dtype=dt).reshape(t["shape"])
    return L.read_bf16(a, t["shape"]) if t["dtype"] == "BF16" else a.astype(np.float32)


# ---------------------------------------------------------------- the base weights' norms

def _q8_0_sumsq(raw: np.ndarray) -> float:
    b = raw.reshape(-1, 34)
    d = b[:, :2].copy().view(np.float16).astype(np.float64)
    q = b[:, 2:].view(np.int8).astype(np.float64)
    return float(((q * d) ** 2).sum())


def _q6_k_sumsq(raw: np.ndarray) -> float:
    b = raw.reshape(-1, 210)
    ql, qh = b[:, :128], b[:, 128:192]
    sc = b[:, 192:208].view(np.int8).astype(np.float32)
    d = b[:, 208:210].copy().view(np.float16).astype(np.float32)
    total = 0.0
    for h in range(2):
        lo, hi, s = ql[:, 64 * h:64 * h + 64], qh[:, 32 * h:32 * h + 32], sc[:, 8 * h:8 * h + 8]
        for l0 in (0, 16):
            sl, i = slice(l0, l0 + 16), l0 // 16
            qs = (((lo[:, sl] & 0xF) | (((hi[:, sl] >> 0) & 3) << 4)),
                  ((lo[:, 32 + l0:48 + l0] & 0xF) | (((hi[:, sl] >> 2) & 3) << 4)),
                  ((lo[:, sl] >> 4) | (((hi[:, sl] >> 4) & 3) << 4)),
                  ((lo[:, 32 + l0:48 + l0] >> 4) | (((hi[:, sl] >> 6) & 3) << 4)))
            for j, q in enumerate(qs):
                y = d * s[:, i + 2 * j:i + 2 * j + 1] * (q.astype(np.int32) - 32)
                total += float((y.astype(np.float64) ** 2).sum())
    return total


def _plain_sumsq(raw: np.ndarray, typ: str) -> float:
    if typ == "F32":
        x = raw.view("<f4").astype(np.float64)
    elif typ == "F16":
        x = raw.view("<f2").astype(np.float64)
    else:
        x = (raw.view("<u2").astype(np.uint32) << 16).view(np.float32).astype(np.float64)
    return float((x ** 2).sum())


# bytes per block, values per block
GGML_BLOCK = {"Q8_0": (34, 32), "Q6_K": (210, 256), "F32": (4, 1), "F16": (2, 1), "BF16": (2, 1)}


def base_norm(pack: Path, goff: int, t: dict) -> float:
    """||W||_F of one pack tensor (its meta entry `t`), streamed in chunks: Q8_0, Q6_K, F32, F16 and BF16 weights; ValueError for another type."""
    typ = t["type"]
    if typ not in GGML_BLOCK:
        raise ValueError(f"base type {typ}")
    bsz, vals = GGML_BLOCK[typ]
    n = int(t["shape"][0]) * int(t["shape"][1])
    if n % vals or t["bytes"] != n // vals * bsz:
        raise ValueError(f"base tensor size {t['bytes']} for {typ} {t['shape']}")
    step = (1 << 24) // bsz * bsz            # bytes per chunk, a whole number of blocks
    total, done = 0.0, 0
    while done < t["bytes"]:
        cnt = min(step, t["bytes"] - done)
        raw = np.fromfile(pack, dtype=np.uint8, count=cnt, offset=goff + t["offset"] + done)
        total += _q8_0_sumsq(raw) if typ == "Q8_0" else _q6_k_sumsq(raw) if typ == "Q6_K" else _plain_sumsq(raw, typ)
        done += cnt
    return math.sqrt(total)


class Pack:
    """What the audit needs of the model file: the tensor table (ggml name -> {shape, type, bytes, offset}), the geometry, and ||W||_F per tensor
    (cached in a JSON file next to the converter cache when `cache` is given)."""

    def __init__(self, path, cache: Path | None = None, meta: dict | None = None):
        self.path, self.cache, self.goff, self.norms = Path(path), cache, 0, {}
        if meta is None:
            from serve.engine.modelfile import ModelFile
            mf = ModelFile(str(self.path))
            meta = json.loads(mf.read("meta"))
            self.goff = mf.section("gguf")[0]
        self.meta = meta
        self.tensors = meta.get("tensors") or {}
        self.geometry = L.Geometry.from_meta(meta)
        self._id = hashlib.sha256(json.dumps(meta.get("tensors"), sort_keys=True).encode()).hexdigest()[:16]
        if cache is not None and cache.is_file():
            try:
                saved = json.loads(cache.read_text())
                self.norms = saved["norms"] if saved.get("id") == self._id else {}
            except (OSError, ValueError, KeyError, TypeError):
                self.norms = {}

    def shape(self, name: str):
        t = self.tensors.get(name)
        return None if t is None else (int(t["shape"][1]), int(t["shape"][0]))   # (out, in)

    def norm(self, name: str) -> float:
        if name not in self.norms:
            self.norms[name] = base_norm(self.path, self.goff, self.tensors[name])
        return self.norms[name]

    def save(self):
        if self.cache is not None:
            self.cache.parent.mkdir(parents=True, exist_ok=True)
            tmp = self.cache.with_suffix(f".{os.getpid()}.tmp")
            tmp.write_text(json.dumps({"id": self._id, "norms": self.norms}))
            os.replace(tmp, self.cache)


# ---------------------------------------------------------------- the audit

def target_covers(key: str, targets) -> bool:
    """PEFT's own rule, exactly: `target_modules` as one string is re.fullmatch-ed against the module's full key (e.g.
    `model.language_model.layers.3.self_attn.q_proj`); as a list each name matches the key when equal or as a suffix after a dot."""
    if isinstance(targets, str):
        try:
            return re.fullmatch(targets, key) is not None
        except re.error:
            return False
    return isinstance(targets, list) and any(isinstance(t, str) and (key == t or key.endswith("." + t)) for t in targets)


def pattern_value(pattern, key: str, default):
    """PEFT's rank_pattern/alpha_pattern lookup: a key equal to the module's key or a suffix of it after a dot (a regex key is not used by this audit)."""
    if isinstance(pattern, dict):
        for p, val in pattern.items():
            if key == p or key.endswith("." + p):
                return val
    return default


def _module_path(m) -> str:
    return "lm_head" if m["head"] else f"layers.{m['layer']}.{m['block']}.{m['mod']}"


def expected_dims(pack: Pack | None, layer: int, mod: str):
    """(out, in) of a module's weight in the pack, or None when there is no pack or it has no such tensor."""
    if pack is None:
        return None
    name = "output.weight" if mod == "lm_head" else f"blk.{layer}.{GGML[mod]}.weight" if mod in GGML else None
    return None if name is None else pack.shape(name)


def audit(adir, pack: Pack | None = None, *, strength: float = 1.0, rank_cap: int = L.MAX_RANK, license: str | None = None,
          base_model: str | None = None, expected_base: str | None = None) -> dict:
    """The verdict on the adapter directory `adir` (adapter_config.json + adapter_model.safetensors). `pack`: the model's `Pack` (shapes and norms;
    without it only what the files themselves show is checked). `license`/`base_model`: what the repo's API gave, recorded in the verdict.
    `expected_base`: the model's Hugging Face repo (the registry's `base`): an adapter trained on another base is warned about, and a
    refused one says so first."""
    adir = Path(adir)
    errors, warnings = [], []
    v = {"audit_version": AUDIT_VERSION, "dir": str(adir), "errors": errors, "warnings": warnings, "license": license}
    # -- the config
    cfg = {}
    try:
        cfg = json.loads((adir / "adapter_config.json").read_text(encoding="utf-8"), object_pairs_hook=_no_dupes)
        if not isinstance(cfg, dict):
            raise ValueError("not an object")
    except (OSError, ValueError) as e:
        errors.append(f"adapter_config.json: {e}")
        cfg = {}
    r, alpha, rslora = cfg.get("r"), cfg.get("lora_alpha"), bool(cfg.get("use_rslora"))
    base = cfg.get("base_model_name_or_path") or base_model
    if isinstance(base, str):
        base = re.sub(r"^https?://huggingface\.co/", "", base).strip("/")
    scale = None
    if isinstance(r, int) and not isinstance(r, bool) and r > 0 and isinstance(alpha, (int, float)) and not isinstance(alpha, bool):
        scale = (alpha / math.sqrt(r) if rslora else alpha / r) * strength
    v["config"] = {"peft_type": cfg.get("peft_type"), "r": r, "alpha": alpha, "rslora": rslora, "scale": scale, "dropout": cfg.get("lora_dropout"),
                   "bias": cfg.get("bias"), "target_modules": cfg.get("target_modules"), "task_type": cfg.get("task_type"),
                   "base_model": base, "peft_version": cfg.get("peft_version")}
    if cfg and cfg.get("peft_type", "LORA") != "LORA":
        errors.append(f"peft_type {cfg.get('peft_type')!r} is not LORA")
    if scale is None and cfg:
        errors.append("r and lora_alpha must be a positive integer and a number")
    wrap = X.wrappers(cfg)       # target_parameters is accepted for mlp.experts.{gate_up_proj,down_proj} only
    for key in FORBIDDEN_CONFIG:
        if cfg.get(key) and not (key == "target_parameters" and wrap):
            errors.append(f"config {key} is set ({json.dumps(cfg[key])[:80]})")
    if cfg.get("bias", "none") != "none":
        errors.append(f"config bias is {cfg.get('bias')!r}")
    odd = sorted(k for k in cfg if any(w in k.lower() for w in ("vocab", "token", "template", "rope", "embed")) and k not in FORBIDDEN_CONFIG)
    if odd:
        warnings.append("config keys naming vocab/token/template/rope/embed: " + ", ".join(odd))
    v["rank_cap"], v["rank_ok"] = rank_cap, isinstance(r, int) and not isinstance(r, bool) and 1 <= r <= rank_cap
    if isinstance(r, int) and not isinstance(r, bool) and r > rank_cap:
        errors.append(f"rank {r} is above the engine cap {rank_cap}")
    v["base_model"] = base
    org, _, model = (expected_base or "").rpartition("/")
    v["fp8_trained"] = bool(base and "fp8" in str(base).lower())
    if v["fp8_trained"]:
        warnings.append(f"trained on an FP8 base ({base}): status testing until the canary is clean")
    elif base and model and not re.fullmatch(rf"(?:unsloth|{re.escape(org)})/{re.escape(model)}", str(base)):
        warnings.append(f"base model {base!r} is not the plain {model}")
    if not license:
        warnings.append("no license recorded")
    # -- the safetensors header
    st = adir / "adapter_model.safetensors"
    try:
        hd = st_header(st)
    except OSError as e:
        errors.append(f"adapter_model.safetensors: {e}")
        v["header"] = None
        return _finish(v)
    v["header"] = {"size": hd["size"], "header_bytes": hd["header_bytes"], "metadata": hd["metadata"], "tensors": len(hd["tensors"]),
                   "layout_ok": not hd["problems"], "problems": hd["problems"],
                   "dtypes": {d: sum(t["dtype"] == d for t in hd["tensors"].values()) for d in sorted({t["dtype"] for t in hd["tensors"].values()})}}
    errors.extend("safetensors: " + p for p in hd["problems"])
    if hd["problems"]:
        return _finish(v)
    # -- names against the config's targets; forbidden extras
    mods: dict[tuple[str, int], dict] = {}
    extras = []
    xpairs: dict[tuple[str, int], dict[str, str]] = {}      # the fused-expert LoRA tensors, by (kind, layer)
    for name in hd["tensors"]:
        xm = X.NAME.fullmatch(name)
        if xm is not None and xm["wrap"] in wrap:
            xpairs.setdefault((wrap[xm["wrap"]], int(xm["layer"])), {})[xm["ab"]] = name
            continue
        m = L.TARGET.fullmatch(name)
        if m is None:
            extras.append(name)
            continue
        mod = "lm_head" if m["head"] else m["mod"]
        layer = -1 if m["head"] else int(m["layer"])
        ent = mods.setdefault((mod, layer), {"head": bool(m["head"]), "layer": layer, "mod": mod, "block": m["block"], "ab": {},
                                             "full": name.removeprefix("base_model.model.").rsplit(".lora_", 1)[0]})
        if m["ab"] in ent["ab"]:
            errors.append(f"{name}: twice")
        ent["ab"][m["ab"]] = name
    if extras:
        errors.append(f"{len(extras)} tensor(s) are not lora_A/lora_B of an engine target, e.g. " + ", ".join(extras[:4]))
    v["extras"] = extras[:50]
    targets = cfg.get("target_modules")
    uncovered = [n for (mod, layer), e in mods.items() if not target_covers(e["full"], targets) for n in [e["full"]]]
    if targets is not None and uncovered:
        errors.append(f"{len(uncovered)} module(s) have tensors but are not in target_modules, e.g. {uncovered[0]}")
    if isinstance(targets, list):
        keys = [e["full"] for e in mods.values()]
        missing = [t for t in targets if isinstance(t, str) and "layers." in t and not any(k == t or k.endswith("." + t) for k in keys)]
        if missing:
            warnings.append(f"{len(missing)} layer-qualified target(s) without tensors, e.g. {missing[0]}")
    v["targets"] = _summary(mods)
    for kind, layer in xpairs:
        v["targets"]["kinds"][kind] = v["targets"]["kinds"].get(kind, 0) + 1
        v["targets"]["layers"] = sorted({*v["targets"]["layers"], layer})
    v["targets"]["modules"] += len(xpairs)
    v["targets"]["kinds"] = dict(sorted(v["targets"]["kinds"].items()))
    # -- pairs, ranks, shapes against the geometry, finiteness
    geometry = pack.geometry if pack else None
    bad_shape, nonfinite, unpaired = [], [], []
    loaded: dict[tuple[str, int], tuple[np.ndarray, np.ndarray]] = {}
    ranks = set()
    for key, e in sorted(mods.items(), key=lambda kv: (kv[0][1], kv[0][0])):
        ab = e["ab"]
        if set(ab) != {"A", "B"}:
            unpaired.append(_module_path(e))
            continue
        ta, tb = hd["tensors"][ab["A"]], hd["tensors"][ab["B"]]
        if len(ta["shape"]) != 2 or len(tb["shape"]) != 2 or ta["shape"][0] != tb["shape"][1]:
            bad_shape.append(f"{_module_path(e)} A{ta['shape']} B{tb['shape']}")
            continue
        ranks.add(ta["shape"][0])
        dims = expected_dims(pack, e["layer"], e["mod"])
        if dims is not None and (tb["shape"][0], ta["shape"][1]) != dims:
            bad_shape.append(f"{_module_path(e)} A{ta['shape']} B{tb['shape']}, the model weight is {dims[0]}x{dims[1]}")
            continue
        a, b = st_read(st, hd, ab["A"]), st_read(st, hd, ab["B"])
        if not (np.isfinite(a).all() and np.isfinite(b).all()):
            nonfinite.append(_module_path(e))
            continue
        loaded[key] = (a, b)
    if unpaired:
        errors.append(f"{len(unpaired)} module(s) without both lora_A and lora_B, e.g. {unpaired[0]}")
    if bad_shape:
        errors.append(f"{len(bad_shape)} module(s) with the wrong shape, e.g. {bad_shape[0]}")
    if nonfinite:
        errors.append(f"{len(nonfinite)} module(s) with non-finite weights, e.g. {nonfinite[0]}")
    v["experts"] = None
    if xpairs:
        v["experts"] = X.check(st, xpairs, lambda stem: pattern_value(cfg.get("rank_pattern"), stem, r),
                               lambda stem, rank: module_scale(cfg, stem, rank, strength), geometry, errors, warnings, OUTLIER)
        ranks.update(v["experts"]["ranks"])
    wrong = []
    for key, (a, b) in loaded.items():
        want = pattern_value(cfg.get("rank_pattern"), mods[key]["full"], r)
        if a.shape[0] != want:
            wrong.append(f"{mods[key]['full']}: rank {a.shape[0]}, the config says {want}")
    if wrong:
        errors.append(f"{len(wrong)} module(s) with a tensor rank unlike the config's r/rank_pattern, e.g. {wrong[0]}")
    for pat in ("rank_pattern", "alpha_pattern"):
        if cfg.get(pat):
            warnings.append(f"config {pat} {json.dumps(cfg[pat])[:80]}: per-module values (honoured by peft_modules since 2458fa10c)")
    if ranks and max(ranks) > rank_cap:
        errors.append(f"a module has rank {max(ranks)}, above the engine cap {rank_cap}")
    v["tensor_ranks"] = sorted(ranks)
    v["finite"] = not nonfinite
    v["shapes_ok"] = not bad_shape and (pack is not None)
    v["geometry_checked"] = pack is not None
    # -- norms per module against the kind's median
    v["norms"] = _norms(loaded, mods, pack, cfg, strength, errors, warnings) if scale is not None else None
    # -- what this engine runs (the converter's own acceptance)
    v["engine"] = _engine(adir, strength, geometry, errors, warnings)
    # a repo id of another model (its own quantized or FP8 copies keep the name's start); a local training path says nothing
    if errors and model and base and str(base).count("/") == 1 and not str(base).split("/")[1].lower().startswith(model.lower()):
        errors.insert(0, f"this adapter is for {base}; the model here is {expected_base}")
    return _finish(v)


def _summary(mods) -> dict:
    kinds: dict[str, int] = {}
    layers = set()
    for e in mods.values():
        kinds[e["mod"]] = kinds.get(e["mod"], 0) + 1
        if e["layer"] >= 0:
            layers.add(e["layer"])
    return {"modules": len(mods), "kinds": dict(sorted(kinds.items())), "layers": sorted(layers)}


def module_scale(cfg: dict, full: str, rank: int, strength: float) -> float:
    """alpha / r (or / sqrt(r) for rsLoRA) of one module, with the config's alpha_pattern, times the strength."""
    alpha = pattern_value(cfg.get("alpha_pattern"), full, cfg.get("lora_alpha"))
    return (alpha / math.sqrt(rank) if cfg.get("use_rslora") else alpha / rank) * strength


def _norms(loaded, mods, pack, cfg, strength, errors, warnings):
    if pack is None:
        return None
    rows = []
    for (mod, layer), (a, b) in loaded.items():
        if mod not in GGML and mod != "lm_head":
            continue
        name = "output.weight" if mod == "lm_head" else f"blk.{layer}.{GGML[mod]}.weight"
        if name not in pack.tensors:
            continue
        try:
            w = pack.norm(name)
        except (ValueError, OSError) as e:
            warnings.append(f"norm of {name}: {e}")
            continue
        a64, b64 = a.astype(np.float64), b.astype(np.float64)
        # ||B A||_F^2 = tr((B^T B)(A A^T)) on the r x r Grams
        scale = module_scale(cfg, mods[(mod, layer)]["full"], a.shape[0], strength)
        fro = abs(scale) * math.sqrt(max(float(((b64.T @ b64) * (a64 @ a64.T)).sum()), 0.0))
        rows.append((mod, layer, fro, w))
    pack.save()
    by: dict[str, list] = {}
    for mod, layer, fro, w in rows:
        by.setdefault(mod, []).append((layer, fro / w if w else math.inf, fro, w))
    kinds, flagged = {}, []
    for mod, rs in by.items():
        ratios = np.array([x[1] for x in rs])
        med = float(np.median(ratios))
        top = max(rs, key=lambda x: x[1])
        kinds[mod] = {"n": len(rs), "median": med, "min": float(ratios.min()), "max": float(ratios.max()), "max_layer": top[0],
                      "max_over_median": (top[1] / med) if med else None}
        for layer, ratio, _, _ in rs:
            if med and ratio > OUTLIER * med:
                flagged.append({"kind": mod, "layer": layer, "ratio": ratio, "over_median": ratio / med})
    if flagged:
        warnings.append(f"{len(flagged)} module(s) above {OUTLIER:g}x their kind's median norm ratio, e.g. {flagged[0]['kind']} layer {flagged[0]['layer']}")
    return {"outlier_factor": OUTLIER, "kinds": kinds, "flagged": flagged}


def engine_bytes(modules) -> int:
    """The size of the engine's file for these modules (lora.lora_bytes without building it)."""
    return 16 + sum(m.nbytes for m in modules)


def _engine(adir: Path, strength: float, g, errors, warnings):
    if g is None:
        return {"checked": False, "runnable": None, "reason": "no pack geometry given"}
    try:
        modules = L.peft_modules(adir, strength, g)
    except L.AdapterError as e:
        errors.append(f"the engine cannot run it: {e}")
        return {"checked": True, "runnable": False, "reason": str(e)}
    kinds = {}
    for m in modules:
        kinds[m.kind] = kinds.get(m.kind, 0) + 1
    return {"checked": True, "runnable": True, "modules": len(modules), "kinds": dict(sorted(kinds.items())),
            "kv_affecting": any(m.kind != "lm_head" for m in modules), "bytes": engine_bytes(modules),
            "scale": sorted({round(m.scale, 6) for m in modules})}


def _finish(v: dict) -> dict:
    v["ok"] = not v["errors"]
    return v


# ---------------------------------------------------------------- the fetch

def check_fetch_name(path: str) -> str:
    """The path if it is one of the data files `fetch` may download; AuditError otherwise."""
    if not isinstance(path, str) or not PATH_OK.fullmatch(path) or ".." in path.split("/"):
        raise AuditError(f"refused file name {path!r}")
    base = path.rsplit("/", 1)[-1]
    if base in FETCH_JSON or base in FETCH_SAFETENSORS or (base.endswith((".gguf", *FETCH_PACKS)) and base[0] != "."):
        return path
    raise AuditError(f"refused {path!r}: only adapter_config.json, adapter_model.safetensors, a named *.gguf and a knowledge pack are fetched")


def api_tree(repo: str, sha: str, timeout: float = 60) -> dict[str, dict]:
    """The HF API's file table of a revision: path -> {size, oid (git blob), lfs (sha256 or None)}."""
    if not SHA40.fullmatch(sha):
        raise AuditError(f"revision {sha!r} is not a full 40-hex sha")
    url = f"{HF}/api/models/{urllib.parse.quote(repo)}/tree/{sha}?recursive=true"
    out = {}
    while url:
        with hf.urlopen(url, headers={"User-Agent": "strata-lora-audit"}, timeout=timeout) as r:
            for f in json.load(r):
                if f.get("type") == "file":
                    out[f["path"]] = {"size": f.get("size"), "oid": f.get("oid"), "lfs": (f.get("lfs") or {}).get("oid")}
            link = r.headers.get("Link") or ""
        m = re.search(r'<([^>]+)>;\s*rel="next"', link)
        url = m.group(1) if m else None
    return out


def curl_get(url: str, out: Path, byte_range: tuple[int, int] | None = None, timeout: int = 900) -> None:
    """curl one file (arguments as a list: no shell; https only). The owner's `hf-token`, for the hub only, goes over
    stdin, not the command line; curl sends it to no other host a redirect names."""
    cmd = ["curl", "-fsSL", "--proto", "=https", "--proto-redir", "=https", "--max-time", str(timeout), "-o", str(out)]
    if byte_range:
        cmd += ["-r", f"{byte_range[0]}-{byte_range[1]}"]
    token = hf.token_for(url)
    head = f"Authorization: Bearer {token}\n" if token else None
    subprocess.run(cmd + (["-H", "@-"] if token else []) + [url], check=True, capture_output=True,
                   input=head.encode() if head else None)


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 22), b""):
            h.update(chunk)
    return h.hexdigest()


def git_blob_id(path: Path) -> str:
    h = hashlib.sha1(b"blob %d\0" % os.path.getsize(path))
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 22), b""):
            h.update(chunk)
    return h.hexdigest()


def fetch(repo: str, sha: str, files, dest, *, tree: dict | None = None, get=curl_get, max_bytes: int = FETCH_MAX_BYTES) -> dict[str, dict]:
    """Download `files` of `repo` at the full revision `sha` into the new (absent or empty) directory `dest`, flat by base name when two paths do not
    collide. Each file is checked against the API tree of that revision: size, and the LFS sha256 (else the git blob id). Returns
    {path: {"file": name in dest, "size": n, "sha256": hex, "verified": "lfs-sha256" | "git-blob"}}. `tree`/`get`: injected by the tests."""
    if not SHA40.fullmatch(sha or ""):
        raise AuditError(f"revision {sha!r} is not a full 40-hex sha")
    if not isinstance(repo, str) or not re.fullmatch(r"[A-Za-z0-9_-][A-Za-z0-9._-]*/[A-Za-z0-9_-][A-Za-z0-9._-]*", repo):
        raise AuditError(f"refused repository name {repo!r}")
    files = [check_fetch_name(f) for f in files]
    if not files or len(set(files)) != len(files):
        raise AuditError("no files, or one named twice")
    dest = Path(dest)
    if dest.exists() and (not dest.is_dir() or any(dest.iterdir())):
        raise AuditError(f"{dest} exists and is not an empty directory")
    names = [f.rsplit("/", 1)[-1] for f in files]
    if len(set(names)) != len(names):
        raise AuditError("two files with the same base name")
    tree = api_tree(repo, sha) if tree is None else tree
    for f in files:
        ent = tree.get(f)
        if ent is None:
            raise AuditError(f"{f} is not in {repo} @ {sha[:8]}")
        if not isinstance(ent.get("size"), int) or ent["size"] > max_bytes:
            raise AuditError(f"{f}: {ent.get('size')} bytes is above the {max_bytes} byte limit")
        if f.endswith((".safetensors", ".gguf")) and not ent.get("lfs"):
            raise AuditError(f"{f}: no LFS sha256 in the API tree to verify against")
    dest.mkdir(parents=True, exist_ok=True)
    out = {}
    for f, name in zip(files, names):
        ent = tree[f]
        tmp = dest / (name + ".part")
        url = f"{HF}/{urllib.parse.quote(repo)}/resolve/{sha}/{urllib.parse.quote(f)}"
        get(url, tmp)
        got = os.path.getsize(tmp)
        if got != ent["size"]:
            tmp.unlink()
            raise AuditError(f"{f}: downloaded {got} bytes, the API says {ent['size']}")
        digest = sha256_file(tmp)
        if ent.get("lfs"):
            ok, how = digest == ent["lfs"], "lfs-sha256"
        else:
            ok, how = git_blob_id(tmp) == ent["oid"], "git-blob"
        if not ok:
            tmp.unlink()
            raise AuditError(f"{f}: checksum differs from the HF API ({how})")
        os.replace(tmp, dest / name)
        out[f] = {"file": name, "size": ent["size"], "sha256": digest, "verified": how}
    return out


def fetch_header(repo: str, sha: str, path: str, dest: Path, *, get=curl_get) -> dict:
    """Range-fetch only the safetensors header of a large adapter (8 bytes, then the JSON header) into `dest` as `<name>.header`; returns the
    parsed header's tensor table summary. The file itself is not downloaded."""
    check_fetch_name(path)
    if not path.endswith(".safetensors") or not SHA40.fullmatch(sha):
        raise AuditError("header fetch: a safetensors file at a full sha")
    url = f"{HF}/{urllib.parse.quote(repo)}/resolve/{sha}/{urllib.parse.quote(path)}"
    dest.mkdir(parents=True, exist_ok=True)
    first = dest / "len.part"
    get(url, first, (0, 7))
    (n,) = struct.unpack("<Q", first.read_bytes())
    first.unlink()
    if n < 2 or n > L.HEADER_MAX:
        raise AuditError(f"header length {n}")
    body = dest / "header.part"
    get(url, body, (8, 7 + n))
    raw = body.read_bytes()
    body.unlink()
    hdr = json.loads(raw, object_pairs_hook=_no_dupes)
    hdr.pop("__metadata__", None)
    return {"header_bytes": n, "tensors": {k: {"dtype": t["dtype"], "shape": t["shape"]} for k, t in hdr.items()}}
