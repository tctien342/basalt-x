"""Routed-expert LoRA: a PEFT adapter over the fused expert weights (`target_parameters` mlp.experts.gate_up_proj / mlp.experts.down_proj,
PEFT's ParamWrapper) as the engine's kind 14/15 modules (BSLTLORA version 2; `lora.peft_modules` and `lora.converted` call this).

Per layer the adapter holds, for E experts of rank r (the names are PEFT's nesting: the first target parameter is the inner `base_layer.`):
  gate_up: lora_A [r*E, H] (expert e = rows e*r..e*r+r-1), lora_B [2I, r*E] (B_e[o, k] = B[o, k*E + e]: interleaved, not blocked)
  down:    lora_A [r*E, I],                                lora_B [H, r*E]
and the expert's delta is scale * B_e @ A_e (gate rows 0..I-1 of gate_up, then up). Each expert becomes one record of the file: A as int8
in Q8_0 blocks of 32 along the input (f16 scales), B as int8 per output row of r values (f32 scale), records expert-major, so one expert's
slices are contiguous (the module header carries alpha / r x strength). The file is written one module at a time from the safetensors
(each tensor is read on its own; the file is several GB). Nothing is executed or unpickled.
"""
from __future__ import annotations

import json
import math
import os
import re
import struct
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from serve.engine import lora as L

PARAMS = ("mlp.experts.gate_up_proj", "mlp.experts.down_proj")      # the only target_parameters accepted
KIND_OF = dict(zip(PARAMS, ("experts.gate_up_proj", "experts.down_proj")))
NAME = re.compile(r"base_model\.model\.(?:model\.)?(?:language_model\.)?layers\.(?P<layer>\d+)\.mlp\.experts\."
                  r"(?P<wrap>(?:base_layer\.)*)lora_(?P<ab>[AB])\.weight")
BLOCK = 32                      # A's Q8_0 block along the input


def wrappers(cfg: dict) -> dict[str, str]:
    """{name prefix of a wrapper level: the module kind it holds} from the config's `target_parameters`; empty when there are none or
    when any is not one of PARAMS (PEFT nests the first parameter innermost: ['gate_up', 'down'] is `base_layer.` = gate_up, '' = down)."""
    tp = cfg.get("target_parameters")
    if not isinstance(tp, list) or not tp or len(set(tp)) != len(tp) or not all(isinstance(p, str) and p in KIND_OF for p in tp):
        return {}
    return {"base_layer." * k: KIND_OF[tp[len(tp) - 1 - k]] for k in range(len(tp))}


def takes(name: str) -> bool:
    """Whether the tensor `name` is a fused-expert LoRA tensor: `modules` handles it (or refuses it), `lora.read_safetensors` leaves it unread."""
    return NAME.fullmatch(name) is not None


class Tensors:
    """The tensor table of a .safetensors file (checked as `lora.read_safetensors` does) and reads of single tensors as float32."""

    def __init__(self, path: Path):
        self.path = Path(path)
        with open(self.path, "rb") as f:
            raw = f.read(8)
            if len(raw) != 8:
                raise L.AdapterError(f"{self.path.name}: not a safetensors file")
            (hlen,) = struct.unpack("<Q", raw)
            if hlen < 2 or hlen > L.HEADER_MAX:
                raise L.AdapterError(f"{self.path.name}: bad header length")
            try:
                header = json.loads(f.read(hlen))
            except (UnicodeDecodeError, ValueError):
                raise L.AdapterError(f"{self.path.name}: unreadable header") from None
            size = os.fstat(f.fileno()).st_size - 8 - hlen
        if not isinstance(header, dict):
            raise L.AdapterError(f"{self.path.name}: unreadable header")
        self.base = 8 + hlen
        self.table: dict[str, tuple[str, tuple[int, int], int]] = {}      # name -> (dtype, shape, offset)
        for name, t in header.items():
            if name == "__metadata__":
                continue
            try:
                dt, shape, (lo, hi) = L.DTYPES[t["dtype"]], tuple(int(x) for x in t["shape"]), t["data_offsets"]
            except (KeyError, TypeError, ValueError):
                raise L.AdapterError(f"{self.path.name}: {name}: unsupported dtype or entry") from None
            if len(shape) != 2 or min(shape) < 1 or not (0 <= lo <= hi <= size) or hi - lo != dt.itemsize * shape[0] * shape[1]:
                raise L.AdapterError(f"{self.path.name}: {name}: bad shape or offsets")
            self.table[name] = (t["dtype"], shape, lo)

    def read(self, name: str) -> np.ndarray:
        dtype, shape, lo = self.table[name]
        a = np.fromfile(self.path, dtype=L.DTYPES[dtype], count=shape[0] * shape[1], offset=self.base + lo).reshape(shape)
        return L.read_bf16(a, shape) if dtype == "BF16" else a.astype(np.float32)


def record_bytes(rank: int, n_in: int, n_out: int) -> int:
    """One expert's record in the file: A int8 and its f16 block scales, B int8 and its f32 row scales."""
    return rank * n_in + 2 * rank * (n_in // BLOCK) + n_out * rank + 4 * n_out


def q8_parts(a: np.ndarray, b: np.ndarray, rank: int, n_expert: int) -> tuple:
    """The four arrays of one module's records, expert-major: A int8 [E, r*in], its f16 block scales [E, r*in/32], B int8 [E, out*r], its
    f32 row scales [E, out]. `a`: [r*E, in] f32, `b`: [out, r*E] f32 (interleaved). A dense module is E = 1 (lora.q8_tables).
    AdapterError when a weight or a scale is not finite."""
    n_in, n_out = a.shape[1], b.shape[0]
    if not (np.isfinite(a).all() and np.isfinite(b).all()):
        raise L.AdapterError("a non-finite weight")
    blocks = a.reshape(n_expert, rank, n_in // BLOCK, BLOCK)
    d = (np.abs(blocks).max(-1) / np.float32(127)).astype(np.float16)        # A's scale per block, rounded to f16
    if not np.isfinite(d).all():
        raise L.AdapterError("a scale does not fit f16")
    d32 = d.astype(np.float32)[..., None]
    qa = np.where(d32 > 0, np.clip(np.rint(blocks / np.where(d32 > 0, d32, 1)), -127, 127), 0).astype(np.int8)
    rows = b.reshape(n_out, rank, n_expert).transpose(2, 0, 1)               # [E, out, r]: B_e[o, k] = b[o, k*E + e]
    bd = (np.abs(rows).max(-1) / np.float32(127)).astype(np.float32)         # B's scale per output row, f32
    qb = np.where(bd[..., None] > 0, np.clip(np.rint(rows / np.where(bd[..., None] > 0, bd[..., None], 1)), -127, 127), 0).astype(np.int8)
    return (qa.reshape(n_expert, -1), d.astype("<f2").reshape(n_expert, -1), qb.reshape(n_expert, -1), bd.astype("<f4").reshape(n_expert, -1))


def quantize(a: np.ndarray, b: np.ndarray, rank: int, n_expert: int) -> np.ndarray:
    """The records of one module: uint8 [E, record bytes] (`q8_parts`, each expert's four arrays in a row)."""
    return np.concatenate([np.ascontiguousarray(p).view(np.uint8) for p in q8_parts(a, b, rank, n_expert)], axis=1)


@dataclass
class ExpertModule:
    """One layer's gate_up or down expert LoRA, converted when the file is written (`chunks`)."""
    kind: str                   # "experts.gate_up_proj" | "experts.down_proj"
    layer: int
    scale: float                # alpha / r x strength
    rank: int
    n_in: int
    n_out: int
    n_expert: int
    tensors: Tensors
    a_name: str
    b_name: str

    @property
    def record_bytes(self) -> int:
        return record_bytes(self.rank, self.n_in, self.n_out)

    @property
    def nbytes(self) -> int:
        return 24 + 4 + self.n_expert * self.record_bytes

    def chunks(self):
        yield struct.pack("<IiIIIfI", L.EXPERT_KIND[self.kind], self.layer, self.rank, self.n_in, self.n_out, self.scale, self.n_expert)
        try:
            records = quantize(self.tensors.read(self.a_name), self.tensors.read(self.b_name), self.rank, self.n_expert)
        except L.AdapterError as e:
            raise L.AdapterError(f"{self.tensors.path.parent.name}: {self.kind} of layer {self.layer}: {e}") from None
        assert records.shape[1] == self.record_bytes
        yield records.tobytes()


def modules(src: Path, wrap: dict[str, str], g: "L.Geometry", strength: float, r: int, alpha: float, ranks: dict, alphas: dict,
            rslora: bool) -> list[ExpertModule]:
    """The expert modules of the adapter directory `src`, in layer order, checked against the model's geometry: [] when it has no fused-expert
    tensors. `wrap`: the config's `wrappers`; a tensor it does not accept is refused as any other target the engine cannot apply. AdapterError
    for a missing tensor of a pair, a shape that is not the geometry's, a layer the model does not have."""
    tensors = Tensors(src / "adapter_model.safetensors")
    pairs: dict[tuple[str, int], dict[str, str]] = {}
    for name in tensors.table:
        m = NAME.fullmatch(name)
        if m is None:
            continue
        if m["wrap"] not in wrap:
            raise L.AdapterError(f"{src.name}: {name}: a target this engine cannot apply LoRA to")
        pairs.setdefault((wrap[m["wrap"]], int(m["layer"])), {})[m["ab"]] = name
    out = []
    for (kind, layer), ab in sorted(pairs.items(), key=lambda kv: (kv[0][1], L.EXPERT_KIND[kv[0][0]])):
        where = f"{src.name}: {kind} of layer {layer}"
        if set(ab) != {"A", "B"}:
            raise L.AdapterError(f"{where}: lora_A and lora_B both")
        stem = ab["A"][len("base_model.model."):ab["A"].rindex(".lora_")]
        mr, ma = L.pattern_value(ranks, stem, r), L.pattern_value(alphas, stem, alpha)
        n_expert, h, i = g.n_expert, g.n_embd, g.n_ff_exp
        if not n_expert or not i:
            raise L.AdapterError(f"{where}: the model's geometry has no routed experts")
        if layer >= g.n_layers:
            raise L.AdapterError(f"{where}: the model has {g.n_layers} layers")
        n_in, n_out = (h, 2 * i) if kind == "experts.gate_up_proj" else (i, h)
        sa, sb = tensors.table[ab["A"]][1], tensors.table[ab["B"]][1]
        if sa != (mr * n_expert, n_in) or sb != (n_out, mr * n_expert):
            raise L.AdapterError(f"{where}: A {sa[0]} x {sa[1]} and B {sb[0]} x {sb[1]}, expected {mr * n_expert} x {n_in} and "
                                 f"{n_out} x {mr * n_expert} ({n_expert} experts of rank {mr})")
        if n_in % BLOCK:
            raise L.AdapterError(f"{where}: input width {n_in} is not a multiple of {BLOCK}")
        scale = (ma / math.sqrt(mr) if rslora else ma / mr) * strength
        out.append(ExpertModule(kind, layer, scale, mr, n_in, n_out, n_expert, tensors, ab["A"], ab["B"]))
    return out


def check(path: Path, pairs: dict, rank_of, scale_of, g: "L.Geometry | None", errors: list, warnings: list, outlier: float) -> dict:
    """The audit of the expert tensors of the file `path` (its layout already checked): `pairs` {(kind, layer): {"A": name, "B": name}};
    `rank_of(stem)` / `scale_of(stem, rank)`: the config's rank and scale of a module. Shapes against the model geometry `g` (E, H, I, r; without it
    only A against B), finiteness, and ||scale x B_e A_e||_F of every expert (the r x r Grams: no dense delta is built). The norms are not
    compared with the base experts' (the pack's tensor table does not hold them): per kind the layers whose median is above `outlier` times the
    median of the layers' are flagged. Returns the verdict's `experts` section; faults go to `errors`, the missing base norms to `warnings`."""
    tensors = Tensors(path)
    bad, nonfinite, unpaired, ranks = [], [], [], set()
    norms: dict[str, list[tuple[int, np.ndarray]]] = {}
    zero_b = {}
    for (kind, layer), ab in sorted(pairs.items(), key=lambda kv: (kv[0][1], L.EXPERT_KIND[kv[0][0]])):
        where = f"{kind} of layer {layer}"
        if set(ab) != {"A", "B"}:
            unpaired.append(where)
            continue
        stem = ab["A"][len("base_model.model."):ab["A"].rindex(".lora_")]
        (_, sa, _), (_, sb, _) = tensors.table[ab["A"]], tensors.table[ab["B"]]
        mr = rank_of(stem)
        if not isinstance(mr, int) or mr < 1 or sa[0] != sb[1] or sa[0] % mr:
            bad.append(f"{where}: A {sa[0]} x {sa[1]} and B {sb[0]} x {sb[1]}, rank {mr}")
            continue
        n_expert = sa[0] // mr
        n_in, n_out = (None, None) if g is None else (g.n_embd, 2 * g.n_ff_exp) if kind == "experts.gate_up_proj" else (g.n_ff_exp, g.n_embd)
        if g is not None and (n_expert != g.n_expert or sa[1] != n_in or sb[0] != n_out):
            bad.append(f"{where}: {n_expert} experts of rank {mr}, A width {sa[1]}, B rows {sb[0]}; the model has {g.n_expert} experts, "
                       f"{n_in} in and {n_out} out")
            continue
        a, b = tensors.read(ab["A"]), tensors.read(ab["B"])
        if not (np.isfinite(a).all() and np.isfinite(b).all()):
            nonfinite.append(where)
            continue
        ranks.add(mr)
        ae, be = a.reshape(n_expert, mr, -1), b.reshape(sb[0], mr, n_expert).transpose(2, 0, 1)      # B_e[o, k] = b[o, k*E + e]
        gram = (np.matmul(ae, ae.transpose(0, 2, 1)).astype(np.float64) * np.matmul(be.transpose(0, 2, 1), be).astype(np.float64)).sum((1, 2))
        norms.setdefault(kind, []).append((layer, abs(scale_of(stem, mr)) * np.sqrt(np.maximum(gram, 0.0))))
        zero_b[kind] = zero_b.get(kind, 0) + int((np.abs(be).max((1, 2)) == 0).sum())
    for what, items in (("with only one of lora_A and lora_B", unpaired), ("with the wrong shape", bad), ("with non-finite weights", nonfinite)):
        if items:
            errors.append(f"{len(items)} expert module(s) {what}, e.g. {items[0]}")
    out = {"modules": sum(len(v) for v in norms.values()), "geometry_checked": g is not None, "ranks": sorted(ranks), "base_norms": False,
           "kinds": {}, "flagged": []}
    for kind, rows in norms.items():
        allv = np.concatenate([n for _, n in rows])
        med = {layer: float(np.median(n)) for layer, n in rows}
        mid = float(np.median(list(med.values())))
        top = max(rows, key=lambda x: x[1].max())
        out["kinds"][kind] = {"layers": len(rows), "experts": int(allv.size), "zero_b": zero_b[kind], "median": float(np.median(allv)),
                              "p95": float(np.percentile(allv, 95)), "max": float(allv.max()), "max_at": [top[0], int(top[1].argmax())]}
        out["flagged"] += [{"kind": kind, "layer": layer, "median": m, "over_median": m / mid} for layer, m in med.items()
                           if mid and m > outlier * mid]
    if norms:
        warnings.append("expert delta norms ||s B A||_F are reported without the base experts' norms (the pack's tensor table has no routed "
                        "experts): no ratio to ||W||")
    if out["flagged"]:
        warnings.append(f"{len(out['flagged'])} expert layer(s) with a median delta norm above {outlier:g}x the kind's layer median, "
                        f"e.g. {out['flagged'][0]['kind']} layer {out['flagged'][0]['layer']}")
    return out
