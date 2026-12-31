"""What the trainer reads of a Basalt pack: dense tensors dequantized under their checkpoint names' order, expert blobs and n-gram
rows by mmap. The pack is opened read-only and never copied."""
from __future__ import annotations

import json
import os
import time
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch

import model_file
from serve.engine.lora import Geometry, gdn_index
from serve.engine.ple_pack_file import table_identity
from train.dequant import NVFP4, dequantize, row_bytes


@dataclass(frozen=True)
class Config:
    """The text model's shape and constants, all from the pack's metadata."""
    n_layers: int
    n_embd: int
    n_vocab: int
    n_head: int
    n_head_kv: int
    head_dim: int
    n_rot: int
    rope_theta: float
    eps: float
    attn_every: int
    k_heads: int                # GDN key heads, value heads, head width
    v_heads: int
    gdn_head: int
    n_expert: int
    top_k: int
    n_ff: int
    hc: int
    idx_heads: int              # QSA's indexer: query heads, head width, token budget, block
    idx_dim: int
    idx_budget: int
    idx_block: int
    ple_layer: int              # -1: none
    ple_mult: tuple[int, ...]
    ple_vocab: tuple[int, ...]
    ple_offset: tuple[int, ...]
    ple_heads_per_ngram: int
    ple_eos: int
    ple_dilation: int

    @classmethod
    def from_meta(cls, meta: dict) -> "Config":
        kv = meta["gguf_kv"]
        if kv.get("general.architecture") != "qwen4exp":
            raise ValueError(f"the trainer knows qwen4exp packs, not {kv.get('general.architecture')!r}")

        def g(key, default=None):
            v = kv.get("qwen4exp." + key, default)
            if v is None:
                raise ValueError(f"the pack's metadata has no qwen4exp.{key}")
            return v
        if not g("expert_weights_norm", True) or g("ssm.output_gate_activation", "sigmoid") != "sigmoid":
            raise ValueError("the trainer is built for Flash-Next's router and GDN gate (renormalised weights, sigmoid)")
        if kv.get("qwen4exp.rope.scaling.type", "none") != "none":
            raise ValueError("the trainer turns positions by the plain RoPE only; this pack's is scaled (Agnes-3.1-Pro): it would train another model")
        layers = g("ple.layers", [])
        return cls(int(g("block_count")), int(g("embedding_length")), int(max(meta["tensors"]["output.weight"]["shape"])),
                   int(g("attention.head_count")), int(g("attention.head_count_kv")), int(g("attention.key_length")),
                   int(g("rope.dimension_count")), float(g("rope.freq_base")), float(g("attention.layer_norm_rms_epsilon")),
                   int(g("full_attention_interval")), int(g("ssm.group_count")), int(g("ssm.time_step_rank")),
                   int(g("ssm.state_size")), int(g("expert_count")), int(g("expert_used_count")),
                   int(g("expert_feed_forward_length")), int(g("hyper_connection.count")),
                   int(g("attention.indexer.head_count")), int(g("attention.indexer.key_length")),
                   int(g("attention.indexer.top_k")), int(max(g("attention.compress_ratios"))),
                   int(layers[0]) if layers else -1, tuple(g("ple.layer_multipliers", ())), tuple(g("ple.head_vocab_sizes", ())),
                   tuple(g("ple.head_offsets", ())), int(g("ple.heads_per_ngram", 0)), int(g("ple.eos_token_id", 0)),
                   int(g("ple.ngram_size", 0)))

    def is_attn(self, layer: int) -> bool:
        return layer % self.attn_every == self.attn_every - 1


# the GDN tensors whose value heads the pack stores in its own order (tools/convert/checkpoint_tensors.py): the axis of the reordered
# index, where the value part starts (in heads' worth of rows) and the rows per head; `Pack.dense` undoes it, so the trainer (and the
# PEFT adapter it writes) works in the checkpoint's order.
_REORDERED = {"attn_qkv.weight": (0, True, True), "attn_gate.weight": (0, False, True), "ssm_out.weight": (1, False, True),
              "ssm_conv1d.weight": (0, True, True), "ssm_alpha.weight": (0, False, False), "ssm_beta.weight": (0, False, False),
              "ssm_a": (0, False, False), "ssm_dt.bias": (0, False, False)}


EXPERT_TAIL = 16                            # an NVFP4 expert ends in FP32 {gate, up, down, 0}: the factors of its matrices
PLE_READERS = 32                            # threads that read n-gram rows: each is a page of its own on the disk


KEEP_FREE = 12 << 30                        # RAM that stays available beside the experts in the page cache
WARM_THREADS, WARM_CHUNK = 8, 8 << 20


def available() -> int:
    """Bytes of RAM a program can still have, the page cache included."""
    with open("/proc/meminfo", encoding="ascii") as f:
        return next(int(line.split()[1]) << 10 for line in f if line.startswith("MemAvailable"))


def warm(path: str | Path, off: int, size: int, keep: int = KEEP_FREE) -> bool:
    """Reads a part of a file into the page cache, in file order, and says whether; not when fewer than `keep` bytes of RAM would be left: a
    cache that is too small loses each page before its next use. The threads run on the NUMA nodes in turn, so that every node gets its share."""
    if available() < size + keep:
        return False
    nodes = []
    for f in sorted(Path("/sys/devices/system/node").glob("node*/cpulist")):
        cpus = {c for r in f.read_text().split(",") if r.strip() for c in range(int(r.split("-")[0]), int(r.split("-")[-1]) + 1)} & os.sched_getaffinity(0)
        if cpus:
            nodes.append(cpus)
    fd = os.open(path, os.O_RDONLY)

    def read(k: int) -> None:
        if nodes:
            os.sched_setaffinity(0, nodes[k % len(nodes)])                          # of this thread
        buffer = memoryview(bytearray(WARM_CHUNK))
        for at in range(off + k * WARM_CHUNK, off + size, WARM_THREADS * WARM_CHUNK):
            os.preadv(fd, [buffer[:min(WARM_CHUNK, off + size - at)]], at)
    try:
        with ThreadPoolExecutor(WARM_THREADS) as pool:
            list(pool.map(read, range(WARM_THREADS)))
    finally:
        os.close(fd)
    return True


class Pack:
    def __init__(self, path: str | Path):
        self.file = model_file.ModelFile(str(path))
        self.meta = json.loads(self.file.read("meta"))
        self.cfg = Config.from_meta(self.meta)
        self.geometry = Geometry.from_meta(self.meta)
        self.tensors = self.meta["tensors"]
        self._maps: dict[str, np.memmap] = {}
        self.expert_layout = self._expert_layout()
        path, off, _ = self.file.at("gguf")
        table = self.tensors.get("per_layer_token_embd.weight")
        if table is not None:
            self._ple_at = off + table["offset"]
            self._ple_fd = os.open(path, os.O_RDONLY)
            os.posix_fadvise(self._ple_fd, self._ple_at, table["bytes"], os.POSIX_FADV_RANDOM)
            self._readers = ThreadPoolExecutor(PLE_READERS)

    def section(self, name: str) -> np.memmap:
        if name not in self._maps:
            path, off, size = self.file.at(name)
            self._maps[name] = np.memmap(path, dtype=np.uint8, mode="r", offset=off, shape=(size,))
        return self._maps[name]

    def raw(self, name: str) -> tuple[torch.Tensor, int, tuple[int, ...]]:
        """A tensor's stored bytes (copied off the mmap), its GGUF type and its shape with the fastest dimension last."""
        t = self.tensors[name]
        data = np.array(self.section("gguf")[t["offset"]:t["offset"] + t["bytes"]])
        return torch.from_numpy(data), int(t["type_id"]), tuple(int(d) for d in reversed(t["shape"]))

    def dense(self, name: str, dtype=torch.float32, device="cpu") -> torch.Tensor:
        """A dense tensor's values, its GDN value heads in the checkpoint's order."""
        raw, qtype, shape = self.raw(name)
        w = dequantize(raw.to(device), qtype, shape, dtype)
        rule = _REORDERED.get(name.split(".", 2)[-1]) if name.startswith("blk.") else None
        if rule is not None:
            axis, after_qk, wide = rule
            g = self.geometry
            idx = gdn_index(w.shape[axis], 2 * g.k_heads * g.head if after_qk else 0, g, None if wide else 1)
            w = w.index_select(axis, torch.from_numpy(np.argsort(idx)).to(w.device))
        return w

    # ---- experts ----
    def warm_experts(self) -> None:
        """Every expert into the page cache when the RAM allows it: a step reads nearly all of them, twice."""
        path, off, size = self.file.at("experts")
        t0 = time.time()
        if warm(path, off, size):
            print(f"experts into RAM: {size / 1e9:.1f} GB in {time.time() - t0:.0f} s", flush=True)
        else:
            print(f"experts stay on disk: {available() >> 30} GiB of RAM available, {size + KEEP_FREE >> 30} needed", flush=True)

    def _expert_layout(self) -> dict[int, tuple[int, int, int, int]]:
        """layer -> (gate/up type, down type, offset in the `experts` section, bytes of one expert)."""
        lines = self.file.read("experts.layout").decode().splitlines()
        if not lines[0].startswith(("# experts v5:", "# experts v6:")):
            raise ValueError(f"experts.layout: {lines[0][:40]!r}: the trainer reads versions 5 and 6 (one type for gate and up)")
        out = {}
        for line in lines[1:]:
            layer, gu, down, off, size = (int(x) for x in line.split())
            c = self.cfg
            if (gu == NVFP4) != (down == NVFP4):
                raise ValueError(f"experts.layout: layer {layer}: NVFP4 beside type {down if gu == NVFP4 else gu} is not supported")
            want = 2 * c.n_ff * row_bytes(gu, c.n_embd) + c.n_embd * row_bytes(down, c.n_ff) + (EXPERT_TAIL if gu == NVFP4 else 0)
            if size != want:
                raise ValueError(f"experts.layout: layer {layer}: {size} bytes an expert, its types make {want}")
            out[layer] = (gu, down, off, size)
        return out

    def expert_blobs(self, layer: int) -> np.ndarray:
        """[experts, bytes]: a layer's experts as stored, each gate rows | up rows | down rows, NVFP4 with the factors behind them (a view of the mmap)."""
        _, _, off, size = self.expert_layout[layer]
        return self.section("experts")[off:off + size * self.cfg.n_expert].reshape(self.cfg.n_expert, size)

    # ---- the n-gram table (PLE) ----
    def ple_rows(self, rows: np.ndarray) -> torch.Tensor:
        """The table's rows, [..., row width] f32: read on demand, the table is 54 GB."""
        t = self.tensors["per_layer_token_embd.weight"]
        uniq, back = np.unique(rows.reshape(-1), return_inverse=True)
        vals = dequantize(torch.from_numpy(self.ple_raw(uniq)).reshape(-1), int(t["type_id"]), (uniq.size, int(t["shape"][0])))
        return vals[torch.from_numpy(back.reshape(-1))].view(*rows.shape, -1)

    def ple_table(self) -> dict:
        """What a knowledge pack says it was made for."""
        path, off, _ = self.file.at("gguf")
        return table_identity(SimpleNamespace(tensors=self.tensors, meta=self.meta, path=path, goff=off))

    def ple_raw(self, uniq: np.ndarray) -> np.ndarray:
        """Rows as stored, [n, bytes]; `uniq` ascending."""
        t = self.tensors["per_layer_token_embd.weight"]
        width, n_rows = (int(d) for d in t["shape"])
        size = row_bytes(int(t["type_id"]), width)
        if uniq.size and (uniq[0] < 0 or uniq[-1] >= n_rows):
            raise ValueError("an n-gram row outside the table")
        raw = bytearray(uniq.size * size)
        view = memoryview(raw)

        def read(part: range) -> None:
            for i in part:
                if os.preadv(self._ple_fd, [view[i * size:(i + 1) * size]], self._ple_at + int(uniq[i]) * size) != size:
                    raise OSError("the pack ended inside the n-gram table")
        list(self._readers.map(read, (range(i, uniq.size, PLE_READERS) for i in range(PLE_READERS))))
        return np.frombuffer(raw, np.uint8).reshape(uniq.size, size)
