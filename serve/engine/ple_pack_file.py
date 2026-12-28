"""Knowledge packs: files that replace rows of the model's per-layer embedding table (its n-gram table), per alias.

The file is PLEOVLY1, the layout of ngram-knowledge-injector (MIT, github.com/ortegaalfredo/ngram-knowledge-injector): a 128-byte
header, a JSON manifest, and per row a u64 row id and the row's Q8_0 bytes; ids ascend and the size is exact. A pack is named by
the first 16 hex of the sha256 of its rows (`digest`), its manifest left out. `convert` also reads ENGRAFT's `.pleo` (Apache-2.0,
github.com/fulvian/engraft-ngram: `PLEO`, u32 n, u32 width, i32 ids, f32 rows).

The packs of a running model, their registry and the engine's side of them: serve/engine/ple_packs.py.
"""
from __future__ import annotations

import hashlib
import json
import os
import struct
import threading
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np

MAGIC, PLEO, HEADER = b"PLEOVLY1", b"PLEO", 128
TENSOR = "per_layer_token_embd.weight"
Q8_0, F16, F32 = 8, 1, 0                    # ggml type ids
BLOCK = np.dtype([("scale", "<f2"), ("q", "i1", 32)])       # one Q8_0 block
ROWS_MAX = 1_000_000                        # the engine's PLE_PACK_ROWS_MAX
MANIFEST_MAX = 1 << 20


class PackError(ValueError):
    """The file is not a pack this model can use; the message says why."""


# ---- rows ----

def q8_0_encode(rows: np.ndarray) -> np.ndarray:
    """float32 [n, width] -> uint8 [n, width / 32 * 34], as ggml's reference encoder: scale = largest magnitude / 127 as f16, codes
    rounded half away from zero."""
    x = np.asarray(rows, np.float32).reshape(-1, 32)
    d = np.abs(x).max(axis=1) / np.float32(127)
    inv = np.divide(np.float32(1), d, out=np.zeros_like(d), where=d != 0)
    v = (x * inv[:, None]).astype(np.float64)
    out = np.empty(len(x), BLOCK)
    with np.errstate(over="ignore"):
        out["scale"] = d.astype(np.float16)
    out["q"] = np.trunc(v + np.copysign(0.5, v)).astype(np.int8)
    return out.view(np.uint8).reshape(len(rows), -1)


def record(row_bytes: int) -> np.dtype:
    return np.dtype([("id", "<u8"), ("row", "u1", row_bytes)])


def digest(ids: np.ndarray, rows: np.ndarray) -> str:
    return hashlib.sha256(_records(ids, rows).tobytes()).hexdigest()[:16]


def _records(ids, rows) -> np.ndarray:
    out = np.empty(len(ids), record(rows.shape[1]))
    out["id"], out["row"] = ids, rows
    return out


# ---- files ----

def read_pack(path) -> tuple[dict, int, np.ndarray, np.ndarray]:
    """(manifest, ggml type, ids, raw rows) of a PLEOVLY1 file; ids as the file has them. PackError when the header, the manifest or
    the size is not right."""
    size = os.path.getsize(path)
    with open(path, "rb") as f:
        h = f.read(HEADER)
        if len(h) != HEADER or h[:8] != MAGIC:
            raise PackError("not a PLEOVLY1 file")
        version, qtype, width, row_bytes, n, m = struct.unpack_from("<HxxIQQQQ", h, 8)
        if version != 1:
            raise PackError(f"PLEOVLY1 version {version}: only 1 is known")
        name = h[56:120].rstrip(b"\0").decode("utf-8", "replace")
        if name != TENSOR:
            raise PackError(f"it replaces rows of {name!r}, not of {TENSOR}")
        if not 1 <= n <= ROWS_MAX or not 0 <= m <= MANIFEST_MAX or not 1 <= row_bytes <= 4 * 4096 or not 1 <= width <= 4096:
            raise PackError(f"a header this server refuses ({n} rows of {width}, a manifest of {m} bytes)")
        if size != HEADER + m + n * (8 + row_bytes):
            raise PackError(f"{size} bytes, its header says {HEADER + m + n * (8 + row_bytes)}")
        try:
            manifest = json.loads(f.read(m)) if m else {}
        except ValueError:
            raise PackError("its manifest is not JSON") from None
        if not isinstance(manifest, dict):
            raise PackError("its manifest is not a JSON object")
        rec = np.fromfile(f, record(row_bytes), n)
    return {**manifest, "row_dim": width}, qtype, rec["id"].copy(), rec["row"].copy()


def _read_pleo(path) -> tuple[np.ndarray, np.ndarray]:
    size = os.path.getsize(path)
    with open(path, "rb") as f:
        head = f.read(12)
        if len(head) != 12:
            raise PackError("the file is cut")
        n, width = struct.unpack("<II", head[4:])
        if not 1 <= n <= ROWS_MAX or not 1 <= width <= 4096 or size != 12 + 4 * n + 4 * n * width:
            raise PackError(f"a .pleo of {n} rows of {width} does not have {size} bytes")
        return np.fromfile(f, "<i4", n).astype(np.int64), np.fromfile(f, "<f4", n * width).reshape(n, width)


def convert(path, table: dict, stock=None) -> tuple[dict, np.ndarray, np.ndarray, dict]:
    """Audit `path` (.plepatch or .pleo) for the model's `table` (the engine's identity of it): (manifest, ids ascending, Q8_0 rows,
    facts {table_checked, dropped}). A table that differs only in its sampled bytes is another quantization of the model: the row ids
    mean the same and a pack brings whole rows, so it is taken, with table_checked false. `stock(ids)` gives the table's own rows: those the file does not change are dropped. Nothing in
    the file is executed; its manifest is data."""
    if table.get("type") != "Q8_0":
        raise PackError(f"this model's table is {table.get('type')}; packs are for Q8_0 tables")
    with open(path, "rb") as f:
        head = f.read(8)
    if head == MAGIC:
        manifest, qtype, ids, raw = read_pack(path)
        width, theirs = manifest["row_dim"], manifest.get("table")
    elif head[:4] == PLEO:
        ids, raw = _read_pleo(path)
        manifest, qtype, width, theirs = {}, F32, raw.shape[1], None
    else:
        raise PackError("neither a .plepatch (PLEOVLY1) nor a .pleo file")
    if width != table["width"]:
        raise PackError(f"made for another table: its rows have {width} values, this model's {table['width']}")
    want = {Q8_0: width // 32 * 34, F16: 2 * width, F32: 4 * width}.get(qtype)
    if want is None:
        raise PackError(f"its rows are of ggml type {qtype}: only F32, F16 and Q8_0 are read")
    if theirs is not None:
        if not isinstance(theirs, dict):
            raise PackError("its manifest's table is not an object")
        differs = [k for k in ("rows", "width", "type", "multipliers", "head_sizes") if theirs.get(k) != table.get(k)]
        if differs:
            raise PackError(f"made for another table: {', '.join(differs)} differ from this model's")
    if head == MAGIC:
        if raw.shape[1] != want:
            raise PackError(f"rows of {raw.shape[1]} bytes, not {want}")
        if qtype != Q8_0:
            raw = np.ascontiguousarray(raw).view("<f4" if qtype == F32 else "<f2").astype(np.float32)
    if int(ids.min()) < 0 or int(ids.max()) >= table["rows"]:
        raise PackError(f"a row id outside this model's table of {table['rows']} rows")
    order = np.argsort(ids, kind="stable")
    ids, raw = ids[order].astype(np.uint64), raw[order]
    if len(ids) > 1 and (ids[1:] == ids[:-1]).any():
        raise PackError("it has a row twice")
    if raw.dtype != np.uint8:
        if not np.isfinite(raw).all():
            raise PackError("a row is not finite")
        raw = q8_0_encode(raw)
    if not np.isfinite(np.ascontiguousarray(raw).view(BLOCK)["scale"]).all():
        raise PackError("a row is not finite")
    dropped = 0
    if stock is not None:
        same = (stock(ids) == raw).all(axis=1)
        dropped, ids, raw = int(same.sum()), ids[~same], raw[~same]
        if not len(ids):
            raise PackError("every row is the model's own: the pack would change nothing")
    return manifest, ids, np.ascontiguousarray(raw), {"table_checked": theirs is not None and theirs.get("sample_sha256") == table.get("sample_sha256"), "dropped": dropped}


def write_pack(path, manifest: dict, table: dict, ids: np.ndarray, rows: np.ndarray) -> None:
    """The pack as a new file (PLEOVLY1, `manifest` with the table's identity), complete or not there at all."""
    width, row_bytes = table["width"], rows.shape[1]
    manifest = {**manifest, "format": "ple-overlay-v1", "table_tensor": TENSOR, "row_dim": width, "qtype": "Q8_0",
                "bytes_per_row": row_bytes, "n_rows": len(ids), "table": table}
    text = json.dumps(manifest, ensure_ascii=False).encode()
    if len(text) > MANIFEST_MAX:
        raise PackError("its manifest is larger than 1 MiB")
    head = bytearray(HEADER)
    head[:8] = MAGIC
    struct.pack_into("<HHIQQQQ", head, 8, 1, 0, Q8_0, width, row_bytes, len(ids), len(text))
    head[56:56 + len(TENSOR)] = TENSOR.encode()
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f".{path.name}.{os.getpid()}.{threading.get_ident()}.tmp")
    try:
        with open(tmp, "xb") as f:
            f.write(head + text)
            f.write(_records(ids, rows).tobytes())
            f.flush()
            os.fsync(f.fileno())
        os.link(tmp, path)                       # (fails when the version is there: a pack file is written once)
    finally:
        tmp.unlink(missing_ok=True)


# ---- the model's own table (`model`: a serve.engine.lora_audit.Pack of the model file) ----

def stock_rows(model, ids: np.ndarray) -> np.ndarray:
    """Rows of the model file's table, as they are stored."""
    t = model.tensors[TENSOR]
    row_bytes = int(t["bytes"]) // int(t["shape"][1])
    out = np.empty((len(ids), row_bytes), np.uint8)
    fd = os.open(model.path, os.O_RDONLY)
    try:
        def part(lo):
            for i in range(lo, min(lo + 512, len(ids))):
                out[i] = np.frombuffer(os.pread(fd, row_bytes, model.goff + t["offset"] + int(ids[i]) * row_bytes), np.uint8)
        with ThreadPoolExecutor(16) as pool:
            list(pool.map(part, range(0, len(ids), 512)))
    finally:
        os.close(fd)
    return out


def table_identity(model) -> dict:
    """What a pack must have been made for: the table's size and type, the n-gram hash's constants, and a hash over 4096 rows (the
    engine's ple_table_identity, src/models/qwen4exp/kernels/ple_pack.cpp)."""
    t = model.tensors.get(TENSOR)
    if t is None:
        raise PackError("this model has no n-gram table")
    width, rows = (int(n) for n in t["shape"])
    kv = {k.split(".ple.", 1)[1]: v for k, v in model.meta["gguf_kv"].items() if ".ple." in k}
    ids = np.arange(4096, dtype=np.uint64) * np.uint64(rows // 4096)
    return {"rows": rows, "width": width, "type": t["type"], "multipliers": kv["layer_multipliers"],
            "head_sizes": kv["head_vocab_sizes"], "sample_sha256": hashlib.sha256(stock_rows(model, ids).tobytes()).hexdigest()}
