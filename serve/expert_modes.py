"""Expert modes: a request, or an alias by default (`defaults.expert_mode`), may let the router pick among a part of each layer's experts
only. The lists are those that published "pruned" models kept (for code, for everyday use, ...); the model file stays whole, and what is
not on the list is simply never picked (engine: kernels/expert_set.hpp).

A list is a file `<id>.json` in the folder `expert-modes` beside the model's adapters:
{"name", "about", "source", "n_expert": 512, "layers": {"0": [expert numbers], ...}}. `full` is the whole model and has no file.
The engine names a list by the digest of its table; its conversations are kept apart by that digest."""
from __future__ import annotations

import json
import re
import threading
from pathlib import Path

ID = re.compile(r"[a-z0-9][a-z0-9-]{0,39}")
FULL = "full"
LIBRARY: "Library | None" = None          # the server's (serve/server.py); None: no model with expert modes


def digest_of(table: bytes) -> str:
    """FNV-1a, as the engine's expert_set_digest."""
    h = 14695981039346656037
    for b in table:
        h = ((h ^ b) * 1099511628211) & 0xFFFFFFFFFFFFFFFF
    return f"{h:016x}"


def table_of(d: dict, layers: int, experts: int) -> bytes:
    """The engine's table of a list, layers x experts bytes with 1 = kept; ValueError names what is wrong."""
    rows = d.get("layers")
    if not isinstance(rows, dict) or set(rows) != {str(i) for i in range(layers)}:
        raise ValueError(f"layers: one list for each of the {layers} layers")
    out = bytearray(layers * experts)
    for key, ids in rows.items():
        if not isinstance(ids, list) or not all(type(e) is int and 0 <= e < experts for e in ids) or len(set(ids)) != len(ids) or not ids:
            raise ValueError(f"layer {key}: different expert numbers from 0 to {experts - 1}")
        for e in ids:
            out[int(key) * experts + e] = 1
    return bytes(out)


def known(ident) -> bool:
    if ident == FULL:
        return True
    try:
        return isinstance(ident, str) and LIBRARY is not None and bool(LIBRARY.digest(ident))
    except (ValueError, OSError):
        return False


def choices() -> list[dict]:
    """What a form offers: the whole model and every list."""
    return [{"value": FULL, "label": "Full model"},
            *({"value": r["id"], "label": r["name"], "help": r["about"]} for r in (LIBRARY.rows() if LIBRARY is not None else ()))]


def with_digest(sampling: dict | None) -> dict | None:
    """A request's sampling with `_experts`, the engine's name of the list its `expert_mode` names; never the client's own word."""
    out = {k: v for k, v in sampling.items() if k != "_experts"} if sampling and "_experts" in sampling else sampling
    mode = (out or {}).get("expert_mode")
    if mode is None or mode == FULL:
        return out
    if LIBRARY is None:
        raise ValueError("expert_mode: this server has no expert modes")
    return {**out, "_experts": LIBRARY.digest(mode)}


class Library:
    def __init__(self, folder: Path, engine, scratch: Path, layers: int, experts: int):
        self.dir, self.engine, self.scratch, self.layers, self.experts = Path(folder), engine, Path(scratch), layers, experts
        self.lock = threading.Lock()
        self._read: dict[str, tuple] = {}         # id -> ((mtime, size), digest, table, row for the page)
        self._there: list[str] = []               # digests the engine of `_gen` has, the one used last at the end
        self._gen = None

    def _entry(self, ident: str) -> tuple:
        """KeyError for an unknown list, ValueError for a broken file."""
        if not ID.fullmatch(ident):
            raise KeyError(ident)
        path = self.dir / f"{ident}.json"
        try:
            st = path.stat()
        except OSError:
            raise KeyError(ident) from None
        have = self._read.get(ident)
        if have is None or have[0] != (st.st_mtime_ns, st.st_size):
            d = json.loads(path.read_text())
            table = table_of(d, self.layers, self.experts)
            sizes = [len(v) for v in d["layers"].values()]
            row = {"id": ident, "name": str(d.get("name") or ident), "about": str(d.get("about") or ""), "source": str(d.get("source") or ""),
                   "kept": sum(sizes), "of": self.layers * self.experts, "fewest": min(sizes), "most": max(sizes)}
            have = self._read[ident] = ((st.st_mtime_ns, st.st_size), digest_of(table), table, row)
        return have

    def rows(self) -> list[dict]:
        out = []
        for path in sorted(self.dir.glob("*.json")):
            try:
                out.append(self._entry(path.stem)[3])
            except (KeyError, ValueError, OSError, AttributeError) as e:
                print(f"[server] expert mode {path.name}: {e}", flush=True)
        return out

    def path(self, ident: str) -> str:
        """The file of a list there is."""
        self._entry(ident)
        return str(self.dir / f"{ident}.json")

    def digest(self, ident: str | None) -> str | None:
        """What the engine calls the list `ident`; None for the whole model. ValueError for one there is not."""
        if ident is None or ident == FULL:
            return None
        try:
            return self._entry(ident)[1]
        except KeyError:
            raise ValueError(f"expert_mode: no list {ident!r} on this server") from None

    def ready(self, digest: str) -> None:
        """Return once the engine has the list; an engine that was started again gets it again."""
        with self.lock:
            gen = (id(self.engine), getattr(self.engine, "gen", 0))
            if self._gen != gen:
                self._gen, self._there = gen, [s["digest"] for s in json.loads(self.engine.expert_command("EXPERTS"))["sets"]]
            if digest in self._there:
                self._there.remove(digest)
                self._there.append(digest)
                return
            table = next((e[2] for e in self._read.values() if e[1] == digest), None)
            if table is None:
                raise ValueError("expert_mode: the list is gone")
            self.scratch.mkdir(parents=True, exist_ok=True)
            file = self.scratch / f"{digest}.bin"
            file.write_bytes(table)
            try:
                self.engine.expert_command(f"EXPERTS ADD {digest} {file}")
            except ValueError as e:
                if "places are taken" not in str(e) or not self._there:
                    raise
                self.engine.expert_command(f"EXPERTS DROP {self._there.pop(0)}")
                self.engine.expert_command(f"EXPERTS ADD {digest} {file}")
            self._there.append(digest)
