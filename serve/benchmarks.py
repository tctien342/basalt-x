"""The results of the console's benchmark (ui/src/features/engine/bench.ts), one row each in an SQLite file, so that aliases and releases can be compared later and from any browser.
Each row names the model and the pack it was measured with, which the server knows; the list has the rows of the model in use, of all its packs.
The page measures; the server only checks the form and keeps them, the newest KEPT. Stdlib only."""
from __future__ import annotations

import json
import math
import sqlite3
import threading
import time
from contextlib import closing
from pathlib import Path

from serve.train.store import Invalid

KEPT = 1000
ROWS = ("conv", "struct", "prose", "prefill")
FIGURES = {"tps", "n", "est", "acc", "len", "each"}      # each: the mean speed of one request, when several ran at once
PARALLEL = (1, 2, 4)
TEXTS = {"model": 200, "gpu": 200, "cpu": 200, "build": 200}
LISTS = {"setup": 12, "speedups": 12}      # what was set for the alias then, and what of the engine's own made it fast: at most so many short texts
WORDS_MAX = 120


def _number(v) -> bool:
    return type(v) in (int, float) and math.isfinite(v) and v >= 0


def _row(r) -> bool:
    return isinstance(r, dict) and not set(r) - FIGURES and _number(r.get("tps")) and _number(r.get("n")) and type(r.get("est")) is bool and all(r.get(k) is None or _number(r[k]) for k in ("acc", "len", "each"))


class Benchmarks:
    def __init__(self, path: str, clock=time.time, base: str = "", pack: str = "", first: bool = True, size: int = 0):
        """`base`: the model in use, `pack` its file and `size` that file's bytes, 0 when not known; `first`: rows from before 2026-12-28, which name neither, are this model's."""
        self.path, self.clock, self.lock = Path(path), clock, threading.Lock()
        self.base, self.pack, self.first, self.size = base, pack, first, size

    def _db(self):
        self.path.parent.mkdir(parents=True, exist_ok=True)
        db = sqlite3.connect(self.path, timeout=30)
        db.execute("CREATE TABLE IF NOT EXISTS runs (id INTEGER PRIMARY KEY AUTOINCREMENT, at REAL NOT NULL, doc TEXT NOT NULL)")
        return closing(db)

    def list(self) -> dict:
        with self.lock, self._db() as db:
            rows = db.execute("SELECT id, at, doc FROM runs ORDER BY id DESC").fetchall()
        runs = [{**json.loads(doc), "id": i, "at": at} for i, at, doc in rows]
        for r in runs:
            if self.size and r.get("pack") == self.pack:
                r.setdefault("size", self.size)      # rows from before 2026-12-31 do not say it
        return {"available": True, "runs": [r for r in runs if (r["base"] == self.base if "base" in r else self.first)]}

    def save(self, spec: dict) -> dict:
        """{"model", "gpu", "cpu", "build", "setup": [text], "speedups"?: [text], "rows": {conv, struct, prose, prefill}, "shared": other requests ran too, "parallel": requests at once} -> the kept run."""
        errors = {k: f"a text of at most {n} characters" for k, n in TEXTS.items() if not isinstance(spec.get(k), str) or len(spec[k]) > n}
        if not errors and not spec["model"].strip():
            errors["model"] = "which alias was measured"
        rows, lists = spec.get("rows"), {k: spec.get(k) for k in LISTS if k != "speedups" or k in spec}      # a page from before 2026-12-31 does not send them
        for k, v in lists.items():
            if not isinstance(v, list) or len(v) > LISTS[k] or not all(isinstance(t, str) and len(t) <= WORDS_MAX for t in v):
                errors[k] = f"at most {LISTS[k]} short texts"
        if not isinstance(rows, dict) or set(rows) != set(ROWS) or not all(map(_row, rows.values())):
            errors["rows"] = "the figures of " + ", ".join(ROWS)
        if type(spec.get("shared", False)) is not bool:
            errors["shared"] = "true or false"
        if type(spec.get("parallel", 1)) is not int or spec.get("parallel", 1) not in PARALLEL:
            errors["parallel"] = "one of " + ", ".join(map(str, PARALLEL))
        if set(spec) - {*TEXTS, *LISTS, "rows", "shared", "parallel"}:
            errors["body"] = "model, gpu, cpu, build, setup, speedups, rows, shared, parallel"
        if errors:
            raise Invalid(errors)
        at, doc = self.clock(), {**{k: spec[k] for k in TEXTS}, **lists, "rows": rows, "shared": spec.get("shared", False), "parallel": spec.get("parallel", 1), "base": self.base, "pack": self.pack, **({"size": self.size} if self.size else {})}
        with self.lock, self._db() as db, db:
            i = db.execute("INSERT INTO runs (at, doc) VALUES (?, ?)", (at, json.dumps(doc, ensure_ascii=False))).lastrowid
            db.execute("DELETE FROM runs WHERE id <= ?", (i - KEPT,))
        return {**doc, "id": i, "at": at}

    def delete(self, ident: int) -> dict:
        with self.lock, self._db() as db, db:
            if not db.execute("DELETE FROM runs WHERE id = ?", (ident,)).rowcount:
                raise KeyError("there is no such run")
        return {"id": ident, "deleted": True}
