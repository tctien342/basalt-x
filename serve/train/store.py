"""The training jobs: one JSON document each in `<root>/jobs.sqlite`, and a folder `<root>/jobs/<id>/` with what the
trainer reads and writes (train/: job.json, data/, state.json, metrics.jsonl, checkpoints/, versions/, control, log.txt).
Also the job's settings (`config`, the trainer's job.json keys) and the night queue's. Stdlib only."""
from __future__ import annotations

import copy
import json
import math
import os
import re
import secrets
import shutil
import sqlite3
import threading
import time
from contextlib import closing
from pathlib import Path
from zoneinfo import ZoneInfo, ZoneInfoNotFoundError

# draft (no usable data yet) / preparing (importing) / ready / queued / running / pausing / paused / evaluating / done / stopped / failed
STATES = ("draft", "preparing", "ready", "queued", "running", "pausing", "paused", "evaluating", "done", "stopped", "failed")
ACTIVE = ("running", "pausing", "evaluating")       # the engine-or-cards states; a system-paused job counts too (`current`)
JOB_ID = re.compile(r"t-[0-9]{8}-[0-9a-f]{4}")
VERSION = re.compile(r"v([1-9][0-9]*)")

DEFAULT_CONFIG = {"base": None, "rank": 16, "alpha": 16.0, "dropout": 0.0, "targets": ["attention", "gdn"], "lr": 1e-4,
                  "warmup": 20, "schedule": "cosine", "batch_tokens": 4096, "grad_accum": 1, "max_len": 4096,
                  "max_steps": 1000, "epochs": 3.0, "weight_decay": 0.01, "clip": 1.0, "seed": 42, "eval_every": 50,
                  "save_every": 50, "early_stop": {"metric": "eval_loss", "patience": 5, "min_delta": 0.002},
                  "init_from": None}
# key -> (kind, lowest, highest)
_RANGES = {"rank": (int, 1, 64), "alpha": (float, 0.1, 512), "dropout": (float, 0, 0.5), "lr": (float, 1e-7, 1e-2),
           "warmup": (int, 0, 10000), "batch_tokens": (int, 256, 32768), "grad_accum": (int, 1, 64),
           "max_len": (int, 128, 16384), "max_steps": (int, 1, 100000), "epochs": (float, 0.1, 100),
           "weight_decay": (float, 0, 1), "clip": (float, 0, 100), "seed": (int, 0, 2**31 - 1),
           "eval_every": (int, 1, 100000), "save_every": (int, 1, 100000)}
DEFAULT_QUEUE = {"start": "23:00", "end": "07:00", "tz": "Asia/Ho_Chi_Minh", "enabled": True, "idle_min": 10}


class Invalid(ValueError):
    """Bad input, by field: {"errors": {field: reason}}."""

    def __init__(self, errors: dict):
        super().__init__("; ".join(f"{k}: {v}" for k, v in errors.items()))
        self.errors = errors


def _number(value, kind, low, high) -> str | None:
    ok = isinstance(value, int) if kind is int else isinstance(value, (int, float))
    if isinstance(value, bool) or not ok or not math.isfinite(value) or not low <= value <= high:
        return f"a {'whole number' if kind is int else 'number'} from {low:g} to {high:g}"
    return None


def check_config(spec, current: dict | None = None) -> dict:
    """`spec` over `current` (else the defaults), checked; Invalid names every bad key."""
    if spec is None:
        spec = {}
    if not isinstance(spec, dict):
        raise Invalid({"config": "an object"})
    errors, out = {}, {**copy.deepcopy(DEFAULT_CONFIG), **copy.deepcopy(current or {})}
    for key, value in spec.items():
        if key in _RANGES:
            why = _number(value, *_RANGES[key])
            if why:
                errors[key] = why
        elif key == "targets":
            if not isinstance(value, list) or not value or not set(value) <= {"attention", "gdn"}:
                errors[key] = 'a list of "attention" and "gdn"'
        elif key == "schedule":
            if value != "cosine":
                errors[key] = '"cosine"'
        elif key == "base":
            if value is not None and not (isinstance(value, str) and 0 < len(value) <= 120):
                errors[key] = "a model alias"
        elif key == "init_from":
            if value is not None and not (isinstance(value, str) and VERSION.fullmatch(value)):
                errors[key] = 'null or a version such as "v1"'
        elif key == "early_stop":
            if not isinstance(value, dict) or set(value) - {"metric", "patience", "min_delta"} \
                    or value.get("metric", "eval_loss") != "eval_loss" \
                    or _number(value.get("patience", 5), int, 0, 100) or _number(value.get("min_delta", 0.0), float, 0, 1):
                errors[key] = "{patience: 0-100, min_delta: 0-1}"
            else:
                value = {**DEFAULT_CONFIG["early_stop"], **value}
        else:
            errors[key] = "unknown setting"
        if key not in errors:
            out[key] = value
    if errors:
        raise Invalid(errors)
    return out


def check_queue(spec, current: dict) -> dict:
    if not isinstance(spec, dict):
        raise Invalid({"window": "an object"})
    errors, out = {}, dict(current)
    for key, value in spec.items():
        if key in ("start", "end"):
            if not isinstance(value, str) or not re.fullmatch(r"([01]\d|2[0-3]):[0-5]\d", value):
                errors[key] = "a time such as 23:00"
        elif key == "tz":
            try:
                ZoneInfo(value)
            except (ZoneInfoNotFoundError, ValueError, TypeError):
                errors[key] = "an IANA zone such as Asia/Ho_Chi_Minh"
        elif key == "enabled":
            if not isinstance(value, bool):
                errors[key] = "true or false"
        elif key == "idle_min":
            why = _number(value, float, 0, 1440)
            if why:
                errors[key] = why
        else:
            errors[key] = "unknown setting"
        if key not in errors:
            out[key] = value
    if not errors and out["start"] == out["end"]:
        errors["end"] = "another time than the start"
    if errors:
        raise Invalid(errors)
    return out


def read_json(path, default=None):
    try:
        with open(path, encoding="utf-8") as f:
            return json.load(f)
    except (OSError, ValueError):
        return default


def read_lines(path) -> list[dict]:
    """The objects of a JSON-lines file; a missing file or a half-written line is skipped."""
    out = []
    try:
        with open(path, encoding="utf-8") as f:
            for line in f:
                try:
                    row = json.loads(line)
                except ValueError:
                    continue
                if isinstance(row, dict):
                    out.append(row)
    except OSError:
        pass
    return out


def write_text(path, text: str) -> None:
    """Atomic: a reader (the trainer) sees the old file or the new one."""
    tmp = f"{path}.{os.getpid()}.{threading.get_ident()}.tmp"
    with open(tmp, "w", encoding="utf-8") as f:
        f.write(text)
    os.replace(tmp, path)


def write_lines(path, rows) -> None:
    write_text(path, "".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows))


class Store:
    def __init__(self, root: str, clock=time.time):
        self.root, self.clock = Path(root), clock
        (self.root / "jobs").mkdir(parents=True, exist_ok=True)
        self.lock = threading.RLock()
        with self.lock, closing(self._db()) as db, db:
            db.execute("CREATE TABLE IF NOT EXISTS jobs (id TEXT PRIMARY KEY, doc TEXT NOT NULL)")
            db.execute("CREATE TABLE IF NOT EXISTS meta (key TEXT PRIMARY KEY, value TEXT NOT NULL)")

    def _db(self):
        return sqlite3.connect(self.root / "jobs.sqlite", timeout=30)

    def folder(self, ident: str) -> Path:
        if not JOB_ID.fullmatch(ident):
            raise KeyError(ident)
        return self.root / "jobs" / ident

    # -- jobs --
    def create(self, name: str, about: str, data: dict, config: dict) -> dict:
        now = self.clock()
        with self.lock:
            while True:
                ident = f"t-{time.strftime('%Y%m%d', time.gmtime(now))}-{secrets.token_hex(2)}"
                if self.get(ident) is None:
                    break
            job = {"id": ident, "name": name, "about": about, "state": "draft", "stage": "train", "mode": "now",
                   "hold": None, "why": "", "asap": False, "created": now, "updated": now, "data": data, "testset": [],
                   "config": config, "run": {"started": False}, "versions": [], "adapter": None, "busy": None,
                   "progress": {}}
            (self.folder(ident) / "data").mkdir(parents=True, exist_ok=True)
            self._put(job)
        return job

    def _put(self, job: dict) -> None:
        with closing(self._db()) as db, db:
            db.execute("INSERT OR REPLACE INTO jobs (id, doc) VALUES (?, ?)", (job["id"], json.dumps(job, ensure_ascii=False)))

    def get(self, ident: str) -> dict | None:
        with self.lock, closing(self._db()) as db:
            row = db.execute("SELECT doc FROM jobs WHERE id = ?", (ident,)).fetchone()
        return json.loads(row[0]) if row else None

    def jobs(self) -> list[dict]:
        with self.lock, closing(self._db()) as db:
            rows = db.execute("SELECT doc FROM jobs").fetchall()
        return sorted((json.loads(r[0]) for r in rows), key=lambda j: (j["created"], j["id"]))

    def update(self, ident: str, change=None, **fields) -> dict | None:
        """Set `fields` and/or call `change(job)` on the stored job; None when it is gone."""
        with self.lock:
            job = self.get(ident)
            if job is None:
                return None
            job.update(fields)
            if change is not None:
                change(job)
            job["updated"] = self.clock()
            self._put(job)
        return job

    def delete(self, ident: str) -> None:
        with self.lock, closing(self._db()) as db, db:
            db.execute("DELETE FROM jobs WHERE id = ?", (ident,))
        shutil.rmtree(self.folder(ident), ignore_errors=True)

    def current(self) -> dict | None:
        """The job that has started and has not ended or been paused by the owner: there is at most one."""
        return next((j for j in self.jobs() if j["state"] in ACTIVE or (j["state"] == "paused" and j["hold"] != "user")), None)

    # -- meta: the queue order and its settings --
    def meta(self, key: str, default=None):
        with self.lock, closing(self._db()) as db:
            row = db.execute("SELECT value FROM meta WHERE key = ?", (key,)).fetchone()
        return json.loads(row[0]) if row else default

    def set_meta(self, key: str, value) -> None:
        with self.lock, closing(self._db()) as db, db:
            db.execute("INSERT OR REPLACE INTO meta (key, value) VALUES (?, ?)", (key, json.dumps(value)))

    def queue(self) -> list[str]:
        """The ids of the queued jobs in their order."""
        with self.lock:
            queued = [j["id"] for j in self.jobs() if j["state"] == "queued"]
            order = [i for i in self.meta("order", []) if i in queued]
        return order + [i for i in queued if i not in order]

    def set_order(self, order: list[str]) -> None:
        self.set_meta("order", order)

    def queue_settings(self) -> dict:
        return {**DEFAULT_QUEUE, **self.meta("queue", {})}

    # -- versions --
    def version_dirs(self, ident: str) -> dict[int, Path]:
        """{N: folder} of the versions a run exported: a whole PEFT folder `versions/vN`."""
        out = {}
        try:
            for d in (self.folder(ident) / "versions").iterdir():
                m = VERSION.fullmatch(d.name)
                if m and (d / "adapter_config.json").is_file() and (d / "adapter_model.safetensors").is_file():
                    out[int(m.group(1))] = d
        except OSError:
            pass
        return dict(sorted(out.items()))
