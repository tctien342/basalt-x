"""The training jobs: one JSON document each in `<root>/jobs.sqlite`, and a folder `<root>/jobs/<id>/` with what the
trainer reads and writes (train/: job.json, data/, state.json, metrics.jsonl, checkpoints/, versions/, control, log.txt).
Also the night queue's settings; a job's own are in settings.py. Stdlib only."""
from __future__ import annotations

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

# draft (no usable data yet) / preparing (importing) / ready / queued / answering (an expert list's job: the model writes the rows' answers) / running / pausing / paused /
# evaluating / done / stopped / failed
STATES = ("draft", "preparing", "ready", "queued", "answering", "running", "pausing", "paused", "evaluating", "done", "stopped", "failed")
ACTIVE = ("answering", "running", "pausing", "evaluating")       # the engine-or-cards states; a system-paused job counts too (`current`)
JOB_ID = re.compile(r"t-[0-9]{8}-[0-9a-f]{4}")
VERSION = re.compile(r"v([1-9][0-9]*)")

DEFAULT_QUEUE = {"start": "23:00", "end": "07:00", "tz": "Asia/Ho_Chi_Minh", "enabled": True, "idle_min": 10,
                 "on_request": "pause", "resume_after_s": 60, "prepare": "idle", "night_cards": "both"}
ON_REQUEST = ("pause", "keep")      # what a chat does to a pack's job on the lent card
NIGHT_CARDS = ("both", "one")       # what a pack's job gets inside the window while nobody asks: the engine sleeps, or it stays awake on the main card
PREPARE = ("idle", "night", "ask")  # when data are prepared for training: by themselves whenever the engine is idle, inside the window, or never
RESUME_S = (10, 3600)               # the range of `resume_after_s`


class Invalid(ValueError):
    """Bad input, by field: {"errors": {field: reason}}."""

    def __init__(self, errors: dict):
        super().__init__("; ".join(f"{k}: {v}" for k, v in errors.items()))
        self.errors = errors


def number_error(value, kind, low, high) -> str | None:
    ok = isinstance(value, int) if kind is int else isinstance(value, (int, float))
    if isinstance(value, bool) or not ok or not math.isfinite(value) or not low <= value <= high:
        return f"a {'whole number' if kind is int else 'number'} from {low:g} to {high:g}"
    return None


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
            why = number_error(value, float, 0, 1440)
            if why:
                errors[key] = why
        elif key == "on_request":
            if value not in ON_REQUEST:
                errors[key] = " or ".join(ON_REQUEST)
        elif key == "night_cards":
            if value not in NIGHT_CARDS:
                errors[key] = " or ".join(NIGHT_CARDS)
        elif key == "prepare":
            if value not in PREPARE:
                errors[key] = " or ".join(PREPARE)
        elif key == "resume_after_s":
            why = number_error(value, int, *RESUME_S)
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


def is_pack(job: dict) -> bool:
    """A knowledge pack's job: its rows are the learning text of a source, its settings the trainer's own."""
    return job["data"].get("source") == "knowledge"


def is_list(job: dict) -> bool:
    """A job that measures which experts the data use and makes a list of them (an expert mode); no weight is trained."""
    return job.get("kind") == "experts"


def is_lora(job: dict) -> bool:
    return not is_pack(job) and not is_list(job)


def read_json(path, default=None):
    try:
        with open(path, encoding="utf-8") as f:
            return json.load(f)
    except (OSError, ValueError):
        return default


def iter_lines(path):
    """The rows of one of our own files, one by one; none when it is missing."""
    if not os.path.isfile(path):
        return
    with open(path, encoding="utf-8") as f:
        for line in f:
            yield json.loads(line)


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
    def create(self, name: str, about: str, data: dict, config: dict, kind: str | None = None) -> dict:
        now = self.clock()
        with self.lock:
            while True:
                ident = f"t-{time.strftime('%Y%m%d', time.gmtime(now))}-{secrets.token_hex(2)}"
                if self.get(ident) is None:
                    break
            job = {"id": ident, "name": name, "about": about, "state": "draft", "stage": "train", "mode": "now",
                   "hold": None, "why": "", "asap": False, "created": now, "updated": now, "data": data, "testset": [],
                   "config": config, "run": {"started": False}, "versions": [], "adapter": None, "busy": None,
                   "progress": {}, **({"kind": kind} if kind else {})}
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

    def line(self) -> list[dict]:
        """The jobs that wait or are at work, in their order: one that was paused keeps its place among the queued."""
        with self.lock:
            jobs = {j["id"]: j for j in self.jobs() if j["state"] in ACTIVE or j["state"] in ("queued", "paused") and j["hold"] != "user"}
            order = [i for i in self.meta("order", []) if i in jobs]
        rest = [i for i in jobs if i not in order]
        return [jobs[i] for i in (*(i for i in rest if jobs[i]["state"] != "queued"), *order, *(i for i in rest if jobs[i]["state"] == "queued"))]

    def queue(self) -> list[str]:
        """The ids of the queued jobs in their order."""
        return [j["id"] for j in self.line() if j["state"] == "queued"]

    def set_order(self, order: list[str]) -> None:
        """`order` for the jobs in it; the others of the line stay where they are."""
        with self.lock:
            given = iter(order)
            self.set_meta("order", [next(given) if j["id"] in order else j["id"] for j in self.line()])

    def queue_settings(self) -> dict:
        return {**DEFAULT_QUEUE, **self.meta("queue", {})}

    # -- versions --
    def version_dirs(self, ident: str) -> dict[int, Path]:
        """{N: folder} of the versions a run exported: a whole PEFT folder `versions/vN`, a knowledge pack's file in it, or the expert lists with their report."""
        out = {}
        try:
            for d in (self.folder(ident) / "versions").iterdir():
                m = VERSION.fullmatch(d.name)
                if m and ((d / "pack.plepatch").is_file() or (d / "report.json").is_file() and any(d.glob("experts-*.json")) or (d / "adapter_config.json").is_file() and (d / "adapter_model.safetensors").is_file()):
                    out[int(m.group(1))] = d
        except OSError:
            pass
        return dict(sorted(out.items()))
