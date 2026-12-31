"""`ask(...)` of the owner's scripts (serve/prepare.py): a question that a worker sends over its pipe is put to the model that the owner chose for the job "data script", an alias
of this engine or the helper, and the answer goes back over the pipe. The script knows no address, key or other route and cannot name the model. Answers are
kept by their question, model and settings, so that the same is not asked again. The model gets no tools and no notes. Stdlib only."""
from __future__ import annotations

import hashlib
import json
import sqlite3
import threading
import time
from contextlib import closing
from pathlib import Path

from serve.helper import HERE, Away, Endpoint, Unusable
from serve.prepare import ScriptError
from serve.train.runner import AT_ONCE, Cancelled

JOB = "data-script"
BUSY = "a script is preparing rows"
PROMPT_MAX, SCHEMA_MAX = 60_000, 8 << 10    # characters of prompt and system together, and of a schema
TOKENS = (1, 4000)
TRIES = 2
KEPT_S = 90 * 86400.0
WAIT_S = 1.0


class Asker:
    """`train`: the TrainCenter, for its caller and its rules for an idle engine. `helper`: who does which job."""

    def __init__(self, train, helper, path):
        self.train, self.job, self.path, self.lock = train, helper.job(JOB, train.writer_alias), Path(path), threading.Lock()
        self.runs: set = set()

    def begin(self, limits: dict) -> "Asking":
        with self._db() as db, db:
            db.execute("DELETE FROM answers WHERE at < ?", (time.time() - KEPT_S,))
        run = Asking(self, limits)
        with self.lock:
            self.runs.add(run)
        return run

    def end(self, run: "Asking") -> None:
        run.halt()
        with self.lock:
            self.runs.discard(run)
            if not self.runs:
                self.train.runner.guests.pop(JOB, None)

    # -- kept answers --
    def _db(self):
        self.path.parent.mkdir(parents=True, exist_ok=True)
        db = sqlite3.connect(self.path, timeout=30)
        db.execute("CREATE TABLE IF NOT EXISTS answers (sha TEXT PRIMARY KEY, answer TEXT NOT NULL, at REAL NOT NULL)")
        return closing(db)

    def kept(self, sha: str) -> dict | None:
        with self._db() as db:
            row = db.execute("SELECT answer FROM answers WHERE sha = ?", (sha,)).fetchone()
        return json.loads(row[0]) if row else None

    def keep(self, sha: str, answer: dict) -> None:
        with self._db() as db, db:
            db.execute("INSERT OR REPLACE INTO answers (sha, answer, at) VALUES (?, ?, ?)", (sha, json.dumps(answer), time.time()))

    def settings(self, who) -> str:
        """What an answer hangs on besides the question."""
        if isinstance(who, Endpoint):
            return json.dumps({k: v for k, v in who.spec().items() if k not in ("key", "calls", "seconds")}, sort_keys=True)
        return f"{who} {self.train.svc.variants().get(who)!r}"


class Asking:
    """The questions of one run. `limits`: {"row", "run"}: calls of a row and of the run at most; a kept answer is none."""

    def __init__(self, asker: Asker, limits: dict):
        self.asker, self.limits, self.lock, self.stop = asker, limits, threading.Lock(), threading.Event()
        self.who = asker.job.endpoint() or asker.job.alias()        # chosen when the run began
        self.flying: set[threading.Event] = set()
        self.calls = self.found = self.tokens_in = self.tokens_out = 0
        self.why = ""                                               # why the engine does not take a call now
        self.took, self.by = 0.0, {}                                # {(model, where): answers}
        self.waits, self.since, self.waited = 0, 0.0, 0.0           # the time in which at least one row waited for the model

    def told(self) -> dict:
        side = self.who.calls if isinstance(self.who, Endpoint) else AT_ONCE
        return {"calls": self.calls, "kept": self.found, "tokens": [self.tokens_in, self.tokens_out], "seconds": round(self.took, 1), "side": side,
                "by": [{"model": m, "at": at, "answers": n} for (m, at), n in self.by.items()]}

    def mark(self) -> str:
        """What the answers hang on besides the questions."""
        return self.asker.settings(self.who)

    def halt(self) -> None:
        self.stop.set()
        with self.asker.train.runner.lock:
            for cancel in list(self.flying):
                cancel.set()

    def idle_s(self) -> float:
        """Seconds that do not count for the run's time limit."""
        with self.lock:
            return self.waited + (time.monotonic() - self.since if self.waits else 0.0)

    @staticmethod
    def checked(spec) -> tuple[list[dict], dict | None, int]:
        """(messages, schema, max_tokens) of what the script sent; ValueError with what is wrong."""
        spec = spec if isinstance(spec, dict) else {}
        prompt, system, schema, most = (spec.get(k) for k in ("prompt", "system", "schema", "max_tokens"))
        if not isinstance(prompt, str) or not prompt.strip() or not (system is None or isinstance(system, str)):
            raise ValueError("ask(prompt, system=None, schema=None, max_tokens=1000): prompt and system are texts")
        if len(prompt) + len(system or "") > PROMPT_MAX:
            raise ValueError(f"prompt and system together are longer than {PROMPT_MAX} characters")
        if schema is not None and (not isinstance(schema, dict) or schema.get("type") != "object" or len(json.dumps(schema)) > SCHEMA_MAX):
            raise ValueError(f'schema: a JSON schema with "type": "object", at most {SCHEMA_MAX >> 10} KiB')
        if type(most) is not int or not TOKENS[0] <= most <= TOKENS[1]:
            raise ValueError(f"max_tokens: {TOKENS[0]}-{TOKENS[1]}")
        return [*([{"role": "system", "content": system}] if system else []), {"role": "user", "content": prompt}], schema, most

    def __call__(self, spec, row: dict) -> dict:
        """The line that goes back to the script: {"answer"} or {"refused": why}. `row`: {"calls", "waited", "by", "lost"} of the row that asks; one whose call failed is not used, whatever the script does."""
        try:
            messages, schema, most = self.checked(spec)
        except ValueError as exc:
            return {"refused": str(exc)}
        try:
            got = self._answer(messages, schema, most, row)
        except LookupError as exc:
            return {"refused": str(exc)}
        except RuntimeError as exc:
            row["lost"] = f"the model gave no usable answer: {exc}"[:300]
            return {"refused": row["lost"]}
        row["by"] = got["by"]
        with self.lock:
            self.tokens_in, self.tokens_out, self.took = self.tokens_in + got["tokens"][0], self.tokens_out + got["tokens"][1], self.took + got["seconds"]
            key = got["by"]["model"], got["by"]["at"]
            self.by[key] = self.by.get(key, 0) + 1
        return {"answer": got["answer"]}

    def _answer(self, messages: list[dict], schema: dict | None, most: int, row: dict) -> dict:
        sha = lambda who: hashlib.sha256(json.dumps([messages, schema, most, self.asker.settings(who)], sort_keys=True).encode()).hexdigest()
        job, away = self.asker.job, None
        if (kept := self.asker.kept(sha(self.who))) is not None:
            with self.lock:
                self.found += 1
            return kept
        if row["calls"] >= self.limits["row"] * row.get("of", 1):       # "of": of a batch of so many
            raise LookupError(f"a row may ask {self.limits['row']} times")
        with self.lock:
            if self.calls >= self.limits["run"]:
                raise ScriptError(f"the script asks more than {self.limits['run']:,} times: raise the limit or take fewer rows. What was answered is kept")
            self.calls += 1
            row["calls"] += 1
            if not self.waits:
                self.since = time.monotonic()
            self.waits += 1
        began = time.monotonic()
        try:
            who = self.who
            if isinstance(who, Endpoint):
                got, away = self._tries(lambda: self._outside(messages, schema, most), job.outside() is not None)
                if got:
                    job.did()
                else:                               # its default alias does it, and the answer says so
                    if away:
                        job.failed(away)
                    who = job.default()
                    if (kept := self.asker.kept(sha(who))) is not None:
                        return kept
            if not isinstance(who, Endpoint):
                job.ran(who)
                got, why = self._tries(lambda: self._engine(who, messages, schema, most))
                if not got:
                    raise RuntimeError(str(why))
            self.asker.keep(sha(who), got)
            return got
        finally:
            row["waited"] += time.monotonic() - began
            with self.lock:
                self.waits -= 1
                if not self.waits:
                    self.waited += time.monotonic() - self.since

    def _tries(self, go, may: bool = True):
        """(what `go()` gives, None), or (None, why) after TRIES."""
        why = None
        for _ in range(TRIES if may else 0):
            try:
                return go(), None
            except ScriptError:
                raise
            except (RuntimeError, ValueError, OSError) as exc:
                why = exc
                if isinstance(exc, Away):
                    self.stop.wait(WAIT_S)
        return None, why

    def _shaped(self, said: dict, schema: dict | None, model: str, at: str, began: float) -> dict:
        text, usage = (said.get("content") or "").strip(), said.get("usage") or {}
        if not text or said.get("cut"):
            raise Unusable(f"{model} gave {'a reply that was cut: raise max_tokens' if text else 'an empty reply'}")
        answer = text
        if schema is not None:
            try:
                answer = json.loads(text)
            except ValueError:
                answer = None
            if not isinstance(answer, dict):
                raise Unusable(f"{model} did not keep to the schema, or its reply was cut")
        return {"answer": answer, "tokens": [int(usage.get("prompt_tokens") or 0), int(usage.get("completion_tokens") or 0)], "seconds": round(said.get("seconds") or time.monotonic() - began, 2),
                "by": {"model": model, "at": at, "date": time.strftime("%Y-%m-%d", time.gmtime())}}

    def _outside(self, messages: list[dict], schema: dict | None, most: int) -> dict:
        cancel, e = threading.Event(), self.who
        with self._cancelled(cancel):
            began = time.monotonic()
            try:
                return self._shaped(e(messages, cancel, max_tokens=most, temperature=0.0, schema=schema), schema, e.model, e.name, began)
            except Cancelled:
                raise ScriptError("stopped") from None

    def _engine(self, alias: str, messages: list[dict], schema: dict | None, most: int) -> dict:
        """One answer of the engine here, beside at most so many others of the server's own work; a request of the owner holds it; asked again when it was dropped."""
        train = self.asker.train
        while not self.stop.is_set():
            cancel = threading.Event()
            with train.runner.call(cancel, "Scripts: ask()"), self._cancelled(cancel):        # from here on a request of the owner is seen
                with train.background(cancel, JOB, BUSY) as why:
                    self.why = why or ""
                    if not why and not cancel.is_set():
                        began = time.monotonic()
                        try:
                            return self._shaped(self.asker.job.through(train.call)(alias, messages, cancel, max_tokens=most, temperature=0.0, schema=schema), schema, alias, HERE, began)
                        except Cancelled:
                            pass
            self.stop.wait(WAIT_S)
        raise ScriptError("stopped")

    def _cancelled(self, cancel: threading.Event):
        return _Among(self.flying, self.asker.train.runner.lock, cancel, self.stop)


class _Among:
    """While in this block, `cancel` is one of `some`; it is set at once when the run was stopped already."""

    def __init__(self, some: set, lock, cancel: threading.Event, stop: threading.Event):
        self.some, self.lock, self.cancel, self.stop = some, lock, cancel, stop

    def __enter__(self):
        with self.lock:
            self.some.add(self.cancel)
        if self.stop.is_set():
            self.cancel.set()

    def __exit__(self, *_):
        with self.lock:
            self.some.discard(self.cancel)
