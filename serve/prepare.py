"""The owner's Python function that turns a stranger's rows into ours, for an adapter's data or a knowledge source: `def prepare(row)` gets one row as a dict and
returns None (leave it out), a dict or a list of dicts. It runs in the jail of serve/sandbox.py, in worker processes that live as long as the run and
talk over their pipes, a JSON line each way: {"row": {..}} in; {"out": [..]} or {"error": ".."} back, one for every row. Results come in the order of the rows.
Before its result a row may send {"ask": {..}}, which this side has a model answer (prepare_ask.py): {"answer": ..} or {"refused": ".."} goes in. A script that asks gets its rows one by one, so nothing else waits in the pipe.
What comes back is a stranger's too: whoever takes it checks it as it checks rows that no script has touched. Stdlib only."""
from __future__ import annotations

import hashlib
import itertools
import json
import os
import queue
import re
import selectors
import threading
import time
from collections import deque
from concurrent.futures import ThreadPoolExecutor
from contextlib import closing
from pathlib import Path

from serve.train import data as data_mod
from serve.train import origin as origin_mod
from serve.train.data import DataError
from serve.train.store import Invalid, read_json, write_text

SCRIPT_MAX = 32 << 10
WORKERS = (1, 24, 8)                # least, most, default
MEM_MIB = 512                       # of one worker
START_S, ROW_S, RUN_S = 20.0, 10.0, 3600.0
CHUNK, CHUNK_BYTES = 64, 256 << 10  # rows that a worker takes at once
LINE_MAX = 4 << 20                  # what a row may become
ASKS = {"row": (1, 50, 4), "run": (1, 100_000, 5000)}       # questions to a model, of a row and of all: least, most, default
OUT_MAX = 200                       # rows that one may become
FAILS, FAILS_FROM = 0.2, 50         # share of failing rows that ends a run, and the rows after which it counts
TRY_S = 180.0               # and may take, waiting for a model included
TRIED = 20
ERRORS_SHOWN = 5
CLAUDE = "written by Claude, its row says"

# what runs in the jail around the owner's text; `print` goes to stderr, so that it cannot stand between the lines
_HOST = '''import json, os, sys, threading
_in, _to = os.fdopen(os.dup(0), "rb"), os.fdopen(os.dup(1), "wb")
os.dup2(os.open("/dev/null", os.O_RDONLY), 0)
os.dup2(2, 1)
def _say(x):
    x = json.dumps(x, allow_nan=False).encode() + b"\\n"
    _to.write(x)
    _to.flush()
def _why(e):
    at, tb = getattr(e, "lineno", None) if isinstance(e, SyntaxError) else None, e.__traceback__
    while tb:
        at, tb = tb.tb_lineno if tb.tb_frame.f_code.co_filename == "prepare.py" else at, tb.tb_next
    text = e.msg if isinstance(e, SyntaxError) else str(e)
    return (type(e).__name__ + (": " + text if text else ""))[:300] + (f" (line {at})" if at else "")
_one = threading.Lock()
def _next():
    line = _in.readline()
    return json.loads(line) if line else os._exit(0)
def ask(prompt, system=None, schema=None, max_tokens=1000):
    with _one:
        _say({"ask": {"prompt": prompt, "system": system, "schema": schema, "max_tokens": max_tokens}})
        got = _next()
    if "refused" in got:
        raise RuntimeError(got["refused"])
    return got["answer"]
def _main(source):
    space = {"__name__": "prepare", "ask": ask}
    try:
        exec(compile(source, "prepare.py", "exec"), space)
        if not callable(prepare := space.get("prepare")):
            raise NameError("there is no function prepare(row)")
    except BaseException as e:
        return _say({"failed": _why(e)})
    _say({"ready": True})
    while True:
        row = _next()["row"]
        try:
            got = prepare(row)
            got = [] if got is None else [got] if isinstance(got, dict) else got
            if not isinstance(got, list) or not all(isinstance(x, dict) for x in got):
                raise TypeError("prepare(row) returns None, a dict or a list of dicts")
            _say({"out": got})
        except BaseException as e:
            _say({"error": _why(e)})
_main('''


class ScriptError(DataError):
    """The script cannot be run at all, or too many rows fail."""


def checksum(script: str) -> str:
    return hashlib.sha256(script.encode()).hexdigest()


def checked(value) -> dict | None:
    """{"text", "workers"?, "asks"?: {"row", "run"}} as it is kept: {"text", "sha", "workers"}, and "asks" when the text has ask() in it. DataError says what is wrong with it."""
    if value in (None, "", {}):
        return None
    value = {"text": value} if isinstance(value, str) else value
    if not isinstance(value, dict) or set(value) - {"text", "workers", "asks", "sha"} or not isinstance(value.get("text"), str):
        raise DataError('script: {"text": the Python text with prepare(row), "workers"?, "asks"?}')
    text, workers = value["text"].replace("\r\n", "\n"), value.get("workers", WORKERS[2])
    if len(text.encode(errors="replace")) > SCRIPT_MAX:
        raise DataError(f"script: at most {SCRIPT_MAX >> 10} KiB")
    if type(workers) is not int or not WORKERS[0] <= workers <= WORKERS[1]:
        raise DataError(f"script: workers: {WORKERS[0]}-{WORKERS[1]}")
    asks = {**{k: v[2] for k, v in ASKS.items()}, **(value.get("asks") or {})}
    if set(asks) != set(ASKS) or any(type(asks[k]) is not int or not v[0] <= asks[k] <= v[1] for k, v in ASKS.items()):
        raise DataError("script: asks: " + ", ".join(f"{k} {v[0]}-{v[1]}" for k, v in ASKS.items()))
    return {"text": text, "sha": checksum(text), "workers": workers, **({"asks": asks} if re.search(r"\bask\b", text) else {})} if text.strip() else None


_ROW = {"calls": 0, "waited": 0.0, "by": None, "lost": None}     # of the row at work: calls to a model, seconds they took, who answered, why the row is not used


class _Worker:
    """One process with the script loaded. `run` gives a list or a text (why the row failed) for each row; a row that hangs, or ends the process, is the only one lost."""

    def __init__(self, sandbox, script: str, asking=None):
        self.sandbox, self.code, self.proc, self.stop, self.asking = sandbox, f"{_HOST}{script!r})\n", None, False, asking

    def _start(self) -> None:
        try:
            self.proc, self.said = self.sandbox.open(self.code)
        except OSError as e:
            raise ScriptError(f"the script did not start: {e}"[:200]) from None
        self.buffer = b""
        os.set_blocking(self.proc.stdin.fileno(), False)
        got = []
        if why := self._talk(b"", got, 1, START_S, None):
            self.close()
            raise ScriptError(f"the script did not start: {why}")
        if "failed" in got[0]:
            self.close()
            raise ScriptError(f"the script does not run: {got[0]['failed']}")

    def close(self) -> None:
        if self.proc is not None:
            self.sandbox.kill(self.proc)
            for pipe in (self.proc.stdin, self.proc.stdout):
                try:
                    pipe.close()
                except OSError:
                    pass
            self.proc = None

    def _talk(self, send: bytes, got: list, count: int, limit: float, asking) -> str | None:
        """Send all of it while messages are read, until `got` has `count`; why the process was given up, else None. Every result starts the clock anew; it stands still while a model is asked."""
        row = dict(_ROW)
        into, out, end = self.proc.stdin.fileno(), self.proc.stdout.fileno(), time.monotonic() + limit
        with selectors.DefaultSelector() as wait:
            wait.register(out, selectors.EVENT_READ)
            if send:
                wait.register(into, selectors.EVENT_WRITE)
            while len(got) < count:
                left = end - time.monotonic()
                ready = [key.fd for key, _ in wait.select(max(0.0, left))]
                if not ready and left <= 0:
                    return f"it took longer than {limit:.0f} s"
                if into in ready:
                    try:
                        send = send[os.write(into, send[:1 << 16]):]
                    except BrokenPipeError:
                        send = b""                  # its end is read below
                    if not send:
                        wait.unregister(into)
                if out not in ready:
                    continue
                if not (data := os.read(out, 1 << 16)):
                    return self._ended()
                *whole, self.buffer = (self.buffer + data).split(b"\n")
                if len(self.buffer) > LINE_MAX or any(len(x) > LINE_MAX for x in whole):
                    return f"it became more than {LINE_MAX >> 20} MiB"
                for line in whole:
                    try:
                        message = json.loads(line)
                    except (ValueError, RecursionError):
                        message = None
                    if not isinstance(message, dict) or len(got) == count:
                        return "the script wrote into its own line to the server"
                    if "ask" in message:
                        waited = row["waited"]
                        reply = asking(message["ask"], row) if asking else {"refused": "ask() works only inside prepare(row)"}
                        if not send:
                            wait.register(into, selectors.EVENT_WRITE)
                        send += json.dumps(reply).encode() + b"\n"
                        end += row["waited"] - waited
                        if len(send) > LINE_MAX:
                            return "the script asks and does not read the answers"
                        if time.monotonic() > end:          # a flood of questions always has the next one ready
                            return f"it took longer than {limit:.0f} s"
                        continue
                    got.append({**message, **row})
                    end, row = time.monotonic() + limit, dict(_ROW)
                if len(got) == count and (self.buffer or send):
                    return "the script wrote into its own line to the server"
        return None

    def _ended(self) -> str:
        self.sandbox.kill(self.proc)
        said = self.said().strip().splitlines()
        return f"the script's process ended{': ' + said[-1][:200] if said else f', perhaps over its {MEM_MIB} MiB of memory'}"

    def run(self, rows: list[bytes]) -> list:
        done: list = []
        while len(done) < len(rows):
            if self.proc is None:
                self._start()
            if self.stop:                           # after the start: whoever set it may have looked for a process too early
                raise ScriptError("stopped")
            got: list = []
            why = self._talk(b"".join(rows[len(done):]), got, len(rows) - len(done), ROW_S, self.asking)
            done += [self._result(m) for m in got]
            if why and len(done) < len(rows):
                done.append(why)
            if why:
                self.close()
        return done

    @staticmethod
    def _result(message: dict):
        out = message.get("out")
        if message["lost"]:                         # not half written, whatever the script made of it
            return message["lost"]
        if isinstance(out, list) and all(isinstance(x, dict) for x in out):
            by = {"by": message["by"]} if message["by"] else {}
            return [{**{k: v for k, v in x.items() if k != "by"}, **by} for x in out] if len(out) <= OUT_MAX else f"it became {len(out)} rows, and {OUT_MAX} are the most"
        return str(message.get("error") or "the script gave no result")[:400]


class Scripts:
    """The scripts' drafts, one for each source or dataset, their tries, and the runs. `sandbox`: a Sandbox with this file's limits (`jail`), None where the server runs no scripts.
    `asker`: who puts a script's questions to a model (prepare_ask.py). `takers`: {"pack" | "lora": who has `script_rows(place)` -> (a key for the place, some of its rows, `check(rows)` -> what our own checks say of what the script made)}."""

    def __init__(self, root, sandbox=None, clock=time.time):
        self.root, self.sandbox, self.clock, self.takers, self.lock = Path(root), sandbox, clock, {}, threading.Lock()
        self.asker = None

    def problem(self) -> str | None:
        return "this server runs no Python scripts: it was started without --mini-tools-python" if self.sandbox is None else self.sandbox.problem()

    def run(self, script: dict, rows, stop=lambda: False) -> "Run":
        if why := self.problem():
            raise ScriptError(f"the script cannot run: {why}")
        return Run(self.sandbox, script, rows, stop, self.asker)

    # -- the draft: {"version", "text", "by", "at", "last": its last try, "before": the text from before the agent changed it, until the owner writes: by taking the change or the old text} --
    def lent(self, script: dict | None) -> tuple[dict | None, dict]:
        """(`lent` for a step in a process of its own, which runs `script` there with `runner`; what the server serves it: aside.py). Without a script (None, {})."""
        if not script:
            return None, {}
        if why := self.problem():
            raise ScriptError(why)
        asking = self.asker.begin(script["asks"]) if self.asker and script.get("asks") else None
        return {"script": script, "venv": self.sandbox.venv, "asks": asking is not None}, {} if asking is None else {
            "ask": lambda spec, row: (asking(spec, row), row), "idle_s": asking.idle_s, "told": asking.told, "end": lambda: self.asker.end(asking)}

    def _file(self, key: str) -> Path:
        return self.root / f"{hashlib.sha1(key.encode()).hexdigest()}.json"

    def _draft(self, key: str) -> dict:
        return read_json(self._file(key)) or {"key": key, "version": 0, "text": "", "by": None, "at": None, "last": None, "before": None}

    def _keep(self, draft: dict) -> dict:
        self.root.mkdir(parents=True, exist_ok=True)
        write_text(self._file(draft["key"]), json.dumps(draft, ensure_ascii=False))
        return draft

    def _place(self, spec: dict):
        if spec.get("for") not in self.takers:
            raise Invalid({"for": "pack or lora"})
        return self.takers[spec["for"]], {k: v for k, v in spec.items() if k in ("source", "job", "repo", "config", "split") and v is not None}

    def _shown(self, draft: dict, kept: dict | None) -> dict:
        return {**{k: draft.get(k) for k in ("version", "text", "by", "at", "last", "before")}, "sha": checksum(draft["text"]), "kept": kept, "problem": self.problem(), "workers": dict(zip(("min", "max", "default"), WORKERS)), "asks": {k: dict(zip(("min", "max", "default"), v)) for k, v in ASKS.items()}}

    def read(self, spec: dict) -> dict:
        """The draft of {"for", "source" | "job" | "repo", "config", "split"}; `kept`: the script that the source or the job has. With "rows": the first so many (1-5) come along, cut to be shown."""
        taker, place = self._place(spec)
        key, kept = taker.script_place(place)
        out = self._shown(self._now(key, kept), kept)
        if spec.get("rows") is not None:
            if str(spec["rows"]) not in ("1", "2", "3", "4", "5"):
                raise Invalid({"rows": "1-5"})
            out["rows"] = [data_mod.clip(row) for row in list(ours(taker.script_rows(place)[0], {}))[:int(spec["rows"])]]
        return out

    def _now(self, key: str, kept: dict | None) -> dict:
        draft = self._draft(key)
        return draft if draft["version"] or not kept else {**draft, "text": kept["text"]}

    def write(self, spec: dict) -> dict:
        """{.., "text", "version": the one it was made from, "by"?}. Changed when somebody else wrote in the meantime."""
        taker, place = self._place(spec)
        if not isinstance(spec.get("text"), str) or type(spec.get("version")) is not int or spec.get("by", "owner") not in ("owner", "agent"):
            raise Invalid({"body": "text, version and by (owner or agent)"})
        checked(spec["text"])
        key, kept = taker.script_place(place)
        with self.lock:
            draft, by = self._now(key, kept), spec.get("by", "owner")
            if draft["version"] != spec["version"]:
                raise Changed(self._shown(draft, kept))
            before = None if by == "owner" else draft["text"] if draft.get("before") is None else draft["before"]
            return self._shown(self._keep({**draft, "version": draft["version"] + 1, "text": spec["text"].replace("\r\n", "\n"), "by": by, "at": self.clock(), "before": before}), kept)

    def attempt(self, spec: dict) -> dict:
        """{.., "workers"?, "asks"?}: the draft on some rows of the place. From now on this text may be kept there."""
        taker, place = self._place(spec)
        key, kept = taker.script_place(place)
        script = checked({"text": self._draft(key)["text"], **{k: spec[k] for k in ("workers", "asks") if spec.get(k) is not None}})
        if script is None:
            raise Invalid({"text": "write a function prepare(row) first"})
        if why := self.problem():
            raise DataError(why)
        rows, check = taker.script_rows(place)
        last = {"sha": script["sha"], "at": self.clock(), **self._try(script, rows, check)}
        with self.lock:                                 # the text may have changed meanwhile: `sha` says what was tried
            return self._shown(self._keep({**self._draft(key), "last": last}), kept)

    def _try(self, script: dict, rows: list[dict], check) -> dict:
        began, out, dropped = time.monotonic(), [], {}
        rows = list(ours(rows[:TRIED], dropped))
        with closing(self.run(script if script.get("asks") else {**script, "workers": min(4, script["workers"])}, rows, lambda: time.monotonic() - began > TRY_S)) as run:
            run.strict = False
            try:
                for row, got in run.pairs:
                    out.append((row, got))
            except ScriptError as exc:
                late = f"stopped after {TRY_S / 60:.0f} minutes: {run.asking and run.asking.why or 'it is too slow'}" if time.monotonic() - began > TRY_S else ""
                return {"error": late or str(exc), "rows": []}
        made = [x for _, got in out if isinstance(got, list) for x in got]
        return {"error": None, **run.told(), "seconds": round(time.monotonic() - began, 2), "refused": dropped, "check": check(made),
                "rows": [{"before": data_mod.clip(row), "after": [data_mod.clip(x) for x in got[:10]] if isinstance(got, list) else [], "error": None if isinstance(got, list) else got} for row, got in out]}

    def allowed(self, key: str, script: dict | None, kept: dict | None = None) -> dict | None:
        """`script`, once its text was tried on the place `key` or is the one kept there."""
        if script and script["sha"] != (kept or {}).get("sha"):
            last = self._draft(key)["last"] or {}
            if last.get("sha") != script["sha"] or last.get("error"):
                raise DataError("script: try this text on some rows first, and look at what it makes of them")
        return script


class Changed(Exception):
    """Somebody else wrote the draft in the meantime; `now` is how it stands (HTTP 409)."""

    def __init__(self, now: dict):
        super().__init__("the script was changed in the meantime: read it again")
        self.now = now


def hub_key(kind: str, repo: str, config: str | None, split: str | None) -> str:
    """The draft's key of a dataset, the same before and after a source or a job is made from it."""
    return f"{kind}:hf:{repo}:{config or ''}:{split or ''}"


class Run:
    """One pass over `rows`. Iterate it for the rows the script made; `told()` counts. `close` ends the processes."""

    def __init__(self, sandbox, script: dict, rows, stop, asker=None):
        self.sandbox, self.script, self.rows, self.stop, self.strict = sandbox, script, iter(rows), stop, True
        self.read = self.made = self.left_out = self.failed = 0
        self.errors: list[dict] = []
        self.asker, self.asking = asker, asker.begin(script["asks"]) if asker and script.get("asks") else None
        self.answered = 0                           # made rows that a model had a part in
        self.pairs = self._pairs()                  # (row, what became of it: a list, or the text why it failed), in the order of the rows

    def told(self) -> dict:
        return {"sha": self.script["sha"], "in": self.read, "out": self.made, "left_out": self.left_out, "failed": self.failed, "errors": self.errors,
                **({"asked": {**self.asking.told(), "rows": self.answered}} if self.asking else {})}

    def close(self) -> None:
        self.pairs.close()
        self._quiet()

    def _quiet(self) -> None:
        if self.asking:
            self.asker.end(self.asking)

    def __iter__(self):
        for _, got in self.pairs:
            if isinstance(got, list):
                yield from got

    def _chunks(self):
        while some := list(itertools.islice(self.rows, 1 if self.asking else CHUNK)):
            lines = [json.dumps({"row": row}, default=str).encode() + b"\n" for row in some]
            at = size = 0
            for n, line in enumerate(lines):
                if n > at and size + len(line) > CHUNK_BYTES:
                    yield some[at:n], lines[at:n]
                    at, size = n, 0
                size += len(line)
            yield some[at:], lines[at:]

    def _pairs(self):
        count, free, waiting, began = self.script["workers"], queue.SimpleQueue(), deque(), time.monotonic()
        workers = [_Worker(self.sandbox, self.script["text"], self.asking) for _ in range(count)]
        for w in workers:
            free.put(w)

        def work(lines: list[bytes]) -> list:
            w = free.get()
            try:
                return w.run(lines)
            finally:
                free.put(w)
        chunks, pool = self._chunks(), ThreadPoolExecutor(count, "prepare")
        try:
            while True:
                while len(waiting) < 3 * count and (chunk := next(chunks, None)):
                    waiting.append((chunk[0], pool.submit(work, chunk[1])))
                if not waiting:
                    break
                some, done = waiting.popleft()
                while True:
                    if self.stop():
                        raise ScriptError("stopped")
                    if (spent := time.monotonic() - began) > RUN_S and spent - (self.asking.idle_s() if self.asking else 0) > RUN_S:
                        raise ScriptError(f"the script needs more than {RUN_S / 60:.0f} minutes for all rows")
                    try:
                        results = done.result(1.0)
                        break
                    except TimeoutError:
                        if done.done():
                            raise
                for row, got in zip(some, results):
                    self._count(got)
                    yield row, got
                self._enough(FAILS_FROM)
            self._enough(1)
        finally:
            for w in workers:
                w.stop = True
            self._quiet()
            for _, done in waiting:
                done.cancel()
            for w in workers:                       # ends the reads of those that are at work
                if (proc := w.proc) is not None:
                    self.sandbox.kill(proc)
            pool.shutdown(wait=True)
            for w in workers:
                w.close()

    def _count(self, got) -> None:
        self.read += 1
        if isinstance(got, list):
            self.made += len(got)
            self.left_out += not got
            self.answered += sum("by" in x for x in got)
            return
        self.failed += 1
        if len(self.errors) < ERRORS_SHOWN:
            self.errors.append({"row": self.read, "error": got})

    def _enough(self, least: int) -> None:
        if self.strict and self.read >= least and self.failed > FAILS * self.read:
            raise ScriptError(f"the script failed on {self.failed:,} of {self.read:,} rows. Row {self.errors[0]['row']:,}: {self.errors[0]['error']}")


def ours(rows, dropped: dict):
    """The rows a script may see: one that names Claude as its author is not among them, whatever the script would do with it."""
    for row in rows:
        if origin_mod.by_claude(row):
            dropped[CLAUDE] = dropped.get(CLAUDE, 0) + 1
        else:
            yield row


class Asked:
    """The Asker and the Asking of a run in a process of its own: the server has them (`Scripts.lent`)."""

    def __init__(self, there):
        self.there = there

    def begin(self, limits: dict) -> "Asked":
        return self

    def end(self, run) -> None:
        self.there("end")

    def told(self) -> dict:
        return self.there("told")

    def idle_s(self) -> float:
        return self.there("idle_s")

    def __call__(self, spec, row: dict) -> dict:
        reply, now = self.there("ask", spec, row)
        row.update(now)
        return reply


def runner(there, lent: dict | None):
    """`run(rows)` of a step in a process of its own, from what `Scripts.lent` gave for it."""
    return lent and (lambda rows: Run(jail(lent["venv"]), lent["script"], rows, lambda: False, Asked(there) if lent["asks"] else None))


def jail(venv: str):
    """The sandbox with the limits of a worker."""
    from serve.sandbox import Sandbox
    return Sandbox(venv, cpu_s=int(RUN_S), mem_mib=MEM_MIB, cpus=1, background=True)
