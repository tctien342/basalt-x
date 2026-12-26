"""The owner's Python that turns a stranger's rows into ours, for an adapter's data or a knowledge source: code blocks (serve/blocks.py), one after the other. A block's `def prepare(row)`
gets one row as a dict and returns None (leave it out), a dict or a list of dicts; its `def prepare_rows(rows)` gets several rows and returns those that go on. It runs in the jail of
serve/sandbox.py, in worker processes that live as long as the run and talk over their pipes, a JSON line each way: {"row": {..}} or {"rows": [..]} in; {"out": [..], "from": [which of the
rows each one was]} or {"error": ".."} back, one for every row or batch. Results come in the order of the rows, and rows go through all blocks as they come, not one block after the whole of another.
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
from collections import Counter, deque
from concurrent.futures import ThreadPoolExecutor
from contextlib import closing
from pathlib import Path

from serve import blocks, ready
from serve.blocks import checked, checksum
from serve.train import data as data_mod
from serve.train import origin as origin_mod
from serve.train.data import DataError
from serve.train.store import Invalid, read_json, write_text

MEM_MIB = 512                       # of one worker
START_S, ROW_S, BATCH_S, RUN_S = 20.0, 10.0, 120.0, 3600.0
CHUNK, CHUNK_BYTES = 64, 256 << 10  # rows that a worker takes at once
LINE_MAX, BATCH_MAX = 4 << 20, 64 << 20      # what a row, or a batch of them, may be and become
OUT_MAX = 200                       # rows that one may become
FAILS, FAILS_FROM = 0.2, 50         # share of failing rows that ends a run, and the rows after which it counts
TRY_S = 180.0               # and may take, waiting for a model included
TRIED = 20
ERRORS_SHOWN = 5
SHOWN = 3                           # rows of a run that are kept to be looked at, for each block
SHOWN_S = 1.0
SHOWN_ROWS = 8                      # of a batch, or of what a row became
KEPT, LAST = "kept", "last.json"    # in the folder of a place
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
    return json.loads(line, parse_constant=lambda _: None) if line else os._exit(0)        # NaN: an empty cell of a table of numbers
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
        one, some = space.get("prepare"), space.get("prepare_rows")
        if callable(one) == callable(some):
            raise NameError("there is no function prepare(row)" if one is None else "a block has prepare(row) or prepare_rows(rows), not both")
    except BaseException as e:
        return _say({"failed": _why(e)})
    _say({"ready": True})
    while True:
        given = _next()
        try:
            if callable(some):
                rows = given["rows"]
                all_ = list(rows)                   # held here, or a row that the function drops leaves its id to a new one
                at = {id(x): n for n, x in enumerate(all_)}
                got = some(rows)
                got = [] if got is None else got if isinstance(got, list) else list(got)
            else:
                at, got = None, one(given["row"])
                got = [] if got is None else [got] if isinstance(got, dict) else got
            if not isinstance(got, list) or not all(isinstance(x, dict) for x in got):
                raise TypeError("prepare_rows(rows) returns a list of dicts" if callable(some) else "prepare(row) returns None, a dict or a list of dicts")
            _say({"out": got, "from": [at.get(id(x)) if at is not None else 0 for x in got]})
        except BaseException as e:
            _say({"error": _why(e)})
_main('''


class ScriptError(DataError):
    """The script cannot be run at all, or too many rows fail."""


_ROW = {"calls": 0, "waited": 0.0, "by": None, "lost": None}     # of the row at work (with "of": of so many): calls to a model, seconds they took, who answered, why the row is not used


class _Worker:
    """One process with a block loaded. `run` gives a list of [which row it was, who answered in it, row] or a text (why it failed) for each row or batch; one that hangs, or ends the process, is the only one lost."""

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

    def _talk(self, send: bytes, got: list, count: int, limit: float, asking, of: int = 1, most: int = LINE_MAX) -> str | None:
        """Send all of it while messages are read, until `got` has `count`; why the process was given up, else None. Every result starts the clock anew; it stands still while a model is asked."""
        row = {**_ROW, "of": of}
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
                if len(self.buffer) > most or any(len(x) > most for x in whole):
                    return f"it became more than {most >> 20} MiB"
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
                        if len(send) > most + LINE_MAX:
                            return "the script asks and does not read the answers"
                        if time.monotonic() > end:          # a flood of questions always has the next one ready
                            return f"it took longer than {limit:.0f} s"
                        continue
                    got.append({**message, **row})
                    end, row = time.monotonic() + limit, {**_ROW, "of": of}
                if len(got) == count and (self.buffer or send):
                    return "the script wrote into its own line to the server"
        return None

    def _ended(self) -> str:
        self.sandbox.kill(self.proc)
        said = self.said().strip().splitlines()
        return f"the script's process ended{': ' + said[-1][:200] if said else f', perhaps over its {MEM_MIB} MiB of memory'}"

    def run(self, rows: list[bytes], of: int = 0) -> list:
        """`of`: each of `rows` is a batch of so many (0: a row)."""
        done: list = []
        while len(done) < len(rows):
            if self.proc is None:
                self._start()
            if self.stop:                           # after the start: whoever set it may have looked for a process too early
                raise ScriptError("stopped")
            got: list = []
            why = self._talk(b"".join(rows[len(done):]), got, len(rows) - len(done), BATCH_S if of else ROW_S, self.asking, of or 1, BATCH_MAX if of else LINE_MAX)
            done += [self._result(m, max(1, of) * OUT_MAX) for m in got]
            if why and len(done) < len(rows):
                done.append(why)
            if why:
                self.close()
        return done

    @staticmethod
    def _result(message: dict, most: int):
        out = message.get("out")
        if message["lost"]:                         # not half written, whatever the script made of it
            return message["lost"]
        if isinstance(out, list) and all(isinstance(x, dict) for x in out):
            at = message.get("from")
            at = at if isinstance(at, list) and len(at) == len(out) and all(n is None or type(n) is int and n >= 0 for n in at) else [None] * len(out)
            return [[n, message["by"], {k: v for k, v in x.items() if k != "by"}] for n, x in zip(at, out)] if len(out) <= most else f"it became {len(out)} rows, and {most} are the most"
        return str(message.get("error") or "the script gave no result")[:400]


class Scripts:
    """The scripts' drafts, one for each source or dataset, their tries, and the runs. `sandbox`: a Sandbox with this file's limits (`jail`), None where the server runs no scripts.
    `asker`: who puts a script's questions to a model (prepare_ask.py). `takers`: {"pack" | "lora": who has `script_rows(place)` -> (a key for the place, some of its rows, `check(rows)` -> what our own checks say of what the script made) and `may_ask(place)`, which raises where no model may write from the rows}."""

    def __init__(self, root, sandbox=None, clock=time.time):
        self.root, self.sandbox, self.clock, self.takers, self.lock = Path(root), sandbox, clock, {}, threading.Lock()
        self.asker = None

    def problem(self) -> str | None:
        return "this server runs no Python scripts: it was started without --mini-tools-python" if self.sandbox is None else self.sandbox.problem()

    def run(self, script: dict, rows, stop=lambda: False, folder=None, watch: bool = False) -> "Chain":
        """The blocks of `script` over `rows`. `folder`: where they keep what they made; `watch`: every row is wanted to be looked at."""
        if why := self.problem():
            raise ScriptError(f"the script cannot run: {why}")
        return Chain(self.sandbox, script, rows, stop, self._askings(script), self.asker and self.asker.end, folder, watch)

    def _askings(self, script: dict) -> dict:
        return {b["id"]: self.asker.begin(b["asks"]) for b in blocks.on(script) if b.get("asks")} if self.asker else {}

    # -- the draft: {"version", "blocks", "read"?, "by", "at", "last": its last try, "before": {"blocks", "read"?} from before the agent changed it, until the owner writes: by taking the change or the old one} --
    def lent(self, script: dict | None, folder=None) -> tuple[dict | None, dict]:
        """(`lent` for a step in a process of its own, which runs `script` there with `runner`; what the server serves it: aside.py). Without a script (None, {})."""
        if not script:
            return None, {}
        if why := self.problem():
            raise ScriptError(why)
        askings = self._askings(script)
        return {"script": script, "venv": self.sandbox.venv, "asks": {k: a.mark() for k, a in askings.items()}, "folder": folder and str(folder)}, {} if not askings else {
            "ask": lambda block, spec, row: (askings[block](spec, row), row), "idle_s": lambda block: askings[block].idle_s(), "told": lambda block: askings[block].told(), "end": lambda: [self.asker.end(a) for a in askings.values()] and None}

    def _file(self, key: str) -> Path:
        return self.root / f"{hashlib.sha1(key.encode()).hexdigest()}.json"

    def _draft(self, key: str) -> dict:
        got = read_json(self._file(key)) or {"key": key, "version": 0, "blocks": [], "by": None, "at": None, "last": None, "before": None}
        if "blocks" not in got:                         # from before there were blocks
            text, before = got.pop("text"), got["before"]
            got = {**got, "blocks": blocks.written(text)["blocks"] if text.strip() else [], "before": None if before is None else blocks.written(before)}
        return got

    def _keep(self, draft: dict) -> dict:
        self.root.mkdir(parents=True, exist_ok=True)
        write_text(self._file(draft["key"]), json.dumps(draft, ensure_ascii=False))
        return draft

    def _place(self, spec: dict):
        if spec.get("for") not in self.takers:
            raise Invalid({"for": "pack or lora"})
        return self.takers[spec["for"]], {k: v for k, v in spec.items() if k in ("source", "job", "repo", "config", "split", "at") and v is not None}

    def _shown(self, draft: dict, kept: dict | None, folder=None) -> dict:
        some, now = draft["blocks"], blocks.written({k: draft[k] for k in ("blocks", "read") if draft.get(k) is not None})
        return {**{k: draft.get(k) for k in ("version", "blocks", "read", "by", "at", "last", "before")}, "text": some[0]["text"] if len(some) == 1 else None if some else "", "sha": blocks.sha(now),
                "kept": kept and {**kept, "blocks": blocks.every(kept)}, "problem": self.problem(), **{k: dict(zip(("min", "max", "default"), v)) for k, v in (("workers", blocks.WORKERS), ("batch", blocks.BATCH))},
                "asks": {k: dict(zip(("min", "max", "default"), v)) for k, v in blocks.ASKS.items()}, "run": read_json(Path(folder) / LAST) if folder else None}

    # -- what a flow is begun from: the ready-made blocks, and flows of the owner's --
    def ready(self, spec: dict) -> dict:
        """{"for", "at"?}: {"blocks": ready.py's, "flows": [{"id", "name", "blocks", "at"}] that the owner kept under a name, then ready.py's, without an id}."""
        kind = self._kind(spec)
        flows = [f for p in sorted((self.root / "flows").glob("*.json")) if (f := read_json(p)) and f["for"] == kind]
        return {"blocks": ready.of(kind), "flows": [*sorted(flows, key=lambda f: f["name"].lower()), *ready.flows(kind)]}

    def _kind(self, spec: dict) -> str:
        """Which rows go through: "pack", "lora", or "facts" behind the facts of a source."""
        if spec.get("for") not in self.takers or spec.get("at") not in (None, "facts"):
            raise Invalid({"for": "pack or lora; at: facts"})
        return spec.get("at") or spec["for"]

    def save_flow(self, spec: dict) -> dict:
        """{"for", "at"?, "name", "blocks"}: kept to begin others from; one of the same name is replaced."""
        name = " ".join(str(spec.get("name") or "").split())
        kind = self._kind(spec)
        if not 1 <= len(name) <= blocks.NAME_MAX:
            raise Invalid({"name": f"1-{blocks.NAME_MAX} characters"})
        some = blocks.written({"blocks": spec.get("blocks")})["blocks"]
        if not some:
            raise Invalid({"blocks": "at least one"})
        ident = hashlib.sha1(json.dumps([kind, name.lower()]).encode()).hexdigest()[:16]
        (self.root / "flows").mkdir(parents=True, exist_ok=True)
        write_text(self.root / "flows" / f"{ident}.json", json.dumps({"id": ident, "for": kind, "name": name, "blocks": some, "at": self.clock()}, ensure_ascii=False))
        return self.ready(spec)

    def drop_flow(self, spec: dict) -> dict:
        """{"for", "id"}."""
        if not re.fullmatch(r"[0-9a-f]{16}", str(spec.get("id"))):
            raise Invalid({"id": "one of the kept flows"})
        (self.root / "flows" / f"{spec['id']}.json").unlink(missing_ok=True)
        return self.ready(spec)

    def read(self, spec: dict) -> dict:
        """The draft of {"for", "source" | "job" | "repo", "config", "split"}; `kept`: the script that the source or the job has; `run`: how its last run went, or goes. With "rows": the first so many (1-5) come along, cut to be shown."""
        taker, place = self._place(spec)
        key, kept = taker.script_place(place)
        out = self._shown(self._now(key, kept), kept, taker.script_folder(place))
        if spec.get("rows") is not None:
            if str(spec["rows"]) not in ("1", "2", "3", "4", "5"):
                raise Invalid({"rows": "1-5"})
            out["rows"] = [data_mod.clip(row) for row in list(ours(taker.script_rows(place)[0], {}))[:int(spec["rows"])]]
        return out

    def _now(self, key: str, kept: dict | None) -> dict:
        draft = self._draft(key)
        return draft if draft["version"] or not kept else {**draft, "blocks": blocks.every(kept), "read": kept.get("read")}

    def write(self, spec: dict) -> dict:
        """{.., "blocks", "read"? | "text" of the only block, "version": the one it was made from, "by"?}. Changed when somebody else wrote in the meantime."""
        taker, place = self._place(spec)
        if ("blocks" in spec) == ("text" in spec) or type(spec.get("version")) is not int or spec.get("by", "owner") not in ("owner", "agent"):
            raise Invalid({"body": "blocks (or the text of the only one), version and by (owner or agent)"})
        key, kept = taker.script_place(place)
        with self.lock:
            draft, by = self._now(key, kept), spec.get("by", "owner")
            if draft["version"] != spec["version"]:
                raise Changed(self._shown(draft, kept, taker.script_folder(place)))
            had = {k: draft.get(k) for k in ("blocks", "read")}
            if "text" in spec:
                if len(had["blocks"]) > 1 or not isinstance(spec["text"], str):
                    raise Invalid({"text": "there are several blocks: send blocks"})
                now = blocks.written({"blocks": [{**(had["blocks"] or [{"name": ""}])[0], "text": spec["text"]}]})
            else:
                now = blocks.written({k: spec[k] for k in ("blocks", "read") if spec.get(k) is not None})
            before = None if by == "owner" else had if draft.get("before") is None else draft["before"]
            return self._shown(self._keep({**draft, "read": None, **now, "version": draft["version"] + 1, "by": by, "at": self.clock(), "before": before}), kept, taker.script_folder(place))

    def attempt(self, spec: dict) -> dict:
        """The draft on some rows of the place, block after block. From now on it may be kept there as it is."""
        taker, place = self._place(spec)
        key, kept = taker.script_place(place)
        now = self._now(key, kept)
        script = checked({k: now[k] for k in ("blocks", "read") if now.get(k) is not None})
        if script is None:
            raise Invalid({"blocks": "write a function prepare(row) first"})
        if why := self.problem():
            raise DataError(why)
        if blocks.asks(script):
            taker.may_ask(place)
        rows, check = taker.script_rows(place)
        last = {"sha": script["sha"], "at": self.clock(), **self._try(script, rows, check)}
        with self.lock:                                 # the blocks may have changed meanwhile: `sha` says what was tried
            return self._shown(self._keep({**self._draft(key), "blocks": now["blocks"], "last": last} if not self._draft(key)["version"] else {**self._draft(key), "last": last}), kept, taker.script_folder(place))

    def _try(self, script: dict, rows: list[dict], check) -> dict:
        began, made, dropped = time.monotonic(), [], {}
        rows = list(ours(rows[:TRIED], dropped))
        with closing(self.run(script, rows, lambda: time.monotonic() - began > TRY_S, watch=True)) as run:
            run.strict = False
            told = lambda: {**run.told(), "blocks": run.shown(), "seconds": round(time.monotonic() - began, 2)}
            try:
                made = list(run.items())
            except ScriptError as exc:
                late = f"stopped after {TRY_S / 60:.0f} minutes: {next((a.why for a in run.askings.values() if a.why), None) or 'it is too slow'}" if time.monotonic() - began > TRY_S else ""
                return {**told(), "error": late or str(exc), "block": None if late else run.broke, "rows": []}
            of: dict[int, list] = {}
            for n, by, x in made:
                of.setdefault(n, []).append(marked(x, by))
            return {"error": None, **told(), "refused": dropped, "check": check([marked(x, by) for _, by, x in made]),
                    "rows": [{"before": data_mod.clip(row), "after": [data_mod.clip(x) for x in of.get(n, [])[:SHOWN_ROWS]], "error": run.lost.get(n)} for n, row in enumerate(rows)]}

    def forget(self, spec: dict) -> dict:
        """{.., "block"}: what this block of the place's script made is thrown away and it runs again, from what the block before it made; what comes after it runs for the rows that are other now."""
        taker, place = self._place(spec)
        key, kept = taker.script_place(place)
        block, folder = next((b for b in blocks.on(kept) if b["id"] == spec.get("block")), None), taker.script_folder(place)
        if block is None or folder is None:
            raise Invalid({"block": "a block that is in use here"})
        for path in (Path(folder) / KEPT).glob(f"{_name(block)}*.jsonl"):
            path.unlink(missing_ok=True)
        taker.script_again(place)
        return self._shown(self._now(key, kept), kept, folder)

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


def marked(row: dict, by: dict | None) -> dict:
    return {**row, "by": by} if by else row


def _name(block: dict) -> str:
    return f"{block['sha'][:16]}-{block.get('batch', 'row')}"


class _Run:
    """One block over `rows`: [number of the source's row, who answered in it so far, row]. `pairs` are (the rows of a unit: one, or a batch; what became of them: [[which of them, who answered, row]], or the text why not), in their order."""

    def __init__(self, chain: "Chain", block: dict, rows, asking, kept, workers: int, slow: bool):
        self.chain, self.block, self.rows, self.asking, self.kept, self.slow = chain, block, iter(rows), asking, kept, slow
        self.title, self.batch, self.count = blocks.title(chain.script, block), block.get("batch"), workers
        self.window = 1 if slow and not asking else 3 * workers         # units at work ahead: not many when an earlier block pays for each with a question
        self.read = self.made = self.left_out = self.failed = self.answered = self.reused = 0
        self.errors, self.by, self.seen, self.busy, self.done = [], Counter(), [], 0.0, False
        self.pairs = self._pairs()

    def told(self) -> dict:
        out = {"in": self.read, "out": self.made, "left_out": self.left_out, "failed": self.failed, "errors": self.errors}
        if self.asking:
            asked = self.asking.told()
            seen = Counter({(b["model"], b["at"]): b["answers"] for b in asked["by"]}) + self.by
            out["asked"] = {**asked, "kept": asked["kept"] + sum(self.by.values()), "by": [{"model": m, "at": at, "answers": n} for (m, at), n in seen.items()], "rows": self.answered}
        return out

    def shown(self) -> dict:
        return {"id": self.block["id"], **self.told(), "reused": self.reused, "seconds": round(self.busy, 1), "done": self.done, "rows": self.seen}

    def wrong(self, why: str) -> ScriptError:
        self.chain.broke = self.block["id"]
        return ScriptError(f"{self.title}: {why}" if self.title else why)

    def items(self):
        for unit, got in self.pairs:
            for n, by, x in got if isinstance(got, list) else ():
                of = unit[n] if n is not None and n < len(unit) else None
                yield [(of or unit[0])[0], by or (of[1] if of else next((i[1] for i in unit if i[1]), None)), x]
        self.done = True

    def _units(self):
        """(unit, its line) for the workers."""
        if self.batch is None:
            for item in self.rows:
                yield [item], json.dumps({"row": item[2]}, default=str).encode() + b"\n"
            return
        while True:
            some, lines, size = [], [], 0
            for item in itertools.islice(self.rows, self.batch or None):
                lines.append(json.dumps(item[2], default=str))
                size += len(lines[-1])
                if size > BATCH_MAX:
                    raise self.wrong(f"its rows together are more than {BATCH_MAX >> 20} MiB: let it take fewer at a time")
                some.append(item)
            if not some:
                return
            yield some, f'{{"rows": [{", ".join(lines)}]}}\n'.encode()
            if not self.batch:
                return

    def _chunks(self):
        most, chunk, size = 1 if self.asking or self.slow or self.batch is not None else CHUNK, [], 0
        for unit, line in self._units():
            if chunk and size + len(line) > CHUNK_BYTES:
                yield chunk
                chunk, size = [], 0
            chunk.append((unit, line, hashlib.sha1(line).hexdigest().encode() if self.kept else None))
            size += len(line)
            if len(chunk) == most:
                yield chunk
                chunk, size = [], 0
        if chunk:
            yield chunk

    def _pairs(self):
        chain, free, waiting, began = self.chain, queue.SimpleQueue(), deque(), time.monotonic()
        workers = [_Worker(chain.sandbox, self.block["text"], self.asking) for _ in range(self.count)]
        for w in workers:
            free.put(w)

        def work(lines: list[bytes], of: int) -> tuple[list, float]:
            w, at = free.get(), time.monotonic()
            try:
                return w.run(lines, of), time.monotonic() - at
            finally:
                free.put(w)
        chunks, pool = self._chunks(), ThreadPoolExecutor(self.count, "prepare")
        try:
            while True:
                while len(waiting) < self.window and (chunk := next(chunks, None)):
                    had = [self.kept.get(key) if self.kept else None for *_, key in chunk]
                    new = [line for (_, line, _), old in zip(chunk, had) if old is None]
                    waiting.append((chunk, had, pool.submit(work, new, len(chunk[0][0]) if self.batch is not None else 0) if new else None))
                if not waiting:
                    break
                chunk, had, done = waiting.popleft()
                results = iter(self._wait(done, began) if done else ())
                for (unit, _, key), old in zip(chunk, had):
                    got = old if old is not None else next(results)
                    if old is None and self.kept and isinstance(got, list):
                        self.kept.put(key, got)
                    self._count(unit, got, old is not None)
                    yield unit, got
                self._enough(FAILS_FROM)
                chain.tick()
            self._enough(1)
        finally:
            for w in workers:
                w.stop = True
            if self.asking:
                chain.end(self.asking)
            for *_, done in waiting:
                if done:
                    done.cancel()
            for w in workers:                       # ends the reads of those that are at work
                if (proc := w.proc) is not None:
                    chain.sandbox.kill(proc)
            pool.shutdown(wait=True)
            for w in workers:
                w.close()

    def _wait(self, done, began: float) -> list:
        while True:
            if self.chain.stop():
                raise ScriptError("stopped")
            if (spent := time.monotonic() - began) > RUN_S and spent - self.chain.idle_s() > RUN_S:
                raise self.wrong(f"the script needs more than {RUN_S / 60:.0f} minutes for all rows")
            try:
                got, took = done.result(1.0)
            except TimeoutError:
                if done.done():
                    raise
                self.chain.tick()
                continue
            except ScriptError as exc:
                raise exc if str(exc) == "stopped" else self.wrong(str(exc)) from None
            self.busy += took
            return got

    def _count(self, unit: list, got, old: bool) -> None:
        at, self.read = self.read + 1, self.read + len(unit)
        self.reused += len(unit) if old else 0
        if isinstance(got, list):
            self.made += len(got)
            self.left_out += 0 if any(n is None for n, *_ in got) else len(unit) - len({n for n, *_ in got})
            self.answered += sum(bool(by) for _, by, _ in got)
            if old:
                self.by.update((by["model"], by["at"]) for _, by, _ in got if by)
        else:
            self.failed += len(unit)
            for n, *_ in unit:
                self.chain.lost.setdefault(n, f"{self.title}: {got}" if self.title else got)
            if len(self.errors) < ERRORS_SHOWN:
                self.errors.append({"row": at, "error": got})
        if self.chain.watch or len(self.seen) < SHOWN:
            before, made = [data_mod.clip(marked(row, by)) for _, by, row in unit[:SHOWN_ROWS]], got if isinstance(got, list) else []
            # of a batch: what became of the rows that are shown, then rows that are none of its own
            after = made if self.batch is None else [x for x in made if x[0] is not None and x[0] < len(before)] + [x for x in made if x[0] is None]
            self.seen.append({"before": before[0] if self.batch is None else before, "of": len(unit), "made": len(made), "after": [data_mod.clip(marked(x, by)) for _, by, x in after[:SHOWN_ROWS]],
                              **({} if self.batch is None else {"from": [n for n, *_ in after[:SHOWN_ROWS]]}), "error": None if isinstance(got, list) else got})

    def _enough(self, least: int) -> None:
        if self.chain.strict and self.read >= least and self.failed > FAILS * self.read:
            raise self.wrong(f"the script failed on {self.failed:,} of {self.read:,} rows. Row {self.errors[0]['row']:,}: {self.errors[0]['error']}")


class Chain:
    """One pass of `rows` through the blocks of a script. Iterate it for the rows that came out, or `items()` for [number of the source's row, who answered in it, row]; `told()` counts. `close` ends the processes.
    With a `folder` each block keeps there what it made (blocks.Kept), and LAST says how the run goes."""

    def __init__(self, sandbox, script: dict, rows, stop, askings: dict, end, folder=None, watch: bool = False):
        some, folder = blocks.on(script), folder and Path(folder)
        self.sandbox, self.script, self.stop, self.askings, self.end, self.folder, self.watch = sandbox, script, stop, askings, end, folder, watch
        self.strict, self.broke, self.error, self.lost, self.at, self.over = True, None, None, {}, 0.0, False
        self.runs: list[_Run] = []
        self.files: dict[str, blocks.Kept | None] = {}          # by name: two blocks that do the same keep it together
        if folder:
            names = [f"{_name(b)}-{hashlib.sha1(askings[b['id']].mark().encode()).hexdigest()[:8] if b['id'] in askings else 'x'}" for b in some]
            self.files = {name: blocks.kept(folder / KEPT, name) for name in dict.fromkeys(names)}
        items, slow = ([n, None, row] for n, row in enumerate(itertools.islice(rows, script.get("read")))), False
        for n, block in enumerate(some):
            kept = self.files[names[n]] if folder else None
            self.runs.append(_Run(self, block, items, askings.get(block["id"]), kept, min(block["workers"], max(1, blocks.TOGETHER // len(some))), slow))
            items, slow = self.runs[-1].items(), slow or block["id"] in askings
        self.last = items

    def items(self):
        try:
            yield from self.last
            self.whole = True
        except ScriptError as exc:
            self.error = str(exc)
            raise

    def __iter__(self):
        for _, by, row in self.items():
            yield marked(row, by)

    def idle_s(self) -> float:
        return sum(a.idle_s() for a in self.askings.values())

    def shown(self) -> list[dict]:
        return [run.shown() for run in self.runs]

    def told(self) -> dict:
        all_ = [(run, run.told()) for run in self.runs]
        total = lambda k: sum(t[k] for _, t in all_)
        out = {"sha": self.script["sha"], "in": all_[0][1]["in"], "out": all_[-1][1]["out"], "left_out": total("left_out"), "failed": total("failed"),
               "errors": [{**({"block": run.title} if run.title else {}), **e} for run, t in all_ for e in t["errors"]][:ERRORS_SHOWN]}
        if self.closing and not self.whole and not self.error:
            out["enough"] = True                    # who takes the rows had as many as it wanted
        if asked := [t["asked"] for _, t in all_ if "asked" in t]:
            by = Counter()
            for a in asked:
                by.update({(b["model"], b["at"]): b["answers"] for b in a["by"]})
            out["asked"] = {**{k: sum(a[k] for a in asked) for k in ("calls", "kept")}, "seconds": round(sum(a["seconds"] for a in asked), 1), "tokens": [sum(a["tokens"][n] for a in asked) for n in (0, 1)], "side": max(a["side"] for a in asked),
                            "rows": self.with_answers(), "by": [{"model": m, "at": at, "answers": n} for (m, at), n in by.items()]}
        return out

    def with_answers(self) -> int:
        """Of the rows that came out, those that a model had a part in: of the last block that asks, unless a later one left some out."""
        return min(self.runs[-1].made, max(run.answered for run in self.runs))

    def tick(self, now: bool = False) -> None:
        if self.folder and not self.over and (now or time.monotonic() - self.at > SHOWN_S):
            self.at = time.monotonic()
            write_text(self.folder / LAST, json.dumps({"at": time.time(), "sha": self.script["sha"], "over": self.closing, "error": self.error, "block": self.broke, "blocks": self.shown()}, ensure_ascii=False))

    closing = whole = False

    def close(self) -> None:
        if self.over:
            return
        self.closing = True
        for run in reversed(self.runs):
            run.pairs.close()
            if run.asking:                          # also when it never began
                self.end(run.asking)
        self.tick(now=True)
        self.over = True
        for kept in self.files.values():
            if kept:
                kept.close()
        if self.folder:
            blocks.tidy(self.folder / KEPT, {f"{name}.jsonl" for name in self.files})


def ours(rows, dropped: dict):
    """The rows a script may see: one that names Claude as its author is not among them, whatever the script would do with it."""
    for row in rows:
        if origin_mod.by_claude(row):
            dropped[CLAUDE] = dropped.get(CLAUDE, 0) + 1
        else:
            yield row


class Asked:
    """The Asking of a block that runs in a process of its own: the server has it (`Scripts.lent`)."""

    def __init__(self, there, block: str, mark: str):
        self.there, self.block, self._mark = there, block, mark

    def mark(self) -> str:
        return self._mark

    def told(self) -> dict:
        return self.there("told", self.block)

    def idle_s(self) -> float:
        return self.there("idle_s", self.block)

    def __call__(self, spec, row: dict) -> dict:
        reply, now = self.there("ask", self.block, spec, row)
        row.update(now)
        return reply


def runner(there, lent: dict | None):
    """`run(rows)` of a step in a process of its own, from what `Scripts.lent` gave for it."""
    return lent and (lambda rows: Chain(jail(lent["venv"]), lent["script"], rows, lambda: False, {k: Asked(there, k, mark) for k, mark in lent["asks"].items()}, lambda asking: None, lent["folder"]))


def jail(venv: str):
    """The sandbox with the limits of a worker."""
    from serve.sandbox import Sandbox
    return Sandbox(venv, cpu_s=int(RUN_S), mem_mib=MEM_MIB, cpus=1, background=True)
