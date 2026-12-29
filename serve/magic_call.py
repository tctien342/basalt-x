"""`magic_call`: the model writes one Python script that calls many tools, the client's and the server's, and reads only what the script prints.

The script runs in the jail of serve/sandbox.py. At a tool it has no answer for yet it ends and says what it needs. A tool of the server runs here at once; for the
client's tools the reply ends in ordinary tool calls, whose ids name the run (`IDS`). In both cases the script is run again from its start with the answers so far, so
nothing waits between two requests and a restart of the server loses nothing. The client sends those calls and their results back with the conversation;
`folded` puts the script and what it printed in their place, so the model reads neither.

Runs are kept in `<config>.scripts.sqlite`, readable by this user alone, for `KEPT_S`; a run that is gone leaves the calls in the prompt as ordinary ones.
Stdlib only."""
from __future__ import annotations

import collections
import contextlib
import json
import os
import re
import secrets
import sqlite3
import threading
import time
import zlib
from typing import NamedTuple

from serve import mini_batch
from serve.tool_calls import ToolCall

NAME = "magic_call"
MAX_CALLS = 64                  # tool calls of one script
SCRIPT_S = 30.0                 # one run of the script, without the tools it waits for
OUTPUT_MAX = 16 << 10           # bytes of what it prints that the model reads
ARGS_MAX, RESULT_MAX, ALL_MAX = 1 << 20, 4 << 20, 32 << 20      # bytes of one call's arguments, of one answer, of all answers of a script
TALK_MAX = 48 << 20             # bytes of the script with its answers, and of what it says
MEMORY_MIB, CPUS = 1024, 2
KEPT_S, KEPT_MAX = 14 * 86400, 2000
IDS = re.compile(r"call_mg([0-9a-f]{16})_(\d{1,3})")

ABOUT = "One Python script calls many tools and works on their results, so the conversation carries only what it prints."
TOOL = {"name": NAME, "description": "Runs a Python 3 script on the server that calls many tools by itself; only what it prints comes back.",
        "parameters": {"type": "object", "properties": {"code": {"type": "string", "description": "Python 3. tools.NAME(arg=value), together([...]), print()."}},
                       "required": ["code"], "additionalProperties": False}}
_GUIDE = (
    '`{name}` (code) is a tool of this server too, called by itself in the normal tool-call format, not inside internal_mini_batch: it runs one Python 3 script that '
    'calls many tools, and you read only what the script prints. Take it when you would make three or more calls just to filter, count, compare or join their results, '
    'or to feed one into the next: reading many files, one query for many items, long results of which a few lines matter. Do not take it for one or two calls, nor '
    'when you must read a result yourself before you can decide what comes next. If the client has a tool of its own that runs a script over its tools (codemode, code '
    'mode and the like), use that one for the client\'s tools, and {name} only for a script that needs this server\'s. In the script:\n'
    '- tools.NAME(arg=value) calls one of the client\'s tools with the arguments it declares{own}; tools["a-b"](...) for a name that is no Python name. A tool of the '
    'client gives the text you would read yourself, line numbers and headers included: use json.loads when it is JSON, and print a sample first when you do not know '
    'its shape. {dicts}\n'
    '- together([("read", {{"path": "a"}}), ("read", {{"path": "b"}})]) makes independent calls at once and gives their results in order.\n'
    '- A call that fails raises ToolError; together() puts the ToolError in its place in the list.\n'
    '- print() what you need, at most 16 KiB. numpy and sympy are there; files, network and commands only by way of the tools, at most {calls} calls. After every '
    'answer the script is run again from its start, so it must do the same each time: no time and no random value in a call. A tool that changes something does so for '
    'real, and the user may be asked for permission as always.\n'
    'Example of code, for a client with glob and read:\nfiles = tools.glob(pattern="src/**/*.py").split()\nfor f, text in zip(files, together([("read", {{"path": f}}) for f in files])):\n    '
    'if "TODO" in str(text): print(f, str(text).count("TODO"))\n')

# What runs in the jail: `said` holds the answers so far, {call: [[ok, value], ...]} in the order the script asked for them.
_HARNESS = '''import collections, io, json, os, random, sys, threading, time, traceback
class ToolError(Exception):
    pass
def main(code, said, now, most):
    to, out, asked, lock = os.dup(1), io.StringIO(), collections.Counter(), threading.RLock()
    os.dup2(2, 1)
    said = json.loads(said)
    def say(head):
        with os.fdopen(to, "wb") as f:
            f.write(json.dumps(head).encode())
        os._exit(0)
    def together(calls):
        with lock:
            got, need = [], []
            for name, args in calls:
                if not isinstance(name, str) or not isinstance(args, dict):
                    raise TypeError('each call is ("name", {"arg": value})')
                key = json.dumps([name, args], sort_keys=True, allow_nan=False)
                n, asked[key] = asked[key], asked[key] + 1
                if n < len(said.get(key, ())):
                    ok, value = said[key][n]
                    got.append(value if ok else ToolError(value))
                else:
                    need.append(json.loads(key))
            if need:
                say({"need": need})
            return got
    def call(name, given, args):
        if len(given) > 1 or given and not isinstance(given[0], dict):
            raise TypeError(f"{name}: name the arguments: tools.{name}(arg=value)")
        got = together([(name, {**(given[0] if given else {}), **args})])[0]
        if isinstance(got, ToolError):
            raise got
        return got
    class Tools:
        def __getitem__(self, name):
            return lambda *given, **args: call(name, given, args)
        def __getattr__(self, name):
            if name.startswith("__"):
                raise AttributeError(name)
            return self[name]
    random.seed(0)
    time.time = lambda: now
    head, sys.stdout = {}, out
    try:
        exec(compile(code, "<script>", "exec"), {"__name__": "__main__", "tools": Tools(), "together": together, "ToolError": ToolError, "json": json})
    except SystemExit:
        pass
    except BaseException as exc:
        lines = [f.lineno for f in traceback.extract_tb(exc.__traceback__) if f.filename == "<script>"]
        if isinstance(exc, SyntaxError) and exc.filename == "<script>":
            lines.append(exc.lineno)
        head = {"error": f"{type(exc).__name__}: {exc.msg if isinstance(exc, SyntaxError) else exc}"[:400], "line": lines[-1] if lines else None}
    text = out.getvalue().encode("utf-8", "replace")
    if len(text) > most:
        head["cut"] = len(text) - most
        text = text[:most // 2] + f"\\n... {head['cut']} bytes cut ...\\n".encode() + text[-(most // 2):]
    say({**head, "out": text.decode("utf-8", "ignore")})
'''


def guide(own: list[str]) -> str:
    """What the prompt says of it. `own`: the server's tools a script may call."""
    return _GUIDE.format(name=NAME, calls=MAX_CALLS, own=" or one of this server's: " + ", ".join(own) if own else "",
                         dicts="A tool of this server gives the dict you know from its results." if own else "").replace(" \n", "\n")


def code_of(body: str | None) -> str | None:
    """The script of a private call that is one `magic_call` (serve/mini_batch.py's arguments as JSON); None for any other."""
    try:
        calls = json.loads(body or "")["calls"]
    except (ValueError, KeyError, TypeError):
        return None
    one = calls[0] if isinstance(calls, list) and len(calls) == 1 else None
    if not isinstance(one, dict) or one.get("tool") != NAME:
        return None
    return one["code"] if isinstance(one.get("code"), str) else ""


class Around(NamedTuple):
    """What a script can reach in this reply. `client`: the client's tools by name, their schemas; `own`: the names of the server's; `run(items)`: a generator that
    runs those, each {"tool", ...arguments}, and returns their rows."""
    box: object
    client: dict
    own: frozenset
    run: object
    cancel: threading.Event | None = None


class Runs:
    """The scripts of the last days. A run: {"code", "at", "calls": [{"name", "args", "ok"?, "value"?}] in the order they were asked for, "row"?: its end, "shown"}."""

    def __init__(self, path: str | None = None, clock=time.time, most: int = KEPT_MAX):
        self.path, self.clock, self.lock, self._memory, self.most = path, clock, threading.RLock(), None, most

    @contextlib.contextmanager
    def _db(self):
        with self.lock:
            if self.path is None:
                db = self._memory = self._memory or sqlite3.connect(":memory:", check_same_thread=False)
            else:
                if not os.path.exists(self.path):            # answers of tools: what the owner's files say
                    os.close(os.open(self.path, os.O_CREAT | os.O_WRONLY, 0o600))
                db = sqlite3.connect(self.path, timeout=30)
            try:
                with db:
                    db.execute("CREATE TABLE IF NOT EXISTS runs (id TEXT PRIMARY KEY, at REAL NOT NULL, doc BLOB NOT NULL)")
                    yield db
            finally:
                if self.path is not None:
                    db.close()

    def get(self, ident: str) -> dict | None:
        try:
            with self._db() as db:
                row = db.execute("SELECT doc FROM runs WHERE id = ?", (ident,)).fetchone()
            return json.loads(zlib.decompress(row[0])) if row else None
        except (sqlite3.Error, zlib.error, ValueError) as exc:
            print(f"[server] warning: {NAME}: a run cannot be read ({exc})", flush=True)
            return None

    def some(self, idents: list[str]) -> dict[str, dict]:
        """Those of them that are kept, in one reading."""
        out = {}
        try:
            with self._db() as db:
                for i in range(0, len(idents), 500):
                    part = idents[i:i + 500]
                    out.update((ident, json.loads(zlib.decompress(doc))) for ident, doc in db.execute(f"SELECT id, doc FROM runs WHERE id IN ({','.join('?' * len(part))})", part))
        except (sqlite3.Error, zlib.error, ValueError) as exc:
            print(f"[server] warning: {NAME}: kept words cannot be read ({exc})", flush=True)
        return out

    def put(self, run: dict) -> None:
        now = self.clock()
        if "row" in run:                                    # over: only what the prompt needs is kept
            run = {**run, "calls": [{"name": c["name"]} for c in run["calls"]]}
        with self._db() as db:
            db.execute("INSERT OR REPLACE INTO runs VALUES (?, ?, ?)", (run["id"], now, zlib.compress(json.dumps(run).encode(), 3)))
            db.execute("DELETE FROM runs WHERE at < ? OR id IN (SELECT id FROM runs ORDER BY at DESC LIMIT -1 OFFSET ?)", (now - KEPT_S, self.most))


def _once(box, run: dict) -> dict:
    """The script from its start with the answers so far: {"need": [[name, args]]} or {"out", "cut"?, "error"?, "line"?}."""
    said = collections.defaultdict(list)
    for c in run["calls"]:
        said[json.dumps([c["name"], c["args"]], sort_keys=True)].append([c["ok"], c["value"]])
    got = box.run(f"{_HARNESS}main({run['code']!r}, {json.dumps(said)!r}, {run['at']!r}, {OUTPUT_MAX})\n", timeout=SCRIPT_S)
    run["ms"] = run.get("ms", 0) + (got.get("ms") or 0)
    try:
        return json.loads(got.get("stdout") or "")
    except ValueError:
        return {"out": "", "error": got.get("error") or "the script ended without a word"}


def _wrong(around: Around, name: str, args: dict) -> str | None:
    """Why this call cannot be made."""
    if name not in around.client and name not in around.own:
        there = sorted({*around.client, *around.own})
        return f"there is no tool {name[:60]!r} for a script; there are " + ", ".join(there[:40]) + (" and more" if len(there) > 40 else "") if there else "there are no tools in this reply"
    if len(json.dumps(args, ensure_ascii=False).encode("utf-8", "replace")) > ARGS_MAX:
        return f"{name}: the arguments are over {ARGS_MAX >> 20} MiB"
    schema = around.client.get(name) or {}
    needed = schema.get("required") if isinstance(schema.get("required"), list) else []
    return f"{name}: {', '.join(map(str, missing))} is missing" if (missing := [k for k in needed if k not in args]) else None


def _answer(call: dict, value, ok: bool = True) -> None:
    if isinstance(value, str) and len(value) > RESULT_MAX:
        value = value[:RESULT_MAX] + f"\n... {len(value) - RESULT_MAX} characters cut ..."
    call.update(ok=ok, value=value)


def _waited(work, cancel):
    """`work()` in a thread, with a ping now and then."""
    job, beat = mini_batch._Job(work, float("inf"), "the script could not be run"), time.monotonic() + mini_batch.BEAT_S
    while job.is_alive() and not (cancel is not None and cancel.is_set()):
        job.join(0.25)
        if time.monotonic() >= beat:
            beat = time.monotonic() + mini_batch.BEAT_S
            yield "ping", None
    return job.row if job.row is not None else {"out": "", "error": job.error or "stopped"}


def new(code: str, box=None, clock=time.time) -> dict:
    """A run of `code`, as serve/py_repair.py puts it right when it does not compile."""
    try:
        code = (box.syntax(code) if box is not None else {}).get("code") or code
    except Exception:       # noqa: BLE001 - the check is a help, never a reason not to run
        pass
    return {"id": secrets.token_hex(8), "code": code, "at": float(int(clock())), "calls": []}


def steps(runs: Runs, run: dict, around: Around):
    """Go on with `run`, yielding ("ping", None) meanwhile, until it is over or needs the client; returns the calls it waits for ([]: `run["row"]` is its result)."""
    while not (cancelled := around.cancel is not None and around.cancel.is_set()) and "row" not in run:
        if waiting := waits(run):
            runs.put(run)
            return waiting
        got = yield from _waited(lambda: _once(around.box, run), around.cancel)
        if "need" not in got:
            run["row"] = _row(run, got)
            break
        need = [{"name": name, "args": args} for name, args in got["need"]]
        if len(run["calls"]) + len(need) > MAX_CALLS:
            run["row"] = _row(run, {"out": "", "error": f"it asked for more than {MAX_CALLS} tool calls. Calls must be the same each time the script runs: no time or random value in them"})
            break
        run["calls"] += need
        mine = []
        for c in need:
            if why := _wrong(around, c["name"], c["args"]):
                _answer(c, why, False)
            elif c["name"] not in around.client:             # a client tool with the name of one of the server's stays the client's
                mine.append(c)
        if mine:
            rows = yield from around.run([{"tool": c["name"], **c["args"]} for c in mine])
            for c, row in zip(mine, rows):
                _answer(c, row["error"] if "error" in row else row, "error" not in row)
        if sum(len(str(c.get("value", ""))) for c in run["calls"]) > ALL_MAX:
            run["row"] = _row(run, {"out": "", "error": f"the tools gave more than {ALL_MAX >> 20} MiB; ask them for less"})
    if not cancelled:
        runs.put(run)
    return []


def _row(run: dict, got: dict) -> dict:
    """The result as an item of serve/mini_batch.py: what the model reads and, hidden from it, what the client's notice shows."""
    n, error = len(run["calls"]), got.get("error")
    said = f"{n} tool call{'s' * (n != 1)} · {run.get('ms', 0) / 1000:.2f} s"
    row = {"id": "n1", "stdout": got.get("out") or "", "calls": n, "code": run["code"], "head": f"{NAME} {'error' if error else 'ok'} · {said}"}
    if got.get("cut"):
        row["truncated"] = True
    if error:
        row["error"] = error + (f" (line {got['line']})" if got.get("line") else "")
    elif not row["stdout"].strip():
        row["note"] = "no output; print() what you need"
    return row


def waits(run: dict) -> list[ToolCall]:
    """The calls the client has not answered yet."""
    return [ToolCall(name=c["name"], arguments=c["args"], id=f"call_mg{run['id']}_{n}") for n, c in enumerate(run["calls"]) if "ok" not in c]


def notice(run: dict, calls: list) -> str:
    """What the client sees of the script when its tools are asked for; kept in the run, to be taken out of the thinking that comes back."""
    names = collections.Counter(c.name for c in calls)
    run["shown"] = mini_batch.notice([{"id": "n1", "code": run["code"], "head": f"{NAME} · its tools run on your side",
                                       "stdout": ", ".join(name + (f" ×{n}" if n > 1 else "") for name, n in names.items())}])
    return run["shown"]


def _run_of(message: dict) -> str | None:
    """The run whose calls, and no others, the message holds or answers."""
    ids = [message.get("_call_id")] if message.get("role") == "tool" else [c.get("_call_id") for c in message.get("tool_calls") or []]
    found = {m[1] if (m := IDS.fullmatch(i)) else None for i in ids if isinstance(i, str)} if ids and all(isinstance(i, str) for i in ids) else {None}
    return found.pop() if len(found) == 1 else None


def _text(content) -> str:
    if isinstance(content, str) or content is None:
        return content or ""
    return "\n".join(p["text"] if isinstance(p.get("text"), str) else f"[{p.get('type') or 'part'}: a script cannot read it]" for p in content if isinstance(p, dict))


def _bare(message: dict) -> dict:
    """The message without the ids that `folded` reads."""
    out = {k: v for k, v in message.items() if k != "_call_id"}
    if out.get("tool_calls"):
        out["tool_calls"] = [{k: v for k, v in c.items() if k != "_call_id"} for c in out["tool_calls"]]
    return out


def keeps(ident) -> bool:
    """Whether the conversion of a request leaves this call id in its messages, for `folded`."""
    return isinstance(ident, str) and IDS.fullmatch(ident) is not None


_TAGGED = re.compile(r"<([a-zA-Z][\w-]*)>.*?</\1>", re.S)


def _spoke(message: dict) -> bool:
    """Whether the user says something here: not a client's note in tags, which many put behind every tool result."""
    return message.get("role") == "user" and bool(_TAGGED.sub("", _text(message.get("content"))).strip())


def folded(messages: list[dict], runs: Runs) -> tuple[list[dict], dict | None, int]:
    """(the messages with each script in the place of the calls it made, the run that goes on now, where its result belongs). The run has the client's new answers.
    What the client wrote between the calls of a run stands behind its result."""
    if not any(_run_of(m) for m in messages):
        return messages, None, 0
    out, at, live, place = [], 0, None, 0
    while at < len(messages):
        ident = _run_of(messages[at]) if messages[at].get("role") == "assistant" else None
        if ident is None:
            out.append(_bare(messages[at]))
            at += 1
            continue
        until = next((i for i in range(at + 1, len(messages)) if messages[i].get("role") == "assistant" and _run_of(messages[i]) != ident), len(messages))
        end = max(i for i in range(at, until) if _run_of(messages[i]) == ident) + 1
        group, between = [m for m in messages[at:end] if _run_of(m) == ident], [_bare(m) for m in messages[at:end] if _run_of(m) != ident]
        run, last = runs.get(ident), until == len(messages)
        if run is not None and "row" not in run and last:
            for m in group:
                n = int(IDS.fullmatch(m["_call_id"])[2]) if m["role"] == "tool" else -1
                if 0 <= n < len(run["calls"]) and "ok" not in run["calls"][n]:
                    _answer(run["calls"][n], _text(m.get("content")))
            if any(map(_spoke, messages[end:])):
                run["row"] = _row(run, {"out": "", "error": "stopped: the user wrote a message meanwhile. Read it, and write a new script if one is still needed"})
                runs.put(run)
        if run is None or ("row" not in run and not last):          # forgotten, or left in the middle: ordinary calls
            out += map(_bare, messages[at:end])
        else:
            first = _bare(group[0])
            if (shown := run.get("shown")) and first.get("reasoning_content"):
                first["reasoning_content"] = first["reasoning_content"].replace(shown, "").replace(shown.strip(), "")
            out.append({**first, "tool_calls": [{"function": {"name": NAME, "arguments": {"code": run["code"]}}}]})
            if "row" in run:
                out.append(result(run))
            else:
                live, place = run, len(out)
            out += between
        at = end
    return out, live, place


def result(run: dict) -> dict:
    return {"role": "tool", "content": mini_batch.packed([run["row"]])}
