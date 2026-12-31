"""API request monitor: the recent calls' input, output, reasoning and raw response.

Always on. In memory within RECORDS per model; with a log (`serve/request_log.py`, `svc.request_log`) the finished ones are kept on disk
for days, and the list and a finished request's text come from there. Self-contained on purpose: the hooks in `serve/handler.py` and `serve/service.py`
are one call each, so a server update touches at most those few lines. The page lives at /api-monitor, data at
/api/monitor, the page is part of the web console (ui/).
"""
from __future__ import annotations

import contextlib
import hashlib
import json
import re
import threading
import time
import uuid
from collections import Counter, deque

from serve import clients, mini_batch, scratch, talks
from serve.request_log import DAYS, text_only
from serve.talks import file_note, slim

RECORDS = 100                  # requests kept in memory, per model and kind (`_kind`): a run of decisions pushes out no chat
TAIL = 160                     # characters of what a running request has written, in the list
KEPT_WHOLE = 4_000_000         # characters of a request that the log keeps whole; of a longer one only what the page can show
CHARS = 131072                 # per field (input, output, reasoning, response, each tool call's arguments)
TOOLS = 128                    # offered tools kept per request
TOOL_PARAMS = 64               # parameters kept per tool
TOOL_TEXT = 240                # characters of a tool's or parameter's description, one line
TOOL_PREVIEW = 2048           # last characters of an unfinished call, on a live detail poll only
TOOL_CALLS = 64                # tool calls kept per request
BENCH_S = 300                  # seconds: a conversation whose private tools ran, or that still goes on, is in the picture so long
PAGE_TEXT = 6000               # characters of a call's arguments and of its result for the console's chat, which keeps them
ASKED = 120                    # characters of the question in the list of requests


def _truncate(value: str) -> tuple[str, bool]:
    return value[:CHARS], len(value) > CHARS


_SUMMARY_SKIP = frozenset(("input", "output", "reasoning", "response", "tools", "tool_calls", "fresh", "before", "steps"))


_FILE_OPENS = re.compile(r"\]\(data:([\w.+-]+/[\w.+-]+);base64,")
_BASE64 = re.compile(r"[A-Za-z0-9+/=]*")


class _TextBuf:
    """Bounded chunk buffer for one streamed text field. A file in a Markdown link becomes a note, whatever pieces it comes in."""

    __slots__ = ("chunks", "length", "file")

    def __init__(self, text: str = "") -> None:
        self.chunks: list[str] = [text] if text else []
        self.length: int = len(text)
        self.file: list | None = None                   # [kind, characters so far] of the file that is coming in

    def _fileless(self, value: str) -> str:
        out = ""
        while value:
            if self.file is None:
                m = _FILE_OPENS.search(value)
                if m is None:
                    return out + value
                out, self.file, value = out + value[:m.start()] + "](", [m[1], 0], value[m.end():]
            n = _BASE64.match(value).end()
            self.file[1] += n
            value = value[n:]
            if value:
                out, self.file = out + file_note(*self.file), None
        return out

    def append(self, value: str) -> bool:
        if self.file is not None or "](data:" in value:
            value = self._fileless(value)
            if not value:
                return False
        rem = CHARS - self.length
        if rem <= 0:
            return True
        n = len(value)
        if n > rem:
            self.chunks.append(value[:rem])
            self.length = CHARS
            return True
        self.chunks.append(value)
        self.length += n
        return False

    def reset(self, value: str) -> tuple[str, bool]:
        text, cut = _truncate(slim(value))
        self.chunks = [text] if text else []
        self.length = len(text)
        return text, cut

    def text(self) -> str:
        if not self.chunks:
            return ""
        if len(self.chunks) == 1:
            return self.chunks[0]
        joined = "".join(self.chunks)
        self.chunks = [joined]
        return joined


def _line(value, limit: int = TOOL_TEXT) -> str:
    """A description cut to one bounded line."""
    text = " ".join(str(value or "").split())
    return text if len(text) <= limit else text[:limit - 1].rstrip() + "…"


def _schema_type(spec) -> str:
    if not isinstance(spec, dict):
        return ""
    kind = spec.get("type")
    if isinstance(kind, list):
        kind = " | ".join(str(k) for k in kind)
    if not kind:
        options = spec.get("anyOf") or spec.get("oneOf")
        if isinstance(options, list):
            kind = " | ".join(t for t in (_schema_type(o) for o in options) if t)
        elif "enum" in spec:
            kind = "enum"
    if kind == "array" and isinstance(spec.get("items"), dict) and spec["items"].get("type"):
        kind = f"array of {_schema_type(spec['items'])}"
    return str(kind or "")


def _offered(tools) -> list:
    """The request's tools as [{name, description, params: [{name, type, required, description}]}], bounded."""
    out = []
    for tool in tools[:TOOLS] if isinstance(tools, list) else []:
        if not isinstance(tool, dict):
            continue
        fn = tool["function"] if isinstance(tool.get("function"), dict) else tool      # chat nests it, the others do not
        name = fn.get("name") or tool.get("type")
        if not name:
            continue
        schema = fn.get("parameters") or fn.get("input_schema") or {}
        props = schema.get("properties") if isinstance(schema, dict) else None
        needed = schema.get("required") if isinstance(schema, dict) else None
        needed = needed if isinstance(needed, list) else []
        params = []
        for pname, spec in list((props if isinstance(props, dict) else {}).items())[:TOOL_PARAMS]:
            spec = spec if isinstance(spec, dict) else {}
            params.append({"name": str(pname), "type": _schema_type(spec), "required": pname in needed,
                           "description": _line(spec.get("description"))})
        out.append({"name": str(name), "description": _line(fn.get("description")), "params": params})
    return out


def _argument_text(value) -> str:
    if isinstance(value, str):
        return value
    try:
        return json.dumps(value, ensure_ascii=False, indent=2)
    except (TypeError, ValueError):
        return repr(value)


# what a harness puts before the user's words: <system-reminder>, <environment_context>; not the tags of HTML, which have one word.
# The name is taken whole: else a tag that is never closed has the text searched again for each shorter name, and nothing else runs meanwhile
HARNESS = re.compile(r"\s*<([A-Za-z]+(?:[-_][A-Za-z]+)+)(?![A-Za-z_-])[^>]*>.*?</\1>", re.DOTALL)


def _asked(req: dict) -> str:
    """The first ASKED characters of the last user message that has text, on one line; empty when none has (pictures, tool results)."""
    turns, bare = req.get("messages") or req.get("input"), ""
    if isinstance(turns, str):
        turns = [{"role": "user", "content": turns}]
    for turn in reversed(turns if isinstance(turns, list) else []):
        if not isinstance(turn, dict) or turn.get("role") != "user":
            continue
        parts = turn.get("content")
        for part in [{"text": parts}] if isinstance(parts, str) else parts if isinstance(parts, list) else []:
            text = part.get("text") if isinstance(part, dict) else None
            if not isinstance(text, str):
                continue
            at = 0
            while block := HARNESS.match(text, at):
                at = block.end()
            if words := " ".join(text[at:at + 20 * ASKED].split()):
                return words[:ASKED]
            bare = bare or " ".join(text[:20 * ASKED].split())[:ASKED]
    return bare


def _decided(req: dict) -> str:
    """The first ASKED characters of a decision's first question, and how many more there are."""
    questions = req.get("questions")
    if not isinstance(questions, dict) or not questions:
        return ""
    name, first = next(iter(questions.items()))
    text = first.get("instructions") if isinstance(first, dict) else None
    more = f" (+{len(questions) - 1} more)" if len(questions) > 1 else ""
    return _line(text if isinstance(text, str) and text.strip() else name, ASKED) + more


def _kind(path: str, own: bool) -> str:
    """"decision", "background" (the server's own work), "chat" or "completion" (raw text continued)."""
    if path in ("/v1/systemone", "/v1beta/decisions"):
        return "decision"
    if own:
        return "background"
    return "chat" if path in ("/v1/chat/completions", "/v1/messages", "/v1/responses") else "completion"


class Monitor:
    """The last RECORDS requests of each kind of one model in memory; the log keeps the finished ones longer."""

    def __init__(self, svc):
        self.svc = svc
        self.records = deque()
        self.trace = threading.local()                  # .record: this request's record (thread per connection)
        self.lock = svc.status_lock
        self._benches: dict[str, dict] = {}             # conversation -> {"at", "running", "tool", "ran"}: where private tools ran lately

    # ------------------------------------------------------------------ lifecycle
    def begin(self, path: str, req: dict, model: str | None = None, headers=None, peer=None):
        """`model`: the alias that answers, when the request does not name it that way. `headers`, `peer` (the socket's address): they say which client asks (serve/clients.py)."""
        log = getattr(self.svc, "request_log", None)
        try:
            raw = json.dumps(text_only(req), ensure_ascii=False, indent=2)       # a picture's bytes would push the text out
        except (TypeError, ValueError):
            raw = repr(req)
        text, cut = _truncate(raw)
        fmt = req.get("response_format")
        call = getattr(getattr(self.svc, "request_ctx", None), "background", None)
        own = call is not None                           # the server's own work: not its text
        kind = _kind(path, own)
        asked = "" if own else _decided(req) if kind == "decision" else _line(req["prompt"][:20 * ASKED], ASKED) if isinstance(req.get("prompt"), str) else _asked(req)
        who = clients.named("own") if own else clients.of(headers or {}, req)
        origin = clients.origin(log.salt, peer, headers, who) if log is not None and headers is not None and not own else None
        if origin and (client := clients.proof(headers, req)):
            log.proven(origin["key"], client)
        record = {"id": uuid.uuid4().hex[:12], "path": path, "model": model or req.get("model") or self.svc.model, "kind": kind,
                  "task": getattr(call, "what", "") if own else "", "who": who, "from": origin,
                  "started_at": time.time(), "finished_at": None, "state": "queued",
                  "stream": bool(req.get("stream")),
                  "response_format": fmt.get("type") if isinstance(fmt, dict) else None,
                  "input": text, "input_truncated": cut, "asked": asked, "background": own,
                  "output": "", "output_truncated": False,
                  "reasoning": "", "reasoning_truncated": False,
                  "response": "", "response_truncated": False,
                  "tools": _offered(req.get("tools")),
                  "tool_calls": [], "tool_calls_truncated": False, "_slots": {},
                  "error": None, "http_status": None, "usage": {}, "timings": {},
                  "wallclock_s": None, "first_token_s": None, "wrote_s": None, "engine": None,
                  "session": "", "fresh": [], "before": 0, "steps": [],
                  "_clock": time.perf_counter(), "_call": call, "_cleared": False, "_said": None, "_now": None,
                  "_raw": raw if cut and log is not None and len(raw) <= KEPT_WHOLE else None, "_saved": False,      # the log keeps the whole request
                  "_bufs": {"output": _TextBuf(), "reasoning": _TextBuf(), "calls": []}}
        with self.lock:
            self.records.append(record)
            same = [r for r in self.records if r["kind"] == kind]
            for old in same[:-RECORDS]:
                self.records.remove(old)
        self.trace.record = record
        return record

    def clear(self) -> int:
        """Forget the finished requests; those still running stay until they finish. Returns how many remain."""
        with self.lock:
            running = [r for r in self.records if r["finished_at"] is None]
            for record in running:
                record["_cleared"] = True               # finish() drops it
            self.records.clear()
            self.records.extend(running)
            return len(running)

    @staticmethod
    def _bufs(record: dict) -> dict:
        bufs = record.get("_bufs")
        if bufs is None:
            bufs = {
                "output": _TextBuf(record["output"]),
                "reasoning": _TextBuf(record["reasoning"]),
                "calls": [_TextBuf(call["arguments"]) for call in record["tool_calls"]],
            }
            record["_bufs"] = bufs
        return bufs

    @staticmethod
    def _flush(record: dict, final: bool = False) -> None:
        """Materialize buffered stream chunks into `record`; lock held."""
        bufs = record.get("_bufs")
        if bufs is not None:
            record["output"] = bufs["output"].text()
            record["reasoning"] = bufs["reasoning"].text()
            for call, buf in zip(record["tool_calls"], bufs["calls"]):
                call["arguments"] = buf.text()
            if final:
                record["_bufs"] = None
                record["_slots"].clear()

    # ------------------------------------------------------------------ conversations and private calls
    def talk(self, messages: list, session: str | None, place=None) -> None:
        """The request in flight has these messages: which conversation it goes on with, and what is new in it. `place`: hears the reply whole."""
        record, log = getattr(self.trace, "record", None), getattr(self.svc, "request_log", None)
        if record is None or record["background"] or record["kind"] != "chat" or record["session"]:
            return
        try:
            now = None
            if log is None:
                ident = ""
            elif session:
                ident = log.talks.of([f"id:{session}"])
                log.talks.said(f"id:{session}", ident)
            else:
                now, keys = scratch._digests(messages)
                ident = log.talks.of(keys)
            rows, before = talks.fresh(messages)
        except Exception as exc:                        # noqa: BLE001 - the page misses a line, the request goes on
            print(f"[server] a request is in no conversation: {type(exc).__name__}: {str(exc)[:120]}", flush=True)
            return
        with self.lock:
            record.update(session=ident, fresh=rows, before=before, _now=now, _said=f"id:{session}" if session and ident else None)
        if place is not None and now is not None:
            def heard(key):
                record["_said"] = key
                log.talks.said(key, ident)
            place.heard = heard

    @contextlib.contextmanager
    def step(self, calls: list[dict]):
        """Around the run of a private batch; yields its entry for `stepped`."""
        record = getattr(self.trace, "record", None)
        at = time.perf_counter()
        entry = {"at_s": round(at - record["_clock"], 3) if record else 0.0, "ms": None, "from": None, "to": None, "calls": [
            {"tool": str(c.get("tool") or "tool")[:80], "args": _argument_text({k: v for k, v in c.items() if k not in ("id", "tool")})[:talks.TEXT]} for c in calls[:32]] or [{"tool": "tool", "args": ""}]}
        bench = None
        with self.lock:
            if record is not None:
                record["steps"].append(entry)
                bench = self._benches.setdefault(record["session"] or record["id"], {"at": 0.0, "running": 0, "ran": 0, "tool": ""})
                bench.update(at=time.time(), running=bench["running"] + 1, ran=bench["ran"] + 1, tool=entry["calls"][0]["tool"].removeprefix("internal_"))
        try:
            yield entry
        finally:
            with self.lock:
                entry["ms"] = int((time.perf_counter() - at) * 1000)
                if bench is not None:
                    bench.update(at=time.time(), running=bench["running"] - 1)

    def stepped(self, entry: dict, rows: list, shown: str) -> None:
        """What the batch gave, and the text of it that the client gets in the thinking."""
        got = []
        for row in rows[:32]:
            text = str(row["error"]) if "error" in row else row["stdout"] if isinstance(row.get("stdout"), str) else mini_batch.packed([{k: v for k, v in row.items() if k != "id"}])[1:-1].replace("\\u003c", "<").replace("\\u003e", ">")
            got.append({"ok": "error" not in row, "result": text[:talks.TEXT], **({"cut": len(text) - talks.TEXT} if len(text) > talks.TEXT else {})})
        with self.lock:
            if len(got) == len(entry["calls"]):
                entry["calls"] = [{**c, **g} for c, g in zip(entry["calls"], got)]
            elif got:
                entry["calls"] = [{**c, **got[0]} for c in entry["calls"]]
            entry["_shown"] = shown.strip()

    def told(self, entry: dict) -> dict:
        """A batch as the console's chat shows it, with its number in the reply, the long texts cut."""
        record = getattr(self.trace, "record", None)
        with self.lock:
            steps = self._steps(record, record["_bufs"]["reasoning"].text()) if record is not None and record.get("_bufs") else []
            n = next((i for i, s in enumerate(record["steps"]) if s is entry), None) if steps else None
            step = steps[n] if n is not None else {k: v for k, v in entry.items() if k[0] != "_"}
        calls = [{**c, "args": c["args"][:PAGE_TEXT], **({"result": c["result"][:PAGE_TEXT]} if "result" in c else {}),
                  **({"cut": c.get("cut", 0) + len(c["result"]) - PAGE_TEXT} if len(c.get("result", "")) > PAGE_TEXT else {})} for c in step["calls"]]
        return {**step, "calls": calls, "index": n or 0}

    @staticmethod
    def _steps(record: dict, reasoning: str) -> list[dict]:
        """The private batches, each with where its text stands in the thinking (JavaScript's counting). Lock held."""
        at = end = 0
        for s in record["steps"]:
            if s["to"] is None and s.get("_shown") and (i := reasoning.find(s["_shown"], at)) >= 0:
                s["from"] = end + talks.units(reasoning[at:i])
                s["to"], s["_end"] = s["from"] + talks.units(s["_shown"]), i + len(s["_shown"])
                s.pop("_shown")
            if s["to"] is not None:
                at, end = s["_end"], s["to"]
        return [{k: v for k, v in s.items() if k[0] != "_"} for s in record["steps"]]

    def benches(self) -> list[dict]:
        """The conversations whose private tools ran in the last BENCH_S seconds, for the picture. Lock not held."""
        now = time.time()
        with self.lock:
            busy = {r["session"] or r["id"]: r["started_at"] for r in self.records if r["finished_at"] is None}
            for key in list(self._benches):
                bench = self._benches[key]
                if key in busy:
                    bench["at"] = now
                elif now - bench["at"] > BENCH_S and not bench["running"]:
                    del self._benches[key]
            return [{"id": hashlib.sha1(key.encode()).hexdigest()[:8], "tool": b["tool"], "ran": b["ran"], "running": b["running"] > 0, "busy": key in busy, "idle_s": int(now - b["at"]), "started": busy.get(key)}
                    for key, b in self._benches.items()]

    def settled(self, row: dict) -> None:
        """The engine's own account of this request (finish reason, slot, speed, drafts, experts), as in the status page's
        history, which keeps only the last few. Called with the lock held."""
        record = getattr(self.trace, "record", None)
        if record is not None:
            record["engine"] = dict(row)

    def watch_tool(self, turn, read):
        """Keep a reader for this turn only. The preview never becomes a captured API event."""
        record = getattr(self.trace, "record", None)
        if record is None:
            return

        def stop():
            with self.lock:
                record.pop("_pending_tool", None)

        with self.lock:
            record["_pending_tool"] = read
        turn.callback(stop)

    def note_timings(self, timings):
        """Remember this request's figures for replies that do not include timings."""
        record = getattr(self.trace, "record", None)
        if record is not None and timings:
            with self.lock:
                if not record["timings"]:
                    record["timings"] = dict(timings)

    def finish(self):
        """Close this request's record; safe to call more than once."""
        record = getattr(self.trace, "record", None)
        if record is None:
            return
        with self.lock:
            record.pop("_pending_tool", None)
            self._flush(record, final=True)
            if record.get("_cleared") and record in self.records:
                self.records.remove(record)
            if record["finished_at"] is None:
                record["finished_at"] = time.time()
                record["wallclock_s"] = round(time.perf_counter() - record["_clock"], 3)
                if record["http_status"] is None and record["state"] != "error":
                    record["http_status"] = 200          # a stream that did not fail never goes through _json
                if record["state"] != "error":
                    record["state"] = "completed"
            raw, record["_raw"] = record["_raw"], None
            log = None if record["_cleared"] or record["_saved"] else getattr(self.svc, "request_log", None)
            if log is not None:
                summary, detail = self._summary(record), self._detail(record)
                said = record["_said"]
                if said is None and record["session"] and record["_now"] is not None and not record["output_truncated"]:
                    said = scratch.after(record["_now"], record["output"], [c["name"] for c in record["tool_calls"]])
                    log.talks.said(said, record["session"])
        if log is not None:
            if raw is not None:
                detail["input"], detail["input_truncated"] = raw, False
            log.add(summary, detail, lambda: record.__setitem__("_saved", True), said)
        self.trace.record = None

    # ------------------------------------------------------------------ capture
    def capture(self, items, api: str):
        """Yield the API's chunks unchanged while recording them; `api` is "openai", "anthropic" or "responses"."""
        record = getattr(self.trace, "record", None)
        if record is None:
            yield from items
            return
        try:
            for item in items:
                if item is not None:
                    self._eat(record, api, item)
                yield item
        finally:
            try:
                close = getattr(items, "close", None)
                if close is not None:
                    close()
            finally:
                with self.lock:
                    self._flush(record)

    def _call(self, record: dict, slot, call_id=None, name=None, arguments: str = "", whole: bool = False) -> None:
        """Fold one tool-call fragment into the record's call for `slot` (the API's index or item id); lock held."""
        calls = record["tool_calls"]
        entry = record["_slots"].get(slot)
        if entry is None:
            if len(calls) >= TOOL_CALLS:
                return
            bufs = record.get("_bufs") or self._bufs(record)
            call = {"id": "", "name": "", "arguments": ""}
            buf = _TextBuf()
            calls.append(call)
            bufs["calls"].append(buf)
            record["_slots"][slot] = (call, buf)
        else:
            call, buf = entry
        if call_id:
            call["id"] = call_id
        if name:
            call["name"] = name
        if arguments:
            if whole:
                call["arguments"], cut = buf.reset(arguments)
            else:
                cut = buf.append(arguments)
            if cut:
                record["tool_calls_truncated"] = True

    def _eat(self, record: dict, api: str, item) -> None:
        content = reasoning = ""
        usage = timings = None
        calls = []                                      # (slot, id, name, arguments fragment, whole)
        try:
            if api == "openai" and isinstance(item, dict):
                choice = (item.get("choices") or [{}])[0]
                delta = choice.get("delta") or {}
                content, reasoning = delta.get("content") or "", delta.get("reasoning_content") or ""
                usage, timings = item.get("usage"), item.get("timings")
                if item.get("loop_guard") == "call":        # the chat takes the last call back
                    with self.lock:
                        if record["tool_calls"]:
                            record["tool_calls"].pop()
                            (record.get("_bufs") or self._bufs(record))["calls"].pop()
                for part in delta.get("tool_calls") or []:
                    fn = part.get("function") or {}
                    calls.append((part.get("index", 0), part.get("id"), fn.get("name"), fn.get("arguments") or "", False))
            elif api == "anthropic" and isinstance(item, tuple) and len(item) == 2:
                name, data = item
                data = data if isinstance(data, dict) else {}
                delta = data.get("delta") or {}
                kind = delta.get("type")
                if kind == "text_delta":
                    content = delta.get("text") or ""
                elif kind == "thinking_delta":
                    reasoning = delta.get("thinking") or ""
                elif kind == "input_json_delta":
                    calls.append((data.get("index", 0), None, None, delta.get("partial_json") or "", False))
                block = data.get("content_block") or {}
                if name == "content_block_start" and block.get("type") == "tool_use":
                    calls.append((data.get("index", 0), block.get("id"), block.get("name"), "", False))
                if name == "message_delta":
                    usage = data.get("usage")
            elif api == "responses" and isinstance(item, dict):
                kind = item.get("type")
                if kind == "response.output_text.delta":
                    content = item.get("delta") or ""
                elif kind in ("response.reasoning_text.delta", "response.reasoning_summary_text.delta"):
                    reasoning = item.get("delta") or ""
                elif kind == "response.output_item.added" and (item.get("item") or {}).get("type") == "function_call":
                    it = item["item"]
                    calls.append((item.get("output_index", it.get("id")), it.get("call_id") or it.get("id"), it.get("name"), "", False))
                elif kind == "response.function_call_arguments.delta":
                    calls.append((item.get("output_index", item.get("item_id")), None, None, item.get("delta") or "", False))
                elif kind == "response.output_item.done" and (item.get("item") or {}).get("type") == "function_call":
                    it = item["item"]
                    calls.append((item.get("output_index", it.get("id")), it.get("call_id") or it.get("id"), it.get("name"),
                                  it.get("arguments") or "", True))
                elif kind in ("response.completed", "response.incomplete"):
                    usage = (item.get("response") or {}).get("usage")
        except (AttributeError, IndexError, TypeError, KeyError):
            return
        if not (content or reasoning or usage or timings or calls):
            return
        with self.lock:
            if calls:
                for slot, call_id, name, arguments, whole in calls:
                    self._call(record, slot, call_id, name, arguments, whole)
            if content or reasoning:
                bufs = record.get("_bufs") or self._bufs(record)
                if content and bufs["output"].append(content):
                    record["output_truncated"] = True
                if reasoning and bufs["reasoning"].append(reasoning):
                    record["reasoning_truncated"] = True
            if usage:
                record["usage"] = dict(usage) if isinstance(usage, dict) else usage
            if timings:
                record["timings"] = dict(timings) if isinstance(timings, dict) else timings
            if record["wrote_s"] is None and (content or calls):
                record["wrote_s"] = round(time.perf_counter() - record["_clock"], 3)      # the thinking is over
            if record["first_token_s"] is None and (content or reasoning or calls):
                record["first_token_s"] = round(time.perf_counter() - record["_clock"], 3)
                record["state"] = "generating"

    def json(self, code: int, obj) -> None:
        """The handler's JSON reply for the request in flight, if any: raw body, status, usage and errors."""
        record = getattr(self.trace, "record", None)
        if record is None:
            return
        try:
            raw = json.dumps(text_only(obj), ensure_ascii=False)
        except (TypeError, ValueError):
            raw = repr(obj)
        body, cut = _truncate(raw)
        error = None
        if code >= 400 and isinstance(obj, dict):
            detail = obj.get("error")
            if isinstance(detail, dict):
                error = {"message": detail.get("message") or detail.get("type") or "error"}
            elif detail:
                error = {"message": str(detail)}
        with self.lock:
            record["http_status"], record["response"], record["response_truncated"] = code, body, cut
            if error:
                record["error"] = error
                record["state"] = "error"
            if isinstance(obj, dict):
                if not record["tool_calls"]:
                    for n, (call_id, name, arguments) in enumerate(self._replied_calls(obj)):
                        self._call(record, n, call_id, name or "tool", arguments, whole=True)
                if isinstance(obj.get("usage"), dict):
                    record["usage"] = dict(obj["usage"])
                if isinstance(obj.get("timings"), dict):
                    record["timings"] = dict(obj["timings"])

    @staticmethod
    def _replied_calls(obj: dict):
        """(id, name, arguments) of the tool calls in a finished reply of any of the three APIs."""
        try:
            for choice in obj.get("choices") or []:
                for call in (choice.get("message") or {}).get("tool_calls") or []:
                    fn = call.get("function") or {}
                    yield call.get("id"), fn.get("name"), _argument_text(fn.get("arguments"))
            for block in obj.get("content") or []:
                if isinstance(block, dict) and block.get("type") == "tool_use":
                    yield block.get("id"), block.get("name"), _argument_text(block.get("input"))
            for part in obj.get("output") or []:
                if isinstance(part, dict) and part.get("type") == "function_call":
                    yield part.get("call_id") or part.get("id"), part.get("name"), _argument_text(part.get("arguments"))
        except (AttributeError, TypeError):
            return

    # ------------------------------------------------------------------ read side
    @staticmethod
    def _summary(record: dict) -> dict:
        out = {key: value for key, value in record.items()
               if key not in _SUMMARY_SKIP and not key.startswith("_")}
        for key in ("usage", "timings", "error"):
            if isinstance(out.get(key), dict):
                out[key] = dict(out[key])
        if record["finished_at"] is None and record.get("_call") is not None:
            out["paused"] = getattr(record["_call"], "stands", None)                  # the server's own work that stands still, and why
        if record["finished_at"] is None and (bufs := record.get("_bufs")):
            text = "".join((bufs["output"] if bufs["output"].length else bufs["reasoning"]).chunks[-TAIL:])      # a chunk has a character at least
            out["tail"] = "" if record["background"] else " ".join(text[-TAIL:].split())
        return out

    @staticmethod
    def _detail(record: dict) -> dict:
        out = {key: value for key, value in record.items() if not key.startswith("_")}
        if record["finished_at"] is None and record.get("_call") is not None:
            out["paused"] = getattr(record["_call"], "stands", None)
        read = record.get("_pending_tool")
        if read and record["finished_at"] is None and not record["error"]:
            pending = read(TOOL_PREVIEW)
            if pending:
                out["pending_tool_call"] = {**pending, "name": pending["name"][:TOOL_TEXT]}
        bufs = record.get("_bufs")
        if bufs is not None:
            out["output"] = bufs["output"].text()
            out["reasoning"] = bufs["reasoning"].text()
            out["tool_calls"] = [
                {"id": call["id"], "name": call["name"], "arguments": buf.text()}
                for call, buf in zip(record["tool_calls"], bufs["calls"])
            ]
        else:
            out["tool_calls"] = [
                {"id": call["id"], "name": call["name"], "arguments": call["arguments"]}
                for call in record["tool_calls"]
            ]
        if isinstance(out.get("usage"), dict):
            out["usage"] = dict(out["usage"])
        if isinstance(out.get("error"), dict):
            out["error"] = dict(out["error"])
        out["steps"] = Monitor._steps(record, out["reasoning"])
        timings = out.get("timings") or {}
        if isinstance(timings, dict):
            timings = dict(timings)
            if "predicted_per_second" not in timings:
                generated, decode_ms = timings.get("generated"), timings.get("decode_ms")
                if isinstance(generated, (int, float)) and isinstance(decode_ms, (int, float)) and decode_ms:
                    timings["predicted_per_second"] = round(generated / (decode_ms / 1000), 1)
        out["timings"] = timings
        return out

    def more(self, request_id: str, output: int, reasoning: int, steps: int = 0) -> dict | None:
        """One record without what does not change while it runs (the request, its tools), and of the texts what follows
        the first `output` and `reasoning` characters: for a reader that has those, several times a second."""
        found = self.snapshot(request_id)
        if found is None:
            return None
        out = {k: v for k, v in found.items() if k not in ("input", "tools")}
        return {**out, "output": found["output"][output:], "reasoning": found["reasoning"][reasoning:], "steps": found["steps"][steps:]}

    def summary(self, record: dict) -> dict:
        with self.lock:
            return self._summary(record)

    def detail(self, record: dict) -> dict:
        with self.lock:
            return self._detail(record)

    def snapshot(self, request_id: str | None = None):
        """This model's records, newest first; with an id, that one record in full, or None."""
        with self.lock:
            if request_id:
                for record in reversed(self.records):
                    if record["id"] == request_id:
                        return self._detail(record)
                return None
            in_flight = len(getattr(self.svc, "live_reqs", {}) or {})
            return {"requests": [self._summary(r) for r in reversed(self.records) if not r["_saved"]], "in_flight": in_flight}


def clear(services) -> dict:
    """Clear every configured model's finished requests, the log's too; the count left are those still in flight."""
    remaining = sum(svc.monitor.clear() for svc in services)
    if (log := _log(services)) is not None:
        log.clear()
    return {"remaining": remaining}


def _log(services):
    return next((log for svc in services if (log := getattr(svc, "request_log", None)) is not None), None)


def more(services, request_id: str, output: int, reasoning: int, steps: int = 0):
    found, log = next((r for svc in services if (r := svc.monitor.more(request_id, output, reasoning, steps)) is not None), None), _log(services)
    return log.named(found) if found and log is not None else found


TURNS = 40                      # requests of a conversation at a time


def _alive(services) -> list[tuple[dict, dict]]:
    """(summary, detail) of the requests of conversations that the log does not have yet, the oldest first."""
    rows = []
    for svc in services:
        with svc.monitor.lock:
            rows += [(Monitor._summary(r), Monitor._detail(r)) for r in svc.monitor.records if r["session"] and not r["_saved"]]
    log = _log(services)
    return sorted(((log.named(summary), detail) for summary, detail in rows), key=lambda x: x[0]["started_at"])


def conversations(services, limit: int = 60, find: str = "", who: str = "", model: str = "", state: str = "", before: float = float("inf")) -> dict:
    """The conversations that fit, the latest first; with `before` those whose last request ended earlier, for a list that goes on. `state`: "running" or "failed".
    `kept`: whether the server keeps them at all. `groups`: how many there are of each client, aliases and state, whatever was asked for."""
    if (log := _log(services)) is None:
        return {"sessions": [], "kept": False, "days": DAYS, "more": False}
    limit, alive, new = min(limit, LISTED[1]), _alive(services), {}
    rows = {t["id"]: t for t in log.talks.rows()}
    for summary, detail in alive:
        ident = detail["session"]
        new[ident] = talks.add(new.get(ident) or rows.get(ident), summary, detail)
        if summary["finished_at"] is None:
            new[ident].update(now=(detail["steps"][-1]["calls"][0]["tool"] if detail["steps"] and detail["steps"][-1]["ms"] is None else ""), tail=summary.get("tail", ""))
    rows.update(new)

    def fits(t):
        return (not who or clients.fits(t["who"]["id"], who)) and (not model or model in t["models"]) and (not state or (t["running"] if state == "running" else t["failed"]) > 0) \
            and t["last"] < before and find.casefold() in " ".join([t["title"], *t["models"], t["id"]]).casefold()
    fit = sorted(filter(fits, rows.values()), key=lambda t: (t["running"] > 0, t["last"]), reverse=True)
    groups = Counter((t["who"]["id"], tuple(t["models"]), "running" if t["running"] else "failed" if t["failed"] else "") for t in rows.values())
    return {"sessions": fit[:limit], "kept": True, "days": DAYS, "more": len(fit) > limit, "whos": clients.known(g[0] for g in groups),
            "groups": [{"who": w, "models": m, "state": s, "count": n} for (w, m, s), n in groups.items()]}


def conversation(services, ident: str, after: float = 0.0, before: float = float("inf")) -> dict | None:
    """One conversation: its row and its requests between these times, the newest TURNS of them; those that the log does not have yet always."""
    if (log := _log(services)) is None:
        return None
    alive = [x for x in _alive(services) if x[1]["session"] == ident]
    row = log.talks.get(ident)
    if row is None and not alive:
        return None
    turns, more = log.talks.turns(ident, after, before, TURNS)
    have = {t["id"] for t in turns}
    for summary, detail in alive:
        row = talks.add(row, summary, detail)
        if summary["id"] not in have:
            turns.append(talks.turn(detail))
    return {"session": row, "turns": turns, "more": more}


def name_client(services, req: dict) -> tuple[int, dict]:
    """POST /api/monitor/clients: which client asks from there. `key` as a request's `from` has it; `client`: a known id, "name:" and an own name, or null to take it back."""
    log, key, client = _log(services), req.get("key"), clients.given(req.get("client"))
    if log is None:
        return 503, {"error": {"message": "the requests are not kept on this server"}}
    if not isinstance(key, str) or not re.fullmatch(r"[0-9a-f]{24}", key) or client is None and req.get("client", "") is not None:
        return 400, {"error": {"message": "send key, the one of a request, and client: a known one, name: and a name of up to 40 characters, or null"}}
    log.call(key, client)
    return 200, {"client": client}


LISTED = (100, 1000)            # rows of the log in the list: when not asked otherwise, and at most


def gather(services, request_id: str | None = None, limit: int = LISTED[0], kind: str = "", model: str = "", state: str = "", find: str = "", who: str = "", before: float = float("inf")):
    """The monitor's answer over every configured model: one list, newest first, each record naming its model.
    With a log: the running ones and the log's newest that fit the filters, and how many the log has of each kind, model, state and client. `before`: those that began earlier."""
    log = _log(services)
    if request_id:
        if log is not None and (found := log.get(request_id)) is not None:          # the whole of it; memory has its start
            return found
        for svc in services:
            found = svc.monitor.snapshot(request_id)
            if found is not None:
                return log.named(found) if log is not None else found
        return None
    parts = [svc.monitor.snapshot() for svc in services]
    requests = sorted((r for part in parts for r in part["requests"]), key=lambda r: r["started_at"], reverse=True)
    if log is not None:
        requests = [log.named(r) for r in requests]

        def fits(r):
            return r["started_at"] < before and (not kind or r["kind"] == kind) and (not model or r["model"] == model) and (not who or clients.fits(r["who"]["id"], who)) and (not state or (r["finished_at"] is None if state == "running" else r["state"] == state)) \
                and find.casefold() in " ".join(str(r[k]) for k in ("asked", "task", "model", "path", "id")).casefold()
        kept = log.list(min(limit, LISTED[1]) + 1, kind, model, state, who, find, before)
        groups = log.groups() + [{"kind": r["kind"], "model": r["model"], "state": r["state"], "who": r["who"]["id"], "count": 1} for r in requests]
        new = {r["id"] for r in requests}
        rows = sorted([r for r in requests if fits(r)] + [r for r in kept[:min(limit, LISTED[1])] if r["id"] not in new], key=lambda r: r["started_at"], reverse=True)
        return {"requests": rows, "in_flight": sum(part["in_flight"] for part in parts), "days": DAYS, "more": len(kept) > min(limit, LISTED[1]),
                "groups": groups, "whos": clients.known(g["who"] for g in groups)}
    return {"requests": requests,
            "in_flight": sum(part["in_flight"] for part in parts), "capacity": RECORDS * len(services)}
