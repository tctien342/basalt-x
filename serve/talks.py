"""The conversations of the Requests page: which requests belong together, and what the model did in each, step by step.

A request names its conversation with a header of its client or, without one, by what was said before (serve/scratch.py `_digests`: what a client sends back is this reply plus a new
question). Kept in the file of the request log (serve/request_log.py), as long as its requests. Stdlib only."""
from __future__ import annotations

import json
import re
import secrets
import threading
import zlib
from collections import OrderedDict

from serve import clients

KNOWN = 20_000                  # digests in memory; the file has the others
NEW, TEXT = 20_000, 16_000      # characters kept of a new message, and of a call's arguments or result
TABLES = ("CREATE TABLE IF NOT EXISTS said (key TEXT PRIMARY KEY, talk TEXT NOT NULL, at REAL NOT NULL) WITHOUT ROWID",
          "CREATE TABLE IF NOT EXISTS talks (id TEXT PRIMARY KEY, last REAL NOT NULL, find TEXT NOT NULL, doc TEXT NOT NULL) WITHOUT ROWID",
          "CREATE INDEX IF NOT EXISTS talks_last ON talks (last)",
          "CREATE TABLE IF NOT EXISTS turns (talk TEXT NOT NULL, started REAL NOT NULL, id TEXT NOT NULL, doc BLOB NOT NULL, PRIMARY KEY (talk, started, id)) WITHOUT ROWID")
_TURN = ("id", "model", "started_at", "finished_at", "wallclock_s", "first_token_s", "wrote_s", "state", "error", "usage", "timings", "asked", "fresh", "before", "steps", "reasoning",
         "reasoning_truncated", "output", "output_truncated", "tool_calls", "engine", "path")


_FILE = re.compile(r"(\]\()?data:([\w.+-]+/[\w.+-]+)(?:;[\w=.-]+)*;base64,([A-Za-z0-9+/=]{200,})")


def file_note(kind: str, chars: int) -> str:
    """What stands in a Markdown link for a file that was in it: still a link, so that a conversation is known again by its texts (serve/scratch.py)."""
    return f"{kind},{chars * 3 // 4096}KB"


def slim(text: str) -> str:
    """A text without the files inside it: a reply's picture is megabytes of base64. JSON stays JSON."""
    if ";base64," not in text:
        return text
    return _FILE.sub(lambda m: f"]({file_note(m[2], len(m[3]))}" if m[1] else f"[{m[2]}, {len(m[3]) * 3 // 4096:,} KB]", text)


def units(text: str) -> int:
    """How long JavaScript takes it to be."""
    return len(text) + sum(c > "\uffff" for c in text)


def fresh(messages: list) -> tuple[list[dict], int]:
    """(what came since the model's last turn, how many messages stand before it), without the system's."""
    at = len(messages)
    while at and (messages[at - 1] or {}).get("role") != "assistant":
        at -= 1
    rows = []
    for m in messages[at:]:
        if m.get("role") in ("system", "developer"):
            continue
        content = m.get("content")
        parts = content if isinstance(content, list) else [{"type": "text", "text": content if isinstance(content, str) else ""}]
        text = "\n".join(p["text"] if isinstance(p.get("text"), str) else f"[{str(p.get('type') or 'file').replace('_url', '')}]" for p in parts if isinstance(p, dict))
        text = slim(text)
        ident = m.get("tool_call_id") or m.get("_call_id")
        rows.append({"role": m.get("role"), "text": text[:NEW], **({"cut": len(text) - NEW} if len(text) > NEW else {}), **({"id": str(ident)} if ident else {})})
    return rows, sum(m.get("role") not in ("system", "developer") for m in messages[:at])


def turn(detail: dict) -> dict:
    """What a conversation shows of one request."""
    return {k: detail[k] for k in _TURN if k in detail}


class Talks:
    """The part of the request log about conversations. `log`: gives a connection to its file; the log's thread writes."""

    def __init__(self, log):
        self.log, self.lock, self.known, self.read = log, threading.Lock(), OrderedDict(), (-1, [])      # `read`: what `rows` gave, and at which change of the log

    def of(self, keys: list[str]) -> str:
        """The conversation that the first known one of `keys` names, or a new one."""
        for key in keys:
            with self.lock:
                if got := self.known.get(key):
                    return got
            with self.log._db() as db:
                if row := db.execute("SELECT talk FROM said WHERE key = ?", (key,)).fetchone():
                    return row[0]
        return secrets.token_hex(6)

    def said(self, key: str, talk: str) -> None:
        with self.lock:
            self.known[key] = talk
            self.known.move_to_end(key)
            while len(self.known) > KNOWN:
                self.known.popitem(last=False)

    def write(self, db, key: str | None, summary: dict, detail: dict) -> None:
        talk, at = detail["session"], summary["started_at"]
        if key:
            db.execute("INSERT OR REPLACE INTO said VALUES (?, ?, ?)", (key, talk, at))
        db.execute("INSERT OR REPLACE INTO turns VALUES (?, ?, ?, ?)", (talk, at, summary["id"], zlib.compress(json.dumps(turn(detail), ensure_ascii=False).encode("utf-8", "surrogatepass"), 1)))
        row = db.execute("SELECT doc FROM talks WHERE id = ?", (talk,)).fetchone()
        doc = add(json.loads(row[0]) if row else None, summary, detail)
        db.execute("INSERT OR REPLACE INTO talks VALUES (?, ?, ?, ?)", (talk, doc["last"], " ".join([doc["title"], *doc["models"], talk]).casefold(), json.dumps(doc)))

    def forget(self, db, before: float) -> None:
        for sql in ("DELETE FROM said WHERE at < ?", "DELETE FROM turns WHERE started < ?", "DELETE FROM talks WHERE last < ?"):
            db.execute(sql, (before,))

    def clear(self, db) -> None:
        with self.lock:
            self.known.clear()
        for table in ("said", "talks", "turns"):
            db.execute(f"DELETE FROM {table}")

    def rows(self) -> list[dict]:
        """All of them, read again only after a write: a poll filters and counts them."""
        seen = self.log.changed
        if self.read[0] != seen:
            with self.log._db() as db:
                self.read = (seen, [self._named(json.loads(r[0])) for r in db.execute("SELECT doc FROM talks")])
        return self.read[1]

    def get(self, talk: str) -> dict | None:
        with self.log._db() as db:
            row = db.execute("SELECT doc FROM talks WHERE id = ?", (talk,)).fetchone()
        return self._named(json.loads(row[0])) if row else None

    def _named(self, doc: dict) -> dict:
        return doc if doc.get("who") else {**doc, "who": clients.named(self.log.whose.get(doc["id"], "unknown"))}

    def turns(self, talk: str, after: float, before: float, limit: int) -> tuple[list[dict], bool]:
        """(the newest that started after and before these times, the oldest first; whether there are more of them)."""
        with self.log._db() as db:
            rows = db.execute("SELECT doc FROM turns WHERE talk = ? AND started > ? AND started < ? ORDER BY started DESC LIMIT ?", (talk, after, before, limit + 1)).fetchall()
        return [json.loads(slim(zlib.decompress(r[0]).decode("utf-8", "surrogatepass"))) for r in rows[:limit]][::-1], len(rows) > limit


def add(doc: dict | None, summary: dict, detail: dict) -> dict:
    """The row of a conversation with one more request, a finished or a running one."""
    doc = dict(doc) if doc else {"id": detail["session"], "title": "", "models": [], "first": summary["started_at"], "last": 0.0, "requests": 0, "failed": 0, "busy_s": 0.0, "out": 0, "own": 0, "client": 0, "running": 0}
    usage, end = summary.get("usage") or {}, summary.get("finished_at") or summary["started_at"]
    out = usage.get("completion_tokens") or usage.get("output_tokens") or 0
    if summary["model"] not in doc["models"]:
        doc["models"] = [*doc["models"], str(summary["model"])]
    if (who := summary.get("who")) and (who["id"] != "unknown" or not doc.get("who")):
        doc["who"] = who
    if not doc["title"] or summary["started_at"] < doc["first"]:
        doc["title"] = summary.get("asked") or doc["title"]
    doc.update(first=min(doc["first"], summary["started_at"]), last=max(doc["last"], end), requests=doc["requests"] + 1, failed=doc["failed"] + (summary["state"] == "error"),
               busy_s=round(doc["busy_s"] + (summary.get("wallclock_s") or 0), 3), out=doc["out"] + (out if isinstance(out, int) else 0),
               own=doc["own"] + sum(len(s["calls"]) for s in detail.get("steps") or ()), client=doc["client"] + len(detail.get("tool_calls") or ()),
               running=doc["running"] + (summary.get("finished_at") is None))
    return doc
