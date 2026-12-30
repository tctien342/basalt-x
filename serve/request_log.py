"""The finished requests of the console's Requests page, kept in an SQLite file for DAYS days, their text only: a picture, a sound or
a video inside a request becomes a short note of what it was. One thread writes; a request never waits for the disk. Stdlib only."""
from __future__ import annotations

import json
import os
import queue
import sqlite3
import sys
import threading
import time
import zlib
from contextlib import closing
from pathlib import Path

from serve import talks
from serve.talks import slim

DAYS = 7                        # at least this long; older ones go once an hour
MEDIA = 256                     # characters: a shorter string is never taken for a file
WAITING = 1000                  # records that may wait for the disk; more are dropped, with a warning
_GROUP = ("kind", "model", "state")


def text_only(value, key: str = "", owner: dict | None = None):
    """The same JSON without files: a data URL or a base64 `data` of a media part becomes "[image/png, 120 KB]", one inside a text too."""
    if isinstance(value, dict):
        return {k: text_only(v, k, value) for k, v in value.items()}
    if isinstance(value, list):
        return [text_only(v, key, owner) for v in value]
    if isinstance(value, str) and len(value) > MEDIA:
        if value.startswith("data:") and ";base64," in value[:MEDIA]:
            kind, _, data = value[5:].partition(";base64,")
            return f"[{kind.split(';')[0] or 'file'}, {len(data) * 3 // 4096:,} KB]"
        if key in ("data", "file_data") and owner and (kind := owner.get("media_type") or owner.get("mime_type") or owner.get("format") or owner.get("filename")):
            return f"[{kind}, {len(value) * 3 // 4096:,} KB]"
        return slim(value)
    return value


class RequestLog:
    def __init__(self, path: str, clock=time.time):
        self.path, self.clock = Path(path), clock
        self.queue: queue.Queue = queue.Queue(WAITING)
        self.talks = talks.Talks(self)                      # which of them are one conversation
        self.pruned, self.counted, self.changed = 0.0, None, 0      # `counted`: (changed, groups), so that a poll counts only after a write
        self.path.parent.mkdir(parents=True, exist_ok=True)
        if not self.path.exists():                          # it holds what people asked
            os.close(os.open(self.path, os.O_CREAT | os.O_WRONLY, 0o600))
        with self._db() as db:
            db.execute("PRAGMA journal_mode=WAL")           # the page reads while the thread writes
            db.execute("CREATE TABLE IF NOT EXISTS requests (id TEXT PRIMARY KEY, started REAL NOT NULL, kind TEXT NOT NULL, model TEXT NOT NULL, state TEXT NOT NULL, "
                       "find TEXT NOT NULL, summary TEXT NOT NULL, doc BLOB NOT NULL) WITHOUT ROWID")
            db.execute("CREATE INDEX IF NOT EXISTS requests_started ON requests (started, kind, model, state)")
            for sql in talks.TABLES:
                db.execute(sql)
        threading.Thread(target=self._write, name="request-log", daemon=True).start()

    def _db(self):
        return closing(sqlite3.connect(self.path, timeout=10, isolation_level=None))

    def add(self, summary: dict, detail: dict, saved, said: str | None = None) -> None:
        """Keep one finished request; `saved()` is called once it is on the disk. `said`: the digest of its conversation with this reply (serve/talks.py)."""
        try:
            self.queue.put_nowait((summary, detail, saved, said))
        except queue.Full:
            print("[server] warning: the request log is behind, one request is not kept", file=sys.stderr, flush=True)

    def flush(self) -> None:
        self.queue.join()

    def _write(self) -> None:
        while True:
            summary, detail, saved, said = self.queue.get()
            try:
                doc = zlib.compress(json.dumps(detail, ensure_ascii=False).encode("utf-8", "surrogatepass"), 1)
                find = " ".join(str(summary.get(k) or "") for k in ("asked", "task", "model", "path", "id")).casefold()
                now = self.clock()
                with self._db() as db:
                    db.execute("INSERT OR REPLACE INTO requests VALUES (?, ?, ?, ?, ?, ?, ?, ?)",
                               (summary["id"], summary["started_at"], summary["kind"], str(summary["model"]), summary["state"], find, json.dumps(summary), doc))
                    if detail.get("session"):
                        self.talks.write(db, said, summary, detail)
                    if now - self.pruned > 3600:
                        self.talks.forget(db, now - DAYS * 86400)
                        db.execute("DELETE FROM requests WHERE started < ?", (now - DAYS * 86400,))
                        self.pruned = now
                self.changed += 1
                saved()
            except Exception as e:                          # a full disk or a broken file costs the log, never a reply
                print(f"[server] warning: a request was not kept: {type(e).__name__}: {e}", file=sys.stderr, flush=True)
            finally:
                self.queue.task_done()

    def list(self, limit: int, kind: str = "", model: str = "", state: str = "", find: str = "") -> list[dict]:
        """The summaries of the newest that fit, newest first."""
        where, args = ["1"], []
        for column, value in zip(_GROUP, (kind, model, state)):
            if value:
                where.append(f"{column} = ?")
                args.append(value)
        if find:
            where.append("instr(find, ?)")
            args.append(find.casefold())
        with self._db() as db:
            rows = db.execute(f"SELECT summary FROM requests WHERE {' AND '.join(where)} ORDER BY started DESC LIMIT ?", (*args, limit)).fetchall()
        return [json.loads(r[0]) for r in rows]

    def groups(self) -> list[dict]:
        """How many there are of each kind, model and state."""
        seen = self.changed
        if self.counted is None or self.counted[0] != seen:
            with self._db() as db:
                rows = db.execute("SELECT kind, model, state, count(*) FROM requests GROUP BY kind, model, state").fetchall()
            self.counted = (seen, [dict(zip((*_GROUP, "count"), r)) for r in rows])
        return self.counted[1]

    def get(self, ident: str) -> dict | None:
        with self._db() as db:
            row = db.execute("SELECT doc FROM requests WHERE id = ?", (ident,)).fetchone()
        return json.loads(slim(zlib.decompress(row[0]).decode("utf-8", "surrogatepass"))) if row else None      # older ones were kept with their pictures

    def clear(self) -> None:
        self.flush()
        with self._db() as db:
            db.execute("DELETE FROM requests")
            self.talks.clear(db)
            db.execute("VACUUM")
        self.changed += 1
