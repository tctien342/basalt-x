"""The finished requests of the console's Requests page, kept in an SQLite file for DAYS days, their text only: a picture, a sound or
a video inside a request becomes a short note of what it was. One thread writes; a request never waits for the disk. Stdlib only."""
from __future__ import annotations

import json
import os
import queue
import secrets
import sqlite3
import sys
import threading
import time
import zlib
from contextlib import closing
from functools import partial
from pathlib import Path

from serve import clients, talks
from serve.talks import slim

DAYS = 7                        # at least this long; older ones go once an hour
MEDIA = 256                     # characters: a shorter string is never taken for a file
WAITING = 1000                  # records that may wait for the disk; more are dropped, with a warning
_GROUP = ("kind", "model", "state")
_WHO = "whose(id, json_extract(summary, '$.who.id'), json_extract(summary, '$.from.key'))"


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
        self.whose: dict[str, str] = {}                     # the client of requests and conversations that were kept without one, by their id (`_older`)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        if not self.path.exists():                          # it holds what people asked
            os.close(os.open(self.path, os.O_CREAT | os.O_WRONLY, 0o600))
        with self._db() as db:
            db.execute("PRAGMA journal_mode=WAL")           # the page reads while the thread writes
            db.execute("CREATE TABLE IF NOT EXISTS requests (id TEXT PRIMARY KEY, started REAL NOT NULL, kind TEXT NOT NULL, model TEXT NOT NULL, state TEXT NOT NULL, "
                       "find TEXT NOT NULL, summary TEXT NOT NULL, doc BLOB NOT NULL) WITHOUT ROWID")
            db.execute("CREATE INDEX IF NOT EXISTS requests_started ON requests (started, kind, model, state)")
            # which client asks from an address with a user-agent (serve/clients.py `origin`): `how` is "hand" or "words"; the row of "salt" has the key of the digests
            db.execute("CREATE TABLE IF NOT EXISTS origins (key TEXT NOT NULL, how TEXT NOT NULL, client TEXT NOT NULL, at REAL NOT NULL, PRIMARY KEY (key, how)) WITHOUT ROWID")
            db.execute("INSERT OR IGNORE INTO origins VALUES ('', 'salt', ?, 0)", (secrets.token_hex(32),))
            self.salt = bytes.fromhex(db.execute("SELECT client FROM origins WHERE how = 'salt'").fetchone()[0])
            self._origins(db)
            for sql in talks.TABLES:
                db.execute(sql)
        threading.Thread(target=self._write, name="request-log", daemon=True).start()

    def _db(self):
        db = sqlite3.connect(self.path, timeout=10, isolation_level=None)
        db.create_function("whose", 3, lambda ident, who, key: self.called.get(key, (None,))[0] or who or self.whose.get(ident, "unknown"))
        db.create_function("fits", 2, clients.fits, deterministic=True)
        return closing(db)

    def _origins(self, db) -> None:
        """`called`: origin -> (client, how); what the owner said goes before what the words showed."""
        self.called = {key: (client, how) for key, how, client in db.execute("SELECT key, how, client FROM origins WHERE how != 'salt' ORDER BY how DESC")}

    def _proven(self, key: str, client: str) -> None:
        with self._db() as db:
            db.execute("INSERT OR REPLACE INTO origins VALUES (?, 'words', ?, ?)", (key, client, self.clock()))
            had = self.called
            self._origins(db)
        self.changed += self.called != had

    def proven(self, key: str, client: str) -> None:
        """A request from there was one that only `client` writes."""
        self._later(partial(self._proven, key, client))

    def call(self, key: str, client: str | None) -> None:
        """The owner says which client asks from there; None takes it back."""
        with self._db() as db:
            if client:
                db.execute("INSERT OR REPLACE INTO origins VALUES (?, 'hand', ?, ?)", (key, client, self.clock()))
            else:
                db.execute("DELETE FROM origins WHERE key = ? AND how = 'hand'", (key,))
            self._origins(db)
        self.changed += 1

    def _older(self) -> None:
        """Which client sent the requests from before it was kept: read from their text, once a start and once a conversation. Nothing is written; in DAYS days there are none left."""
        with self._db() as db:
            for ident, talk, kind in db.execute("SELECT id, json_extract(summary, '$.session'), kind FROM requests WHERE json_extract(summary, '$.who') IS NULL ORDER BY +started DESC").fetchall():
                who = "own" if kind == "background" else self.whose.get(talk or "")
                if who is None and kind == "chat":
                    who = clients.by_text(self._doc(db, ident))
                    if talk:
                        self.whose[talk] = who
                self.whose[ident] = who or "unknown"
        self.changed += bool(self.whose)

    def add(self, summary: dict, detail: dict, saved, said: str | None = None) -> None:
        """Keep one finished request; `saved()` is called once it is on the disk. `said`: the digest of its conversation with this reply (serve/talks.py)."""
        self._later(partial(self._keep, summary, detail, saved, said))

    def _later(self, job) -> None:
        try:
            self.queue.put_nowait(job)
        except queue.Full:
            print("[server] warning: the request log is behind, one request is not kept", file=sys.stderr, flush=True)

    def flush(self) -> None:
        self.queue.join()

    def _write(self) -> None:
        try:
            self._older()
        except Exception as e:                              # the list says "unknown" then
            print(f"[server] warning: the clients of older requests are not known: {type(e).__name__}: {e}", file=sys.stderr, flush=True)
        while True:
            job = self.queue.get()
            try:
                job()
            except Exception as e:                          # a full disk or a broken file costs the log, never a reply
                print(f"[server] warning: a request was not kept: {type(e).__name__}: {e}", file=sys.stderr, flush=True)
            finally:
                self.queue.task_done()

    def _keep(self, summary: dict, detail: dict, saved, said: str | None) -> None:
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
                db.execute("DELETE FROM origins WHERE how = 'words' AND at < ?", (now - DAYS * 86400,))
                self._origins(db)
                self.pruned = now
        self.changed += 1
        saved()

    def list(self, limit: int, kind: str = "", model: str = "", state: str = "", who: str = "", find: str = "", before: float = float("inf")) -> list[dict]:
        """The summaries of the newest that fit and began before `before`, newest first."""
        # "+": not by the index on `started`. The table is read through in some ms, and each row that is looked up by its id costs half of one, for its long text lies in the way
        where, args = ["+started < ?"], [before]
        for column, value in zip(_GROUP, (kind, model, state)):
            if value:
                where.append(f"{column} = ?")
                args.append(value)
        if who:
            where.append(f"fits({_WHO}, ?)")
            args.append(who)
        if find:
            where.append("instr(find, ?)")
            args.append(find.casefold())
        with self._db() as db:
            rows = db.execute(f"SELECT summary FROM requests WHERE {' AND '.join(where)} ORDER BY +started DESC LIMIT ?", (*args, limit)).fetchall()
        return [self.named(json.loads(r[0])) for r in rows]

    def named(self, record: dict) -> dict:
        """A request or a conversation with the client it is known to come from; `how`: "hand" or "words" when it did not say so itself."""
        if called := self.called.get((record.get("from") or {}).get("key")):
            return {**record, "who": {**clients.named(called[0]), "how": called[1]}}
        return record if record.get("who") else {**record, "who": clients.named(self.whose.get(record.get("id"), "unknown"))}

    def groups(self) -> list[dict]:
        """How many there are of each kind, model, state and client."""
        seen = self.changed
        if self.counted is None or self.counted[0] != seen:
            with self._db() as db:
                rows = db.execute(f"SELECT kind, model, state, {_WHO}, count(*) FROM requests GROUP BY 1, 2, 3, 4").fetchall()
            self.counted = (seen, [dict(zip((*_GROUP, "who", "count"), r)) for r in rows])
        return self.counted[1]

    @staticmethod
    def _doc(db, ident: str) -> dict | None:
        row = db.execute("SELECT doc FROM requests WHERE id = ?", (ident,)).fetchone()
        return json.loads(slim(zlib.decompress(row[0]).decode("utf-8", "surrogatepass"))) if row else None      # older ones were kept with their pictures

    def get(self, ident: str) -> dict | None:
        with self._db() as db:
            doc = self._doc(db, ident)
        return doc and self.named(doc)

    def clear(self) -> None:
        self.flush()
        with self._db() as db:
            db.execute("DELETE FROM requests")
            self.talks.clear(db)
            db.execute("DELETE FROM origins WHERE how = 'words'")        # what the owner named stays named
            self._origins(db)
            db.execute("VACUUM")
        self.changed += 1
