"""The console's conversations: one row each in an SQLite file, as the page's chat keeps them (ui/src/features/chat/threads.ts). The server only stores them: the page runs the
tools, and nothing here reaches a prompt by itself. Every save names the revision it was made from, so that two open pages never overwrite each other. Stdlib only."""
from __future__ import annotations

import json
import os
import re
import sqlite3
import threading
import time
import zlib
from contextlib import closing
from pathlib import Path

from serve.train.store import Invalid

CHAT_ID = re.compile(r"[a-z0-9][a-z0-9-]{7,39}")
BODY_MAX = 32 << 20                 # one conversation: 200 messages, pages and dataset rows that tools read among them
TITLE_MAX = 120
CHATS_MAX = 2000


class Newer(Exception):
    """The conversation was saved from another page since. `rev`: where it stands."""

    def __init__(self, rev: int):
        super().__init__("this conversation was changed on another page")
        self.rev = rev


class Chats:
    def __init__(self, path: str, clock=time.time):
        self.path, self.clock, self.lock = Path(path), clock, threading.Lock()

    def _db(self):
        new = not self.path.exists()
        self.path.parent.mkdir(parents=True, exist_ok=True)
        if new:                                             # it may hold what the owner keeps to themselves
            os.close(os.open(self.path, os.O_CREAT | os.O_WRONLY, 0o600))
        db = sqlite3.connect(self.path, timeout=30)
        db.execute("CREATE TABLE IF NOT EXISTS chats (id TEXT PRIMARY KEY, title TEXT NOT NULL, rev INTEGER NOT NULL, created REAL NOT NULL, updated REAL NOT NULL, messages INTEGER NOT NULL, doc BLOB NOT NULL)")
        return closing(db)

    def list(self) -> dict:
        with self.lock, self._db() as db:
            rows = db.execute("SELECT id, title, rev, updated, messages FROM chats ORDER BY updated DESC, id").fetchall()
        return {"available": True, "chats": [dict(zip(("id", "title", "rev", "updated", "messages"), r)) for r in rows]}

    def get(self, ident: str) -> dict:
        with self.lock, self._db() as db:
            row = db.execute("SELECT title, rev, updated, doc FROM chats WHERE id = ?", (ident,)).fetchone()
        if row is None:
            raise KeyError("there is no such conversation")
        return {"id": ident, "title": row[0], "rev": row[1], "updated": row[2], **json.loads(zlib.decompress(row[3]))}

    def save(self, ident: str, spec: dict) -> dict:
        """{"rev": the one it was made from, 0 for a new one, "title", "settings": {}, "messages": []} -> {"id", "rev", "updated"}."""
        errors = {}
        if not CHAT_ID.fullmatch(ident):
            errors["id"] = "8 to 40 small letters, digits and -"
        if type(spec.get("rev")) is not int or spec["rev"] < 0:
            errors["rev"] = "the revision it was made from, 0 for a new one"
        if not isinstance(spec.get("title"), str) or not spec["title"].strip():
            errors["title"] = "a text"
        if not isinstance(spec.get("settings"), dict):
            errors["settings"] = "an object"
        if not isinstance(spec.get("messages"), list) or not all(isinstance(m, dict) and isinstance(m.get("role"), str) for m in spec["messages"]):
            errors["messages"] = "a list of messages"
        if set(spec) - {"rev", "title", "settings", "messages"}:
            errors["body"] = "rev, title, settings, messages"
        if errors:
            raise Invalid(errors)
        doc = zlib.compress(json.dumps({"settings": spec["settings"], "messages": spec["messages"]}, ensure_ascii=False).encode("utf-8", "surrogatepass"), 6)
        with self.lock, self._db() as db, db:
            db.execute("BEGIN IMMEDIATE")
            row = db.execute("SELECT rev, created FROM chats WHERE id = ?", (ident,)).fetchone()
            if (row[0] if row else 0) != spec["rev"]:
                raise Newer(row[0] if row else 0)
            if row is None and db.execute("SELECT count(*) FROM chats").fetchone()[0] >= CHATS_MAX:
                raise Invalid({"chats": f"{CHATS_MAX:,} conversations are kept: delete some first"})
            now, rev = self.clock(), spec["rev"] + 1
            db.execute("INSERT OR REPLACE INTO chats VALUES (?, ?, ?, ?, ?, ?, ?)", (ident, spec["title"].strip()[:TITLE_MAX], rev, row[1] if row else now, now, len(spec["messages"]), doc))
        return {"id": ident, "rev": rev, "updated": now}

    def delete(self, ident: str) -> dict:
        with self.lock, self._db() as db, db:
            if not db.execute("DELETE FROM chats WHERE id = ?", (ident,)).rowcount:
                raise KeyError("there is no such conversation")
        return {"id": ident, "deleted": True}
