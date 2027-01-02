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
BODY_MAX = 32 << 20                 # one conversation with all its messages, pages and dataset rows that tools read among them
LAST, LAST_CHARS = 30, 300_000      # what `last` gives at most: enough for the first view
FILE_LATER = 20_000                 # characters of a file from which on `last` leaves it out
TITLE_MAX = 120
CHATS_MAX = 2000


class Newer(Exception):
    """The conversation was saved from another page since. `rev`: where it stands."""

    def __init__(self, rev: int):
        super().__init__("this conversation was changed on another page")
        self.rev = rev


class Forked(Exception):
    """The conversation has more forks than the user was told. `forks`: how many."""

    def __init__(self, forks: int):
        super().__init__(f"this conversation has {forks} forks, which would go with it")
        self.forks = forks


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
        # beside the rows and not in them: releases before forks write rows of seven columns. `main` is never a fork itself
        db.execute("CREATE TABLE IF NOT EXISTS forks (id TEXT PRIMARY KEY, main TEXT NOT NULL, at INTEGER NOT NULL)")
        return closing(db)

    def list(self) -> dict:
        with self.lock, self._db() as db:
            rows = db.execute("SELECT c.id, c.title, c.rev, c.updated, c.messages, m.id FROM chats c LEFT JOIN forks f ON f.id = c.id LEFT JOIN chats m ON m.id = f.main ORDER BY c.updated DESC, c.id").fetchall()
        return {"available": True, "chats": [{**dict(zip(("id", "title", "rev", "updated", "messages"), r)), **({"main": r[5]} if r[5] else {})} for r in rows]}

    def get(self, ident: str) -> dict:
        with self.lock, self._db() as db:
            row = db.execute("SELECT title, rev, updated, doc FROM chats WHERE id = ?", (ident,)).fetchone()
            fork = db.execute("SELECT main, at FROM forks WHERE id = ? AND main IN (SELECT id FROM chats)", (ident,)).fetchone()
        if row is None:
            raise KeyError("there is no such conversation")
        return {"id": ident, "title": row[0], "rev": row[1], "updated": row[2], **({"fork": {"main": fork[0], "at": fork[1]}} if fork else {}), **json.loads(zlib.decompress(row[3]))}

    def last(self, ident: str) -> dict:
        """`get` with the end of the messages only, to show it at once. `before`: how many come before them. A large file is there without its `url` and says `later`."""
        chat = self.get(ident)
        messages, at, size = chat["messages"], len(chat["messages"]), 0
        for m in messages[::-1][:LAST]:
            files = [{**f, "url": "", "later": True} if isinstance(f, dict) and len(str(f.get("url", ""))) > FILE_LATER else f for f in m.get("files") or []]
            m = {**m, "files": files} if files else m
            size += len(json.dumps(m, ensure_ascii=False))
            if size > LAST_CHARS and at < len(messages):
                break
            at -= 1
            messages[at] = m
        return {**chat, "messages": messages[at:], "before": at}

    def save(self, ident: str, spec: dict) -> dict:
        """{"rev": the one it was made from, 0 for a new one, "title", "settings": {}, "messages": []} -> {"id", "rev", "updated"}. With `keep` so many of the
        first messages of that revision stay as they are, and `messages` come behind them. `fork` {"main", "at"}: it left that conversation at that message; a
        new one with `keep` takes its first messages from the conversation and revision `from`: [id, rev]."""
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
        keep = spec.get("keep", 0)
        if type(keep) is not int or keep < 0:
            errors["keep"] = "how many of the first messages stay"
        fork = spec.get("fork")
        if fork is not None and not (isinstance(fork, dict) and isinstance(fork.get("main"), str) and fork["main"] != ident and type(fork.get("at")) is int and fork["at"] >= 0
                                     and ("from" not in fork or isinstance(fork["from"], list) and [type(x) for x in fork["from"]] == [str, int])):
            errors["fork"] = '{"main", "at", "from": [id, rev]}'
        if set(spec) - {"rev", "title", "settings", "messages", "keep", "fork"}:
            errors["body"] = "rev, title, settings, messages, keep, fork"
        if errors:
            raise Invalid(errors)
        messages = spec["messages"]
        if keep:
            source, rev = fork["from"] if fork and "from" in fork and not spec["rev"] else (ident, spec["rev"])
            try:
                had = self.get(source)
            except KeyError:
                had = {"rev": 0}
            if had["rev"] != rev:
                raise Newer(had["rev"]) if source == ident else Invalid({"keep": f"{source} is at revision {had['rev']}"})
            if keep > len(had["messages"]):
                raise Invalid({"keep": f"revision {had['rev']} has {len(had['messages'])} messages"})
            messages = had["messages"][:keep] + messages
        text = json.dumps({"settings": spec["settings"], "messages": messages}, ensure_ascii=False).encode("utf-8", "surrogatepass")
        if len(text) > BODY_MAX:
            raise Invalid({"messages": f"a conversation is kept up to {BODY_MAX >> 20} MiB"})
        doc = zlib.compress(text, 6)
        with self.lock, self._db() as db, db:
            db.execute("BEGIN IMMEDIATE")
            row = db.execute("SELECT rev, created FROM chats WHERE id = ?", (ident,)).fetchone()
            if (row[0] if row else 0) != spec["rev"]:
                raise Newer(row[0] if row else 0)
            if row is None and db.execute("SELECT count(*) FROM chats").fetchone()[0] >= CHATS_MAX:
                raise Invalid({"chats": f"{CHATS_MAX:,} conversations are kept: delete some first"})
            now, rev = self.clock(), spec["rev"] + 1
            if fork:
                main = db.execute("SELECT main FROM forks WHERE id = ?", (fork["main"],)).fetchone()
                db.execute("INSERT OR REPLACE INTO forks VALUES (?, ?, ?)", (ident, main[0] if main else fork["main"], fork["at"]))
            db.execute("INSERT OR REPLACE INTO chats VALUES (?, ?, ?, ?, ?, ?, ?)", (ident, spec["title"].strip()[:TITLE_MAX], rev, row[1] if row else now, now, len(messages), doc))
        return {"id": ident, "rev": rev, "updated": now}

    def main(self, ident: str) -> str | None:
        """The conversation that this one is a fork of."""
        with self.lock, self._db() as db:
            row = db.execute("SELECT main FROM forks WHERE id = ?", (ident,)).fetchone()
        return row[0] if row else None

    def forks(self, ident: str) -> tuple[list[str], list[str]]:
        """Its forks; and when it is a fork itself, the main conversation with the other ones."""
        with self.lock, self._db() as db:
            own = db.execute("SELECT id FROM chats WHERE id IN (SELECT id FROM forks WHERE main = ?)", (ident,)).fetchall()
            others = db.execute("SELECT id FROM chats WHERE id != ?1 AND (id IN (SELECT main FROM forks WHERE id = ?1) OR id IN (SELECT id FROM forks WHERE main = (SELECT main FROM forks WHERE id = ?1)))", (ident,)).fetchall()
        return [r[0] for r in own], [r[0] for r in others]

    def delete(self, ident: str, forks: int = 0) -> dict:
        """With its forks, of which the user was told `forks`: more of them, and nothing goes."""
        with self.lock, self._db() as db, db:
            db.execute("BEGIN IMMEDIATE")
            gone = [r[0] for r in db.execute("SELECT id FROM chats WHERE id IN (SELECT id FROM forks WHERE main = ?)", (ident,))]
            if len(gone) > forks:
                raise Forked(len(gone))
            if not db.execute("DELETE FROM chats WHERE id = ?", (ident,)).rowcount:
                raise KeyError("there is no such conversation")
            db.executemany("DELETE FROM chats WHERE id = ?", [(i,) for i in gone])
            db.executemany("DELETE FROM forks WHERE id = ?", [(i,) for i in (ident, *gone)])
        return {"id": ident, "deleted": True}
