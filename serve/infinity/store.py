"""Where Infinity keeps its notes: one SQLite file (WAL, mode 0600). Every step of a fold is one transaction; a server that dies between two of them goes on with the next.

A message is known by its digest, which covers all before it (serve/infinity/history.py): the messages of all conversations are one forest, and two that begin the same share the
beginning. What a message is kept as is its `source`, so nothing here is of one conversation alone. Nodes, facts, rules and renders carry the digest of the last message they are
about; a reader names the digests of its own history and gets nothing that hangs on another. `talks` has the last message of each conversation. One that nobody used for `days`, or
the oldest while the file holds more than `most` bytes, goes as a whole: its messages that no other has, and what hangs on them."""
from __future__ import annotations

import json
import os
import sqlite3
import threading
import time
import unicodedata
from contextlib import contextmanager
from dataclasses import replace

from . import history
from .render import Fact, Pin, State
from .tree import Node

SCHEMA = """
CREATE TABLE IF NOT EXISTS messages (id INTEGER PRIMARY KEY, key TEXT NOT NULL UNIQUE, prev TEXT NOT NULL, root TEXT NOT NULL, seq INTEGER NOT NULL, role TEXT NOT NULL, text TEXT NOT NULL);
CREATE TABLE IF NOT EXISTS talks (tip TEXT PRIMARY KEY, root TEXT NOT NULL, at REAL NOT NULL) WITHOUT ROWID;
CREATE TABLE IF NOT EXISTS nodes (id INTEGER PRIMARY KEY, key TEXT NOT NULL, lo INTEGER NOT NULL, hi INTEGER NOT NULL, doc TEXT NOT NULL);
CREATE TABLE IF NOT EXISTS facts (id INTEGER PRIMARY KEY, key TEXT NOT NULL, seq INTEGER NOT NULL, name TEXT NOT NULL, value TEXT NOT NULL, quote TEXT NOT NULL, UNIQUE (key, name, value));
CREATE TABLE IF NOT EXISTS pins (id INTEGER PRIMARY KEY, key TEXT NOT NULL, seq INTEGER NOT NULL, quote TEXT NOT NULL, UNIQUE (key, quote));
CREATE TABLE IF NOT EXISTS renders (id INTEGER PRIMARY KEY, key TEXT NOT NULL, upto INTEGER NOT NULL, cut INTEGER NOT NULL, base INTEGER NOT NULL, state TEXT NOT NULL, rev INTEGER NOT NULL,
    owner TEXT NOT NULL, at REAL NOT NULL, why TEXT NOT NULL, job TEXT NOT NULL, doc TEXT);
CREATE INDEX IF NOT EXISTS nodes_key ON nodes (key, lo);
CREATE INDEX IF NOT EXISTS facts_name ON facts (name);
CREATE INDEX IF NOT EXISTS renders_key ON renders (key);
CREATE INDEX IF NOT EXISTS talks_root ON talks (root);
CREATE VIRTUAL TABLE IF NOT EXISTS words USING fts5(root, body, content='', contentless_delete=1, tokenize='unicode61 remove_diacritics 2');
CREATE TRIGGER IF NOT EXISTS messages_gone AFTER DELETE ON messages BEGIN DELETE FROM words WHERE rowid = old.id * 3; END;
CREATE TRIGGER IF NOT EXISTS nodes_gone AFTER DELETE ON nodes BEGIN DELETE FROM words WHERE rowid = old.id * 3 + 1; END;
CREATE TRIGGER IF NOT EXISTS facts_gone AFTER DELETE ON facts BEGIN DELETE FROM words WHERE rowid = old.id * 3 + 2; END;
"""
KINDS = ("message", "node", "fact")
_NODE = ("lo", "hi", "level", "status", "titles", "avoid", "dead", "tally", "label", "short", "detail", "size", "outcome", "why", "now")
_REACHED = "WITH RECURSIVE live(key) AS (SELECT tip FROM talks UNION SELECT prev FROM messages JOIN live USING (key)) SELECT key FROM live"


class Lost(Exception):
    """Another one went on with this fold."""


class _Plain(dict):
    """For str.translate: each character without its marks, one for one; `đ` is no `d` with a mark for Unicode."""

    def __missing__(self, code: int) -> int:
        base = unicodedata.normalize("NFD", chr(code))[0]
        self[code] = out = {"đ": "d", "Đ": "D"}.get(base, base)
        return out


_PLAIN = _Plain()


def plain(text: str) -> str:
    """`text` without diacritics, as long as its NFC form."""
    return unicodedata.normalize("NFC", text).translate(_PLAIN)


def _chunks(items: list, n: int = 500):
    for i in range(0, len(items), n):
        yield items[i:i + n]


class Store:
    def __init__(self, path: str, most: int = 4 << 30, days: float = 30, clock=time.time):
        self.path, self.most, self.days, self.clock, self.lock = path, most, days, clock, threading.RLock()
        if not os.path.exists(path):
            os.close(os.open(path, os.O_CREAT | os.O_WRONLY, 0o600))
        self.db = sqlite3.connect(path, timeout=30, isolation_level=None, check_same_thread=False)
        self.db.execute("PRAGMA auto_vacuum=INCREMENTAL")
        self.db.execute("PRAGMA journal_mode=WAL")
        self.db.execute("PRAGMA synchronous=NORMAL")
        self.db.execute("PRAGMA secure_delete=ON")
        self.db.executescript(SCHEMA)
        self.db.execute("INSERT INTO words (words, rank) VALUES ('secure-delete', 1)")

    def close(self) -> None:
        with self.lock:
            self.db.close()

    @contextmanager
    def step(self):
        """The write lock and one transaction."""
        with self.lock:
            self.db.execute("BEGIN IMMEDIATE")
            try:
                yield self.db
                self.db.execute("COMMIT")
            except BaseException:
                if self.db.in_transaction:          # a full disk has ended it already
                    self.db.execute("ROLLBACK")
                raise

    def _all(self, sql: str, args=()) -> list:
        with self.lock:
            return self.db.execute(sql, args).fetchall()

    def _index(self, db, kind: str, ident: int, root: str, text: str) -> None:
        db.execute("INSERT INTO words (rowid, root, body) VALUES (?, ?, ?)", (ident * 3 + KINDS.index(kind), f"r{root}", plain(text)))

    # ---- messages ----

    def append(self, keys: list[str], rows: list) -> None:
        """The turns of a history that are not here yet, and that somebody uses it."""
        known = lambda n: not n or bool(self._all("SELECT 1 FROM messages WHERE key = ?", (keys[n - 1],)))
        with self.step() as db:
            lo, hi = 0, len(keys)
            while lo < hi:                      # what is here is always a beginning
                mid = (lo + hi + 1) // 2
                lo, hi = (mid, hi) if known(mid) else (lo, mid - 1)
            for i in range(lo, len(keys)):
                text = history.body(rows[i].source).encode("utf-8", "replace").decode()
                ident = db.execute("INSERT INTO messages (key, prev, root, seq, role, text) VALUES (?, ?, ?, ?, ?, ?)", (keys[i], keys[i - 1] if i else "", keys[0], i, rows[i].source["role"], text)).lastrowid
                self._index(db, "message", ident, keys[0], text)
            ours = set(keys)
            db.executemany("DELETE FROM talks WHERE tip = ?", [r for r in db.execute("SELECT tip FROM talks WHERE root = ?", (keys[0],)).fetchall() if r[0] in ours])
            db.execute("INSERT INTO talks VALUES (?, ?, ?)", (keys[-1], keys[0], self.clock()))

    def size(self) -> int:
        pages, free, each = (self._all(f"PRAGMA {x}")[0][0] for x in ("page_count", "freelist_count", "page_size"))
        return (pages - free) * each

    def tidy(self) -> int:
        """Removes what is too old or too much; how many conversations went. The newest one stays."""
        gone = 0
        with self.step() as db:
            gone += db.execute("DELETE FROM talks WHERE at < ?", (self.clock() - self.days * 86400,)).rowcount
            if gone:
                self._sweep(db)
            while self.size() > self.most and (n := db.execute("SELECT count(*) FROM talks").fetchone()[0]) > 1:
                gone += db.execute("DELETE FROM talks WHERE tip IN (SELECT tip FROM talks ORDER BY at LIMIT ?)", (max(1, n // 10),)).rowcount
                self._sweep(db)
        if gone:
            self._all("PRAGMA incremental_vacuum")
        return gone

    def forget(self, keys: list[str], shared: int = 0) -> None:
        """This conversation, with all that hangs on its messages, except what another one has too. `shared`: so many of its first turns belong to one that stays, whether it has asked since or not."""
        ours = set(keys)
        with self.step() as db:
            db.executemany("DELETE FROM talks WHERE tip = ?", [r for r in db.execute("SELECT tip FROM talks WHERE root = ?", (keys[0],)).fetchall() if r[0] in ours])
            if tip := next((k for k in reversed(keys[:shared]) if db.execute("SELECT 1 FROM messages WHERE key = ?", (k,)).fetchone()), None):
                db.execute("INSERT INTO talks VALUES (?, ?, ?)", (tip, keys[0], self.clock()))
            self._sweep(db)
            db.execute("INSERT INTO words (words) VALUES ('optimize')")         # or the words of what is gone stay in the file until a merge
        self._all("PRAGMA wal_checkpoint(TRUNCATE)")

    def _sweep(self, db) -> None:
        db.execute(f"DELETE FROM messages WHERE key NOT IN ({_REACHED})")
        for table in ("nodes", "facts", "pins", "renders"):
            db.execute(f"DELETE FROM {table} WHERE key NOT IN (SELECT key FROM messages)")

    # ---- renders: folds under way and what they made ----

    def renders(self, keys: list[str], base: int | None, states: tuple) -> list[dict]:
        """Those that hold for this history, the longest first."""
        out = []
        for some in _chunks(keys):
            out += self._all(f"SELECT id, key, upto, cut, base, state, rev, owner, at, job FROM renders WHERE key IN ({','.join('?' * len(some))}) AND state IN ({','.join('?' * len(states))})", (*some, *states))
        rows = [dict(zip(("id", "key", "upto", "cut", "base", "state", "rev", "owner", "at", "job"), r)) for r in out]
        return sorted(({**r, "job": json.loads(r["job"])} for r in rows if r["key"] == keys[r["upto"] - 1] and base in (None, r["base"])), key=lambda r: (-r["cut"], -r["upto"], -r["id"]))

    def begin(self, keys: list[str], upto: int, cut: int, base: int, owner: str, job: dict) -> dict:
        with self.step() as db:
            row = {"key": keys[upto - 1], "upto": upto, "cut": cut, "base": base, "state": "plan", "rev": 0, "owner": owner, "at": self.clock(), "job": job}
            row["id"] = db.execute("INSERT INTO renders (key, upto, cut, base, state, rev, owner, at, why, job) VALUES (?, ?, ?, ?, ?, ?, ?, ?, '', ?)",
                                   (*(row[k] for k in ("key", "upto", "cut", "base", "state", "rev", "owner", "at")), json.dumps(job, ensure_ascii=False))).lastrowid
        return row

    def go(self, row: dict, state: str, *, job: dict | None = None, owner: str | None = None, why: str = "", made: tuple | None = None) -> dict:
        """The next step of a fold. `made`: (the state it made, the history's digests). Lost: somebody else took a step in between."""
        new = {**row, "state": state, "rev": row["rev"] + 1, "at": self.clock(), "job": row["job"] if job is None else job, "owner": row["owner"] if owner is None else owner}
        with self.step() as db:
            doc = json.dumps(self._keep(db, *made), ensure_ascii=False) if made else None
            if db.execute("UPDATE renders SET state = ?, rev = ?, at = ?, job = ?, owner = ?, why = ?, doc = coalesce(?, doc) WHERE id = ? AND rev = ?",
                          (state, new["rev"], new["at"], json.dumps(new["job"], ensure_ascii=False), new["owner"], why, doc, row["id"], row["rev"])).rowcount != 1:
                raise Lost
        return new

    def made(self, keys: list[str], state: State, upto: int, fixed: int) -> int:
        """A state that needed no model: another base."""
        with self.step() as db:
            return db.execute("INSERT INTO renders (key, upto, cut, base, state, rev, owner, at, why, job, doc) VALUES (?, ?, ?, ?, 'swapped', 0, '', ?, '', ?, ?)",
                              (keys[upto - 1], upto, state.cut, state.base, self.clock(), json.dumps({"fixed": fixed}), json.dumps(self._keep(db, state, keys), ensure_ascii=False))).lastrowid

    def _node(self, db, n: Node, keys: list[str]) -> int:
        if n.id is not None:
            return n.id
        kids = [k if isinstance(k, int) else self._node(db, k, keys) for k in n.kids]
        ident = db.execute("INSERT INTO nodes (key, lo, hi, doc) VALUES (?, ?, ?, ?)",
                           (keys[n.hi - 1], n.lo, n.hi, json.dumps({**{k: getattr(n, k) for k in _NODE}, "kids": kids}, ensure_ascii=False))).lastrowid
        if not kids:
            self._index(db, "node", ident, keys[0], "\n".join([*n.titles, n.outcome, n.why, *n.avoid]))
        return ident

    def _fact(self, db, f: Fact, keys: list[str]) -> int:
        if f.id is not None:
            return f.id
        if row := db.execute("SELECT id FROM facts WHERE key = ? AND name = ? AND value = ?", (keys[f.seq], f.name, f.value)).fetchone():
            return row[0]
        ident = db.execute("INSERT INTO facts (key, seq, name, value, quote) VALUES (?, ?, ?, ?, ?)", (keys[f.seq], f.seq, f.name, f.value, f.quote)).lastrowid
        self._index(db, "fact", ident, keys[0], f"{f.name}\n{f.value}")
        return ident

    def _pin(self, db, p: Pin, keys: list[str]) -> int:
        if p.id is not None:
            return p.id
        db.execute("INSERT OR IGNORE INTO pins (key, seq, quote) VALUES (?, ?, ?)", (keys[p.seq], p.seq, p.quote))
        return db.execute("SELECT id FROM pins WHERE key = ? AND quote = ?", (keys[p.seq], p.quote)).fetchone()[0]

    def _keep(self, db, state: State, keys: list[str]) -> dict:
        known = {}

        def node(n: Node) -> int:
            if (n.lo, n.hi, n.level, n.status) not in known:
                known[n.lo, n.hi, n.level, n.status] = self._node(db, n, keys)
            return known[n.lo, n.hi, n.level, n.status]
        return {"store": [node(n) for n in state.store], "flow": [[node(n), n.shown] for n in state.flow], "open": [node(n) for n in state.open],
                "facts": [[self._fact(db, f, keys), f.last] for f in state.facts], "stowed": state.stowed, "pins": [self._pin(db, p, keys) for p in state.pins],
                "ask": state.ask, "limits": state.limits, "lines": state.lines}

    def _by_id(self, table: str, fields: str, ids: list[int]) -> dict[int, tuple]:
        return {r[0]: r[1:] for some in _chunks(list(dict.fromkeys(ids))) for r in self._all(f"SELECT id, {fields} FROM {table} WHERE id IN ({','.join('?' * len(some))})", some)}

    def nodes(self, ids: list[int]) -> list[Node]:
        out = {}
        for ident, (doc,) in self._by_id("nodes", "doc", ids).items():
            doc = json.loads(doc)
            out[ident] = Node(**{k: tuple(v) if isinstance(v, list) else v for k, v in doc.items()}, id=ident)
        return [out[i] for i in ids]

    def state(self, row: dict) -> State:
        doc = json.loads(self._all("SELECT doc FROM renders WHERE id = ?", (row["id"],))[0][0])
        nodes = dict(zip(ids := list(dict.fromkeys([*doc["store"], *doc["open"], *(i for i, _ in doc["flow"])])), self.nodes(ids)))
        facts, pins = self._by_id("facts", "name, value, quote, seq", [i for i, _ in doc["facts"]]), self._by_id("pins", "quote, seq", doc["pins"])
        return State(row["cut"], row["base"], tuple(nodes[i] for i in doc["store"]), tuple(_shown(nodes[i], shown) for i, shown in doc["flow"]), tuple(nodes[i] for i in doc["open"]),
                     tuple(Fact(*facts[i], last, i) for i, last in doc["facts"]), doc["stowed"], tuple(Pin(*pins[i], i) for i in doc["pins"]), doc["ask"] and tuple(doc["ask"]),
                     tuple(doc["limits"]), doc["lines"])

    # ---- search ----

    def find(self, keys: list[str], terms: list[str], most: int) -> list[tuple]:
        """(kind, number, score) of what has one of the terms and belongs to this history, the best first."""
        ask = f'root : "r{keys[0]}" AND body : ({" OR ".join(chr(34) + t.replace(chr(34), " ") + chr(34) for t in terms)})'
        ours, out = set(keys), []
        with self.lock:
            for rowid, score in self.db.execute("SELECT rowid, bm25(words, 0, 1) FROM words WHERE words MATCH ? ORDER BY bm25(words, 0, 1), rowid", (ask,)):
                kind, ident = KINDS[rowid % 3], rowid // 3
                row = self.db.execute(f"SELECT key FROM {kind}s WHERE id = ?", (ident,)).fetchone()
                if row and row[0] in ours:
                    out.append((kind, ident, -score))
                    if len(out) >= most:
                        break
        return out

    def row(self, kind: str, ident: int) -> tuple:
        return self._all({"message": "SELECT seq, role, text FROM messages WHERE id = ?", "fact": "SELECT seq, name, value, quote FROM facts WHERE id = ?"}[kind], (ident,))[0]

    def newer(self, keys: list[str], seq: int, name: str) -> str | None:
        """The value that took the place of a fact of this name."""
        ours = set(keys)
        rows = [r for r in self._all("SELECT key, value FROM facts WHERE name = ? AND seq > ? ORDER BY seq DESC", (name, seq)) if r[0] in ours]
        return rows[0][1] if rows else None

    def node_at(self, keys: list[str], lo: int, hi: int) -> Node | None:
        rows = self._all("SELECT id FROM nodes WHERE key = ? AND lo = ? ORDER BY id DESC LIMIT 1", (keys[hi - 1], lo)) if lo < hi <= len(keys) else []
        return self.nodes([rows[0][0]])[0] if rows else None


def _shown(n: Node, shown: bool) -> Node:
    return replace(n, shown=True) if shown else n

