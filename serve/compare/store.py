"""The comparisons on disk: `comparisons.sqlite` (a row each, a row for every answer and every try before the last one) and their files in the folder `comparison-files/<id>/<k>`.
A file is there as long as its comparison. Everything is kept until the owner deletes it. Stdlib only."""
from __future__ import annotations

import json
import os
import shutil
import sqlite3
import threading
from pathlib import Path

from serve.compare.spec import folded

ANSWER_TEXTS = ("thinking", "text")
TRY_BEFORE = {"by": None, "patch": "", "places": None, "left_out": None, "said": None}   # of rows written before there were patches, speeds, and mending by hand
BEFORE, HEAD_BEFORE = {**TRY_BEFORE, "speed": None, "retries": None}, {"measured_on": None}


class Store:
    """All calls are short; one connection under one lock."""

    def __init__(self, folder: str):
        self.path, self.files, self.lock = Path(folder) / "comparisons.sqlite", Path(folder) / "comparison-files", threading.Lock()
        self.path.parent.mkdir(parents=True, exist_ok=True)
        if not self.path.exists():                          # it holds what the owner asked
            os.close(os.open(self.path, os.O_CREAT | os.O_WRONLY, 0o600))
        self.db = sqlite3.connect(self.path, timeout=30, check_same_thread=False, isolation_level=None)
        self.db.execute("PRAGMA journal_mode=WAL")
        self.db.execute("PRAGMA synchronous=NORMAL")
        for table in ("comparisons (n INTEGER PRIMARY KEY AUTOINCREMENT, id TEXT UNIQUE NOT NULL, find TEXT NOT NULL, place INTEGER, doc TEXT NOT NULL)",
                      "answers (id TEXT NOT NULL, n INTEGER NOT NULL, doc TEXT NOT NULL, thinking TEXT NOT NULL, text TEXT NOT NULL, PRIMARY KEY (id, n))",
                      "tries (id TEXT NOT NULL, n INTEGER NOT NULL, try INTEGER NOT NULL, doc TEXT NOT NULL, thinking TEXT NOT NULL, text TEXT NOT NULL, PRIMARY KEY (id, n, try))",
                      "facts (key TEXT PRIMARY KEY, value TEXT NOT NULL)"):
            self.db.execute(f"CREATE TABLE IF NOT EXISTS {table}")

    def _all(self, *writes) -> None:
        with self.lock:
            self.db.execute("BEGIN IMMEDIATE")
            try:
                for sql, row in writes:
                    self.db.execute(sql, row)
                self.db.execute("COMMIT")
            except BaseException:
                self.db.execute("ROLLBACK")
                raise

    # `doc`: a comparison's row (Center._head) or an answer's (Center._row), without what has a column of its own
    @staticmethod
    def _head(head: dict) -> tuple:
        return ("INSERT INTO comparisons (id, find, doc) VALUES (?, ?, ?) ON CONFLICT (id) DO UPDATE SET find = excluded.find, doc = excluded.doc",
                (head["id"], folded(head["title"] + "\n" + head["asked"]["prompt"]), json.dumps(head, ensure_ascii=False)))

    @staticmethod
    def _places(ids: list[str]) -> list[tuple]:
        return [("UPDATE comparisons SET place = NULL WHERE place IS NOT NULL", ()), *(("UPDATE comparisons SET place = ? WHERE id = ?", row) for row in enumerate(ids))]

    @staticmethod
    def _answer(ident: str, a: dict) -> tuple:
        return ("INSERT OR REPLACE INTO answers VALUES (?, ?, ?, ?, ?)", (ident, a["n"], json.dumps({k: v for k, v in a.items() if k not in (*ANSWER_TEXTS, "earlier")}, ensure_ascii=False), a["thinking"], a["text"]))

    def add(self, heads: list[tuple[dict, list[dict]]], order: list[str]) -> None:
        """New ones, and the queue with them."""
        self._all(*(w for head, answers in heads for w in (self._head(head), *(self._answer(head["id"], a) for a in answers))), *self._places(order))

    def places(self, ids: list[str]) -> None:
        """The queue, the one that runs first."""
        self._all(*self._places(ids))

    def save(self, *heads: dict) -> None:
        self._all(*map(self._head, heads))

    def save_answer(self, ident: str, a: dict) -> None:
        """With the tries before this one: they are few and do not change, but `again` takes them away."""
        self._all(self._answer(ident, a), ("DELETE FROM tries WHERE id = ? AND n = ? AND try > ?", (ident, a["n"], len(a["earlier"]))),
                  *(("INSERT OR IGNORE INTO tries VALUES (?, ?, ?, ?, ?, ?)", (ident, a["n"], t["try"], json.dumps({k: v for k, v in t.items() if k not in ANSWER_TEXTS}, ensure_ascii=False), t["thinking"], t["text"])) for t in a["earlier"]))

    def _rows(self, sql: str, args=()) -> list:
        with self.lock:
            return self.db.execute(sql, args).fetchall()

    def get(self, ident: str) -> tuple[dict, list[dict]]:
        rows = self._rows("SELECT doc FROM comparisons WHERE id = ?", (ident,))
        if not rows:
            raise KeyError("there is no such comparison")
        tries: dict[int, list] = {}
        for n, doc, thinking, text in self._rows("SELECT n, doc, thinking, text FROM tries WHERE id = ? ORDER BY n, try", (ident,)):
            tries.setdefault(n, []).append({**TRY_BEFORE, **json.loads(doc), "thinking": thinking, "text": text})
        return {**HEAD_BEFORE, **json.loads(rows[0][0])}, [{**BEFORE, **json.loads(doc), "thinking": thinking, "text": text, "earlier": tries.get(n, [])}
                                        for n, doc, thinking, text in self._rows("SELECT n, doc, thinking, text FROM answers WHERE id = ? ORDER BY n", (ident,))]

    def heads(self, ids: list[str] | None = None, before: int | None = None, find: str = "", limit: int = 30) -> list[tuple[int, dict, list[dict]]]:
        """[(its number, the comparison, its answers without texts)], the newest first, or those of `ids` in their order."""
        if ids is not None:
            rows = self._rows(f"SELECT n, doc FROM comparisons WHERE id IN ({','.join('?' * len(ids))})", ids)
        else:
            like = "%" + folded(find).replace("\\", "\\\\").replace("%", "\\%").replace("_", "\\_") + "%"
            rows = self._rows("SELECT n, doc FROM comparisons WHERE n < ? AND find LIKE ? ESCAPE '\\' ORDER BY n DESC LIMIT ?", (before or 1 << 62, like, limit))
        heads = [(n, {**HEAD_BEFORE, **json.loads(doc)}) for n, doc in rows]
        if ids is not None:
            heads.sort(key=lambda h: ids.index(h[1]["id"]))
        answers: dict[str, list] = {h["id"]: [] for _, h in heads}
        for ident, doc in self._rows(f"SELECT id, doc FROM answers WHERE id IN ({','.join('?' * len(answers))}) ORDER BY id, n", list(answers)):
            answers[ident].append({**BEFORE, **json.loads(doc)})
        return [(n, h, answers[h["id"]]) for n, h in heads]

    def waiting(self) -> list[str]:
        """Those of the queue in their order, the one that ran first."""
        return [i for i, in self._rows("SELECT id FROM comparisons WHERE place IS NOT NULL ORDER BY place, n")]

    def delete(self, ident: str) -> None:
        self._all(*((f"DELETE FROM {table} WHERE id = ?", (ident,)) for table in ("comparisons", "answers", "tries")))
        shutil.rmtree(self.files / ident, ignore_errors=True)

    def fact(self, key: str) -> str | None:
        rows = self._rows("SELECT value FROM facts WHERE key = ?", (key,))
        return rows[0][0] if rows else None

    def set_fact(self, key: str, value: str) -> None:
        self._all(("INSERT OR REPLACE INTO facts VALUES (?, ?)", (key, value)))

    # -- files --
    def keep(self, ident: str, k: int, data: bytes) -> None:
        folder = self.files / ident
        folder.mkdir(parents=True, exist_ok=True, mode=0o700)
        with open(os.open(folder / str(k), os.O_CREAT | os.O_WRONLY | os.O_TRUNC, 0o600), "wb") as f:
            f.write(data)

    def read(self, ident: str, k: int) -> bytes:
        try:
            return (self.files / ident / str(k)).read_bytes()
        except OSError:
            raise KeyError("there is no such file") from None

    def drop_files(self, ident: str) -> None:
        shutil.rmtree(self.files / ident, ignore_errors=True)

    def close(self) -> None:
        with self.lock:
            self.db.close()
