"""The backgrounds on disk: `grounds.sqlite`, a row each (Grounds' own dict, with its versions but without their code) and a row for the code of every version. Kept until deleted. Stdlib only."""
from __future__ import annotations

import json
import os
import sqlite3
import threading
from pathlib import Path


class Store:
    """All calls are short; one connection under one lock."""

    def __init__(self, folder: str):
        self.path, self.lock = Path(folder) / "grounds.sqlite", threading.Lock()
        self.path.parent.mkdir(parents=True, exist_ok=True)
        if not self.path.exists():                          # it holds what the owner asked
            os.close(os.open(self.path, os.O_CREAT | os.O_WRONLY, 0o600))
        self.db = sqlite3.connect(self.path, timeout=30, check_same_thread=False, isolation_level=None)
        self.db.execute("PRAGMA journal_mode=WAL")
        self.db.execute("PRAGMA synchronous=NORMAL")
        self.db.execute("CREATE TABLE IF NOT EXISTS grounds (id TEXT PRIMARY KEY, doc TEXT NOT NULL)")
        self.db.execute("CREATE TABLE IF NOT EXISTS codes (id TEXT NOT NULL, n INTEGER NOT NULL, code TEXT NOT NULL, PRIMARY KEY (id, n))")

        self.db.execute("CREATE TABLE IF NOT EXISTS setting (key TEXT PRIMARY KEY, value TEXT NOT NULL)")

    def setting(self, key: str, default):
        with self.lock:
            row = self.db.execute("SELECT value FROM setting WHERE key = ?", (key,)).fetchone()
        return json.loads(row[0]) if row else default

    def set(self, key: str, value) -> None:
        self._all(("INSERT OR REPLACE INTO setting VALUES (?, ?)", (key, json.dumps(value))))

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

    def all(self) -> list[dict]:
        with self.lock:
            return [json.loads(doc) for doc, in self.db.execute("SELECT doc FROM grounds")]

    def save(self, ground: dict, codes: dict[int, str]) -> None:
        """`codes`: of the versions that are new."""
        self._all(("INSERT OR REPLACE INTO grounds VALUES (?, ?)", (ground["id"], json.dumps(ground, ensure_ascii=False))),
                  *(("INSERT INTO codes VALUES (?, ?, ?)", (ground["id"], n, code)) for n, code in codes.items()))

    def code(self, ident: str, n: int) -> str:
        with self.lock:
            return self.db.execute("SELECT code FROM codes WHERE id = ? AND n = ?", (ident, n)).fetchone()[0]

    def delete(self, ident: str) -> None:
        self._all(("DELETE FROM grounds WHERE id = ?", (ident,)), ("DELETE FROM codes WHERE id = ?", (ident,)))
