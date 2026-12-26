"""The knowledge sources: one JSON document each and a row per page in `<root>/knowledge.sqlite`; the pages' texts by checksum in
`<root>/<id>/text/` with the facts written from them, and what each version of a source held in `<root>/<id>/vN.json`. Stdlib only."""
from __future__ import annotations

import hashlib
import json
import re
import shutil
import sqlite3
import threading
import time
from contextlib import closing
from pathlib import Path

from serve.train.store import read_json, write_text

SOURCE_ID = re.compile(r"[a-z0-9][a-z0-9-]{0,47}")
VERSIONS_KEPT = 10
_FIELDS = ("key", "url", "show", "title", "sha", "chars", "etag", "modified", "tag", "fetched", "links", "error", "at")


class Store:
    def __init__(self, root: str, clock=time.time):
        self.root, self.clock = Path(root), clock
        self.root.mkdir(parents=True, exist_ok=True)
        self.lock = threading.RLock()
        with self.lock, closing(self._db()) as db, db:
            db.execute("CREATE TABLE IF NOT EXISTS sources (id TEXT PRIMARY KEY, doc TEXT NOT NULL)")
            db.execute("CREATE TABLE IF NOT EXISTS pages (source TEXT NOT NULL, key TEXT NOT NULL, url TEXT, show TEXT, title TEXT, sha TEXT, chars INTEGER, "
                       "etag TEXT, modified TEXT, tag TEXT, fetched REAL, links TEXT, error TEXT, at INTEGER, PRIMARY KEY (source, key))")

    def _db(self):
        db = sqlite3.connect(self.root / "knowledge.sqlite", timeout=30)
        db.row_factory = sqlite3.Row
        return db

    def folder(self, ident: str) -> Path:
        if not SOURCE_ID.fullmatch(ident):
            raise KeyError(ident)
        return self.root / ident

    # -- sources --
    def create(self, ident: str, doc: dict) -> dict:
        """`ident` or, when it is taken, the same with a number."""
        with self.lock:
            name, n = ident, 1
            while self.get(name) is not None or self.folder(name).exists():
                n += 1
                name = f"{ident[:44]}-{n}"
            now = self.clock()
            doc = {"id": name, "created": now, "updated": now, **doc}
            (self.folder(name) / "text").mkdir(parents=True)
            self._put(doc)
        return doc

    def _put(self, doc: dict) -> None:
        with closing(self._db()) as db, db:
            db.execute("INSERT OR REPLACE INTO sources (id, doc) VALUES (?, ?)", (doc["id"], json.dumps(doc, ensure_ascii=False)))

    def get(self, ident: str) -> dict | None:
        with self.lock, closing(self._db()) as db:
            row = db.execute("SELECT doc FROM sources WHERE id = ?", (ident,)).fetchone()
        return json.loads(row[0]) if row else None

    def sources(self) -> list[dict]:
        with self.lock, closing(self._db()) as db:
            rows = db.execute("SELECT doc FROM sources").fetchall()
        return sorted((json.loads(r[0]) for r in rows), key=lambda d: (d["created"], d["id"]))

    def update(self, ident: str, **fields) -> dict | None:
        with self.lock:
            doc = self.get(ident)
            if doc is not None:
                doc.update(fields, updated=self.clock())
                self._put(doc)
        return doc

    def delete(self, ident: str) -> None:
        with self.lock:
            with closing(self._db()) as db, db:
                db.execute("DELETE FROM sources WHERE id = ?", (ident,))
                db.execute("DELETE FROM pages WHERE source = ?", (ident,))
            shutil.rmtree(self.folder(ident), ignore_errors=True)

    # -- pages --
    def pages(self, ident: str) -> dict[str, dict]:
        """{key: page} in the order of the source's own list."""
        with self.lock, closing(self._db()) as db:
            rows = db.execute("SELECT * FROM pages WHERE source = ? ORDER BY at, key", (ident,)).fetchall()
        return {r["key"]: {**{k: r[k] for k in _FIELDS}, "links": json.loads(r["links"] or "[]")} for r in rows}

    def titles(self, ident: str, most: int) -> list[str]:
        """Of its first pages, in the order of `pages`."""
        with self.lock, closing(self._db()) as db:
            return [r[0] for r in db.execute("SELECT title FROM pages WHERE source = ? AND title != '' GROUP BY title ORDER BY min(at), min(key) LIMIT ?", (ident, most)).fetchall()]

    def put_page(self, ident: str, page: dict) -> None:
        row = [json.dumps(page.get("links") or []) if k == "links" else page.get(k) for k in _FIELDS]
        with self.lock, closing(self._db()) as db, db:
            db.execute(f"INSERT OR REPLACE INTO pages (source, {', '.join(_FIELDS)}) VALUES (?{', ?' * len(_FIELDS)})", (ident, *row))

    def drop_pages(self, ident: str, keys) -> None:
        with self.lock, closing(self._db()) as db, db:
            db.executemany("DELETE FROM pages WHERE source = ? AND key = ?", [(ident, k) for k in keys])

    def put_text(self, ident: str, text: str) -> str:
        sha = hashlib.sha256(text.encode()).hexdigest()
        file = self.folder(ident) / "text" / sha
        if not file.exists():
            write_text(file, text)
        return sha

    def facts(self, ident: str, sha: str) -> dict | None:
        """What was written from the page text `sha` (serve/knowledge/writer.py)."""
        if not re.fullmatch(r"[0-9a-f]{64}", sha or ""):
            raise KeyError("no such page")
        return read_json(self.folder(ident) / "text" / f"{sha}.facts.json")

    def put_facts(self, ident: str, sha: str, kept: dict) -> None:
        with self.lock:
            if (self.folder(ident) / "text" / sha).exists():        # not of a source deleted, or a page dropped, meanwhile
                write_text(self.folder(ident) / "text" / f"{sha}.facts.json", json.dumps(kept, ensure_ascii=False))

    def plan(self, ident: str) -> dict:
        """Of the last writing: {"v", "names": what its facts are about, "left": what did not fit}."""
        return read_json(self.folder(ident) / "plan.json") or {}

    def put_plan(self, ident: str, plan: dict) -> None:
        with self.lock:
            if self.folder(ident).exists():
                write_text(self.folder(ident) / "plan.json", json.dumps(plan, ensure_ascii=False))

    def text(self, ident: str, sha: str) -> str:
        if not re.fullmatch(r"[0-9a-f]{64}", sha or ""):
            raise KeyError("no such page")
        try:
            return (self.folder(ident) / "text" / sha).read_text(encoding="utf-8")
        except OSError:
            raise KeyError("no such page") from None

    # -- versions --
    def write_version(self, ident: str, v: int, pages: dict[str, dict], **facts) -> None:
        """What the source holds as version `v`; texts that neither a kept version nor a page as it was read names any more go."""
        folder = self.folder(ident)
        held = {k: {"sha": p["sha"], "title": p["title"], "url": p["show"] or p["url"], "chars": p["chars"]} for k, p in pages.items() if p["sha"]}
        write_text(folder / f"v{v}.json", json.dumps({"v": v, "at": self.clock(), **facts, "pages": held}, ensure_ascii=False))
        (folder / f"v{v - VERSIONS_KEPT}.json").unlink(missing_ok=True)
        named = {p["sha"] for file in folder.glob("v*.json") for p in (read_json(file) or {}).get("pages", {}).values()} | {p["sha"] for p in self.pages(ident).values()}
        for file in (folder / "text").iterdir():
            if file.name.split(".")[0] not in named:
                file.unlink(missing_ok=True)

    def version(self, ident: str, v: int) -> dict | None:
        return read_json(self.folder(ident) / f"v{int(v)}.json")
