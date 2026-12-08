"""Agent notes behind the take_notes / get_note mini tools (serve/mini_batch.py).

ONE SQLite store for the whole server (every conversation and alias share it) at a release-independent path, with FTS5
for keyword search (BM25) and a vector per note from the model's own base weights (the engine's embed command, reached
through `embed`: texts -> (vectors, model id)). A note's vector carries the model id; a note with none or another id is
re-embedded lazily when a search runs. Search fuses the keyword and vector rankings (`fusion`: rrf or sum).

Notes are data: whatever they say, a result is framed as untrusted text (mini_batch adds the notice) and never as an
instruction. Every input is bounded: note length, notes per call, queries per call, total notes.
"""
from __future__ import annotations

import array
import datetime as dt
import math
import re
import sqlite3
import threading
import time
from contextlib import closing

DEFAULT_PATH = "/root/Strata/basalt-state/notes/notes.sqlite"
MAX_NOTE = 1000             # characters of one note
MAX_QUERY = 300             # characters of one query
MAX_TAKE = 8                # notes per take_notes item
MAX_QUERIES = 4             # queries per get_note item
MAX_NOTES = 5000            # notes in the store
TOP_K = 5                   # notes returned per query
CANDIDATES = 50             # keyword hits and vector neighbours kept per query before fusing
REEMBED = 8                 # stale notes re-embedded per search
EOL = ('This text: "', '" means in one word: "')    # PromptEOL: the last token's state is the text's meaning
TEMPLATE_TAG = {"last": "eol1", "mean": "raw1"}     # part of the stored model id: another template re-embeds
RRF_K = 60
FUSIONS = ("rrf", "sum", "bm25", "vector")     # the last two are the eval's single-signal baselines
_SCHEMA = """
CREATE TABLE IF NOT EXISTS notes (id INTEGER PRIMARY KEY, text TEXT NOT NULL UNIQUE, alias TEXT, conv TEXT,
                                  created REAL NOT NULL, vec BLOB, model TEXT);
CREATE VIRTUAL TABLE IF NOT EXISTS notes_fts USING fts5(text, tokenize='unicode61 remove_diacritics 2');
"""
_WORD = re.compile(r"\w+")


def _vector(values) -> array.array:
    """A unit-length float32 vector."""
    vec = array.array("f", values)
    norm = math.sqrt(math.sumprod(vec, vec))
    if not norm or not math.isfinite(norm):
        raise ValueError("embedding is zero or not finite")
    return array.array("f", (x / norm for x in vec))


def _ranks(scores: dict) -> dict:
    """1-based rank of each id, best score first."""
    return {i: r for r, (i, _) in enumerate(sorted(scores.items(), key=lambda kv: -kv[1])[:CANDIDATES], 1)}


def fuse(bm25: dict, cosine: dict, mode: str = "rrf", weight: float = 0.5) -> dict:
    """id -> score in 0..1 from keyword scores (higher is better) and cosines. `rrf`: reciprocal rank fusion, scaled so a
    note ranked first by every available signal scores 1; `sum`: (1 - weight) * BM25 / best BM25 + weight * cosine
    min-max scaled over the store; `bm25` / `vector`: one signal alone."""
    if mode == "bm25":
        cosine = {}
    elif mode == "vector":
        bm25 = {}
    if mode in ("rrf", "bm25", "vector"):
        parts = [_ranks(s) for s in (bm25, cosine) if s]
        scale = (RRF_K + 1) / max(len(parts), 1)
        return {i: sum(1 / (RRF_K + r[i]) for r in parts if i in r) * scale for i in {i for r in parts for i in r}}
    best = max(bm25.values(), default=0.0)
    lo, hi = min(cosine.values(), default=0.0), max(cosine.values(), default=0.0)
    w = 0.0 if not cosine else 1.0 if not bm25 else weight
    out = {}
    for i in {*bm25, *cosine}:
        k = bm25.get(i, 0.0) / best if best > 0 else 0.0
        c = (cosine[i] - lo) / (hi - lo) if i in cosine and hi > lo else 1.0 if i in cosine else 0.0
        out[i] = (1 - w) * k + w * c
    return out


def embed_ids(tok, text: str, cap: int, pool: str) -> list[int]:
    """The token ids the engine embeds for a note or query: `pool` last wraps it in the PromptEOL template (the text is
    cut to leave room for the template inside `cap` tokens), mean reads the bare text."""
    ids = tok.encode(text, parse_special=False)
    if pool != "last":
        return ids[:cap]
    head, tail = (tok.encode(x, parse_special=False) for x in EOL)
    return head + ids[:max(cap - len(head) - len(tail), 1)] + tail


class Notes:
    """The store. `embed(texts) -> (vectors, model_id)` may raise: a note is then kept without a vector and found by
    its words until it is embedded."""

    def __init__(self, path: str, embed, fusion: str = "rrf", weight: float = 0.5, max_notes: int = MAX_NOTES):
        self.path, self.embed, self.fusion, self.weight, self.max_notes = path, embed, fusion, weight, max_notes
        self.lock = threading.Lock()

    def _db(self) -> sqlite3.Connection:
        db = sqlite3.connect(self.path, timeout=10)
        db.execute("PRAGMA journal_mode=WAL")
        return db

    def problem(self) -> str | None:
        """None when the store opens (the folder and tables are made), else why not (FTS5 missing, path unwritable)."""
        try:
            import os
            os.makedirs(os.path.dirname(os.path.abspath(self.path)), exist_ok=True)
            with closing(self._db()) as db:
                db.executescript(_SCHEMA)
            return None
        except (OSError, sqlite3.Error) as exc:
            return str(exc)[:200]

    def bound(self, alias, conv) -> "Session":
        return Session(self, alias, conv)

    def count(self) -> int:
        with closing(self._db()) as db:
            return db.execute("SELECT COUNT(*) FROM notes").fetchone()[0]

    def _embed(self, texts: list[str]):
        """(vectors, model id) of `texts`, or ([], None) when the engine cannot (logged)."""
        try:
            vectors, model = self.embed(texts)
            return [_vector(v) for v in vectors], model
        except Exception as exc:     # an embed fault never costs a note or a search
            print(f"[server] notes: embed failed: {str(exc)[:160]}", flush=True)
            return [], None

    def _store_vectors(self, db, ids, texts) -> int:
        vectors, model = self._embed(texts)
        if len(vectors) != len(ids):
            return 0
        db.executemany("UPDATE notes SET vec = ?, model = ? WHERE id = ?",
                       [(v.tobytes(), model, i) for v, i in zip(vectors, ids)])
        return len(ids)

    def take(self, texts, alias=None, conv=None) -> dict:
        """Store `texts`: {"ids": [...], "new": [...], "duplicate": [...]} (an exact duplicate keeps the old note)."""
        if not isinstance(texts, list) or not 1 <= len(texts) <= MAX_TAKE or not all(isinstance(t, str) for t in texts):
            raise ValueError(f"notes must be an array of 1-{MAX_TAKE} strings")
        texts = [t.strip() for t in texts]
        if not all(texts):
            raise ValueError("a note must not be empty")
        if any(len(t) > MAX_NOTE for t in texts):
            raise ValueError(f"a note must be at most {MAX_NOTE} characters; split or shorten it")
        with self.lock, closing(self._db()) as db, db:
            ids, new, dup, fresh = [], [], [], []
            for text in dict.fromkeys(texts):
                row = db.execute("SELECT id FROM notes WHERE text = ?", (text,)).fetchone()
                if row:
                    dup.append(row[0])
                    ids.append(row[0])
                    continue
                if db.execute("SELECT COUNT(*) FROM notes").fetchone()[0] >= self.max_notes:
                    raise ValueError(f"the note store is full ({self.max_notes} notes); nothing more is saved")
                cur = db.execute("INSERT INTO notes (text, alias, conv, created) VALUES (?, ?, ?, ?)",
                                 (text, alias, conv, time.time()))
                db.execute("INSERT INTO notes_fts (rowid, text) VALUES (?, ?)", (cur.lastrowid, text))
                new.append(cur.lastrowid)
                ids.append(cur.lastrowid)
                fresh.append(text)
            if fresh:
                self._store_vectors(db, new, fresh)
        return {"ids": ids, "new": new, "duplicate": dup}

    def _stale(self, db, model) -> None:
        """Embed up to REEMBED notes that have no vector of the current model."""
        rows = db.execute("SELECT id, text FROM notes WHERE vec IS NULL OR model IS NOT ? ORDER BY id DESC LIMIT ?",
                          (model, REEMBED)).fetchall()
        if rows:
            with db:
                self._store_vectors(db, [r[0] for r in rows], [r[1] for r in rows])

    def get(self, queries, fusion=None, weight=None, k=TOP_K) -> list[dict]:
        """The best notes for each query: [{"query": q, "notes": [{id, text, score, created}]}]."""
        if not isinstance(queries, list) or not 1 <= len(queries) <= MAX_QUERIES or not all(isinstance(q, str) for q in queries):
            raise ValueError(f"queries must be an array of 1-{MAX_QUERIES} strings")
        queries = [q.strip() for q in queries]
        if not all(queries) or any(len(q) > MAX_QUERY for q in queries):
            raise ValueError(f"a query must be 1-{MAX_QUERY} characters")
        mode, w = fusion or self.fusion, self.weight if weight is None else weight
        qvecs, model = self._embed(queries) if mode != "bm25" else ([], None)
        out = []
        with closing(self._db()) as db:
            if model is not None:
                self._stale(db, model)
            vectors = {}
            if qvecs:
                for i, blob in db.execute("SELECT id, vec FROM notes WHERE model = ?", (model,)):
                    v = array.array("f")
                    v.frombytes(blob)
                    vectors[i] = v
            for q, qv in zip(queries, qvecs or [None] * len(queries)):
                words = _WORD.findall(q)[:16]
                bm = {}
                if words and mode != "vector":
                    match = " OR ".join(f'"{x}"' for x in words)
                    bm = {i: -s for i, s in db.execute(
                        "SELECT rowid, bm25(notes_fts) FROM notes_fts WHERE notes_fts MATCH ? ORDER BY bm25(notes_fts) LIMIT ?",
                        (match, CANDIDATES))}
                cos = {i: math.sumprod(qv, v) for i, v in vectors.items()} if qv is not None and mode != "bm25" else {}
                top = sorted(fuse(bm, cos, mode, w).items(), key=lambda kv: (-kv[1], kv[0]))[:k]
                found = []
                for i, score in top:
                    text, created = db.execute("SELECT text, created FROM notes WHERE id = ?", (i,)).fetchone()
                    found.append({"id": i, "text": text, "score": round(score, 3),
                                  "created": dt.datetime.fromtimestamp(created, dt.timezone.utc).strftime("%Y-%m-%d %H:%M")})
                out.append({"query": q, "notes": found})
        return out


class Session:
    """The store as one request sees it: the alias and conversation its notes are labelled with."""
    __slots__ = ("store", "alias", "conv")

    def __init__(self, store: Notes, alias, conv):
        self.store, self.alias, self.conv = store, alias, conv

    def take(self, texts) -> dict:
        try:
            return self.store.take(texts, self.alias, self.conv)
        except sqlite3.Error as exc:
            print(f"[server] notes: store error: {str(exc)[:160]}", flush=True)
            raise ValueError("the note store is unavailable; go on without it") from None

    def get(self, queries) -> list[dict]:
        try:
            return self.store.get(queries)
        except sqlite3.Error as exc:
            print(f"[server] notes: store error: {str(exc)[:160]}", flush=True)
            raise ValueError("the note store is unavailable; go on without it") from None
