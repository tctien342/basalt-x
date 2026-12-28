"""Finding passages in the sources: `<root>/index.sqlite`, beside the store's file and made from it alone, so it may be deleted at any time. It holds where
each passage begins and ends (passages.py), its words (FTS5 without the text), a vector where the engine gave one, and what the web guard said of a passage.
The texts stay the store's: there is no second copy of a document.

A source is indexed at its newest version by a thread of its own: a page that is the same is left alone, a new or changed one is cut anew, one that is gone
leaves. Words are found from then on; the vectors come after, GROUP texts a call, and only while `busy()` says that nothing else wants the engine. Those of pages that a
check is still reading are made ahead (`expect`): a vector is kept under its text, so a search meets it only once the check is over. `now` says which source has its turn and how far it is, for whoever shows it: it is only written here, and reading it asks nothing."""
from __future__ import annotations

import datetime as dt
import email.utils
import hashlib
import re
import sqlite3
import threading
import time
from collections import deque
from contextlib import closing

from serve.knowledge import passages as ps
from serve.notes import fuse

FOUND_MAX = 10              # passages of one search
CANDIDATES = 50             # of each ranking, before they are put together
MEANING = 0.3               # the vectors' share of a passage's score, the words have the rest: it loses nothing that the words find (README)
QUERY_MAX, WORDS_MAX = 500, 32
WEIGHTS = "2.0, 3.0, 1.0"   # of a word in the page's title, the headings, the text
DATED = 400                 # characters at a page's beginning in which a date is the page's own
SENSIBLE = 946684800.0      # the year 2000
TICK_S, RETRY_S = 30.0, 60.0
GROUP = 8                   # passages of one call: a request that comes just then waits for the call (README)
BUSY_S = 2.0                # until the engine is asked for again when something else had it
PACED = 12                  # calls behind the pace that is shown
READ = 1000                 # characters of a passage behind its vector, title and headings among them: the engine reads 256 tokens of a text
_WORD = re.compile(r"\w+")
_SCHEMA = """
CREATE TABLE IF NOT EXISTS sources (id TEXT PRIMARY KEY, v INTEGER NOT NULL, at REAL NOT NULL, error TEXT);
CREATE TABLE IF NOT EXISTS pages (source TEXT, page TEXT, mark TEXT NOT NULL, PRIMARY KEY (source, page));
CREATE TABLE IF NOT EXISTS passages (n INTEGER PRIMARY KEY, source TEXT NOT NULL, h TEXT NOT NULL, page TEXT NOT NULL, ord INTEGER NOT NULL, sha TEXT NOT NULL, start INTEGER NOT NULL, stop INTEGER NOT NULL,
                                     lead TEXT NOT NULL, title TEXT NOT NULL, heading TEXT NOT NULL, link TEXT, at REAL, hash TEXT NOT NULL, vec TEXT NOT NULL, UNIQUE (source, h));
CREATE INDEX IF NOT EXISTS passages_page ON passages (source, page, ord);
CREATE INDEX IF NOT EXISTS passages_hash ON passages (hash);
CREATE INDEX IF NOT EXISTS passages_vec ON passages (vec);
CREATE TABLE IF NOT EXISTS vectors (key TEXT NOT NULL, model TEXT NOT NULL, v BLOB, PRIMARY KEY (key, model));
CREATE TABLE IF NOT EXISTS ahead (source TEXT, key TEXT, PRIMARY KEY (source, key));
CREATE VIRTUAL TABLE IF NOT EXISTS words USING fts5(title, heading, text, content='', contentless_delete=1, tokenize='unicode61 remove_diacritics 2');
CREATE TABLE IF NOT EXISTS guarded (hash TEXT PRIMARY KEY, at REAL NOT NULL, held INTEGER NOT NULL, text TEXT);
"""
# until 2026-12-28 a text had one vector, so that another pack's took its place; a release of before reads and writes the new table too
_ONE_EACH = "ALTER TABLE vectors RENAME TO vectors_one; " + next(x for x in _SCHEMA.splitlines() if " vectors (" in x) + " INSERT INTO vectors SELECT key, model, v FROM vectors_one ORDER BY rowid; DROP TABLE vectors_one;"
_ROW = "n, source, h, page, ord, sha, start, stop, lead, title, heading, link, at, hash"
_UNUSED = "DELETE FROM vectors WHERE key NOT IN (SELECT vec FROM passages) AND key NOT IN (SELECT key FROM ahead)"
_HAS = "passages JOIN vectors ON vectors.key = passages.vec AND vectors.model = ? AND vectors.v IS NOT NULL"


def _modified(page: dict) -> float | None:
    """When the site says that the page was changed; a mirror's 1970 says nothing."""
    try:
        at = email.utils.parsedate_to_datetime(page.get("modified")).timestamp()
    except (TypeError, ValueError):
        at = 0.0
    return at if at >= SENSIBLE else ps.day(page.get("tag") or "")


def _hash(text: str) -> str:
    return hashlib.sha1(" ".join(text.split()).encode()).hexdigest()


def _packed(values) -> bytes:
    import numpy as np
    v = np.asarray(values, np.float32)
    norm = float(np.linalg.norm(v))
    if not norm or not np.isfinite(norm):
        raise ValueError("the vector is zero or not finite")
    return (v / norm).astype(np.float16).tobytes()


def _vector_text(title: str, heading: str, said: str) -> str:
    return ". ".join(t for t in (title, heading, said) if t)[:READ]


class Index:
    """`embed(texts, passages=False)` -> (unit vectors, the model's id), raising while the engine cannot; None: words only. `busy()`: why the engine is not free for the passages' vectors now, or None.
    `space()`: the id `embed` would name now, or None while that is not known."""

    def __init__(self, store, clock=time.time, embed=None, busy=lambda: None, space=lambda: None):
        self.store, self.clock, self.path = store, clock, store.root / "index.sqlite"
        self.embed, self.busy, self.space = embed, busy, space
        self.lock = threading.RLock()                   # one writer at a time
        self.wake, self.closed, self.asked = threading.Event(), threading.Event(), deque()
        self.building: str | None = None
        self.now: dict | None = None                    # the vectors under way: {"source", "name", "done", "total", "per_s", "waits": why they rest, or None}; replaced, never changed
        self.pace: deque = deque(maxlen=PACED)          # (when a call ended, passages it gave), without a rest between them
        self.pieces: dict[str, tuple[str, str]] = {}    # {a vector's key: (source, text)}: of pages whose check still runs
        self.failed: dict[str, float] = {}              # {source: when it may be tried again}
        self.thread = threading.Thread(target=self._run, name="knowledge-index", daemon=True)
        with self.lock, closing(self._db()) as db:
            if [r["name"] for r in db.execute("PRAGMA table_info(vectors)") if r["pk"]] == ["key"]:
                db.executescript(f"BEGIN IMMEDIATE; {_ONE_EACH} COMMIT;")
            db.executescript(_SCHEMA)
            self.model = next((r[0] for r in db.execute("SELECT model FROM vectors ORDER BY rowid DESC LIMIT 1")), None)
        self.matrix: dict[str, tuple] = {}              # {source: (what it was made from, passage numbers, their vectors)}

    def _db(self):
        db = sqlite3.connect(self.path, timeout=30)
        db.row_factory = sqlite3.Row
        db.execute("PRAGMA journal_mode=WAL")           # a search reads while the thread writes
        return db

    def start(self) -> None:
        self.thread.start()

    def close(self) -> None:
        self.closed.set()
        self.wake.set()
        if self.thread.is_alive():
            self.thread.join(10)

    # -- keeping it as the sources are --
    def _run(self) -> None:
        while not self.closed.is_set():
            self.wake.clear()
            self.catch_up()
            self.wake.wait(BUSY_S if self.vectorize() else TICK_S)

    def catch_up(self) -> None:
        """Every source at its newest version; what is no source any more goes."""
        docs = {d["id"]: d for d in self.store.sources()}
        with closing(self._db()) as db:
            had = {r["id"]: r["v"] for r in db.execute("SELECT id, v FROM sources WHERE error IS NULL")}
            known = {r[0] for r in db.execute("SELECT id FROM sources UNION SELECT DISTINCT source FROM pages UNION SELECT DISTINCT source FROM ahead")}
        known |= {source for source, _ in list(self.pieces.values())}
        for ident in known - docs.keys():
            self.forget(ident)
        for ident, doc in docs.items():
            if self.closed.is_set():
                return
            if doc["version"] and had.get(ident) != doc["version"] and self.failed.get(ident, 0) <= self.clock():
                self.building = ident
                self._rests("another source is being divided into passages")
                try:
                    self.build(ident)
                    self.failed.pop(ident, None)
                except Exception as exc:                # noqa: BLE001 - one source must not end the others' turns
                    print(f"[server] knowledge: {ident}: index: {type(exc).__name__}: {str(exc)[:160]}", flush=True)
                    self.failed[ident] = self.clock() + RETRY_S
                    with self.lock, closing(self._db()) as db, db:
                        db.execute("INSERT OR REPLACE INTO sources VALUES (?, 0, ?, ?)", (ident, self.clock(), str(exc)[:200] or type(exc).__name__))
                finally:
                    self.building = None

    def expect(self, ident: str, key: str, title: str, text: str) -> None:
        """A page that a running check has read: its new passages get their vectors when no others wait."""
        if self.embed is None:
            return
        title = ps.bare(title) or key
        said = [_vector_text(title, ps.heading(p.path, title), p.lead + text[p.start:p.end]) for p in ps.cut(text)]
        with self.lock, closing(self._db()) as db:
            new = {k: (ident, t) for t in said if not db.execute("SELECT 1 FROM vectors WHERE key = ? AND model = ?", (k := _hash(t), self.model or "")).fetchone()}
            first = new and not self.pieces
            self.pieces.update(new)
        if first:                                       # else its thread is at them, and each wake costs it a round
            self.wake.set()

    def _made(self, db, ident: str) -> None:
        """The source's passages are the index's own now, or it is gone: nothing is ahead of them any more."""
        self.pieces = {k: x for k, x in self.pieces.items() if x[0] != ident}
        db.execute("DELETE FROM ahead WHERE source = ?", (ident,))
        db.execute(_UNUSED)

    def vectorize(self) -> bool:
        """Gives passages their vectors, GROUP a call, until something else wants the engine; whether some still lack one."""
        many = GROUP
        while self.embed is not None and not self.closed.is_set() and not self.wake.is_set():
            self._at(self.space())
            with closing(self._db()) as db:
                rows = db.execute("SELECT * FROM passages WHERE vec NOT IN (SELECT key FROM vectors WHERE model = ?) LIMIT ?", (self.model or "", many)).fetchall()
            rows = list({r["vec"]: r for r in rows}.values())          # (the same text on two pages has one vector)
            with self.lock:
                early = [] if rows else [(k, *x) for k, x in list(self.pieces.items())[:many]]
            if not rows and not early:
                self.now = None
                return False
            why = self.busy()
            source = early[0][1] if early else rows[0]["source"]
            self._turn(source, why, bool(early))
            if why:
                return True
            try:
                todo = early or [(r["vec"], r["source"], _vector_text(r["title"], r["heading"], r["lead"] + self.store.text(r["source"], r["sha"])[r["start"]:r["stop"]])) for r in rows]
                got, model = self.embed([text for _, _, text in todo], passages=True)
                got = [_packed(v) for v in got]
            except KeyError:                            # the page changed just now
                self.wake.set()
                return True
            except ValueError as exc:
                if len(todo) > 1:                       # one of them: each by itself
                    many = 1
                    continue
                got, model = [None], self.model or ""   # this text cannot have one: it is found by its words
                print(f"[server] knowledge: {source}: no vector for a passage: {str(exc)[:120]}", flush=True)
            except Exception as exc:                    # noqa: BLE001 - the engine went away
                print(f"[server] knowledge: vectors wait: {type(exc).__name__}: {str(exc)[:120]}", flush=True)
                self._rests("the engine gave none just now")
                self.wake.wait(RETRY_S)
                return True
            self._at(model)
            many = min(GROUP, 2 * many)
            with self.lock, closing(self._db()) as db, db:
                db.executemany("INSERT OR REPLACE INTO vectors VALUES (?, ?, ?)", [(key, model, v) for (key, _, _), v in zip(todo, got)])
                if early:
                    db.executemany("INSERT OR IGNORE INTO ahead VALUES (?, ?)", [(ident, key) for key, ident, _ in todo])
                    for key, _, _ in todo:
                        self.pieces.pop(key, None)
            self.pace.append((time.monotonic(), len(todo)))
        return self.embed is not None

    def _at(self, model: str | None) -> None:
        """The vectors are those of the space `model` from now on (`<pack>:<how they are made>`). Each pack keeps its own, as their cosines are not known to agree and a change back
        must not cost the making again; those made another way than now are nobody's any more."""
        if model and model != self.model:
            self.model = model
            with self.lock, closing(self._db()) as db, db:
                db.execute("DELETE FROM vectors WHERE substr(model, instr(model, ':')) != ?", (model[model.find(":"):],))

    def _turn(self, ident: str, waits: str | None, early: bool = False) -> None:
        """Notes for `now` that this source has its turn. `early`: of a check that still runs, so the total is what it has read so far. The pace is that of the last calls, and stays as it was while they rest."""
        with closing(self._db()) as db:
            left = sum(source == ident for source, _ in list(self.pieces.values()))
            total, left = (left + db.execute("SELECT count(*) FROM ahead WHERE source = ?", (ident,)).fetchone()[0], left) if early else db.execute("SELECT count(*), coalesce(sum(vec NOT IN (SELECT key FROM vectors WHERE model = ?)), 0) FROM passages WHERE source = ?", (self.model or "", ident)).fetchone()
        was, paced = self.now, list(self.pace)
        per_s = round(sum(n for _, n in paced[1:]) / (paced[-1][0] - paced[0][0]), 1) if len(paced) > 2 and paced[-1][0] > paced[0][0] else was and was["per_s"]
        if waits:
            self.pace.clear()
        self.now = {"source": ident, "name": (self.store.get(ident) or {}).get("name") or ident, "done": total - left, "total": total, "per_s": per_s, "waits": waits}

    def _rests(self, why: str) -> None:
        self.pace.clear()
        if self.now:
            self.now = {**self.now, "waits": why}

    def build(self, ident: str) -> None:
        doc = self.store.get(ident)
        if doc is None:
            return
        v, kind = doc["version"], doc["kind"]
        pages, read = (self.store.version(ident, v) or {}).get("pages", {}), self.store.pages(ident)
        now = {}
        for key, p in pages.items():
            link = p["url"] if p.get("url") and re.match(r"https?://", p["url"]) else None
            now[key] = (p["sha"], ps.bare(p["title"] or "") or key, link, _modified(read.get(key) or {}) if kind != "upload" else None)
        marks = {key: hashlib.sha1(repr(x).encode()).hexdigest() for key, x in now.items()}
        with closing(self._db()) as db:
            had = dict(db.execute("SELECT page, mark FROM pages WHERE source = ?", (ident,)).fetchall())
        changed = [k for k in had if had[k] != marks.get(k)]
        new = [k for k in now if had.get(k) != marks[k]]
        for some, work in ((changed, self._drop), (new, lambda db, ident, key: self._put(db, ident, key, marks[key], *now[key]))):
            for at in range(0, len(some), 20):          # a search never waits long for the writer
                if self.closed.is_set():
                    return
                with self.lock, closing(self._db()) as db, db:
                    if self.store.get(ident) is None:   # deleted meanwhile
                        return
                    for key in some[at:at + 20]:
                        work(db, ident, key)
        with self.lock, closing(self._db()) as db, db:
            db.execute("INSERT OR REPLACE INTO sources VALUES (?, ?, ?, NULL)", (ident, v, self.clock()))
            self._made(db, ident)

    @staticmethod
    def _drop(db, ident: str, key: str) -> None:
        db.execute("DELETE FROM words WHERE rowid IN (SELECT n FROM passages WHERE source = ? AND page = ?)", (ident, key))
        db.execute("DELETE FROM passages WHERE source = ? AND page = ?", (ident, key))
        db.execute("DELETE FROM pages WHERE source = ? AND page = ?", (ident, key))

    def _put(self, db, ident: str, key: str, mark: str, sha: str, title: str, link: str | None, modified: float | None) -> None:
        text = self.store.text(ident, sha)
        own = ps.day(title) or ps.day(key) or ps.day(text[:DATED]) or modified
        for n, p in enumerate(ps.cut(text)):
            said, heading = p.lead + text[p.start:p.end], ps.heading(p.path, title)
            h = hashlib.sha1(f"{key}\0{said}".encode()).hexdigest()[:10]
            at = next((d for t in reversed(p.path) if (d := ps.day(t))), None) or own
            row = db.execute("INSERT OR IGNORE INTO passages (source, h, page, ord, sha, start, stop, lead, title, heading, link, at, hash, vec) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
                             (ident, h, key, n, sha, p.start, p.end, p.lead, title, heading, link, at, _hash(said), _hash(_vector_text(title, heading, said))))
            if row.rowcount:
                db.execute("INSERT INTO words (rowid, title, heading, text) VALUES (?, ?, ?, ?)", (row.lastrowid, title, heading, said))
        db.execute("INSERT OR REPLACE INTO pages VALUES (?, ?, ?)", (ident, key, mark))

    def forget(self, ident: str) -> None:
        with self.lock, closing(self._db()) as db, db:
            db.execute("DELETE FROM words WHERE rowid IN (SELECT n FROM passages WHERE source = ?)", (ident,))
            for table, column in (("passages", "source"), ("pages", "source"), ("sources", "id")):
                db.execute(f"DELETE FROM {table} WHERE {column} = ?", (ident,))
            db.execute("DELETE FROM guarded WHERE hash NOT IN (SELECT hash FROM passages)")
            self._made(db, ident)
        self.matrix.pop(ident, None)

    def vectors_kept(self) -> tuple[int, int]:
        """How many vectors there are, and their bytes."""
        with closing(self._db()) as db:
            return tuple(db.execute("SELECT count(v), coalesce(sum(length(v)), 0) FROM vectors").fetchone())

    def drop_vectors(self) -> None:
        """Every vector goes and is made again from the kept text while nothing else wants the engine; until then the words alone find passages."""
        with self.lock, closing(self._db()) as db, db:
            db.execute("DELETE FROM vectors")
        self.matrix.clear()
        self.wake.set()

    def states(self) -> dict[str, dict]:
        """{source: {"state", "passages", "vectors", "at", "error", "making"}} of every source. `making`: None once no passage waits for a vector, else {"left", "per_s", "waits", "next": another source goes first}."""
        with closing(self._db()) as db:
            rows = {r["id"]: r for r in db.execute("SELECT * FROM sources")}
            count = dict(db.execute("SELECT source, count(*) FROM passages GROUP BY source").fetchall())
            vectors = dict(db.execute(f"SELECT source, count(*) FROM {_HAS} GROUP BY source", (self.model or "",)).fetchall())
            left = dict(db.execute("SELECT source, count(*) FROM passages WHERE vec NOT IN (SELECT key FROM vectors WHERE model = ?) GROUP BY source", (self.model or "",)).fetchall()) if self.embed else {}
        now = self.now or {"source": None, "per_s": None, "waits": None}
        out = {}
        for doc in self.store.sources():
            ident, r = doc["id"], rows.get(doc["id"])
            ready = r is not None and r["error"] is None and r["v"] == doc["version"]
            out[ident] = {"state": "none" if not doc["version"] else "ready" if ready else "failed" if r is not None and r["error"] and self.building != ident else "building",
                          "passages": count.get(ident, 0), "vectors": vectors.get(ident, 0), "at": r["at"] if r is not None else None, "error": r["error"] if r is not None else None,
                          "making": {"left": left[ident], "per_s": now["per_s"], "waits": now["waits"], "next": now["source"] not in (None, ident)} if left.get(ident) else None}
        return out

    # -- reading --
    def _shown(self, r, score: float | None = None) -> dict | None:
        try:
            text = r["lead"] + self.store.text(r["source"], r["sha"])[r["start"]:r["stop"]].strip("\n")
        except KeyError:                                # a new version took the page's text away just now
            return None
        return {"id": f"{r['source']}:{r['h']}", "source": r["source"], "title": r["title"], "heading": r["heading"], "text": text, "link": r["link"], "at": r["at"],
                **({} if score is None else {"score": round(score, 3)})}

    def _meant(self, db, queries: list[str], sources: list[str]) -> list[dict[int, float]] | None:
        """For each query {passage: cosine} of the nearest; None while there are no vectors, or the engine gives none for the queries."""
        import numpy as np
        if self.embed is None or not self.model:
            return None
        self._at(self.space())
        parts = []
        for ident in sources:
            mark = (self.model, *db.execute(f"SELECT count(*), max(n) FROM {_HAS} WHERE source = ?", (self.model, ident)).fetchone())
            if mark[1] and self.matrix.get(ident, (None,))[0] != mark:
                rows = db.execute(f"SELECT n, v FROM {_HAS} WHERE source = ?", (self.model, ident)).fetchall()
                self.matrix[ident] = (mark, np.array([r[0] for r in rows]), np.frombuffer(b"".join(r[1] for r in rows), np.float16).reshape(len(rows), -1).astype(np.float32))
            if mark[1]:
                parts.append(self.matrix[ident][1:])
        if not parts:
            return None
        try:
            asked, model = self.embed([q[:READ] for q in queries])
        except Exception as exc:                        # noqa: BLE001 - then by their words
            print(f"[server] knowledge: searched by words only: {type(exc).__name__}: {str(exc)[:120]}", flush=True)
            return None
        if model != self.model:                         # another pack since: its own vectors from the next search on, and those that lack are made
            self._at(model)
            self.wake.set()
            return None
        out = []
        for q in np.asarray(asked, np.float32):
            near = {}
            for ns, vectors in parts:
                close = np.einsum("ij,j->i", vectors, q)            # on one thread: `@` would take every core from the engine
                best = np.argpartition(-close, CANDIDATES)[:CANDIDATES] if len(close) > CANDIDATES else range(len(close))
                near.update((int(ns[i]), float(close[i])) for i in best)
            out.append(dict(sorted(near.items(), key=lambda x: -x[1])[:CANDIDATES]))
        return out

    def search(self, queries: list[str], sources: list[str], limit: int = 5) -> tuple[list[list[dict]], str]:
        """(for each query the best passages, how they were found: "words" or "words+meaning"). ValueError for a bad query."""
        if not all(isinstance(q, str) and 1 <= len(q.strip()) <= QUERY_MAX for q in queries):
            raise ValueError(f"a query is a text of 1-{QUERY_MAX} characters")
        if not sources:
            return [[] for _ in queries], "words"
        out, among = [], ", ".join("?" * len(sources))
        with closing(self._db()) as db:
            meant = self._meant(db, queries, sources)
            for n, query in enumerate(queries):
                words = list(dict.fromkeys(w.lower() for w in _WORD.findall(query)))[:WORDS_MAX]
                said = dict(db.execute(f"SELECT passages.n, -bm25(words, {WEIGHTS}) AS score FROM words JOIN passages ON passages.n = words.rowid WHERE words MATCH ? AND source IN ({among}) "
                                       "ORDER BY score DESC, n LIMIT ?", (" OR ".join(f'"{w}"' for w in words), *sources, CANDIDATES)).fetchall()) if words else {}
                scores = fuse(said, meant[n] if meant else {}, "sum", MEANING)
                rows, seen = [], set()
                for at in sorted(scores, key=lambda i: (-scores[i], i)):
                    r = db.execute(f"SELECT {_ROW} FROM passages WHERE n = ?", (at,)).fetchone()
                    if r is None or r["hash"] in seen:  # gone just now, or the same text on another page
                        continue
                    seen.add(r["hash"])
                    if (row := self._shown(r, scores[at])) is not None:
                        rows.append(row)
                    if len(rows) == limit:
                        break
                out.append(rows)
        return out, "words+meaning" if meant else "words"

    # -- the web guard's word on a stranger's text: asked once, kept as long as a passage has the text --
    def verdicts(self, texts: list[str]) -> dict[str, tuple[int, str]]:
        """{text: (parts cut out, what is left)} of those that were looked at."""
        with closing(self._db()) as db:
            rows = {t: db.execute("SELECT held, text FROM guarded WHERE hash = ?", (_hash(t),)).fetchone() for t in texts}
        return {t: (r["held"], t if r["text"] is None else r["text"]) for t, r in rows.items() if r is not None}

    def judged(self, text: str, held: int, left: str) -> tuple[int, str]:
        with self.lock, closing(self._db()) as db, db:
            db.execute("INSERT OR REPLACE INTO guarded VALUES (?, ?, ?, ?)", (_hash(text), self.clock(), held, left if held else None))
        return held, left

    def passage(self, ident: str, around: int = 0) -> dict:
        """One passage with the ids beside it on its page and `around` of them on each side; KeyError for none."""
        source, _, h = ident.partition(":")
        with closing(self._db()) as db:
            r = db.execute(f"SELECT {_ROW} FROM passages WHERE source = ? AND h = ?", (source, h)).fetchone()
            if r is None or (shown := self._shown(r)) is None:
                raise KeyError(f"no passage {ident}")
            beside = lambda sign, order: db.execute(f"SELECT {_ROW} FROM passages WHERE source = ? AND page = ? AND ord {sign} ? ORDER BY ord {order} LIMIT ?", (source, r["page"], r["ord"], max(1, around))).fetchall()
            before, after = beside("<", "DESC"), beside(">", "ASC")
        name = lambda rows: f"{source}:{rows[0]['h']}" if rows else None
        out = {**shown, "before": name(before), "after": name(after)}
        if around:
            brief = lambda rows: [{k: p[k] for k in ("id", "heading", "text")} for x in rows if (p := self._shown(x))]
            out["around"] = {"before": brief(before[::-1]), "after": brief(after)}
        return out
