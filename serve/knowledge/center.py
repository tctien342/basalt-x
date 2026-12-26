"""Knowledge sources that keep themselves up to date: a link (a documentation site, a GitHub folder, one page or file, a Hugging Face dataset) or a set of
uploaded files. Each is read again at its interval; only pages whose text changed, came or went make a new version of it. A source may have a script of the
owner's (serve/prepare.py): then a version holds what the script made of the pages or rows, and the store's pages are what was read.
`serve/api/knowledge.py` is the HTTP face. The learning text for a pack is `writer.py`'s; nothing else here uses the model."""
from __future__ import annotations

import contextlib
import functools
import hashlib
import json
import os
import re
import sys
import tempfile
import threading
import time
from collections import deque
from concurrent import futures

from serve import blocks, github, prepare
from serve.knowledge import dataset as ds
from serve.knowledge import factblocks as fb
from serve.knowledge import library
from serve.knowledge import passages as ps
from serve.knowledge import listing as ls
from serve.knowledge import pages as pg
from serve.knowledge import rerank
from serve.knowledge.index import FOUND_MAX, Index
from serve.knowledge.store import SOURCE_ID, Store
from serve.knowledge.web import BUSY, Hosts, Web, WebError, clean_url
from serve.knowledge.writer import CAPACITY, FACTS, STALE, TRAINED, WORDINGS, WORDINGS_DEFAULT, Writer
from serve.knowledge.corpus import LANGUAGES
from serve.train import advisor
from serve.train import data as data_mod
from serve.train import origin as origin_mod
from serve.train.data import DataError
from serve.train.manager import Conflict, slug
from serve.train.store import Invalid

NAME_MAX = 80
ABOUT_MAX = 200                     # what a source is about, in the model's prompt
NOTES = ("claude",)                 # who wrote a source's text, as its owner noted it
SURE = "it was noted that Claude wrote its text, and then a pack may be trained on it: send sure: true when that is not so"
EVERY_H = (0, 720)                  # 0: only when asked
EVERY_DEFAULT = 24
UPLOAD_MAX = 32 << 20
SOURCE_CHARS = 64 << 20             # text of one source
CHECKS_KEPT = 20
CHECK_S, LOOK_S = 3600.0, 45.0
TICK_S = 30.0
SOURCES_AT_ONCE = 4                 # checks at the same time
PAGES_AHEAD = 8                     # pages of one check that are asked for or taken apart at the same time; how many requests a site gets is web.py's
TRIES = 3                           # for a page whose site is busy
VECTOR_LAYER = 16                   # of the passages' and the questions' vectors: finds as much as the notes' 32 for less than two thirds of the time (README)
SETTLE_S = 5.0                      # without a request, before passages are given vectors
_MARKS = re.compile(r"[<>|\[\]{}()`*#;:\"\\]+")
SAMPLED = 8                         # facts of a dataset that its page shows


class KnowledgeCenter:
    def __init__(self, path: str, clock=time.time, web=Web, train=None, helper=None):
        """`train`: the TrainCenter whose engine writes the learning text; None: sources only."""
        self.store, self.clock, self.web = Store(path, clock), clock, functools.partial(web, hosts=Hosts())
        self.lock = threading.RLock()               # a source's document and its pages change together
        self.wake, self.closed = threading.Event(), threading.Event()
        self.asked: deque[str] = deque()
        self.doing: dict[str, dict] = {}            # {source: {"done", "total", "cancel", "script": whether it has one, "stopped", "thread"}}: the checks that run
        self.auto = False                           # whether nobody asked for it
        self.thread = threading.Thread(target=self._run, name="knowledge", daemon=True)
        self.writer = Writer(self.store, train, clock, helper) if train is not None else None
        self.index = Index(self.store, clock, self._embed if train is not None and getattr(train.svc, "notes", None) is not None else None, self._engine_busy, self._space)
        self.answers = None                         # asks this server's own decisions for the second ranking (web_guard.http_answers); None: there is none
        self.python = train.python if train is not None else sys.executable         # reads parquet files
        self.scripts = train.scripts if train is not None else prepare.Scripts(os.path.join(path, ".scripts"))
        self.scripts.takers["pack"] = self
        self.inspected: tuple = (None, None)        # the dataset looked at last, so that other columns are tried without another download

    def start(self) -> None:
        self.thread.start()
        self.index.start()
        if self.writer:
            self.writer.start()

    def close(self) -> None:
        if self.writer:
            self.writer.close()
        self.index.close()
        self.closed.set()
        self.wake.set()
        end = time.monotonic() + 10
        if self.thread.is_alive():
            self.thread.join(10)
        running = list(self.doing.values())
        for doing in running:
            doing["cancel"].set()
        for doing in running:
            if "thread" in doing:
                doing["thread"].join(max(0.0, end - time.monotonic()))

    # -- reading --
    def _source(self, ident: str) -> dict:
        doc = self.store.get(ident) if SOURCE_ID.fullmatch(ident) else None
        if doc is None:
            raise KeyError(f"no knowledge source {ident}")
        return doc

    def _next(self, doc: dict) -> float | None:
        """When it is read again by itself: at its interval, sooner after a failure (1 h, then twice as long each time), and when GitHub's limit is over."""
        if doc["kind"] == "upload" or not doc["every_h"]:
            return None
        checks = doc["checks"]
        if not checks:
            return doc["created"]
        if limit := checks[0].get("limit"):
            return github.again(limit)
        fails = next((i for i, c in enumerate(checks) if c["ok"]), len(checks))
        return checks[0]["at"] + 3600 * (min(doc["every_h"], 2 ** (fails - 1)) if fails else doc["every_h"])

    def _library(self):
        """The model's aliases (serve/engine/lora_library.py), None where there are none."""
        return getattr(self.writer.train.svc, "lora_library", None) if self.writer else None

    def looked_up_by(self) -> dict[str, list[str]]:
        """{source: the aliases that look things up in it}."""
        return self._library().knowledge() if self._library() else {}

    def summary(self, doc: dict, states: dict | None = None, by: dict | None = None) -> dict:
        """`states`, `by`: of the index and the aliases, when many are asked for at once."""
        mine, why = self.doing.get(doc["id"]), ds.refused(doc)
        return {**{k: doc[k] for k in ("id", "name", "kind", "link", "how", "licence", "commit", "every_h", "pages", "chars", "version", "changed", "note", "created")}, "dataset": doc.get("dataset"), "script": doc.get("script"), "fact_script": doc.get("fact_script"), "prepared": {k: v for k, v in p.items() if k not in ("of", "answered")} if (p := doc.get("prepared")) else None,
                "index": (states or self.index.states()).get(doc["id"]), "looked_up_by": (self.looked_up_by() if by is None else by).get(doc["id"], []), "about": doc.get("about") or "",
                "origin_note": doc.get("origin_note"), "wants_pack": ds.wanted(doc), "trainable": why is None, "why_not": why,
                "state": "checking" if mine else "waiting" if doc["id"] in self.asked else "idle",
                "progress": {"done": mine["done"], "total": mine["total"]} if mine else None,
                "last": doc["checks"][0] if doc["checks"] else None, "next": self._next(doc),
                "subject": doc.get("subject") or ("" if doc["link"] else doc["name"]), "retrain": bool(doc.get("retrain")), "learn": doc.get("learn"), "learnt": doc.get("learnt"), "stale": bool(self.writer and self.writer.stale(doc)), "writing": self.writer.state(doc) if self.writer else None, "waits": self.writer.waits(doc) if self.writer else None}

    def overview(self) -> dict:
        states, by = self.index.states(), self.looked_up_by()
        return {"available": True, "reason": None, "sources": [self.summary(d, states, by) for d in reversed(self.store.sources())],
                "files": [k for k in pg.KINDS if k != ".pdf" or pg.reads_pdf()], "upload_mib": UPLOAD_MAX >> 20, "every_h": {"min": EVERY_H[0], "max": EVERY_H[1], "default": EVERY_DEFAULT},
                "languages": LANGUAGES if self.writer else {}, "facts": {"min": FACTS[0], "max": FACTS[1], "default": CAPACITY},
                "wordings": {"min": WORDINGS[0], "max": WORDINGS[1], "default": WORDINGS_DEFAULT}, "trained": TRAINED,
                "who": self.writer.who() if self.writer else None}

    def detail(self, ident: str) -> dict:
        doc = self._source(ident)
        rows = [{k: p[k] for k in ("key", "title", "sha", "chars", "fetched", "error")} | {"url": p["show"] or p["url"]} for p in self.store.pages(ident).values()]
        if doc.get("prepared"):                         # what is learnt from, and what could not be read
            by = doc["prepared"].get("answered") or {}
            rows = [{"key": k, "fetched": doc["changed"], "error": None, **p, "answered": by.get(k)} for k, p in self._last(doc).items()] + [r for r in rows if r["error"]]
        facts = (doc.get("learnt") or {}).get("facts")
        return {**self.summary(doc), "pack": self.writer.train.pack_plan(ident, facts) if self.writer and facts else None, "checks": doc["checks"], "versions": doc["versions"], "page_list": rows, "sample": self._sample(doc), **{k: v for k, v in self.store.plan(ident).items() if k != "v"}}

    def _sample(self, doc: dict) -> list[dict]:
        """The first facts of a dataset whose rows are facts."""
        if not ds.is_rows(doc) or not (page := next((p for p in self._last(doc).values() if p.get("sha")), None)):
            return []
        some = ds.facts("\n".join(self.store.text(doc["id"], page["sha"]).split("\n", 2 + 3 * SAMPLED)[:2 + 3 * SAMPLED]))
        return [{"subject": f["subject"], "question": f["ask"][0], "answer": f["answer"]} for f in some[:SAMPLED]]

    def page(self, ident: str, sha: str) -> dict:
        self._source(ident)
        kept = self.store.facts(ident, sha) or {}
        return {"text": self.store.text(ident, sha), "facts": [{k: f[k] for k in ("fact", "quote", "answer", "old", "version", "by", "forms")} | ({"answered": f["answered"]} if f.get("answered") else {}) for f in kept.get("facts", []) if not f.get("out")],
                "dropped": [*kept.get("dropped", []), *({**f, "why": f["out"]} for f in kept.get("facts", []) if f.get("out"))]}

    def write(self, ident: str, spec: dict) -> dict:
        """{"languages"?, "facts"?, "wordings"?, "night"?, "subject"?}: the writer that is set writes the learning text now; "night": again by itself after a change, at the hours of the setting `prepare`."""
        doc, writer = self._source(ident), self._writes()
        self._allowed(doc)
        writer.ask({"subject": self.summary(doc)["subject"], **doc}, spec)
        return self.summary(self._source(ident))

    def advise(self, ident: str, spec: dict) -> dict:
        """{"question"?}: what the training advisor says of the pack this source makes; nothing is changed."""
        writer, detail = self._writes(), self.detail(ident)
        self._allowed(self._source(ident))
        limits = {"facts": FACTS, "wordings": WORDINGS, "languages": list(LANGUAGES), "read_again_every_h": EVERY_H}
        return writer.train.advisor.advise(advisor.source_facts(detail, writer.facts(ident, "in"), limits), spec)

    def _writes(self) -> Writer:
        if self.writer is None:
            raise Conflict("this server has no model to write with")
        return self.writer

    @staticmethod
    def _allowed(doc: dict) -> None:
        if why := ds.refused(doc):
            raise Conflict(why)

    def train(self, ident: str, spec: dict) -> dict:
        """{"night"?}: a pack is trained on the learning text as it is now, at once or in the night queue: a job of the training queue, which puts what it made into the pack library."""
        doc = self._source(ident)
        if set(spec) - {"night"} or type(spec.get("night", False)) is not bool:
            raise Invalid({"body": "night: true or false"})
        if self.writer is None:
            raise Conflict("this server has no model to train for")
        self._allowed(doc)
        if (self.writer.state(doc) or {}).get("step"):
            raise Conflict("its learning text is being written: wait for it, or stop it first")
        if self.writer.stale(doc):
            raise Conflict(STALE)
        got = self.writer.pack_rows(ident) if (doc.get("learnt") or {}).get("v") else {"train": []}
        if not got["train"]:
            raise Conflict("there is no learning text to train on: write it first")
        job = self.writer.train.create_pack(ident, doc["name"], got, "queue" if spec.get("night") else "start")
        self.store.update(ident, wants_pack=True)
        return job

    def facts(self, ident: str, state: str, start: int) -> dict:
        self._source(ident)
        return self._writes().facts(ident, state, start)

    def fact(self, ident: str, spec: dict) -> dict:
        """The owner's hand on one fact, or on all of a section: see `Writer.change`."""
        self._source(ident)
        self._writes().change(ident, spec)
        return {"ok": True}

    # -- the operator's verbs --
    def _checked(self, spec: dict, allowed: set) -> dict:
        errors, out = {}, {}
        if set(spec) - allowed:
            errors["body"] = ", ".join(sorted(allowed))
        if spec.get("name") is not None:
            if not isinstance(spec["name"], str) or not 1 <= len(spec["name"].strip()) <= NAME_MAX:
                errors["name"] = f"1-{NAME_MAX} characters"
            else:
                out["name"] = spec["name"].strip()
        if "every_h" in spec:
            if type(spec["every_h"]) is not int or not EVERY_H[0] <= spec["every_h"] <= EVERY_H[1]:
                errors["every_h"] = f"whole hours from 1 to {EVERY_H[1]}, or 0 for never by itself"
            else:
                out["every_h"] = spec["every_h"]
        for key in ("retrain", "wants_pack"):
            if key in spec:
                if type(spec[key]) is not bool:
                    errors[key] = "true or false"
                else:
                    out[key] = spec[key]
        if "about" in spec:
            if not isinstance(spec["about"], str) or len(about := " ".join(spec["about"].split())) > ABOUT_MAX:
                errors["about"] = f"one line of at most {ABOUT_MAX} characters"
            else:
                out["about"] = about
        if "origin_note" in spec:
            if spec["origin_note"] not in (None, *NOTES):
                errors["origin_note"] = f"{', '.join(NOTES)} or null"
            else:
                out["origin_note"] = spec["origin_note"]
        if "link" in spec:
            try:
                if not isinstance(spec["link"], str) or len(spec["link"]) > 2000:
                    raise WebError("a link such as https://nextjs.org/docs")
                out["link"] = clean_url(spec["link"])
                if library.id_of(out["link"]):
                    raise WebError("Context7 holds excerpts that a language model wrote: look for the library by its name, and its own documentation is read")
            except WebError as exc:
                errors["link"] = str(exc)
        for key in ("script", "fact_script"):
            if key in spec:
                try:
                    out[key] = prepare.checked(spec[key])
                except DataError as exc:
                    errors[key] = str(exc)
        if errors:
            raise Invalid(errors)
        if at := ds.of_link(out.get("link", "")):
            out.update(link=ds.link_of(at), dataset=ds.checked(at, spec.get("dataset")))
        elif "dataset" in spec:
            raise Invalid({"dataset": "only with the link of a dataset on Hugging Face"})
        return out

    def _look_dataset(self, link: str, want: dict) -> dict:
        key = tuple(want[k] for k in ("repo", "ref", "config", "split"))
        if self.inspected[0] != key:
            with tempfile.TemporaryDirectory(prefix=".look-", dir=self.store.root) as tmp:
                self.inspected = key, data_mod.inspect({"repo": want["repo"], "revision": want["ref"], "config": want["config"], "split": want["split"]}, tmp, self.python)
        got, found = self.inspected[1], ds.look(want, self.inspected[1])
        licence = got["licence"]
        most = ds.ROWS.get(found["shape"], ds.ROWS["facts"])
        return {"link": link, "kind": "dataset", "how": f"the dataset {want['repo']} on Hugging Face", "name": want["repo"].split("/")[1][:NAME_MAX], "licence": ", ".join(map(str, licence)) if isinstance(licence, list) else licence,
                "pages": got["rows"], "limit": most, "links": None, "sample": [], "dataset": found}

    def find(self, spec: dict) -> dict:
        """{"name"}: libraries of that name, {"libraries"}. {"library": an id of them, or the link of its page on Context7}: {"name", "links"} of its own documentation, for `look`."""
        key, value = next(iter(spec.items()), ("", None))
        if len(spec) != 1 or key not in ("name", "library") or not isinstance(value, str) or not 1 <= len(value.strip()) <= 300:
            raise Invalid({"name": "a library's name, or {library} with its id"})
        web, value = self.web(seconds=LOOK_S), value.strip()
        if key == "name":
            return {"libraries": library.search(web, value)}
        return library.origin(web, library.id_of(value) or value)

    def look(self, spec: dict) -> dict:
        """What a link holds, before it is added; nothing is kept. For a dataset {"dataset": {config, split, columns, rows}} tries other choices."""
        got = self._checked(spec, {"link", "dataset"})
        if "link" not in got:
            raise Invalid({"link": "a link such as https://nextjs.org/docs"})
        same = next((d["id"] for d in self.store.sources() if d["link"] == got["link"]), None)
        if "dataset" in got:
            return {**self._look_dataset(got["link"], got["dataset"]), "same": same}
        web = self.web(seconds=LOOK_S)
        found, first = ls.look(web, got["link"])
        try:
            page = self._read(first) if first is not None else None
        except pg.Unreadable as exc:
            if found.kind in ("file", "crawl"):         # there is nothing but this page to go on from
                raise WebError(str(exc)) from None
            page = None
        below = len({k for u in page["links"] if (k := ls.page_key(u)) and ls.inside(u, *self._scope(found))}) if found.crawl and page else 0
        return {"link": got["link"], "kind": found.kind, "how": found.how, "name": (found.title or (page or {}).get("title") or got["link"].split("/")[2])[:NAME_MAX],
                "licence": found.licence or (page or {}).get("licence"), "pages": found.found if not found.crawl else None, "limit": ls.CRAWL_MAX if found.crawl else ls.PAGES_MAX,
                "links": below if found.crawl else None, "sample": [e.title or e.key for e in found.entries[:8]],
                "same": same}

    def create(self, spec: dict) -> dict:
        """{"link", "name"?, "every_h"?, "dataset"?, "script"?: for a dataset, "about"?, "origin_note"?, "wants_pack"?}: a source that is read at once; without a link one for uploaded files.
        It is there to be looked up; with "wants_pack": true a model also picks facts from it and writes the learning text."""
        got = self._checked(spec, {"link", "name", "every_h", "dataset", "script", "about", "origin_note", "wants_pack"})
        link, want, now = got.get("link"), got.get("dataset"), {}
        if link is None and "name" not in got:
            raise Invalid({"name": f"1-{NAME_MAX} characters"})
        if want:                                        # refused before it is kept
            now = ds.resolve(want)
            want = {**want, **now["of"]}
            if want["refused"]:
                raise DataError(want["refused"])
        elif got.get("script"):
            raise Invalid({"script": "a script needs pages to be tried on: add the source first"})
        script = self.scripts.allowed(self.script_place(want)[0], got.get("script")) if want else None
        if blocks.asks(script) or got.get("wants_pack"):
            self._allowed(got)
        with self.lock:
            if link and any(d["link"] == link for d in self.store.sources()):
                raise Conflict("this link is a source already")
            name = got.get("name") or (want["repo"].split("/")[1] if want else link.split("/")[2])
            doc = self.store.create(slug(name), {**({"dataset": want, "subject": now["title"], "script": script} if want else {}), "name": name, "named": "name" in got, "kind": "dataset" if want else "link" if link else "upload", "link": link, "how": "" if link else "uploaded files", "licence": now.get("licence"), "commit": None,
                                                 "every_h": got.get("every_h", EVERY_DEFAULT) if link else 0, "pages": 0, "chars": 0, "version": 0, "changed": None, "wants_pack": got.get("wants_pack", False), **{k: got[k] for k in ("about", "origin_note") if got.get(k)},
                                                 "note": "", "checks": [], "versions": []})
        if link:
            self._ask(doc["id"])
        return self.summary(doc)

    def edit(self, ident: str, spec: dict) -> dict:
        """{"name"?, "every_h"?, "retrain"?, "script"?: a tried one, or null: with another script everything is prepared anew, "fact_script"?: the same for the blocks behind the facts, which work at the next writing,
        "about"?, "wants_pack"?: false ends whatever learns from it, "origin_note"?: "claude" does so for good; null needs "sure": true}."""
        sure = spec.get("sure")
        got = self._checked({k: v for k, v in spec.items() if k != "sure"}, {"name", "every_h", "retrain", "script", "fact_script", "about", "origin_note", "wants_pack"})
        with self.lock:
            was = self._source(ident)
            if was["kind"] == "upload":
                got.pop("every_h", None)
            if was.get("origin_note") and "origin_note" in got and got["origin_note"] is None and sure is not True:
                raise Conflict(SURE)
            if got.get("wants_pack") or got.get("retrain") or got.get("fact_script") or blocks.asks(got.get("script")):
                self._allowed({**was, **got})
            if "script" in got:
                self.scripts.allowed(self.script_place({"source": ident})[0], got["script"], was.get("script"))
            if "fact_script" in got:
                self.scripts.allowed(self.script_place({"source": ident, "at": "facts"})[0], got["fact_script"], was.get("fact_script"))
            if got.get("origin_note"):
                got["wants_pack"] = False
            if got.get("wants_pack") and not ds.wanted(was):
                got.update(stopped=None, **self._learns({**was, **got}))
            doc = self.store.update(ident, **got, **({"named": True} if "name" in got else {}))
        if got.get("wants_pack") is False and ds.wanted(was):
            self._unlearn(doc)
        if "script" in got and (got["script"] or {}).get("sha") != (was.get("prepared") or {}).get("sha"):     # also after a run that failed, say at a limit that is higher now
            self._ask(ident)
        self.wake.set()
        return self.summary(doc)

    def _learns(self, doc: dict) -> dict:
        """How a source that was read is learned until its owner says otherwise: {"learn"}, {} when that is settled or it has no name to call it by."""
        if self.writer and doc["version"] and not doc.get("learn") and ds.wanted(doc):
            with contextlib.suppress(Invalid):
                return {"learn": Writer.checked({"subject": self.summary(doc)["subject"]})}
        return {}

    def _unlearn(self, doc: dict) -> None:
        """No pack is made of it any more: whatever writes learning text from it or trains on it ends. What was made of it before stays with its owner."""
        if self.writer is None:
            return
        self.writer.stop(doc["id"])
        for job in self.writer.train.store.jobs():
            if self.writer.rests_on(job, doc) and job["state"] in ("running", "pausing", "paused", "answering", "evaluating", "queued"):
                with contextlib.suppress(Conflict, KeyError):       # it ended just now
                    self.writer.train.act(job["id"], "stop")

    # -- looking things up (index.py) --
    def _awake(self) -> bool:
        """Whether the engine can be asked for a vector beside whatever else it does: one with slots, loaded and not asleep."""
        svc = self.writer.train.svc
        return bool(getattr(svc.engine, "batch", 0)) and svc.loaded() and getattr(svc.engine, "asleep", False) is not True

    def _embed(self, texts: list[str], passages: bool = False):
        """The vectors of questions, or of `passages`: those in one call of the engine as far as it takes them together, in performance mode. It never wakes the model."""
        if not self._awake():
            raise RuntimeError("the model is not awake")
        return self.writer.train.svc.notes_embed(texts, VECTOR_LAYER, "mean", **({"rows": 4096, "performance": True} if passages else {}))

    def _space(self) -> str | None:
        """The model id `_embed` would name now; None while the model is not awake."""
        return self.writer.train.svc.embed_space(VECTOR_LAYER, "mean") if self._awake() else None

    def _engine_busy(self) -> str | None:
        """Why the passages' vectors wait: a request, any other work of the server, a trainer beside the engine, a GPU window or the owner's quiet flag."""
        runner = self.writer.train.runner
        if not self._awake():
            return "the model is not awake"
        if runner._alive() or runner._gpu_locked() or os.path.exists(runner.quiet_flag):
            return "the cards are in use"
        return runner.why_busy(settle=SETTLE_S)

    def told(self, doc: dict) -> str:
        """What is in a source, for the model's prompt: its owner's words, else its subject, else the titles of its first pages. Those two may be a stranger's: short, and without signs of markup."""
        plain = lambda text, most: " ".join(_MARKS.sub(" ", text).split())[:most].strip()
        if doc.get("about"):
            return doc["about"]
        if (subject := plain(doc.get("subject") or "", 60)) and subject.lower() not in doc["name"].lower():
            return subject
        titles = [t for t in (plain(ps.bare(t), 40) for t in self.store.titles(doc["id"], 3)) if t]
        return f"with the pages {', '.join(titles)}" if titles else ""

    def look_up(self, queries: list[str], sources: list[str], keep: int | None = None) -> tuple[list[dict], dict]:
        """(the passages for all of the queries together, {"how", "reranked", "rerank_ms"}): the best of each query in turn, `knowledge-candidates` of them, put in order by the engine when
        there are more than are kept. `keep`: how many, instead of `knowledge-passages`."""
        many, few = self.writer.train.svc.engine_settings.knowledge_sizes() if self.writer is not None else (rerank.CANDIDATES[0], rerank.PASSAGES[0])
        keep, got, ms = keep or few, {}, None
        lists, how = self.index.search(queries, sources, max(many, keep))
        for row in (rows[n] for n in range(max(map(len, lists), default=0)) for rows in lists if n < len(rows)):
            got.setdefault(row["id"], row)
        rows = list(got.values())[:max(many, keep)]
        if len(rows) > keep and self.answers is not None and self._awake():
            began = time.monotonic()
            try:
                rows, ms = rerank.ranked(self.answers, " / ".join(queries), rows), round((time.monotonic() - began) * 1000, 1)
            except (OSError, RuntimeError) as exc:              # the first ranking stands
                print(f"[server] knowledge: a search was not ranked again: {str(exc)[:160] or type(exc).__name__}", flush=True)
        return rows[:keep], {"how": how, "reranked": ms is not None, "rerank_ms": ms}

    def search(self, spec: dict) -> dict:
        """{"query", "sources"?: [ids], all without, "limit"?: 1-10, else `knowledge-passages`}: the owner's own search, as the page tries it."""
        if set(spec) - {"query", "sources", "limit"}:
            raise Invalid({"body": "query, sources, limit"})
        names, limit, began = {d["id"]: d["name"] for d in self.store.sources()}, spec.get("limit"), time.monotonic()
        ids = names if spec.get("sources") is None else spec["sources"]
        if not isinstance(ids, (list, dict)) or any(not isinstance(i, str) or i not in names for i in ids):
            raise Invalid({"sources": "ids of knowledge sources"})
        if limit is not None and (type(limit) is not int or not 1 <= limit <= FOUND_MAX):
            raise Invalid({"limit": f"1-{FOUND_MAX}"})
        try:
            found, how = self.look_up([spec.get("query")], list(ids), limit)
        except ValueError as exc:
            raise Invalid({"query": str(exc)}) from None
        return {"passages": [{**p, "source_name": names[p["source"]]} for p in found], "ms": round((time.monotonic() - began) * 1000, 1), **how}

    def passage(self, ident: str, around: str) -> dict:
        if not around.isdigit() or int(around) > 5:
            raise Invalid({"around": "0-5"})
        return self.index.passage(ident, int(around))

    # -- the script of a source (serve/prepare.py) --
    def may_ask(self, place: dict) -> None:
        """No model writes from the rows of a source that Claude wrote."""
        for doc in [self._source(str(place["source"]))] if "source" in place else [d for d in self.store.sources() if self.writer and self.writer.rests_on({"data": {**place, "source": "hf"}}, d)]:
            self._allowed(doc)

    def script_place(self, place: dict) -> tuple[str, dict | None]:
        """(the key of its draft, the script it has) of {"source"}, with "at": "facts" of the blocks behind its facts, or of a dataset {"repo", "config", "split"}."""
        doc = self._source(str(place["source"])) if "source" in place else None
        if self._behind(place):
            return f"pack:facts:{doc['id']}", doc.get("fact_script")
        want = doc.get("dataset") if doc else place
        if want is not None:
            if not data_mod.REPO.fullmatch(str(want.get("repo"))):
                raise Invalid({"repo": '"owner/name" of a Hugging Face dataset, or a source'})
            return prepare.hub_key("pack", want["repo"], want.get("config"), want.get("split")), doc and doc.get("script")
        return f"pack:source:{doc['id']}", doc.get("script")

    def _behind(self, place: dict) -> bool:
        """Whether the place is the one behind the facts."""
        if "at" in place and (place["at"] != "facts" or "source" not in place or self.writer is None):
            raise Invalid({"at": "facts, with a source"})
        return "at" in place

    def script_folder(self, place: dict):
        """Where the blocks of a source's script keep what they made; None for a dataset that is no source yet."""
        if self._behind(place):
            return self.writer.fact_folder(str(place["source"]))
        return self.store.folder(str(place["source"])) / "blocks" if "source" in place else None

    def script_again(self, place: dict) -> None:
        """Its script goes over everything again, though neither it nor the pages changed."""
        if self._behind(place):
            doc = self._source(str(place["source"]))
            return self.writer.ask(doc, doc.get("learn") or {})
        with self.lock:
            doc = self._source(str(place["source"]))
            if had := doc.get("prepared"):
                self.store.update(doc["id"], prepared={**had, "sha": "", "of": ""})
        self._ask(doc["id"])

    def script_rows(self, place: dict) -> tuple[list[dict], object]:
        """(rows to try a script on, what our checks say of what it makes): the first rows of a dataset, or pages, or facts, from all over the source."""
        doc = self._source(str(place["source"])) if "source" in place else None
        if self._behind(place):
            return self.writer.fact_rows(doc, prepare.TRIED)
        want = doc.get("dataset") if doc else place
        if want is not None:
            with tempfile.TemporaryDirectory(prefix=".try-", dir=self.store.root) as tmp:
                return data_mod.sample({"repo": want["repo"], "revision": want.get("ref"), "config": want.get("config"), "split": want.get("split")}, tmp, self.python), ds.tried
        pages = [p for p in self.store.pages(doc["id"]).values() if p["sha"]]
        if not pages:
            raise Conflict("the source has no pages yet")
        return [self._row(doc["id"], p) for p in pages[::max(1, len(pages) // prepare.TRIED)][:prepare.TRIED]], ds.tried

    def _row(self, ident: str, page: dict) -> dict:
        return {"url": page["show"] or page["url"] or "", "title": page["title"] or page["key"], "text": self.store.text(ident, page["sha"])}

    def _last(self, doc: dict) -> dict:
        return (self.store.version(doc["id"], doc["version"]) or {}).get("pages", {}) if doc["version"] else {}

    def _prepared(self, doc: dict, doing: dict) -> dict:
        """What `_close` needs to know of the script over the pages as they are read now: {} without one, {"prepared", "made": the pages, None when neither they nor the script changed}."""
        script, was, ident = doc.get("script"), doc.get("prepared"), doc["id"]
        if not script:
            return {"prepared": None}
        pages = {k: p for k, p in self.store.pages(ident).items() if p["sha"]}
        of = hashlib.sha1(json.dumps([[k, p["sha"], p["title"]] for k, p in pages.items()]).encode()).hexdigest()
        if was and (was["sha"], was["of"]) == (script["sha"], of) or not pages:
            return {"prepared": was, "made": None}
        doing.update(done=0, total=len(pages))

        def rows():
            for n, page in enumerate(pages.values()):
                doing.update(done=n)
                yield self._row(ident, page)
        made, told = ds.prepared({k: {"url": p["show"] or p["url"], "title": p["title"] or p["key"]} for k, p in pages.items()}, self.scripts.run(script, rows(), doing["stopped"], self.script_folder({"source": ident})))
        return {"prepared": {**self._told(told, made, doc), "of": of}, "made": made}

    @staticmethod
    def _told(told: dict, made: list[dict], doc: dict) -> dict:
        """What the script did, with the origin of what it made and, for pages, the model that had a part in each."""
        return {**told, "origin": origin_mod.with_answers((doc.get("dataset") or {}).get("origin"), told), "answered": {p["key"]: p["answered"] for p in made if p.get("answered")}}

    def _ask(self, ident: str) -> None:
        if ident not in self.asked:
            self.asked.append(ident)
        self.wake.set()

    def check(self, ident: str) -> dict:
        doc = self._source(ident)
        if doc["kind"] == "upload":
            raise Conflict("uploaded files have no link to check: upload the newer file under the same name")
        if ident not in self.doing:
            self._ask(ident)
        return self.summary(doc)

    def stop(self, ident: str) -> dict:
        doc = self._source(ident)
        if ident in self.asked:
            self.asked.remove(ident)
        if doing := self.doing.get(ident):
            doing["cancel"].set()
        if self.writer:
            self.writer.stop(ident)
        return self.summary(doc)

    def delete(self, ident: str) -> dict:
        self.stop(ident)
        if library := self._library():
            library.drop_knowledge(ident)               # first: refused while the library is at work, and then nothing is deleted
        with self.lock:
            self._source(ident)
            self.store.delete(ident)
        self.index.wake.set()
        return {"id": ident, "deleted": True}

    # -- uploads --
    def upload(self, ident: str, name: str, read, length: int) -> dict:
        """One file of an upload source; the same name again replaces it."""
        if self._source(ident)["kind"] != "upload":
            raise Conflict("this source is a link; make another one for files")
        name = os.path.basename(name.replace("\\", "/")).strip()[:120]
        kind = pg.kind_of(name)
        if kind is None:
            raise pg.Unreadable(f"only {', '.join(pg.KINDS)} files")
        if length > UPLOAD_MAX:
            raise pg.Unreadable(f"larger than {UPLOAD_MAX >> 20} MiB")
        body = bytearray()
        while len(body) < length:
            chunk = read(min(length - len(body), 1 << 20))
            if not chunk:
                raise pg.Unreadable("the upload stopped early")
            body += chunk
        got = pg.extract(kind, bytes(body))
        with self.lock:
            self._source(ident)                         # deleted meanwhile
            before = self.store.pages(ident)
            at = before[name]["at"] if name in before else max((p["at"] or 0 for p in before.values()), default=0) + 1
            self._keep(ident, {"key": name, "url": None, "show": None, "at": at}, got)
            return self._files_changed(ident)

    def remove(self, ident: str, spec: dict) -> dict:
        """{"file": name} out of an upload source."""
        with self.lock:
            if self._source(ident)["kind"] != "upload":
                raise Conflict("the pages of a link are the site's")
            before = self.store.pages(ident)
            if spec.get("file") not in before:
                raise KeyError("no such file")
            self.store.drop_pages(ident, [spec["file"]])
            return self._files_changed(ident)

    def _files_changed(self, ident: str) -> dict:
        doc = self._source(ident)
        if doc.get("script"):                           # it goes over all files, when the uploads are through
            self._ask(ident)
            return self.summary(doc)
        return self.summary(self._close(ident, {}))

    # -- the checks --
    def _run(self) -> None:
        """Begins what is due, each in a thread of its own."""
        while not self.closed.is_set():
            ident = self._due()
            if ident is None:
                self.wake.wait(TICK_S)
                self.wake.clear()
                continue
            doing = self._begin(ident)                  # here: until then it is due
            doing["thread"] = threading.Thread(target=self.refresh, args=(ident, self.auto, doing), name=f"knowledge-{ident}", daemon=True)
            doing["thread"].start()

    def _begin(self, ident: str) -> dict:
        doing = self.doing[ident] = {"done": 0, "total": 0, "cancel": threading.Event(), "script": bool((self.store.get(ident) or {}).get("script"))}
        return doing

    def _free(self, doc: dict) -> bool:
        """Whether it can be checked beside those that are. Of sources with a script one at a time: its blocks take the cores, or the engine."""
        running = list(self.doing.values())
        return len(running) < SOURCES_AT_ONCE and doc["id"] not in self.doing and not (doc.get("script") and any(d["script"] for d in running))

    def _due(self) -> str | None:
        """The source whose check can begin now: what was asked for first."""
        for ident in list(self.asked):
            if (doc := self.store.get(ident)) is None or self._free(doc):
                with contextlib.suppress(ValueError):   # stopped meanwhile
                    self.asked.remove(ident)
                    if doc is not None:
                        self.auto = False
                        return ident
        self.auto = True
        due = [(at, d["id"]) for d in self.store.sources() if self._free(d) and (at := self._next(d)) is not None and at <= self.clock() and not (self._asks(d) and self.writer.why_not(False))]
        return min(due)[1] if due else None

    def _held_up(self) -> bool:
        """Whether something that the owner asked for waits for the end of a check."""
        return any(not self._free(doc) for ident in list(self.asked) if (doc := self.store.get(ident)))

    def _asks(self, doc: dict) -> bool:
        """Whether its script asks a model here: reading it is then the engine's work too."""
        return self.writer is not None and blocks.asks(doc.get("script"))

    def _gone(self, doc: dict) -> bool:
        """Whether the source was deleted since its check began, also when a new one has its name."""
        now = self.store.get(doc["id"])
        return now is None or now["created"] != doc["created"]

    def _failed(self, doc: dict, why: str, limit: dict | None = None) -> None:
        with self.lock:
            if not self._gone(doc):
                self.store.update(doc["id"], checks=[{"at": self.clock(), "ok": False, "error": why, **({"limit": limit} if limit else {})}, *self.store.get(doc["id"])["checks"]][:CHECKS_KEPT])

    @staticmethod
    def _read(reply) -> dict:
        kind = pg.kind_of(reply.url, reply.type, reply.body)
        return pg.extract(kind, reply.body if kind == "pdf" else reply.text().encode(), reply.url)

    @staticmethod
    def _scope(found: ls.Listing) -> tuple[str, str]:
        return found.entries[0].url.split("/")[2], found.crawl

    def _subject(self, web, link: str, found: ls.Listing, first) -> str:
        """What the learning text calls the product, until the owner says otherwise."""
        if found.kind == "github":
            title = ls.readme_title(web, link, found.commit)
        elif not (title := found.title) and first is not None:
            try:
                title = self._read(first)["title"]
            except pg.Unreadable:
                title = ""
        return ls.subject_of(title, link.split("/")[2])

    def _keep(self, ident: str, page: dict, got: dict) -> None:
        self.store.put_page(ident, {**page, "title": got["title"] or page.get("title") or "", "sha": self.store.put_text(ident, got["text"]), "chars": len(got["text"]),
                                    "links": got["links"] if page.get("follow") else [], "fetched": self.clock(), "error": None})

    def refresh(self, ident: str, auto: bool = False, doing: dict | None = None) -> dict | None:
        """Read the source again. What cannot be read keeps its last text; a check that finds no page at all changes nothing. `auto`: nobody asked for it, so a script
        that asks a model ends when the server may not prepare data any more or the owner wants something read; the answers it had are kept for its next turn."""
        doing, web, began = doing or self._begin(ident), None, time.monotonic()
        cancel, ended = doing["cancel"], lambda: False
        try:
            if (doc := self.store.get(ident)) is None:
                return None
            if auto and self._asks(doc):
                ended = lambda: bool(self._held_up() or self.writer.train.runner.why_not_prepare())
            doing["stopped"] = lambda: cancel.is_set() or ended()
            if blocks.asks(doc.get("script")) and (why := ds.refused(doc)):
                raise DataError(f"its script asks a model, and {why}: take the script away")
            if doc.get("dataset"):
                return self._refresh_dataset(doc, doing, began)
            if doc["kind"] == "upload":                                 # only its script has something to do
                made = self._prepared(doc, doing)
                with self.lock:
                    return self._close(ident, {"seconds": round(time.monotonic() - began, 1)}, **made) if not self._gone(doc) else None
            web = self.web(seconds=CHECK_S, cancel=cancel)
            found, first = ls.look(web, doc["link"], doc["commit"] if doc["pages"] else None)
            before = self.store.pages(ident)
            if found.kind == "github" and not found.entries:            # the same commit
                made = self._prepared(doc, doing)
                with self.lock:
                    return self._close(ident, {"seconds": round(time.monotonic() - began, 1)}, **made) if not self._gone(doc) else None
            facts = self._fetch(ident, web, found, first, before, doing)
            made = self._prepared(doc, doing)
            facts["seconds"] = round(time.monotonic() - began, 1)
            subject = doc.get("subject") or self._subject(web, doc["link"], found, first)
            with self.lock:
                if self._gone(doc):
                    return None
                title = found.title if not doc["named"] else None
                more = f"{found.found:,} pages were found and the first {len(found.entries):,} are read: link to a part of it for the rest" if found.found > len(found.entries) else ""
                self.store.update(ident, subject=doc.get("subject") or subject, how=found.how, licence=found.licence or facts.pop("licence", None) or doc["licence"], commit=found.commit, note=more,
                                  **({"name": title[:NAME_MAX]} if title else {}))
                return self._close(ident, facts, **made)
        except (WebError, DataError) as exc:
            if cancel.is_set() or not ended():
                self._failed(doc, str(exc), getattr(exc, "limit", None))
        except Exception as exc:                        # one bad source must not end the others' updates
            print(f"[server] knowledge: {ident}: {type(exc).__name__}: {str(exc)[:160]}", flush=True)
            self._failed(doc, "the check ended with an error of this server; its log says which")
        finally:
            cancel.set()                                # for the pages that are still asked for
            if web is not None:
                web.close()
            self.doing.pop(ident, None)                 # after its check is kept: until then it is due
            self.wake.set()
        return None

    def _refresh_dataset(self, doc: dict, doing: dict, began: float) -> dict | None:
        """The rows of a dataset, read anew only when it has another commit."""
        ident, want, script = doc["id"], doc["dataset"], doc.get("script")
        now = ds.resolve(want)
        with self.lock:
            if self._gone(doc):
                return None
            want = {**want, **now["of"]}
            self.store.update(ident, dataset=want)
        if want["refused"]:
            raise DataError(want["refused"])
        if doc["version"] and doc["commit"] == now["commit"] and (doc.get("prepared") or {}).get("sha") == (script or {}).get("sha"):
            return self._close(ident, {"seconds": round(time.monotonic() - began, 1)})
        want, pages, told = ds.read(want, now["commit"], self.store.root, self.python, doing["stopped"], lambda n: doing.update(done=n, total=max(n, want["rows"])), self.scripts.lent(script, self.script_folder({"source": ident})))
        with self.lock:
            if self._gone(doc):
                return None
            before = self.store.pages(ident)
            for at, page in enumerate(pages, 1):
                self._keep(ident, {"key": page["key"], "url": None, "show": None, "at": at}, {**page, "links": []})
            self.store.drop_pages(ident, before.keys() - {p["key"] for p in pages})
            self.store.update(ident, dataset=want, prepared=told and self._told(told, pages, {"dataset": want}), commit=now["commit"], licence=now["licence"], how=f"the dataset {want['repo']} on Hugging Face")
            return self._close(ident, {"seconds": round(time.monotonic() - began, 1)})

    def _page(self, web, get, entry: ls.Entry, old: dict | None, first) -> tuple:
        """(the site's answer, what its page says) for one page that is asked for only when it may have changed; (None, None) when it did not."""
        if old and old["sha"] and entry.tag and entry.tag == old["tag"]:
            return None, None
        asks = {"If-None-Match": old["etag"]} if old and old["sha"] and old["etag"] else \
            {"If-Modified-Since": old["modified"]} if old and old["sha"] and old["modified"] else {}
        reply = first if first is not None and entry.url == first.url else None
        for _ in range(TRIES):
            if reply is None or reply.status in BUSY:       # its next turn is after the rest that the site wants (web.py)
                reply = get(entry.url, {"Accept": ls.PAGE_TYPES, **asks})
        return reply, self._read(reply) if reply.status == 200 else None

    @staticmethod
    def _aside(work, *args) -> futures.Future:
        """`work` in a thread of its own, which nobody has to wait for."""
        out = futures.Future()

        def run():
            try:
                out.set_result(work(*args))
            except BaseException as exc:
                out.set_exception(exc)
        threading.Thread(target=run, name="knowledge-page", daemon=True).start()
        return out

    def _fetch(self, ident: str, web, found: ls.Listing, first, before: dict, doing: dict) -> dict:
        """Every page of the list. {"failed", "gone", "licence"}. Up to `PAGES_AHEAD` are read at the same time and kept in the order of the list, so it ends as if one were read after the other."""
        todo, seen, chars, reading = deque(found.entries), {e.key for e in found.entries}, 0, deque()
        failed, licence, at, limit = [], None, 0, ls.CRAWL_MAX if found.crawl else ls.PAGES_MAX
        gone, get = set(), functools.partial(github.raw, web) if found.kind == "github" else web.get
        while True:
            while todo and len(reading) < PAGES_AHEAD and at + len(reading) < limit and chars <= SOURCE_CHARS:
                entry = todo.popleft()
                reading.append((entry, self._aside(self._page, web, get, entry, before.get(entry.key), first)))
            if not reading and (not todo or at >= limit):
                break
            doing.update(done=at, total=min(limit, at + len(reading) + len(todo)))
            entry, page_read = reading.popleft() if reading else (todo.popleft(), None)
            while page_read and not web.cancel.is_set() and not page_read.done():
                futures.wait([page_read], 0.2)
            at += 1
            old = before.get(entry.key)
            page = {"key": entry.key, "url": entry.url, "show": entry.show, "title": entry.title, "tag": entry.tag, "at": at, "follow": bool(found.crawl)}
            links = (old or {}).get("links") or []
            fresh = None
            with self.lock:                                     # a source that was stopped, or deleted, gets nothing more
                if web.cancel.is_set():
                    raise WebError("stopped; the next check goes on from here")
                try:
                    if chars > SOURCE_CHARS:
                        raise pg.Unreadable("the source is full: link to a part of it")
                    reply, got = page_read.result()
                    if reply is None:
                        self.store.put_page(ident, {**old, "url": entry.url, "show": entry.show, "at": at, "error": None})
                    elif reply.status == 304:
                        self.store.put_page(ident, {**old, "url": entry.url, "tag": entry.tag, "at": at, "error": None})
                    elif reply.status in (404, 410):
                        gone.add(entry.key)
                        continue
                    elif reply.status != 200:
                        raise WebError(f"the site answered {reply.status}", reply.status)
                    else:
                        links, licence = got["links"], licence or got["licence"]
                        self._keep(ident, {**page, "etag": reply.headers.get("etag"), "modified": reply.headers.get("last-modified")}, got)
                        chars += len(got["text"])
                        fresh = (got["title"] or page["title"] or "", got["text"])
                except github.Limited:                          # the commit is not read to its end: the next check goes on
                    raise
                except (WebError, pg.Unreadable) as exc:
                    failed.append(entry.key)
                    self.store.put_page(ident, {**(old or page), "url": entry.url, "at": at, "error": str(exc)[:200]})
            if fresh and not doing["script"]:                   # (a script makes other texts of them)
                self.index.expect(ident, entry.key, *fresh)
            for url in links if found.crawl else ():
                key = ls.page_key(url)
                if key and key not in seen and ls.inside(url, *self._scope(found)):
                    seen.add(key)
                    todo.append(ls.Entry(key, url.split("#")[0].split("?")[0]))
        if len(failed) + len(gone) >= at:
            why = next((p["error"] for p in self.store.pages(ident).values() if p["error"]), "the pages are gone")
            raise WebError(f"no page could be read: {why}")
        self.store.drop_pages(ident, [k for k in before if k not in seen or k in gone])
        return {"failed": len(failed), "licence": licence}

    def _close(self, ident: str, facts: dict, made: list[dict] | None = None, **fields) -> dict:
        """The check is over: a new version when a text came, went or changed. `made`: the pages of the script; then `fields` has "prepared"."""
        if fields:
            self.store.update(ident, **fields)
        now, doc = self.store.pages(ident), self._source(ident)
        if fields.get("prepared"):
            now = {p["key"]: {"title": p["title"], "sha": self.store.put_text(ident, p["text"]), "chars": len(p["text"]), "show": p.get("url"), "url": None} for p in made} if made is not None else \
                {k: {**p, "show": None} for k, p in self._last(doc).items()}
        held = lambda pages: {line: "" for p in pages.values() for line in ds.lines(self.store.text(ident, p["sha"]))} if ds.is_rows(doc) else {k: p["sha"] for k, p in pages.items()}     # what is counted: rows of a table, else pages
        has = held({k: p for k, p in now.items() if p["sha"]})
        # against the last version, not the pages before this check: a stopped check may have left newer ones
        was = held((self.store.version(ident, doc["version"]) or {}).get("pages", {})) if doc["version"] else {}
        diff = {"new": len(has.keys() - was.keys()), "changed": sum(has[k] != was[k] for k in has.keys() & was.keys()), "removed": len(was.keys() - has.keys())}
        check = {"at": self.clock(), "ok": True, **diff, "failed": facts.get("failed", 0), "seconds": facts.get("seconds")}
        fields = {"pages": len(has), "chars": sum(p["chars"] or 0 for p in now.values() if p["sha"]), "checks": [check, *doc["checks"]][:CHECKS_KEPT]}
        if any(diff.values()):
            v = doc["version"] + 1
            self.store.write_version(ident, v, now, commit=doc["commit"], **diff)
            entry = {"v": v, "at": self.clock(), "pages": len(has), "commit": doc["commit"], **diff}
            fields.update(version=v, changed=entry["at"], versions=[entry, *doc["versions"]][:10])
            if v == 1:
                fields.update(self._learns({**doc, "version": v}))
        try:
            return self.store.update(ident, **fields)
        finally:
            self.index.wake.set()
