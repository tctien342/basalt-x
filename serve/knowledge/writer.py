"""Writes the learning text of the sources (serve/knowledge/corpus.py) with the model that serves here, beside its owner: a request drops
the call in progress, and it is made again when the engine is idle. One source at a time, a page at a time; a finished page is kept
by its text's checksum, so an interrupted run goes on and a new version of a source writes its new pages only."""
from __future__ import annotations

import json
import threading
import time
from collections import deque

from serve.knowledge import corpus as cp
from serve.train.manager import Conflict
from serve.train.runner import Cancelled
from serve.train.store import Invalid

FACTS = (10, 5000)
FACTS_DEFAULT = 300                 # published work on this table stops here
RETRY_S = 3600.0                    # by night, after a failure
TICK_S = 5.0
BUSY = "the learning text of a source is being written"


class Stopped(Exception):
    pass


class Writer:
    """`train`: the TrainCenter, for its caller, its rules for an idle engine and its night window."""

    def __init__(self, store, train, clock=time.time):
        self.store, self.train, self.clock = store, train, clock
        self.asked: deque[str] = deque()
        self.doing: dict | None = None              # {"id", "done", "total", "facts", "asap", "why", "stop", "call"}
        self.wake, self.closed = threading.Event(), threading.Event()
        self.thread = threading.Thread(target=self._run, name="knowledge-writer", daemon=True)

    def start(self) -> None:
        self.thread.start()

    def close(self) -> None:
        self.closed.set()
        self.wake.set()
        self._halt()
        if self.thread.is_alive():
            self.thread.join(10)

    def _halt(self) -> None:
        if doing := self.doing:
            doing["stop"].set()
            if call := doing["call"]:
                call.set()

    # -- the operator's verbs --
    @staticmethod
    def checked(spec: dict) -> dict:
        errors = {} if set(spec) <= {"languages", "facts", "night"} else {"body": "languages, facts, night"}
        languages, facts, night = spec.get("languages"), spec.get("facts", FACTS_DEFAULT), spec.get("night", True)
        if not isinstance(languages, list) or not languages or any(not isinstance(x, str) or x not in cp.LANGUAGES for x in languages) or len(set(languages)) != len(languages):
            errors["languages"] = f"one or more of {', '.join(cp.LANGUAGES)}"
        if type(facts) is not int or not FACTS[0] <= facts <= FACTS[1]:
            errors["facts"] = f"{FACTS[0]}-{FACTS[1]}"
        if type(night) is not bool:
            errors["night"] = "true or false"
        if errors:
            raise Invalid(errors)
        return {"languages": languages, "facts": facts, "night": night}

    def ask(self, doc: dict, spec: dict) -> None:
        """The owner's click: begin as soon as no request runs, whatever the hour."""
        got = self.checked(spec)
        if not doc["version"]:
            raise Conflict("nothing has been read of this source yet")
        if self.doing and self.doing["id"] == doc["id"]:
            raise Conflict("it is being written: stop it first")
        self.store.update(doc["id"], learn=got)
        if doc["id"] not in self.asked:
            self.asked.append(doc["id"])
        self.wake.set()

    def stop(self, ident: str) -> None:
        self._begun(ident)
        if (doing := self.doing) and doing["id"] == ident:
            self._halt()

    def state(self, doc: dict) -> dict | None:
        """What it does with this source now, None when nothing."""
        doing = self.doing
        if doing and doing["id"] == doc["id"]:
            return {k: doing[k] for k in ("done", "total", "facts", "why")}
        return {"done": 0, "total": 0, "facts": 0, "why": "waiting for its turn"} if doc["id"] in self.asked else None

    # -- whose turn --
    def _run(self) -> None:
        while not self.closed.is_set():
            ident, asap = (self.asked[0], True) if self.asked else (self._due(), False)
            if ident is None:
                self.wake.wait(TICK_S)
                self.wake.clear()
                continue
            try:
                self.write(ident, asap)
            except Exception as exc:                # one bad source must not end the others' turns
                print(f"[server] knowledge: {ident}: writing: {type(exc).__name__}: {str(exc)[:160]}", flush=True)
                self.store.update(ident, learnt={**((self.store.get(ident) or {}).get("learnt") or {}), "error": str(exc)[:300], "tried": self.clock()})

    def _due(self) -> str | None:
        """By night: a source whose newest version has no learning text yet."""
        if not self.train.runner.window_open():
            return None
        for doc in self.store.sources():
            learn, had = doc.get("learn"), doc.get("learnt") or {}
            if learn and learn["night"] and doc["version"] and had.get("v") != doc["version"] and self.clock() - (had.get("tried") or 0) >= RETRY_S and self._why_not(False) is None:
                return doc["id"]
        return None

    def _why_not(self, asap: bool) -> str | None:
        runner = self.train.runner
        if not asap and not runner.window_open():
            return "the night window is over"
        if (job := self.train.store.current()) is not None:
            return f"the training job {job['name']} is at work"
        return runner.why_waits({"asap": asap, "stage": "train", "mode": "now" if asap else "night"})

    # -- one source --
    def _call(self, prompt: str, schema: dict, temperature: float, max_tokens: int) -> str:
        doing, runner = self.doing, self.train.runner
        while True:
            with runner.lock:                       # the queue starts no job between this look and the call
                why = self._why_not(doing["asap"])
                runner.guest = None if why else BUSY
            doing["why"] = why or ""
            if doing["stop"].is_set() or (why and not doing["asap"] and not runner.window_open()):
                raise Stopped(why or "stopped")
            if why:
                doing["stop"].wait(1.0)
                continue
            cancel = doing["call"] = threading.Event()
            if doing["stop"].is_set():
                raise Stopped("stopped")
            try:
                got = self.train.call(self.train.writer_alias(), [{"role": "user", "content": prompt}], cancel, max_tokens=max_tokens, temperature=temperature, schema=schema)
                return got.get("content") or ""
            except Cancelled:
                continue
            finally:
                doing["call"] = None

    def _begun(self, ident: str) -> None:
        if ident in self.asked:
            self.asked.remove(ident)

    def write(self, ident: str, asap: bool) -> None:
        doc = self.store.get(ident)
        if doc is None or not doc.get("learn"):
            self._begun(ident)
            return
        learn, v = doc["learn"], doc["version"]
        pages = (self.store.version(ident, v) or {}).get("pages", {})
        count, began, model = cp.quota(learn["facts"], max(1, len(pages))), time.monotonic(), self.train.writer_alias()
        doing = self.doing = {"id": ident, "done": 0, "total": len(pages), "facts": 0, "asap": asap, "why": "", "stop": threading.Event(), "call": None}
        self._begun(ident)                          # only now: it is never shown as neither waiting nor written
        try:
            for page in pages.values():
                if doing["facts"] >= learn["facts"]:
                    break
                kept = self._page(ident, doc["name"], page, count, learn["languages"], model)
                doing["facts"] += cp.rows(kept, "", learn["languages"], count)[2]
                doing["done"] += 1
            train, test, used = self.corpus(ident, v)
            kinds = {k: sum(t["kind"] == k for t in test) for k in ("wording", "sentence", "free", "two")}
            self.store.update(ident, learnt={"v": v, "at": self.clock(), "facts": used, "pages": doing["done"], "of": len(pages), "rows": len(train), "test": kinds, "languages": learn["languages"],
                                             "model": model, "seconds": round(time.monotonic() - began, 1), "error": None if used else "the model found no fact that its page bears out"})
        except Stopped:
            pass                                    # what is written stays; the next run goes on from there
        finally:
            self.train.runner.guest = None
            self.doing = None

    def _page(self, ident: str, source: str, page: dict, count: int, languages: list[str], model: str) -> dict:
        kept = self.store.facts(ident, page["sha"])
        if kept is None or kept["asked"] < count:
            facts, dropped = cp.facts_of(self._call, source, page["title"], self.store.text(ident, page["sha"]), count)
            kept = {"asked": count, "model": model, "dropped": dropped, "facts": [{**f, "forms": {}} for f in facts], "pairs": {}}
        for lang in languages:
            if lang not in kept["pairs"]:
                for f, forms in zip(kept["facts"], cp.wordings(self._call, kept["facts"], lang)):
                    f["forms"][lang] = forms
                kept["pairs"][lang] = cp.pairs(self._call, kept["facts"], lang)
        self.store.put_facts(ident, page["sha"], kept)
        return kept

    def corpus(self, ident: str, v: int) -> tuple[list[dict], list[dict], int]:
        """(training rows, test questions, facts) of version `v` as its source's settings say; what is not written yet is left out."""
        doc, train, test, used, seen = self.store.get(ident), [], [], 0, set()
        pages = (self.store.version(ident, v) or {}).get("pages", {})
        learn = doc["learn"]
        count = cp.quota(learn["facts"], max(1, len(pages)))
        for page in pages.values():
            kept = self.store.facts(ident, page["sha"])
            if kept is None or page["sha"] in seen or used >= learn["facts"]:
                continue
            seen.add(page["sha"])
            a, b, n = cp.rows(kept, page["sha"][:12], learn["languages"], min(count, learn["facts"] - used))
            train, test, used = train + a, test + b, used + n
        return train, cp.unseen(train, test), used
