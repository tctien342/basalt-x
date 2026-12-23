"""Writes the learning text of the sources (serve/knowledge/corpus.py) with the model that serves here, beside its owner: a request drops
the calls in progress, and they are made again when the engine is idle. One source at a time, AT_ONCE calls side by side: first the facts of its
pages, then their wordings, a few facts a call. What is finished is kept by the page text's checksum, so an interrupted run goes on and a new version of a source writes its new pages only."""
from __future__ import annotations

import re
import threading
import time
from collections import deque

from serve.knowledge import corpus as cp
from serve.knowledge.models import HERE, ROLES, Away, Models, Unusable
from serve.train.manager import Conflict
from serve.train.runner import Cancelled
from serve.train.store import Invalid

FACTS = (10, 5000)
FACTS_DEFAULT = 300                 # published work on this table stops here
RETRY_S = 3600.0                    # by night, after a failure
TICK_S = 5.0
AT_ONCE = 3                         # calls side by side of the engine: it has four places, one stays the owner's
AWAY_S = 30.0                       # until an endpoint that did not answer is asked again
SUBJECT_MAX = 60
BUSY = "the learning text of a source is being written"


class Stopped(Exception):
    pass


def messages(prompt: str | list[dict]) -> list[dict]:
    return [{"role": "user", "content": prompt}] if isinstance(prompt, str) else prompt


class Writer:
    """`train`: the TrainCenter, for its caller, its rules for an idle engine and its night window."""

    def __init__(self, store, train, clock=time.time):
        self.store, self.train, self.clock = store, train, clock
        self.models = Models(store.root)            # who writes and who checks
        self.asked: deque[str] = deque()
        self.doing: dict | None = None              # {"id", "step", "done", "total", "facts", "asap", "why", "stop", "calls", "outside", "places", "models"}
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
            with self.train.runner.lock:
                for call in [*doing["calls"], *doing["outside"]]:
                    call.set()

    # -- the operator's verbs --
    @staticmethod
    def checked(spec: dict) -> dict:
        errors = {} if set(spec) <= {"languages", "facts", "night", "subject"} else {"body": "languages, facts, night, subject"}
        subject = spec.get("subject")
        if not isinstance(subject, str) or not 1 <= len(subject.strip()) <= SUBJECT_MAX or not re.search(r"\w", subject) or re.search(r"[/\\\n]", subject):
            errors["subject"] = f"the name people use for it, at most {SUBJECT_MAX} characters and no path"
        languages, facts, night = spec.get("languages"), spec.get("facts", FACTS_DEFAULT), spec.get("night", True)
        if not isinstance(languages, list) or not languages or any(not isinstance(x, str) or x not in cp.LANGUAGES for x in languages) or len(set(languages)) != len(languages):
            errors["languages"] = f"one or more of {', '.join(cp.LANGUAGES)}"
        if type(facts) is not int or not FACTS[0] <= facts <= FACTS[1]:
            errors["facts"] = f"{FACTS[0]}-{FACTS[1]}"
        if type(night) is not bool:
            errors["night"] = "true or false"
        if errors:
            raise Invalid(errors)
        return {"languages": languages, "facts": facts, "night": night, "subject": subject.strip()}

    def ask(self, doc: dict, spec: dict) -> None:
        """The owner's click: begin as soon as no request runs, whatever the hour."""
        got = self.checked({"subject": (doc.get("learn") or {}).get("subject") or doc.get("subject"), **spec})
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
            return {k: doing[k] for k in ("step", "done", "total", "facts", "why")}
        return {"step": "facts", "done": 0, "total": 0, "facts": 0, "why": "waiting for its turn"} if doc["id"] in self.asked else None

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

    def _why_not(self, asap: bool, own: bool = False) -> str | None:
        runner = self.train.runner
        if not asap and not runner.window_open():
            return "the night window is over"
        if (job := self.train.store.current()) is not None:
            return f"the training job {job['name']} is at work"
        return runner.why_waits({"asap": asap, "stage": "train", "mode": "now" if asap else "night"}, own)

    # -- one source --
    def _ask(self, role: str):
        """`ask` of corpus.py for a role: the engine's or the endpoint's that the owner chose for it when the writing began."""
        e = self.doing["models"][role]
        return self._call if e is None else lambda *a: self._outside(role, e, *a)

    def _outside(self, role: str, e, prompt: str | list[dict], schema: dict, temperature: float, max_tokens: int) -> str:
        """One answer of an endpoint. It costs the engine nothing, so it goes on beside the owner's requests; while the endpoint is away the
        job waits and says so, and no other model takes over."""
        doing = self.doing
        while True:
            if doing["stop"].is_set():
                raise Stopped("stopped")
            if not doing["asap"] and not self.train.runner.window_open():
                raise Stopped("the night window is over")
            cancel = threading.Event()
            with self.train.runner.lock:
                doing["outside"].add(cancel)
            try:
                with doing["places"][role]:
                    got = e(messages(prompt), cancel, max_tokens=max_tokens, temperature=temperature, schema=schema)
                if doing["away"].pop(role, None):
                    doing["why"] = ""
                return got["content"]
            except Away as exc:
                doing["away"][role] = True
                doing["why"] = f"the {role} is away, asked again every {AWAY_S:.0f} s: {exc}"
            except Unusable as exc:                 # corpus.py asks once more, then goes on without this piece
                doing["cut"].append(str(exc))
                return ""
            except Cancelled:
                continue                            # only a stop cancels these
            finally:
                with self.train.runner.lock:
                    doing["outside"].discard(cancel)
            doing["stop"].wait(AWAY_S)

    def _call(self, prompt: str | list[dict], schema: dict, temperature: float, max_tokens: int) -> str:
        """One answer of the engine here, from any thread, AT_ONCE at a time: asked again when a request of the owner dropped it."""
        with self.doing["places"][HERE]:
            return self._engine(prompt, schema, temperature, max_tokens)

    def _engine(self, prompt: str | list[dict], schema: dict, temperature: float, max_tokens: int) -> str:
        doing, runner = self.doing, self.train.runner
        while True:
            cancel = threading.Event()
            with runner.call(cancel):                   # from here on a request of the owner sets it
                with runner.lock:                       # the queue starts no job between this look and the call
                    why = self._why_not(doing["asap"], own=bool(doing["calls"]))
                    runner.guest = None if why else BUSY
                    if not why:
                        doing["calls"].add(cancel)
                if why or not doing["away"]:
                    doing["why"] = why or ""
                try:
                    if doing["stop"].is_set() or (why and not doing["asap"] and not runner.window_open()):
                        raise Stopped(why or "stopped")
                    if not why:
                        got = self.train.call(self.train.writer_alias(), messages(prompt), cancel, max_tokens=max_tokens, temperature=temperature, schema=schema)
                        return got.get("content") or ""
                except Cancelled:
                    why = "a request is running"
                finally:
                    with runner.lock:
                        doing["calls"].discard(cancel)
            doing["stop"].wait(1.0)

    def _side_by_side(self, work, jobs) -> None:
        """`work(job)` for each of `jobs`, as many at a time as the busier of the two models takes. The first error ends the others' calls and is raised."""
        doing, jobs, lock, errors = self.doing, iter(jobs), threading.Lock(), []

        def run():
            while not errors:
                with lock:
                    job = next(jobs, None)
                if job is None:
                    return
                try:
                    work(job)
                except Exception as exc:
                    errors.append(exc)
                    self._halt()
        threads = [threading.Thread(target=run, name=f"knowledge-writer-{n}", daemon=True) for n in range(max(e.calls if e else AT_ONCE for e in doing["models"].values()))]
        for t in threads:
            t.start()
        for t in threads:
            t.join()
        if errors:
            raise next((e for e in errors if not isinstance(e, Stopped)), errors[0])
        if doing["stop"].is_set():
            raise Stopped("stopped")

    def _begun(self, ident: str) -> None:
        if ident in self.asked:
            self.asked.remove(ident)

    def _pages(self, ident: str, v: int) -> list[dict]:
        """The pages of a version, each text once. Those that say what has changed come first: there the model is most likely out of date,
        and with fewer facts than pages the last ones are not read."""
        pages = list({p["sha"]: p for p in (self.store.version(ident, v) or {}).get("pages", {}).values()}.values())
        return sorted(pages, key=lambda p: cp.changes(self.store.text(ident, p["sha"])) == 0)

    def write(self, ident: str, asap: bool) -> None:
        doc = self.store.get(ident)
        if doc is None or not doc.get("learn"):
            self._begun(ident)
            return
        learn, v = doc["learn"], doc["version"]
        pages = self._pages(ident, v)
        count, began, model = cp.quota(learn["facts"], max(1, len(pages))), time.monotonic(), self.train.writer_alias()
        chosen_models = {role: self.models.of(role) for role in ROLES}
        by = {role: {"model": e.model, "at": e.name} if e else {"model": model, "at": HERE} for role, e in chosen_models.items()}
        doing = self.doing = {"id": ident, "step": "facts", "done": 0, "total": len(pages), "facts": 0, "asap": asap, "why": "", "stop": threading.Event(), "calls": set(), "outside": set(), "away": {}, "cut": [],
                              "models": chosen_models, "places": {HERE: threading.Semaphore(AT_ONCE), **{role: threading.Semaphore(e.calls) for role, e in chosen_models.items() if e}}}
        self._begun(ident)                          # only now: it is never shown as neither waiting nor written
        lock, kept = threading.Lock(), {}           # {sha: what is kept of the page}, in the order of the pages at the end

        # one model for both: the second look goes on in its conversation; two: the checker reads the page itself
        write, check = self._ask("writer"), None if by["writer"] == by["checker"] else self._ask("checker")

        def read(page: dict) -> None:
            got = self.store.facts(ident, page["sha"])
            if got is None or got["asked"] < count or got["subject"] != learn["subject"]:
                facts, dropped = cp.facts_of(write, learn["subject"], page["title"], self.store.text(ident, page["sha"]), count, check)
                got = {"asked": count, "subject": learn["subject"], "dropped": dropped, "facts": [{**f, "by": {**by, "date": self.clock()}, "forms": {}} for f in facts], "pairs": {}}
                self.store.put_facts(ident, page["sha"], got)
            with lock:
                kept[page["sha"]] = got
                doing["done"] += 1
                doing["facts"] += len(cp.taken(got, count))

        def word(job: tuple) -> None:
            lang, some = job                        # [(sha, number of the fact on its page)]
            facts = [{**kept[sha]["facts"][i], "page": sha} for sha, i in some]
            order = list(dict.fromkeys(sha for sha, _ in some))
            forms, both = cp.wordings(write, learn["subject"], [{**f, "page": order.index(f["page"]) + 1} for f in facts], lang, check)
            for f, got in zip(facts, forms):
                if got:
                    got["by"] = {**by, "date": self.clock()}
                if got and f["old"]:
                    got["before"] = cp.before(self._call, got["questions"][-1], got["answer"], f["old"])
            with lock:
                for (sha, i), got in zip(some, forms):
                    kept[sha]["facts"][i]["forms"][lang] = got
                for p in both:
                    kept[some[p["facts"][0]][0]]["pairs"].setdefault(lang, []).append({"question": p["question"], "facts": [some[n][1] for n in p["facts"]]})
                for sha in order:
                    self.store.put_facts(ident, sha, kept[sha])
                doing["done"] += len(some)
        try:
            self._side_by_side(read, (p for p in pages if doing["facts"] < learn["facts"]))
            chosen = [(p["sha"], i) for p in pages if p["sha"] in kept for i in cp.taken(kept[p["sha"]], count)][:learn["facts"]]
            jobs = []
            for lang in learn["languages"]:
                todo = [(sha, i) for sha, i in chosen if lang not in kept[sha]["facts"][i]["forms"]]
                jobs += [(lang, todo[at:at + cp.TOGETHER]) for at in range(0, len(todo), cp.TOGETHER)]
            read_pages, total = doing["done"], len(chosen) * len(learn["languages"])
            doing.update(step="wordings", total=total, done=total - sum(len(some) for _, some in jobs))
            self._side_by_side(word, jobs)
            train, test, used = self.corpus(ident, v)
            kinds = {k: sum(t["kind"] == k for t in test) for k in ("wording", "update", "sentence", "free", "two")}
            self.store.update(ident, learnt={"v": v, "at": self.clock(), "facts": used, "pages": read_pages, "of": len(pages), "rows": len(train), "test": kinds, "languages": learn["languages"],
                                             "subject": learn["subject"], "by": by, "cut": {"replies": len(doing["cut"]), "last": doing["cut"][-1]} if doing["cut"] else None, "seconds": round(time.monotonic() - began, 1), "error": None if used else "the model found no fact that its page bears out"})
        except Stopped:
            pass                                    # what is written stays; the next run goes on from there
        finally:
            self.train.runner.guest = None
            self.doing = None

    def corpus(self, ident: str, v: int) -> tuple[list[dict], list[dict], int]:
        """(training rows, test questions, facts) of version `v` as its source's settings say; what is not written yet is left out."""
        doc, train, test, used = self.store.get(ident), [], [], 0
        pages = self._pages(ident, v)
        learn = doc["learn"]
        count = cp.quota(learn["facts"], max(1, len(pages)))
        for page in pages:
            kept = self.store.facts(ident, page["sha"])
            if kept is None or kept["subject"] != learn["subject"] or used >= learn["facts"]:
                continue
            a, b, n = cp.rows(kept, page["sha"][:12], learn["languages"], count, learn["facts"] - used)
            train, test, used = train + a, test + b, used + n
        return train, cp.unseen(train, test), used
