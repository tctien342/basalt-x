"""Writes the learning text of the sources (serve/knowledge/corpus.py) with the model that serves here, beside its owner: a request drops
the calls in progress, and they are made again when the engine is idle. One source at a time. The writer
picks candidates from every section; the engine sorts them, in one conversation that first asks it for them without the page: what it knows, and what is not worth learning; from the rest `corpus.choose` takes the best; the checker compares these with their
sections, and what falls out is replaced by the next best; then come the wordings. What is finished is kept by the page text's checksum, so an interrupted run goes on, and of a page that changed
only the changed lines are read again: a fact goes with its line."""
from __future__ import annotations

import json
import math
import re
import threading
import time
from collections import deque
from contextlib import closing

from serve import blocks
from serve.knowledge import corpus as cp
from serve.knowledge import dataset as ds
from serve.helper import HERE, Away, Endpoint, Helper, Unusable
from serve.knowledge.store import VERSIONS_KEPT
from serve.knowledge import factblocks as fb
from serve.prepare import ScriptError
from serve.train.manager import Conflict
from serve.background import PAUSED
from serve.train.runner import AT_ONCE, PREPARE_S, Cancelled
from serve.train.store import Invalid

FACTS = (10, 5000)
ROLES = ("reader", "writer", "checker")      # who lists the facts, who puts them into words, who compares
CAPACITY = 300                      # facts in one pack: as far as published work on this table goes (100 to 300); to be replaced by what is measured here
WORDINGS = (3, 10)                  # different questions trained for a fact
WORDINGS_DEFAULT = 8
TRAINED = ["en"]                    # the model thinks in English whatever it is asked in: that is what a pack is taught in
RETRY_S = 3600.0                    # by itself, after a failure
SETTLED_S = 60.0                    # ... and after a change: more files may come, or another choice of the owner
TICK_S = 5.0
ABOUT = 1500                        # characters of its section that go with a fact when its questions are written
POOL = 3                            # so many conversations full of facts lie ready before one is sorted while pages are still read
AWAY_S = 30.0                       # until an endpoint that did not answer is asked again
SUBJECT_MAX = 60
NAME_TOKENS = 3                     # a pack finds a fact by the last three tokens up to the end of its name: a shorter one is another row with every word before it
COMMON = (20, 0.1)                  # a name in more sections than these, and in more than this share of them, would wake the pack at most questions
MUTE = "no questions could be written for it that can be used: the next writing tries once more"
STALE = "the blocks behind the facts changed after its learning text was written: write the learning text again first"
STATES = ("in", "look", "refused", "weak", "left", "known", "same", "dropped")        # of a fact, for the page
FACTS_SHOWN = 100
EDIT_MAX = 600
BUSY = "the learning text of a source is being written"


class Stopped(Exception):
    pass


def messages(prompt: str | list[dict]) -> list[dict]:
    return [{"role": "user", "content": prompt}] if isinstance(prompt, str) else prompt


def _batches(kept: dict[str, dict]) -> list[list[tuple]]:
    """[[(page, fact, number of its question)]] still to be asked of the model without a pack: in one call only questions of different pages, or rows of a dataset that stand far apart, and never two about one fact.
    Of a page's facts the first question was asked when they were sorted (`corpus.sift`), and the second is asked only where that was right: it is known when both are."""
    due = lambda f, q: "base" not in f if f.get("row") else q == 1 and len(f.get("base") or ()) == 1 and f["base"][0] in cp.KNOWS and not f.get("refused")
    out = []
    for q in range(2):
        rounds: dict[int, list] = {}
        for sha, k in kept.items():
            for n, f in enumerate(f for f in k["facts"] if due(f, q) and not f.get("out") and len(f["ask"]) > q):
                rounds.setdefault(-1 if f.get("row") else n, []).append((sha, f, q))
        rows = rounds.pop(-1, [])
        step = math.ceil(len(rows) / cp.ASKED)
        out += [rows[at::step] for at in range(step)] + [some[at:at + cp.ASKED] for some in rounds.values() for at in range(0, len(some), cp.ASKED)]
    return out


class Writer:
    """`train`: the TrainCenter, for its caller, its rules for an idle engine and its settings for the hours."""

    def __init__(self, store, train, clock=time.time, helper=None):
        self.store, self.train, self.clock = store, train, clock
        train.runner.stale = self.stale_job
        helper = helper or Helper()
        self.jobs = {role: helper.job(f"knowledge-{role}", train.writer_alias) for role in ROLES}      # who does it
        self.asked: deque[str] = deque()
        self.doing: dict | None = None              # {"id", "step", "done", "total", "facts", "asap", "why", "stop", "calls", "outside", "places", "models", "by", "again"}
        self.names: tuple = (None, {})              # (source, version), {name: why a pack would not find it reliably}
        self.hand = threading.Lock()                # the owner's changes to the facts, one at a time
        self.wake, self.closed = threading.Event(), threading.Event()
        self.thread = threading.Thread(target=self._run, name="knowledge-writer", daemon=True)

    def start(self) -> None:
        self.thread.start()

    def who(self) -> dict:
        """{role: {"model", "at"}}: who does it from the next writing on."""
        return {role: {"model": e.model, "at": e.name} if (e := job.endpoint()) else {"model": job.alias(), "at": HERE} for role, job in self.jobs.items()}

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
        errors = {} if set(spec) <= {"languages", "facts", "night", "subject", "wordings"} else {"body": "languages, facts, night, subject, wordings"}
        subject = spec.get("subject")
        if not isinstance(subject, str) or not 1 <= len(subject.strip()) <= SUBJECT_MAX or not re.search(r"\w", subject) or re.search(r"[/\\\n]", subject):
            errors["subject"] = f"the name people use for it, at most {SUBJECT_MAX} characters and no path"
        languages, facts, night = spec.get("languages", TRAINED), spec.get("facts", CAPACITY), spec.get("night", True)
        if not isinstance(languages, list) or not languages or any(not isinstance(x, str) or x not in cp.LANGUAGES for x in languages) or len(set(languages)) != len(languages):
            errors["languages"] = f"one or more of {', '.join(cp.LANGUAGES)}"
        if type(facts) is not int or not FACTS[0] <= facts <= FACTS[1]:
            errors["facts"] = f"{FACTS[0]}-{FACTS[1]}"
        wordings = spec.get("wordings", WORDINGS_DEFAULT)
        if type(wordings) is not int or not WORDINGS[0] <= wordings <= WORDINGS[1]:
            errors["wordings"] = f"{WORDINGS[0]}-{WORDINGS[1]}"
        if type(night) is not bool:
            errors["night"] = "true or false"
        if errors:
            raise Invalid(errors)
        return {"languages": languages, "facts": facts, "night": night, "subject": subject.strip(), "wordings": wordings}

    def ask(self, doc: dict, spec: dict) -> None:
        """The owner's click: begin as soon as no request runs, whatever the hour."""
        if why := ds.refused(doc):
            raise Conflict(why)
        got = self.checked({"subject": (doc.get("learn") or {}).get("subject") or doc.get("subject"), **spec})
        if not doc["version"]:
            raise Conflict("nothing has been read of this source yet")
        if (doing := self.doing) and doing["id"] == doc["id"] and doing["asap"]:
            raise Conflict("it is being written: stop it first")
        self.store.update(doc["id"], learn=got, stopped=None, wants_pack=True)
        if doc["id"] not in self.asked:
            self.asked.append(doc["id"])
        self.wake.set()

    def stop(self, ident: str) -> None:
        """The owner's: it is not begun again by itself until the source changes or the owner starts it."""
        self._begun(ident)
        self.store.update(ident, stopped=self.store.get(ident)["version"])
        if (doing := self.doing) and doing["id"] == ident:
            self._halt()

    def state(self, doc: dict) -> dict | None:
        """What it does with this source now, None when nothing."""
        doing = self.doing
        if doing and doing["id"] == doc["id"]:
            paused = {"why": PAUSED} if self.train.runner.background.held(doing["calls"]) else {}
            at = [{k: lane[k] for k in ("step", "done", "total")} for lane in doing.get("lanes") or () if lane["done"] < lane["total"]]
            return {**{k: doing[k] for k in ("step", "done", "total", "facts", "why")}, **(at[0] if at else {}), "beside": at[1:], **({"why": why} if (run := doing.get("run")) and (why := next((a.why for a in run.askings.values() if a.why), "")) else {}), "auto": not doing["asap"], **paused}
        return {"step": "facts", "done": 0, "total": 0, "facts": 0, "why": "waiting for its turn", "auto": False} if doc["id"] in self.asked else None

    def waits(self, doc: dict) -> str | None:
        """Why its learning text, which nobody has to ask for, is not begun; None when there is none to write or it is at work."""
        if not self._open(doc) or self.state(doc):
            return None
        return "another source is written first" if self.doing or self.asked else self.why_not(False) or "it begins in a moment"

    # -- whose turn --
    def _run(self) -> None:
        while not self.closed.is_set():
            self._retrain()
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
            finally:
                self.doing = None                   # after the error is kept: whoever sees that nothing is written sees why

    def _retrain(self) -> None:
        """The packs of what was written anew by itself, into the night queue; one whose training has begun takes the new text after it."""
        for doc in self.store.sources():
            if not ds.wanted(doc) or self.stale(doc):       # after the next writing
                continue
            old = (job := self.train.pack_queued(doc["id"])) and self.stale_job(job)      # it waits with rows from before the blocks changed: it takes the new ones
            if not old and (not doc.get("pack_due") or doc.get("retrain") and not self.train.pack_waits(doc["id"])):
                continue
            try:
                if (old or doc.get("retrain")) and (got := self.pack_rows(doc["id"]))["train"]:
                    self.train.create_pack(doc["id"], doc["name"], got, "queue", changed=True)
            except Conflict:                        # its training began just now
                continue
            except Exception as exc:                # said in the journal; the owner can still train it
                print(f"[server] knowledge: {doc['id']}: its pack was not queued: {type(exc).__name__}: {str(exc)[:160]}", flush=True)
            self.store.update(doc["id"], pack_due=False)

    def stale(self, doc: dict) -> bool:
        """Whether its learning text was written with other blocks behind the facts than it has now: no pack is trained on it then."""
        had, now = doc.get("learnt") or {}, (doc.get("fact_script") or {}).get("sha", "")
        return bool(had.get("v")) and any((x or {}).get("sha", "") != now for x in (had.get("blocks"), doc.get("fact_blocks")))

    @staticmethod
    def rests_on(job: dict, doc: dict) -> bool:
        """Whether a training job has rows of this source: its pack, or an adapter from the same dataset."""
        data, repo = job.get("data") or {}, (doc.get("dataset") or {}).get("repo")
        return data.get("source") == "knowledge" and data.get("of") == doc["id"] or bool(repo) and repo.lower() in [str(s.get("repo")).lower() for s in (data, *(data.get("sources") or []))]

    def stale_job(self, job: dict) -> str | None:
        """Why a job may not begin with the rows that it has: one of any kind when they are of a source that Claude wrote, a pack's when its blocks changed."""
        if why := next((ds.refused(d) for d in self.store.sources() if ds.refused(d) and self.rests_on(job, d)), None):
            return why
        doc = self.store.get(job["data"]["of"]) if job["data"].get("source") == "knowledge" else None
        if doc is None or (job["data"].get("fact_script") or {}).get("sha", "") == (doc.get("fact_script") or {}).get("sha", ""):
            return None
        return STALE if self.stale(doc) else "its rows are from before the blocks behind the facts changed: train the pack from its source"

    def _due(self) -> str | None:
        """The source whose turn it is without a click."""
        due = [d["id"] for d in self.store.sources() if self._open(d) and self.clock() - d["changed"] >= SETTLED_S]
        return due[0] if due and self.why_not(False) is None else None

    def _open(self, doc: dict) -> bool:
        """Whether the newest version is to be written without a click: of a new source, or of one that was learned before and changed, or whose blocks behind the facts did. Not after a stop, until the source changes or the owner starts it."""
        learn, had, v = doc.get("learn"), doc.get("learnt") or {}, doc["version"]
        return bool(learn and learn["night"] and v and (v != had.get("v") or self.stale(doc)) and v != doc.get("stopped") and ds.wanted(doc) and self.clock() - (had.get("tried") or 0) >= RETRY_S)

    def why_not(self, asap: bool, own: bool = False) -> str | None:
        """Why no call may be made now. `asap`: the owner clicked; else it is for what the server prepares by itself, which wakes a sleeping engine only at night."""
        runner = self.train.runner
        if not asap:
            if why := runner.why_not_prepare():
                return why
            engine = runner.svc.engine
            if not runner.window_open() and (engine.asleep is True or not engine.alive()):
                return "the engine is asleep"
        if why := runner.training_first(asap):
            return why
        return runner.why_waits({"asap": asap, "stage": "train", "mode": "now" if asap else "night"}, own, None if asap else PREPARE_S)

    # -- one source --
    def _ask(self, role: str, think: bool | None = None):
        """`ask` of corpus.py for a role: of the alias or the helper that the owner chose for it when the writing began. `think`: whether the helper does, None: as it is set up."""
        who, job = self.doing["models"][role], self.jobs[role]
        return (lambda *a: self._outside(role, who, *a, think=think)) if isinstance(who, Endpoint) else lambda *a: (job.ran(who), self._call(*a, alias=who, job=job))[1]

    def _outside(self, role: str, e, prompt: str | list[dict], schema: dict, temperature: float, max_tokens: int, think: bool | None = None) -> str:
        """One answer of the helper. It costs the engine nothing, so it goes on beside the owner's requests. When the helper is away it is asked
        once more, then the default alias answers; what that model had a part in says so."""
        doing, job, tries = self.doing, self.jobs[role], 0
        while True:
            if tries == 2 or (not tries and job.outside() is None):
                doing["by"][role]["also"] = job.default()
                doing["away"].pop(role, None)
                job.ran(job.default())
                return self._call(prompt, schema, temperature, max_tokens, alias=job.default())
            if doing["stop"].is_set():
                raise Stopped("stopped")
            cancel = threading.Event()
            with self.train.runner.lock:
                doing["outside"].add(cancel)
            try:
                with doing["places"][role]:
                    got = e(messages(prompt), cancel, max_tokens=max_tokens, temperature=temperature, schema=schema, think=think)
                if doing["away"].pop(role, None):
                    doing["why"] = ""
                job.did()
                return got["content"]
            except Away as exc:
                tries += 1
                if tries == 2:
                    job.failed(exc)
                    continue
                doing["away"][role] = True
                doing["why"] = f"the {role} is away, asked again in {AWAY_S:.0f} s: {exc}"
            except Unusable as exc:                 # corpus.py asks once more; the second time the default alias answers
                doing["cut"].append(str(exc))
                if (piece := json.dumps(prompt)) not in doing["again"]:
                    doing["again"].add(piece)
                    return ""
                job.failed(exc)
                tries = 2
                continue
            except Cancelled:
                continue                            # only a stop cancels these
            finally:
                with self.train.runner.lock:
                    doing["outside"].discard(cancel)
            doing["stop"].wait(AWAY_S)

    def _call(self, prompt: str | list[dict], schema: dict, temperature: float, max_tokens: int, alias: str | None = None, job=None) -> str:
        """One answer of the engine here, from any thread, AT_ONCE at a time: a request of the owner holds it; asked again when it was dropped."""
        return self._engine(alias or self.train.writer_alias(), prompt, schema, temperature, max_tokens, job.through(self.train.call) if job else self.train.call)

    def _engine(self, alias: str, prompt: str | list[dict], schema: dict, temperature: float, max_tokens: int, call) -> str:
        doing, runner = self.doing, self.train.runner
        while True:
            cancel = threading.Event()
            with runner.call(cancel, "Knowledge: facts and text"):                   # from here on a request of the owner is seen
                with runner.lock:                       # the queue starts no job between this look and the call
                    why = self.why_not(doing["asap"], own=bool(self.train.sent))
                    if why:
                        runner.guests.pop("knowledge", None)
                    else:
                        runner.guests["knowledge"] = BUSY
                        doing["calls"].add(cancel)
                        self.train.sent.add(cancel)
                if why or not doing["away"]:
                    doing["why"] = why or ""
                try:
                    if doing["stop"].is_set():
                        raise Stopped("stopped")
                    if not why:
                        got = call(alias, messages(prompt), cancel, max_tokens=max_tokens, temperature=temperature, schema=schema)
                        return got.get("content") or ""
                except Cancelled:
                    why = "a request is running"
                finally:
                    with runner.lock:
                        doing["calls"].discard(cancel)
                        self.train.sent.discard(cancel)
            doing["stop"].wait(1.0)

    def _side_by_side(self, *lanes: dict) -> None:
        """The steps of `lanes` at the same time: a later one takes up what the earlier ones finish. Each is {"step", "role": whose model does it, None: the engine, "work": work(job),
        "take": take(last) gives its next job, or None: nothing now, and with `last` (the earlier ones have ended) nothing any more, "done", "total"}. As many calls of a step at a
        time as its model takes. The first error ends the others' calls and is raised."""
        doing, cond, errors = self.doing, threading.Condition(), []
        busy, ended = [0] * len(lanes), [False] * len(lanes)
        doing["lanes"] = lanes

        def job_of(k: int):
            with cond:
                while not errors and not doing["stop"].is_set() and not ended[k]:
                    last = all(ended[:k]) and not any(busy[:k])
                    if (job := lanes[k]["take"](last)) is not None:
                        busy[k] += 1
                        return job
                    if last:
                        ended[k] = True
                        cond.notify_all()
                    else:
                        cond.wait(1.0)
            return None

        def run(k: int):
            while (job := job_of(k)) is not None:
                try:
                    lanes[k]["work"](job)
                except Exception as exc:
                    errors.append(exc)
                    self._halt()
                finally:
                    with cond:
                        busy[k] -= 1
                        cond.notify_all()
        calls = lambda role: e.calls if isinstance(e := doing["models"].get(role), Endpoint) else AT_ONCE
        threads = [threading.Thread(target=run, args=(k,), name=f"knowledge-writer-{k}-{n}", daemon=True) for k, lane in enumerate(lanes) for n in range(calls(lane["role"]))]
        for t in threads:
            t.start()
        for t in threads:
            while t.is_alive():
                t.join(1.0)
                # what nobody asked for ends for the owner's click on another source, and when it may not run any more; it goes on from there later
                if not doing["asap"] and not doing["stop"].is_set() and (self.asked or self.train.runner.why_not_prepare()):
                    self._halt()
        doing.update({k: lanes[-1][k] for k in ("step", "done", "total")}, lanes=())
        if errors:
            raise next((e for e in errors if not isinstance(e, Stopped)), errors[0])
        if doing["stop"].is_set():
            raise Stopped("stopped")

    def _begun(self, ident: str) -> None:
        if ident in self.asked:
            self.asked.remove(ident)

    def _pages(self, ident: str, v: int) -> list[dict]:
        """The pages of a version, each text once. Those that say what has changed come first: there the model is most likely out of date."""
        pages = list({p["sha"]: {**p, "key": key} for key, p in (self.store.version(ident, v) or {}).get("pages", {}).items()}.values())
        return sorted(pages, key=lambda p: cp.changes(self.store.text(ident, p["sha"])) == 0)

    def _parts(self, ident: str, sha: str) -> list[dict]:
        """The sections of a page; of a dataset's table its facts, each a section."""
        text = self.store.text(ident, sha)
        return [{"path": [], "text": "\n".join(f"{q} {f['answer']}" for q in f["ask"])} for f in ds.facts(text)] if ds.is_rows(self.store.get(ident)) else cp.sections(text)

    def write(self, ident: str, asap: bool) -> None:
        doc = self.store.get(ident)
        if doc is None or not doc.get("learn") or not ds.wanted(doc):
            self._begun(ident)
            return
        learn, v = doc["learn"], doc["version"]
        subject, languages = learn["subject"], learn["languages"]
        pages = {p["sha"]: p for p in self._pages(ident, v)}
        parts, rows = {sha: self._parts(ident, sha) for sha in pages}, ds.is_rows(doc)
        kept = {sha: self._kept(ident, v, p, subject, parts[sha]) for sha, p in pages.items()}
        for f in (f for k in kept.values() for f in k["facts"]):
            f["forms"] = {lang: w for lang, w in f["forms"].items() if w}         # no usable wording in an earlier run: one more try
        had = {sha: self._lines(ident, k["after"]) for sha, k in kept.items()}
        linked, order = cp.links({sha: (p["key"], self.store.text(ident, sha)) for sha, p in pages.items()}), {sha: n for n, sha in enumerate(pages)}
        count = learn.get("wordings", WORDINGS_DEFAULT)
        began = time.monotonic()
        chosen_models, by = {role: job.endpoint() or job.alias() for role, job in self.jobs.items()}, self.who()
        doing = self.doing = {"id": ident, "step": "facts", "done": 0, "total": 0, "facts": 0, "asap": asap, "why": "", "stop": threading.Event(), "calls": set(), "outside": set(), "away": {}, "cut": [], "again": set(), "by": by, "lanes": (),
                              "models": chosen_models, "places": {role: threading.Semaphore(e.calls) for role, e in chosen_models.items() if isinstance(e, Endpoint)}}
        if asap:                                    # a click that came just now has its own turn
            self._begun(ident)                      # only now: it is never shown as neither waiting nor written
        lock, write, check = threading.Lock(), self._ask("writer"), self._ask("checker")
        lists = self._ask("reader", think=False) if isinstance(chosen_models["reader"], Endpoint) else None         # measured on the helper: thinking took four times as long and the facts were no better

        def save(shas, n: int = 0, step: str = "") -> None:         # with the lock
            for sha in dict.fromkeys(shas):
                self.store.put_facts(ident, sha, kept[sha])
            for x in doing["lanes"]:
                x["done"] += n if x["step"] == step else 0

        def lane(step: str, role: str | None, work, jobs: list = (), total: int | None = None, take=None) -> dict:
            some = iter(jobs)
            return {"step": step, "role": role, "work": work, "take": take or (lambda last: next(some, None)), "done": 0, "total": len(jobs) if total is None else total}

        chars = cp.a_fact(x for some in parts.values() for x in some)

        def read(job: tuple) -> None:
            sha, n = job
            part = parts[sha][n]
            got = cp.gather(lists, subject, pages[sha]["title"], part, chars) if lists else cp.pick(self._ask("reader"), subject, pages[sha]["title"], part, cp.share(part["text"], chars))
            with lock:
                if got is None:                     # it is read again by the next run
                    doing["unread"] = doing.get("unread", 0) + 1
                    return save([], 1, "facts")
                there = {f["ident"] for f in kept[sha]["facts"]}
                for f, why in got:
                    if why:
                        kept[sha]["dropped"].append({**f, "why": why})
                    elif f["quote"] not in had[sha] and f["ident"] not in there:       # a line that stood there before has its facts already
                        kept[sha]["facts"].append({**f, "section": n, "by": {**by, "date": self.clock()}, "forms": {}})
                        doing["facts"] += 1
                        if early:
                            pool.append((sha, kept[sha]["facts"][-1]))
                            sorting["total"] += 1
                kept[sha]["read"].append(n)
                save([sha], 1, "facts")

        def alive() -> list[dict]:
            return self._alive(kept, languages, linked)

        def sift(some: list) -> None:               # [(page, fact)]
            got = cp.sift(self._call, subject, [{**f, "place": cp.place(pages[sha]["title"], parts[sha][f["section"]], f["quote"])} for sha, f in some])
            with lock:
                for (_, f), (said, why) in zip(some, got or []):          # not read: asked again by the next run
                    f.pop("refused", None)
                    f.update(base=[said], sifted=cp.SIEVE, **({"refused": why} if why else {}))
                save([sha for sha, _ in some], len(some), "sorting")

        def ask(batch: list) -> None:               # [(page, fact, number of its question)]
            got = cp.known(self._call, "" if rows else subject, [(f, f["ask"][q]) for _, f, q in batch])
            with lock:
                for (_, f, q), said in zip(batch, got):
                    if said is None:                # not measured: asked again by the next run
                        continue
                    if not f.get("row"):
                        f["base"].append(said)
                        continue
                    replies = asked.setdefault(id(f), {})
                    replies[q] = said
                    if len(replies) == len(f["ask"]):
                        f["base"] = [replies[q] for q in sorted(replies)]
                save([sha for sha, f, _ in batch if "base" in f], len(batch), "asking")

        def compare(job: tuple) -> None:            # (page, section), facts
            (sha, n), some = job
            got = cp.look(check, subject, pages[sha]["title"], parts[sha][n], some)
            with lock:
                for f, (new, why) in zip(some, got):
                    f.update(new, checked=True, **({"out": why} if why else {}))
                self._long_enough(kept[sha]["facts"], subject)
                there = {f["ident"] for f in some}
                for f in kept[sha]["facts"]:        # what holds is put into words while the others are compared
                    if f["ident"] in there and not f.get("out"):
                        to_word(f)
                save([sha], len(some), "checking")

        def word(job: tuple) -> None:
            lang, some = job
            own = cp.given(some[0], count) if rows and lang == some[0]["lang"] else None
            forms, both = ([own], []) if own else cp.wordings(write, some[0]["subject"] if rows else subject, [{**f, "page": order[f["page"]] + 1, "about": parts[f["page"]][f["section"]]["text"][:ABOUT]} for f in some], lang, count, check)
            said = [cp.before(self._call, got["questions"][-1], f) if got and f["old"] else None for f, got in zip(some, forms)]
            with lock:
                for f, got, old in zip(some, forms, said):
                    f["forms"][lang] = got and {**got, "count": count, "by": {**by, "date": self.clock()}, **({"before": old} if old else {})}
                for p in both:
                    kept[some[p["facts"][0]]["page"]]["pairs"].append({"question": p["question"], "facts": [some[n]["ident"] for n in p["facts"]], "lang": lang})
                save([f["page"] for f in some], len(some), "wordings")

        by_name = lambda x: (cp.plain(x[1]["subject"]), cp.plain(x[1]["answer"]))
        unsorted = lambda: [] if rows else [(sha, f) for sha, k in kept.items() for f in k["facts"] if f.get("sifted") != cp.SIEVE and not any(f.get(x) for x in ("out", "drop", "pin", "edited")) and not fb.left_out(f)]

        def some_to_sift(last: bool) -> list | None:
            """By name: repeats and names that clash stand together, from whatever pages. While pages are still read, only out of a good number."""
            with lock:
                if not pool or not last and len(pool) < POOL * cp.SIFTED:
                    return None
                pool.sort(key=by_name)
                n = math.ceil(len(pool) / math.ceil(len(pool) / cp.SIFTED)) if last else cp.SIFTED
                some, pool[:n] = pool[:n], []
                return some

        def to_word(f: dict) -> None:               # with the lock
            for lang in languages:
                if f["forms"].get(lang, {}).get("count", 0) < count:
                    words[lang].append(f)
                    wording["total"] += 1

        def some_to_word(last: bool) -> tuple | None:
            with lock:
                for lang, all_ in words.items():
                    if all_ and (last or len(all_) >= size):
                        all_.sort(key=lambda f: order[f["page"]])
                        some, all_[:size] = all_[:size], []
                        return lang, some
            return None
        weak, size = self._weak(ident, v), 1 if rows else cp.TOGETHER
        # the owner's blocks behind the facts want all of them before they are sorted
        early = not rows and not doc.get("fact_script") and not any(f.get("blocks") for k in kept.values() for f in k["facts"])
        pool = unsorted() if early else []
        reading = lane("facts", "reader", read, [(sha, n) for sha in pages for n in range(len(parts[sha])) if n not in kept[sha]["read"]])
        sorting = lane("sorting", None, sift, take=some_to_sift, total=len(pool))
        try:
            self._side_by_side(reading, *([sorting] if early else []))
            passed = None if rows else self._blocks(doc, pages, parts, kept, doing)
            if not early and not rows:
                with lock:
                    save(kept if passed else [])
                    pool = unsorted()
                    sorting["total"] = len(pool)
                self._side_by_side(sorting)
            asked: dict[int, dict] = {}
            batches = _batches(kept)
            self._side_by_side(lane("asking", None, ask, batches, sum(map(len, batches))))
            while True:                             # what the checker or the wordings take out is replaced by the next best
                with lock:
                    save([sha for sha, k in kept.items() if not rows and self._long_enough(k["facts"], subject)])
                chosen = cp.choose(alive(), learn["facts"], weak)["in"]
                groups: dict[tuple, list] = {}
                words: dict[str, list] = {lang: [] for lang in languages}
                wording = lane("wordings", "writer", word, take=some_to_word, total=0)
                for f in chosen:
                    if f.get("checked"):
                        to_word(f)
                    else:
                        groups.setdefault((f["page"], f["section"]), []).append(f)
                if not groups and not wording["total"]:
                    break
                self._side_by_side(lane("checking", "checker", compare, list(groups.items()), sum(map(len, groups.values()))), wording)
            choice = cp.choose(alive(), learn["facts"], weak)
            train, test, used = self.corpus(ident, v)
            left: dict[tuple, int] = {}
            for f in () if rows else choice["left"]:
                left[f["page"], f["section"]] = left.get((f["page"], f["section"]), 0) + 1
            self.store.put_plan(ident, {"v": v, "names": sorted({f["subject"] for f in choice["in"]}, key=str.lower), "left": [{"page": pages[sha]["title"] or pages[sha]["key"], "sha": sha, "section": " > ".join(parts[sha][n]["path"][1:]), "n": n, "facts": c} for (sha, n), c in left.items()]})
            facts, fit = [f for k in kept.values() for f in k["facts"]], alive()
            refused, cut = sum(bool(f.get("refused")) and not f.get("out") and not f.get("drop") for f in facts), sum(bool(fb.left_out(f)) for f in facts)
            self.store.update(ident, **({"pack_due": True} if used and not asap else {}), learnt={
                "v": v, "at": self.clock(), "facts": len(used), **({"pages": sum(len(f["ask"]) for f in used), "of": sum(len(f["ask"]) for f in facts)} if rows else {"pages": len({f["page"] for f in choice["in"]}), "of": len(pages)}), "rows": len(train), "test": {k: sum(t["kind"] == k for t in test) for k in cp.KINDS}, "languages": languages,
                "found": len(facts), "known": len(choice["known"]), "left": len(choice["left"]), "same": len(choice["same"]), "weak": len(choice["weak"]), "against": len(choice["against"]), "refused": refused, "out": len(facts) - len(fit) - refused - cut, **({"blocks": {**passed, "left_out": cut}} if passed else {}), "unread": doing.get("unread", 0),
                "subject": subject, "by": by, "cut": {"replies": len(doing["cut"]), "last": doing["cut"][-1]} if doing["cut"] else None, "seconds": round(time.monotonic() - began, 1), "error": None if used else "no fact was found that its page bears out and the model does not know"})
        except Stopped:
            pass                                    # what is written stays; the next run goes on from there
        finally:
            self.train.runner.guests.pop("knowledge", None)

    # -- the owner's blocks behind the facts --
    def _blocks(self, doc: dict, pages: dict, parts: dict, kept: dict, doing: dict) -> dict | None:
        """Every fact goes through them again at each writing; what they made is kept, so only what is new to them takes time. {"sha", "in", "changed", "failed"}, None without any."""
        script, some = doc.get("fact_script"), [(sha, f) for sha, k in kept.items() for f in k["facts"] if not fb.by_hand(f)]
        if not blocks.on(script) or not some:
            self.store.update(doc["id"], fact_blocks=blocks.record(script, {}) if script else None)
            had = [(sha, f) for sha, f in some if f.get("blocks")]
            other = [(sha, f) for sha, f in had if fb.let_go(f)]
            self._unpair(kept, other)
            return {"sha": script["sha"] if script else "", "in": 0, "changed": len(other), "failed": 0} if had or script else None
        given = [self._fact_row(pages[sha], parts[sha], f) for sha, f in some]
        doing.update(step="blocks", done=0, total=len(some))

        def rows():
            for n, x in enumerate(given):
                doing.update(done=n)
                yield x
        with closing(self.train.scripts.run(script, rows(), doing["stop"].is_set, self.fact_folder(doc["id"]))) as run:
            doing["run"] = run
            try:
                made = [x for _, _, x in run.items()]
                others = fb.settle([(f, x) for (_, f), x in zip(some, given)], made, run.lost, doc["learn"]["subject"])
            except ScriptError:
                if doing["stop"].is_set():
                    raise Stopped from None
                raise
            except ValueError as exc:
                raise ScriptError(f"your blocks behind the facts: {exc}") from None
            finally:
                doing["run"] = None
        self._unpair(kept, [at for at, other in zip(some, others) if other])
        told = run.told()
        self.store.update(doc["id"], fact_blocks=blocks.record(script, told))
        return {"sha": script["sha"], "in": len(some), "changed": sum(bool(f["blocks"]["did"]) and not fb.left_out(f) for _, f in some), "failed": told["failed"]}

    @staticmethod
    def _unpair(kept: dict, other: list) -> None:
        """What was written for two facts together goes with either of them."""
        for sha in {sha for sha, _ in other}:
            idents = {f["ident"] for at, f in other if at == sha}
            kept[sha]["pairs"] = [p for p in kept[sha]["pairs"] if not idents & {*p["facts"]}]

    @staticmethod
    def _fact_row(page: dict, parts: list[dict], f: dict) -> dict:
        return fb.row(f, page, cp.place(page["title"], parts[f["section"]], f["quote"]))

    def fact_folder(self, ident: str):
        return self.store.folder(ident) / "fact-blocks"

    def fact_rows(self, doc: dict, most: int) -> tuple[list[dict], object]:
        """(facts from all over a source as its blocks get them, the check of what those make)."""
        if why := ds.refused(doc):
            raise Conflict(why)
        if ds.is_rows(doc):
            raise Conflict("its rows are facts already: the blocks before them are the place")
        pages = {p["sha"]: p for p in self._pages(doc["id"], doc["version"])} if doc["version"] and doc.get("learn") else {}
        some = [(sha, f) for sha in pages for f in (self._fits(doc["id"], sha, doc["learn"]["subject"]) or {"facts": []})["facts"] if not fb.by_hand(f)]
        if not some:
            raise Conflict("no facts are picked yet: write its learning text first")
        some = some[::max(1, len(some) // most)][:most]
        parts = {sha: self._parts(doc["id"], sha) for sha, _ in some}
        given = [self._fact_row(pages[sha], parts[sha], f) for sha, f in some]
        return given, fb.tried([(f, x) for (_, f), x in zip(some, given)], doc["learn"]["subject"])

    # -- what is kept of a page: {"subject", "after", "read", "facts", "dropped", "pairs"} --
    def _kept(self, ident: str, v: int, page: dict, subject: str, parts: list[dict]) -> dict:
        """What was written from the page's text, or a beginning: with the facts of the page's text before whose lines still stand there. "read": the numbers of the sections that are done."""
        if (got := self._fits(ident, page["sha"], subject)) is not None:
            return got
        new = {"subject": subject, "after": None, "read": [], "facts": [], "dropped": [], "pairs": []}
        if rows := ds.is_rows(self.store.get(ident)):               # they are facts as they stand
            new.update(read=[*range(len(parts))], facts=ds.facts(self.store.text(ident, page["sha"])))
        for u in range(v - 1, max(0, v - VERSIONS_KEPT), -1):
            sha = ((self.store.version(ident, u) or {}).get("pages", {}).get(page["key"]) or {}).get("sha")
            if sha is None or sha == page["sha"] or (old := self._fits(ident, sha, subject)) is None:
                continue
            if rows:                                # what was asked of a row and written for it stays, as long as its questions are the same
                there = {f["ident"]: f for f in old["facts"]}
                new["facts"] = [{**f, **({k: v for k, v in was.items() if k != "section"} if (was["ask"], was["quote"]) == (f["ask"], f["quote"]) else {k: was[k] for k in ("pin", "drop") if k in was})}
                                if (was := there.get(f["ident"])) else f for f in new["facts"]]
                break
            had = self._lines(ident, sha, set(old["read"]))         # of the sections that were read then
            new["after"] = sha
            for n, part in enumerate(parts):
                lines = set(cp.numbered(part["text"])[1].values())
                new["facts"] += [{**f, "section": n} for f in old["facts"] if f["quote"] in lines]
                if lines <= had:
                    new["read"].append(n)
            there = {f["ident"] for f in new["facts"]}
            new["pairs"] = [p for p in old["pairs"] if set(p["facts"]) <= there]
            break
        return new

    def _fits(self, ident: str, sha: str, subject: str) -> dict | None:
        got = self.store.facts(ident, sha)
        return got if got and got["subject"] == subject and "read" in got else None

    def _lines(self, ident: str, sha: str | None, read: set | None = None) -> set[str]:
        """The lines of a page's text that a fact can rest on; `read`: of these sections only, else of all that were read."""
        if sha is None or (read is None and (old := self.store.facts(ident, sha)) is None):
            return set()
        read = set(old["read"]) if read is None else read
        try:
            return {line for n, part in enumerate(cp.sections(self.store.text(ident, sha))) if n in read for line in cp.numbered(part["text"])[1].values()}
        except KeyError:                            # no kept version names it any more
            return set()

    def _long_enough(self, facts: list[dict], subject: str) -> bool:
        """Puts the product before each name that is one token too short to be found reliably; whether there was one. A shorter one stays weak: "Go" says too little with it too."""
        found = False
        for n, f in enumerate(facts):
            if f["subject"] and not f.get("pin") and not f.get("edited") and self.train._count(" " + f["subject"]) == NAME_TOKENS - 1 and not f["subject"].startswith(subject):
                facts[n], found = cp.with_product(f, subject), True
        return found

    @staticmethod
    def _alive(kept: dict[str, dict], languages: list[str], linked: dict[str, int]) -> list[dict]:
        """The candidates that nothing speaks against so far, each with where it stands."""
        out = []
        for sha, k in kept.items():
            for f in k["facts"]:
                if not f.get("out") and not f.get("refused") and not f.get("drop") and not fb.left_out(f) and all(f["forms"].get(lang, True) for lang in languages):
                    f.update(page=sha, links=linked[sha])
                    out.append(f)
        return out

    def _all(self, ident: str, v: int) -> tuple[dict, dict[str, dict], dict[str, dict], dict]:
        """(the settings, {sha: page}, {sha: what is kept of it}, the choice) of version `v` as it stands now."""
        learn, pages = self.store.get(ident)["learn"], {p["sha"]: p for p in self._pages(ident, v)}
        kept = {sha: got for sha in pages if (got := self._fits(ident, sha, learn["subject"])) is not None}
        linked = cp.links({sha: (p["key"], self.store.text(ident, sha)) for sha, p in pages.items()})
        return learn, pages, kept, cp.choose(self._alive(kept, learn["languages"], linked), learn["facts"], self._weak(ident, v))

    def _weak(self, ident: str, v: int):
        """`weak` of `corpus.choose` for this version: why a pack would not wake reliably at the name a fact hangs on."""
        if self.names[0] != (ident, v):
            self.names = (ident, v), {}
        said, texts, product = self.names[1], [], self.store.get(ident)["learn"]["subject"] + " "

        def look(name: str) -> str | None:
            if (n := self.train._count(" " + name)) < NAME_TOKENS:
                return f"its name \"{name}\" is too short to be found reliably: {n} token{'s' if n > 1 else ''}, and {NAME_TOKENS} are needed"
            if not texts:
                texts.extend(cp.plain(x["text"]) for p in self._pages(ident, v) for x in self._parts(ident, p["sha"]))
            word = cp.plain(name.removeprefix(product))         # `_long_enough` makes no common name a rare one
            n = sum(word in t and cp.has(t, word) for t in texts)
            return f"its name \"{name}\" stands in {n} of {len(texts)} sections: the pack would wake at most questions" if n > max(COMMON[0], COMMON[1] * len(texts)) else None

        def weak(f: dict) -> str | None:
            if f["subject"] not in said:
                said[f["subject"]] = look(f["subject"])
            return said[f["subject"]]
        return weak

    # -- the owner's hand --
    def facts(self, ident: str, state: str, start: int = 0) -> dict:
        """{"counts": {state: n}, "facts": FACTS_SHOWN of one state}. "in": goes into the pack; "look": the models disagree about it (refused by the checker, or two facts contradict each
        other), or no wordings came of it; "refused": not worth learning, as the model said when it sorted them; "weak", "left", "known", "same" as in `corpus.choose`; "dropped": by the owner."""
        doc = self.store.get(ident)
        if not doc or not doc.get("learn") or not doc["version"]:
            return {"counts": {}, "facts": []}
        _, pages, kept, choice = self._all(ident, doc["version"])
        every = [(sha, f) for sha, k in kept.items() for f in k["facts"]]
        against = {id(f): other["fact"] for two in choice["against"] for f, other in (two, two[::-1])}
        by = {id(f): name for name in ("in", "left", "known") for f in choice[name]}
        feeble = {id(f): why for f, why in choice["weak"]}
        by.update({id(f): "same" for f, _ in choice["same"]})
        by.update(dict.fromkeys(feeble, "weak"))
        rows: dict[str, list] = {name: [] for name in STATES}
        mute = lambda f: not all(f["forms"].get(lang, True) for lang in doc["learn"]["languages"])
        for sha, f in every:
            name = "dropped" if f.get("drop") else "look" if f.get("out") else "refused" if f.get("refused") or fb.left_out(f) else by.get(id(f)) or ("look" if id(f) in against or mute(f) else None)
            if name:
                rows[name].append((sha, f))
        order = {id(f): n for n, f in enumerate(choice["in"] + choice["left"])}
        rows["in"].sort(key=lambda x: order[id(x[1])])
        rows["left"].sort(key=lambda x: order[id(x[1])])
        return {"counts": {name: len(some) for name, some in rows.items()}, "facts": [
            {**{k: f.get(k) for k in ("ident", "fact", "subject", "quote", "answer", "old", "version", "first", "by", "edited", "answered")}, "pin": bool(f.get("pin")), "sha": sha, "page": pages[sha]["title"] or pages[sha]["key"], "url": pages[sha]["url"],
             "why": f.get("out") or f.get("refused") or fb.left_out(f) or feeble.get(id(f)) or (f"it contradicts: {against[id(f)]}" if id(f) in against else MUTE if mute(f) else "")} for sha, f in rows.get(state, [])[start:start + FACTS_SHOWN]]}

    def change(self, ident: str, spec: dict) -> None:
        """{"sha", "ident" or "section", "do": pin|unpin|drop|take|edit, "fact"?, "answer"?}: for the next writing. "take": the owner says that it holds."""
        do, sha, one, section = (spec.get(k) for k in ("do", "sha", "ident", "section"))
        if set(spec) - {"do", "sha", "ident", "section", "fact", "answer"} or do not in ("pin", "unpin", "drop", "take", "edit") or not isinstance(sha, str) or (one is None) == (section is None) or (do == "edit" and one is None):
            raise Invalid({"body": "sha, ident or section, do: pin, unpin, drop, take or edit (with ident)"})
        doc = self.store.get(ident)
        with self.hand:
            if (self.doing and self.doing["id"] == ident) or ident in self.asked:
                raise Conflict("its learning text is being written: stop it first, or wait")
            kept = self._fits(ident, sha, (doc.get("learn") or {}).get("subject", ""))
            some = [f for f in (kept or {}).get("facts", []) if (f["ident"] == one if one is not None else f["section"] == section)]
            if not some:
                raise KeyError("no such fact")
            for f in some:
                if do == "edit":
                    if not all(isinstance(spec.get(k), str) and 0 < len(spec[k].strip()) <= EDIT_MAX for k in ("fact", "answer")):
                        raise Invalid({"fact": f"a sentence and its answer, at most {EDIT_MAX} characters"})
                    try:
                        f.update(cp.edited(f, spec["fact"], spec["answer"], kept["subject"]), edited=self.clock(), forms={})
                    except ValueError as exc:
                        raise Invalid({"fact": str(exc)}) from None
                    kept["pairs"] = [p for p in kept["pairs"] if one not in p["facts"]]
                if do in ("take", "edit"):
                    f["checked"] = True
                if do in ("pin", "take", "edit"):
                    (f.get("blocks") or {}).pop("why", None)        # from here on it is the owner's; let go again, the blocks get it as it was picked
                    if do == "edit":
                        f.pop("blocks", None)
                    for k in ("out", "refused", "drop"):
                        f.pop(k, None)
                if do == "drop":
                    f["drop"] = True
                if do in ("pin", "take"):
                    f["pin"] = True
                if do in ("unpin", "drop"):
                    f.pop("pin", None)
            self.store.put_facts(ident, sha, kept)

    def pack_rows(self, ident: str) -> dict:
        """What a pack is trained on, of the learning text as it is: {"v", "train", "eval": rows, "names": of the facts in them, "languages", "licence", "dataset": {repo, revision, origin}: both stay with the pack, "script": what made the rows, "fact_script": the blocks behind the facts that this text was written with}."""
        doc = self.store.get(ident)
        if why := ds.refused(doc):
            raise Conflict(why)
        train, _, used = self.corpus(ident, doc["learnt"]["v"])
        taught, languages = {r["fact"] for r in train}, doc["learn"]["languages"]
        used = [f for f in used if f["ident"] in taught]
        return {"v": doc["learnt"]["v"], "train": train, "eval": cp.held(used, languages), "names": [f["subject"] for f in used], "languages": languages, "licence": doc["licence"],
                "dataset": {"repo": of["repo"], "revision": doc["commit"], "origin": (doc.get("prepared") or {}).get("origin") or of["origin"]} if (of := doc.get("dataset")) else None,
                "script": blocks.record(doc["script"], doc.get("prepared") or {}) if doc.get("script") else None,
                "fact_script": doc.get("fact_blocks")}

    def corpus(self, ident: str, v: int) -> tuple[list[dict], list[dict], list[dict]]:
        """(training rows, test questions, facts) of version `v` as its source's settings say; what is not written yet is left out."""
        learn, _, kept, choice = self._all(ident, v)
        used, known = [f for f in choice["in"] if f.get("checked") and all(f["forms"].get(lang) for lang in learn["languages"])], choice["known"]
        known = [f for f in known if {*f["base"]} == {"right"}]       # the test compares letter for letter
        n = min(len(known), math.ceil(len(used) * cp.STAY))
        train, test = cp.rows(used, [p for k in kept.values() for p in k["pairs"]], [known[i * len(known) // n] for i in range(n)], learn["languages"])
        return train, cp.unseen(train, test), used
