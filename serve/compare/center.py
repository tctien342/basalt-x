"""The comparisons: a queue that is worked off one after the other, the answers of each asked over the server's own port as background calls (serve/background.py), checked and mended
(check.py), kept in a Store and told to whoever watches. The contract of the API: README.md. Stdlib only."""
from __future__ import annotations

import json
import secrets
import statistics
import threading
import time
import weakref
from pathlib import Path

from serve import ROOT
from serve.compare import check as checks
from serve.compare import mend as mends
from serve.compare import patch as patches
from serve.compare import spec as specs
from serve.compare import words as keywords
from serve.compare.ask import Refused, Trouble, stream
from serve.engine.lora import ALIAS_SAMPLING
from serve.service_core import GREEDY_DROPS
from serve.train.manager import Conflict
from serve.train.store import Invalid

WAITING_MAX = 100
SAVE_S = 2.0                    # so much of a text a crash may lose
LOOK_S = 0.25                   # how often the states that follow from the engine are looked at while something runs
TELL_S = 0.05                   # the least time between two lots of changes to one watcher
ALIVE_S = 10.0
ATTEMPTS, AGAIN_S = 3, 5.0      # an engine that fails to answer, not the answer's fault
OVER = ("done", "stopped", "failed")
WAS = ("display", "about", "purpose", "avatar", "instructions", "skills", "defaults")
TEXTS = ("thinking", "text", "patch")
NO_FIGURES = {"tokens": None, "thinking_tokens": None, "answer_tokens": None, "prompt_tokens": None}


class Run:
    """An answer under way."""

    def __init__(self):
        self.cancel, self.call, self.asks, self.saved = threading.Event(), None, True, 0.0      # `asks`: at the engine, else in the check
        self.began, self.first = 0.0, None      # when the engine was asked; {"s": seconds to the first token, None when it stood still before that}


class Live:
    """A comparison in memory: one of the queue, or one that somebody watches."""

    def __init__(self, head: dict, answers: list[dict]):
        self.head, self.answers, self.runs, self.gone = head, answers, {}, False
        self.at, self.shown, self.seqs, self.lives = 0, None, [0] * len(answers), [0] * len(answers)     # `lives`: how often the text of an answer began anew
        self.states, self.failed = [None] * len(answers), {}                                             # {answer: (how often, not before)}
        self.words = threading.Lock()                                                                    # one answer has the keywords found, the others wait for them
        self.held = None                                                                                 # the answer that waits until the engine is free


def speeds(answers: list[dict]) -> dict:
    """The median, the lowest and the highest of the answers that have a speed."""
    rates = [a["speed"]["rate"] for a in answers if a["speed"] and a["speed"]["rate"] is not None]
    return {"median": round(statistics.median(rates), 1), "low": min(rates), "high": max(rates), "of": len(rates)} if rates else {"median": None, "low": None, "high": None, "of": 0}


class Center:
    def __init__(self, store, svc, router, host: str, port: int, key=lambda: None, check=None, clock=time.time):
        self.store, self.svc, self.router, self.host, self.port, self.key, self.check, self.clock = store, svc, router, host, port, key, check or checks.Checker(None), clock
        self.cv = threading.Condition(threading.RLock())
        self.places = threading.Semaphore(64)           # the number at once is `_most`
        self.seq = int(time.time())                     # rises over a restart too
        self.known = weakref.WeakValueDictionary()
        self.paused, self.closing, self.running, self.thread = store.fact("paused") == "1", False, None, None
        self.setting = {**specs.SETTING, **json.loads(store.fact("setting") or "{}")}
        self.followers = []                             # called after `setting` or `paused` has changed: other work under the same rules (serve/grounds)
        self._limit()
        with self.cv:
            self.queue = [self._live(ident) for ident in store.waiting()]
            for live in self.queue:
                for a in live.answers:
                    if a["state"] in ("reading", "writing"):
                        self._anew(live, a, "restart")
                if live.head["state"] == "running" and self.running is None and self._can(live):
                    self.running = live
                elif live.head["state"] == "running":
                    live.head["state"] = "queued"
                    store.save(live.head)

    def start(self) -> None:
        self._tell()
        self.thread = threading.Thread(target=self._work, daemon=True, name="comparisons")
        self.thread.start()

    def close(self) -> None:
        """What was written stays, and is asked anew after the start."""
        with self.cv:
            self.closing = True
            for live in list(self.known.values()):
                for n in list(live.runs):
                    self._halt(live, n)
                    self.store.save_answer(live.head["id"], live.answers[n])
            self.cv.notify_all()
        if self.thread is not None:
            self.thread.join(5)

    # -- in memory (the caller holds cv) --
    def _live(self, ident: str) -> Live:
        live = self.known.get(ident)
        if live is None:
            live = self.known[ident] = Live(*self.store.get(ident))
        return live

    @staticmethod
    def _base(head: dict, a: dict) -> str:
        """The model of the alias of an answer; one that was added later may be of another."""
        return head["columns"][a["column"]].get("base", head["base"])

    def _can(self, live: Live) -> bool:
        """Whether the model in use can go on with it."""
        left = [a for a in live.answers if a["state"] not in OVER]
        return not left or any(self._base(live.head, a) == self.svc.model for a in left)

    def _waits_for(self, head: dict, answers: list[dict], why: str | None) -> str | None:
        """The model that is not in use."""
        return next((self._base(head, a) for a in answers if a["state"] not in OVER), None) if why == "model" else None

    def _touch(self, live: Live, a: dict | None = None) -> None:
        self.seq += 1
        if a is None:
            live.at = self.seq
        else:
            live.seqs[a["n"]] = self.seq
        self.cv.notify_all()

    def _save(self, live: Live, a: dict | None = None) -> None:
        if live.gone:
            return
        if a is None:
            self.store.save(live.head)
        else:
            self.store.save_answer(live.head["id"], a)
        self._touch(live, a)

    def _halt(self, live: Live, n: int) -> None:
        """Ends the call of an answer: its thread finds that it is not wanted any more and writes nothing."""
        if run := live.runs.pop(n, None):
            run.cancel.set()
            if run.call is not None:
                run.call.drop()

    @staticmethod
    def _way(a: dict) -> str | None:
        """How this try is asked for: as changes, unless there is no file that could take them."""
        if not a["earlier"]:
            return None
        if a["earlier"][-1]["check"] is None:           # it was stopped, and somebody has it mended
            return "patch" if a["earlier"][-1]["finish"] == "stop" else "file"
        return "file" if {"none", "cut", "empty"}.intersection(e["kind"] for e in a["earlier"][-1]["check"]["errors"]) else "patch"

    def _clear(self, live: Live, a: dict) -> None:
        a.update(thinking="", text="", patch="", places=None, left_out=None, by=self._way(a), finish=None, error=None, why=None, check=None, total=None, ended=None, figures=dict(NO_FIGURES))
        if not a["earlier"]:
            a["speed"] = None
        live.lives[a["n"]] += 1

    def _anew(self, live: Live, a: dict, why: str) -> None:
        """It was cut. Its finished tries stay."""
        if any(a[k] for k in TEXTS):
            a["anew"] = {"why": why, "at": self.clock(), "times": (a["anew"] or {}).get("times", 0) + 1}
        self._clear(live, a)
        a["state"] = "waiting"
        self._save(live, a)

    def _order(self) -> None:
        """The queue as it is now, on disk and for whoever watches."""
        if self.running in self.queue:
            self.queue.remove(self.running)
            self.queue.insert(0, self.running)
        self.store.places([live.head["id"] for live in self.queue])
        self._look()
        self.cv.notify_all()

    def closed(self) -> bool:
        return self.router is not None and self.router.takes_none()

    # -- what is shown --
    def _state(self, live: Live, a: dict) -> tuple[str, str | None]:
        run = live.runs.get(a["n"])
        call = run.call if run is not None else None
        if call is not None and call.since is not None and a["state"] in ("waiting", "reading", "writing"):
            return "paused", call.stands
        if live.held == a["n"] and a["state"] == "waiting" and not self.paused:
            return "waiting", "busy"
        if call is not None and a["state"] in ("reading", "writing") and call.rests:
            return a["state"], "limit"
        return a["state"], a["why"]

    def _whole_state(self, live: Live) -> tuple[str, str | None, int | None]:
        """(state, why, place)"""
        state = live.head["state"]
        if state == "running":
            shown = [self._state(live, live.answers[n]) for n in live.runs]
            if self.paused:
                return "paused", "hand", None
            if self.closed():
                return "running", "engine", None
            if live.held is not None or shown and all(s == ("paused", "busy") for s in shown):
                return "running", "busy", None
            if shown and all(why == "limit" for _, why in shown):
                return "running", "limit", None
            return ("paused", "request", None) if shown and all(s == ("paused", "request") for s in shown) else ("running", None, None)
        if state == "queued":
            line = [x for x in self.queue if x is not self.running]
            place = line.index(live) + 1 if live in line else None
            why = "hand" if self.paused else "model" if not self._can(live) else "queue" if self.running is not None or place != 1 else "engine" if self.closed() else None
            return "queued", why, place
        return state, None, None

    def _look(self) -> None:
        """Marks what looks otherwise than before, though nobody wrote it: standing still, places."""
        for live in {*self.queue, *self.known.values()}:
            if (now := self._whole_state(live)) != live.shown:
                live.shown = now
                self._touch(live)
            for a in live.answers if live.runs or any(live.states) else ():
                if (now := self._state(live, a)) != live.states[a["n"]]:
                    live.states[a["n"]] = now
                    self._touch(live, a)

    def _answer(self, live: Live, a: dict, texts: bool) -> dict:
        state, why = self._state(live, a)
        drop = () if texts else TEXTS
        return {**{k: v for k, v in a.items() if k not in drop}, "state": state, "why": why, "earlier": [{k: v for k, v in t.items() if k not in drop} for t in a["earlier"]]}

    def _whole(self, live: Live, answers: bool = True) -> dict:
        state, why, place = self._whole_state(live)
        out = {**{k: v for k, v in live.head.items() if k not in specs.GONE}, "columns": [{**c, "speed": self._speeds(live.head, live.answers, i)} for i, c in enumerate(live.head["columns"])],
               "state": state, "why": why, "waits_for": self._waits_for(live.head, live.answers, why), "place": place, "seq": max(live.at, *live.seqs)}
        return {**out, "answers": [self._answer(live, a, True) for a in live.answers]} if answers else out

    @staticmethod
    def _speeds(head: dict, answers: list[dict], column: int) -> dict | None:
        return speeds([a for a in answers if a["column"] == column]) if head["asked"]["order"] == "measured" else None

    def _row(self, head: dict, answers: list[dict], shown: tuple) -> dict:
        """`answers` as they are shown."""
        asked, over = head["asked"], [a for a in answers if a["check"] is not None and a["state"] in ("done", "failed")]
        counts = {"all": len(answers), **{s: sum(a["state"] == s for a in answers) for s in ("waiting", "reading", "writing", "checking", "paused", "done", "stopped", "failed")}}
        return {**{k: head[k] for k in ("id", "title", "kind", "at", "started", "ended", "by", "base")}, "order": asked["order"], "state": shown[0], "why": shown[1], "place": shown[2], "waits_for": self._waits_for(head, answers, shown[1]),
                "repeats": asked["repeats"], "retries": asked["retries"], "temperature": asked["temperature"], "files": len(asked["files"]), "prompt": asked["prompt"][:300],
                "columns": [{"model": c["model"], "effort": c["effort"], "display": c["was"].get("display", ""), "avatar": c["was"].get("avatar", ""),
                             "speed": self._speeds(head, answers, i)} for i, c in enumerate(head["columns"])], "counts": counts,
                "checked": None if head["kind"] == "text" else {"at_once": sum(a["check"]["sound"] is True and a["try"] == 1 for a in over), "mended": sum(a["check"]["sound"] is True and a["try"] > 1 for a in over),
                                                                "faulty": sum(a["check"]["sound"] is False for a in over), "partly": sum(a["check"]["sound"] is None for a in over), "no_browser": sum(not a["check"]["browser"] for a in over), "retries": sum(a["try"] - 1 for a in over)},
                "error": next((a["error"] for a in answers if a["error"]), None)}

    def _live_row(self, live: Live) -> dict:
        return self._row(live.head, [self._answer(live, a, False) for a in live.answers], self._whole_state(live))

    def rows(self, ids: list[str] | None = None, before: int | None = None, find: str = "", limit: int = 30) -> dict:
        with self.cv:
            got = self.store.heads(ids, before, find, limit + 1)
            more, got = ids is None and len(got) > limit, got if ids is not None else got[:limit]
            rows = [self._live_row(self.known[h["id"]]) if h["id"] in self.known else self._row(h, answers, (h["state"], None, None)) for _, h, answers in got]
            return {"comparisons": rows, "next": str(got[-1][0]) if more else None}

    def get(self, ident: str) -> dict:
        with self.cv:
            return self._whole(self._live(ident))

    def line(self) -> dict:
        with self.cv:
            return {"paused": self.paused, "setting": self.shown_setting(), "running": self._live_row(self.running) if self.running else None, "waiting": [self._live_row(x) for x in self.queue if x is not self.running]}

    # -- adding --
    def served(self, name: str) -> str | None:
        v = self.svc.variants().get(name)
        return "this server has no such alias" if v is None else v.refused

    def _was(self, name: str) -> dict:
        """The alias as it is now."""
        library = getattr(self.svc, "lora_library", None)
        row = next((r for r in library.aliases()["aliases"] if r["name"] == name), None) if library is not None else None
        if row is None:
            v = self.svc.variants().get(name)
            return {"defaults": dict(v.defaults), "adapters": [{"id": x, "strength": 1.0} for x in v.adapters]} if v is not None else {}
        return {**{k: row[k] for k in WAS if row.get(k)}, "adapters": [{"id": x, "strength": row["effective"].get(x, 1.0)} for x in row["adapters"]]}

    def add(self, asked: list, one: bool) -> list[str]:
        """The ids of the new ones: all of `asked`, or Invalid and none."""
        files, wrong, good = [], {}, []
        for i, spec in enumerate(asked):
            try:
                good.append(specs.checked(spec, self.served))
                try:
                    files.append([self._file(part) for part in good[-1]["files"]])
                except (KeyError, ValueError) as exc:
                    raise Invalid({"files": str(exc.args[0])}) from None
            except Invalid as exc:
                wrong.update({k if one else f"{i}.{k}": v for k, v in exc.errors.items()})
        if wrong:
            raise Invalid(wrong)
        made = []
        for spec, parts in zip(good, files):
            ident, title, by = secrets.token_hex(6), spec.pop("title"), spec.pop("by")
            spec["files"] = [{"name": name, "type": media, "size": len(data), "file": k} for k, (name, media, data) in enumerate(parts)]
            head = {"id": ident, "title": title, "kind": spec["kind"], "state": "queued", "at": self.clock(), "started": None, "ended": None, "by": by,
                    "base": self.svc.model, "pack": self._pack(), "measured_on": None, "asked": {**spec, "title": title}, "keywords": None, "columns": [{**c, "was": self._was(c["model"])} for c in spec["aliases"]]}
            answers = []
            every = [(column, repeat) for repeat in range(1, spec["repeats"] + 1) for column in range(len(spec["aliases"]))]
            for column, repeat in sorted(every) if spec["order"] == "measured" else every:
                answers.append(self._blank(len(answers), column, repeat))
            made.append((head, answers, parts))
        try:
            with self.cv:
                if sum(x is not self.running for x in self.queue) + len(made) > WAITING_MAX:
                    raise Conflict(f"at most {WAITING_MAX} comparisons may wait")
                for head, _, parts in made:
                    for k, (_, _, data) in enumerate(parts):
                        self.store.keep(head["id"], k, data)
                self.store.add([(head, answers) for head, answers, _ in made], [x.head["id"] for x in self.queue] + [head["id"] for head, _, _ in made])
                for head, answers, _ in made:
                    self.known[head["id"]] = live = Live(head, answers)
                    self.queue.append(live)
                self._look()
                self.cv.notify_all()
        except BaseException:
            if not all(head["id"] in self.known for head, _, _ in made):
                for head, _, _ in made:
                    self.store.drop_files(head["id"])
            raise
        return [head["id"] for head, _, _ in made]

    @staticmethod
    def _blank(n: int, column: int, repeat: int) -> dict:
        """An answer that was not asked yet."""
        return {"n": n, "column": column, "repeat": repeat, "state": "waiting", "why": None, "try": 1, "check": None, "earlier": [],
                "by": None, "patch": "", "places": None, "left_out": None, "said": None, "retries": None, "total": None, "thinking": "", "text": "", "finish": None, "error": None, "anew": None, "changed": [], "started": None, "ended": None, "figures": dict(NO_FIGURES), "speed": None}

    def extend(self, ident: str, alias) -> None:
        """One alias more, asked as the others were and after them. What is there is not touched; a comparison that was over is next in the queue."""
        if why := specs.alias_fault(alias, self.served):
            raise Invalid({"aliases": why})
        with self.cv:
            live = self._live(ident)
            head, asked, line = live.head, live.head["asked"], list(self.queue)
            if len(head["columns"]) >= specs.ALIASES[1]:
                raise Conflict(f"a comparison has at most {specs.ALIASES[1]} aliases")
            alias = {"model": alias["model"], "effort": alias.get("effort")}
            here = {k: v for k, v in (("base", self.svc.model), ("pack", self._pack())) if head.get(k) not in (None, v)}      # where it is not as with the others
            new = [self._blank(len(live.answers) + r, len(head["columns"]), r + 1) for r in range(asked["repeats"])]
            more = {"columns": [*head["columns"], {**alias, "was": self._was(alias["model"]), **here}], "asked": {**asked, "aliases": [*asked["aliases"], alias]}}
            if live not in line:
                more.update(state="queued", ended=None)
                line.insert(1 if self.running is not None else 0, live)
            self.store.add([({**head, **more}, new)], [x.head["id"] for x in line])      # the disk first: when it is full nothing has changed
            head.update(more)
            self.queue = line
            live.answers += new
            live.seqs += [0] * len(new)
            live.lives += [0] * len(new)
            live.states += [None] * len(new)
            self._touch(live)
            self._look()

    def _pack(self) -> str:
        return getattr(getattr(self.svc, "benchmarks", None), "pack", "") or ""

    def _measured_on(self) -> dict:
        """What the answers are written on now: names of parts, nothing of where they are."""
        static = getattr(getattr(getattr(self.router, "shared", None), "telemetry", None), "static", None) or {}
        folder = ROOT.parent if ROOT.name == "bridge" else None         # releases/<name>/bridge
        return {"cards": [(g.get("name") or "GPU").removeprefix("NVIDIA ").removeprefix("GeForce ") for g in static.get("gpus") or ()],
                "pack": Path(self._pack()).stem if self._pack().endswith((".basalt", ".gguf")) else self._pack(),
                "release": folder.name if folder else (getattr(self.router, "build", None) or {}).get("commit") or ""}

    def _file(self, part) -> tuple[str, str, bytes]:
        if isinstance(part, dict) and part.get("type") == "kept":
            head, _ = self.store.get(str(part.get("from")))
            row = next((f for f in head["asked"]["files"] if f["file"] == part.get("file")), None)
            if row is None:
                raise KeyError("there is no such file")
            return row["name"], row["type"], self.store.read(head["id"], row["file"])
        return specs.file_of(part, self._stored)

    def _stored(self, link: str) -> bytes:
        files = getattr(getattr(self.svc, "system_tools", None), "files", None)
        if files is None:
            raise ValueError("a file needs its data: address")
        with files.opened(link, specs.BODY_MAX) as (size, read):
            data = b"".join(iter(lambda: read(256 << 10), b""))
        if len(data) != size:
            raise RuntimeError("the storage broke off")
        return data

    def file(self, ident: str, k: int) -> bytes:
        return self.store.read(self.store.get(ident)[0]["id"], k)

    # -- by hand --
    def pause(self, on: bool, ident: str | None = None) -> None:
        with self.cv:
            if ident is not None:
                live = self._live(ident)
                if live is not self.running:
                    raise Conflict("only the comparison that runs can be paused; one that waits can be moved or stopped" if live in self.queue else "it is over")
            self.paused = on
            self.store.set_fact("paused", "1" if on else "0")
            calls = [run.call for run in self.running.runs.values() if run.call is not None] if self.running is not None else []
            for call in calls:
                call.pause(on)
            self._look()
            self.cv.notify_all()
        self._follow()

    def skip(self) -> None:
        """The next one goes on in place of the one that runs, which comes behind it."""
        with self.cv:
            live, after = self.running, next((x for x in self.queue if x is not self.running and self._can(x)), None)
            if live is None or after is None:
                raise Conflict("nothing waits behind it" if live is not None else "no comparison runs")
            for n in list(live.runs):
                self._halt(live, n)
                if live.answers[n]["state"] != "checking":
                    self._anew(live, live.answers[n], "skipped")
            live.head["state"] = "queued"
            self.queue.remove(live)
            self.queue.insert(self.queue.index(after) + 1, live)
            self.running = after
            self._begin(after)
            self._save(live)
            self._order()

    def move(self, ident: str, to: str | None = None, before: str | None = None) -> None:
        with self.cv:
            live = self._live(ident)
            if live not in self.queue or live is self.running:
                raise Conflict("only one that waits can be moved")
            line = [x for x in self.queue if x is not self.running]
            at = line.index(live)
            line.remove(live)
            if before is not None:
                goal = next((i for i, x in enumerate(line) if x.head["id"] == before), None)
                if goal is None:
                    raise Conflict("the one it is to come before does not wait")
            else:
                goal = {"first": 0, "up": max(0, at - 1), "down": at + 1, "last": len(line)}.get(to)
                if goal is None:
                    raise Invalid({"to": "one of first, up, down, last"})
            line.insert(goal, live)
            self.queue = ([self.running] if self.running is not None else []) + line
            self._order()

    def set(self, ident: str, change: dict) -> None:
        wrong = {k: "unknown field" for k in set(change) - {"title", "when_busy"}}
        title = change.get("title")
        if "title" in change and (not isinstance(title, str) or not title.strip() or len(title) > specs.TITLE_MAX):
            wrong["title"] = f"a text of at most {specs.TITLE_MAX} characters, not empty"
        if wrong:
            raise Invalid(wrong)
        with self.cv:
            live = self._live(ident)
            if title is not None:
                live.head["title"] = title.strip()
            self._save(live)

    # -- the setting for all --
    def _limit(self) -> None:
        self.svc.background.limit = self.setting["limit"] if self.setting["when_busy"] == "share" else None

    def _tell(self) -> None:
        for svc in getattr(self.router, "engines", None) or [self.svc]:
            self.svc.background.tell(svc.engine)

    def _why_not(self) -> str | None:
        """Why the engine cannot hold comparisons to a limit; None when it can."""
        info = getattr(self.svc.engine, "info", None) or {}
        return None if info.get("aside") == 1 else "This engine cannot hold comparisons to a limit" if info else "The engine has not started yet"

    def shown_setting(self) -> dict:
        why = self._why_not()
        return {**self.setting, "can_limit": why is None, "why_not": why}

    def set_all(self, change: dict) -> dict:
        """What comparisons do while another request runs: at once, for those under way too."""
        with self.cv:
            now = specs.setting_of(change, self.setting)
            if change.get("limit") is not None and (why := self._why_not()):
                raise Conflict(why)
            self.setting = now
            self.store.set_fact("setting", json.dumps(now))
            self._limit()
            for run in self.running.runs.values() if self.running is not None else ():
                if run.call is not None and not run.call.alone:
                    run.call.share = now["when_busy"] == "share"
                    run.call.look()
            self._look()
            self.cv.notify_all()
        self._follow()
        self._tell()            # it may wait for the engine
        return self.shown_setting()

    def _follow(self) -> None:
        for follow in self.followers:
            follow()

    def measures(self) -> bool:
        """Whether speeds are being measured, which other work would disturb."""
        live = self.running
        return live is not None and live.head["asked"]["order"] == "measured" and not self.paused

    def stop(self, ident: str, n: int | None = None) -> None:
        """One answer, or all that are not over."""
        with self.cv:
            live = self._live(ident)
            if live not in self.queue or n is not None and self._one(live, n)["state"] in OVER:
                raise Conflict("it is over")
            for a in live.answers:
                if a["state"] not in OVER and n in (None, a["n"]):
                    self._halt(live, a["n"])
                    a.update(state="stopped", why=None, ended=self.clock())
                    self._save(live, a)
            if n is None:
                self._leave(live, "stopped")
            elif live is not self.running and all(a["state"] in OVER for a in live.answers):
                self._leave(live, "done")
            self.cv.notify_all()

    def again(self, ident: str, n: int) -> None:
        with self.cv:
            live = self._live(ident)
            a = self._one(live, n)
            if a["state"] not in OVER:
                raise Conflict("it is not over")
            a.update(earlier=[], anew=None, changed=[], started=None, said=None, retries=None, state="waiting")
            a["try"] = 1
            live.failed.pop(n, None)
            self._once_more(live, a)

    def _once_more(self, live: Live, a: dict) -> None:
        """An answer that was over is written again: its comparison is next in the queue."""
        self._clear(live, a)
        self._save(live, a)
        if live not in self.queue:
            live.head.update(state="queued", ended=None)
            self.queue.insert(1 if self.running is not None else 0, live)
            self._save(live)
            self._order()
        self.cv.notify_all()

    def mend(self, ident: str, n: int, said) -> None:
        """One try more at an answer that is over, from the file that is there. `said`: what is wrong with it, all that the alias is told; "": what the check found."""
        said = mends.cleaned(said)
        with self.cv:
            live = self._live(ident)
            a = self._one(live, n)
            model, text = live.head["columns"][a["column"]]["model"], a["text"].strip()
            if a["state"] not in OVER:
                raise Conflict("it is not over")
            if live.head["kind"] == "text":
                raise Conflict("only a page or a drawing can be mended")
            if not text and not a["earlier"]:
                raise Conflict("there is no file that could be mended; it can be run again")
            if (base := self._base(live.head, a)) != self.svc.model:
                raise Conflict(f"{base} wrote it, and another model is in use now")
            if why := self.served(model):
                raise Conflict(f"{model}: {why}")
            if not said and not ((a if text else a["earlier"][-1])["check"] or {}).get("errors"):
                raise Invalid({"said": "say what is wrong: the check found nothing"})
            if text:                                # else it was stopped before it had a file, and that try begins again
                self._next_try(a)
            a.update(said=said or None, retries=a["try"] - 1, anew=None, changed=[], state="waiting")
            live.failed.pop(n, None)
            self._once_more(live, a)

    def delete(self, ident: str) -> None:
        with self.cv:
            live = self._live(ident)
            for n in list(live.runs):
                self._halt(live, n)
            live.gone = True
            self.store.delete(ident)
            self.known.pop(ident, None)
            if live in self.queue:
                self.queue.remove(live)
                self.running = None if self.running is live else self.running
                self._order()
            self._touch(live)

    @staticmethod
    def _one(live: Live, n: int) -> dict:
        if not 0 <= n < len(live.answers):
            raise KeyError("there is no such answer")
        return live.answers[n]

    # -- the queue --
    def _begin(self, live: Live) -> None:
        live.head.update(state="running", started=live.head["started"] or self.clock())
        self._save(live)

    def _leave(self, live: Live, state: str) -> None:
        live.head.update(state=state, ended=self.clock())
        self._save(live)
        self.queue.remove(live)
        self.running = None if self.running is live else self.running
        self._order()

    def _most(self) -> int:
        """Answers at the engine at once: as many as it has places."""
        slots = getattr(self.svc.engine, "slots_for", None)
        return max(1, len(slots(None))) if slots is not None else 1

    def _work(self) -> None:
        with self.cv:
            while not self.closing:
                try:
                    self.cv.wait(self._step())
                except Exception as exc:        # noqa: BLE001 - a full disk: said, and tried again
                    print(f"[server] warning: comparisons: {type(exc).__name__}: {str(exc)[:200]}", flush=True)
                    self.cv.wait(AGAIN_S)

    def _step(self) -> float | None:
        """Starts what can be started; how long to wait for the next look."""
        self._look()
        if self.running is None and not self.paused:
            if (live := next((x for x in self.queue if self._can(x)), None)) is None:
                return None
            if self.closed():
                return 1.0
            self.running = live
            self._begin(live)
            self._order()
        live = self.running
        if live is None:
            return None
        live.held, order = None, live.head["asked"]["order"]
        if all(a["state"] in OVER for a in live.answers):
            self._leave(live, "done")
            return 0.0
        if not live.runs and not self._can(live):       # what is left is for another model
            live.head["state"], self.running = "queued", None
            self._save(live)
            self._order()
            return 0.0
        if self.paused:
            return LOOK_S if live.runs else None
        if self.closed():
            return LOOK_S if live.runs else 1.0
        for a in sorted(live.answers, key=lambda a: (a["try"] == 1, a["n"])):       # one that is mended goes before those not begun
            if a["n"] in live.runs or a["state"] not in ("waiting", "checking") or self._base(live.head, a) != self.svc.model:
                continue
            asks = a["state"] == "waiting"
            if asks and live.failed.get(a["n"], (0, 0.0))[1] > self.clock():
                if order == "measured":
                    break
                continue
            if order != "all" and live.runs or asks and sum(r.asks for r in live.runs.values()) >= self._most():
                break
            if order == "measured" and asks and not self.svc.background.free():
                live.held = a["n"]
                self._look()
                break
            run = live.runs[a["n"]] = Run()
            run.asks = asks
            threading.Thread(target=self._run, args=(live, a, run), daemon=True, name="comparison").start()
        return LOOK_S

    # -- one answer, on its own thread --
    def _run(self, live: Live, a: dict, run: Run) -> None:
        wanted = lambda: live.runs.get(a["n"]) is run       # noqa: E731
        fail = None
        try:
            later = run.asks and self._find_words(live, run, wanted) and live.head["asked"]["order"] == "measured"     # measured once the engine is still again
            if run.asks and not later:
                self._ask(live, a, run, wanted)
            if not later and wanted() and live.head["kind"] != "text":
                got = self.check(a["text"], live.head["kind"], a["finish"], run.cancel)
                with self.cv:
                    if wanted():
                        self._judge(live, a, got)
        except Refused as exc:
            fail = str(exc)
        except Exception as exc:            # noqa: BLE001 - Trouble, a connection that broke, a fault of this code: tried again a few times
            with self.cv:
                if wanted() and run.cancel.is_set():        # the background hub dropped it
                    self._anew(live, a, "dropped")
                elif wanted():
                    times = live.failed.get(a["n"], (0, 0.0))[0] + (not self.closed() and not isinstance(exc, ConnectionRefusedError))
                    live.failed[a["n"]] = (times, self.clock() + AGAIN_S)
                    if times < ATTEMPTS:
                        self._anew(live, a, "dropped")
                    else:
                        fail = f"The engine did not answer: {str(exc) or type(exc).__name__}"[:500]
        with self.cv:
            if fail is not None and wanted():
                a.update(state="failed", why="engine", error=fail, ended=self.clock())
                self._save(live, a)
            if wanted():
                del live.runs[a["n"]]
            self.cv.notify_all()

    @staticmethod
    def _next_try(a: dict) -> None:
        a["earlier"] = [*a["earlier"], {k: a[k] for k in ("try", "by", "patch", "places", "left_out", "said", "thinking", "text", "finish", "figures", "check")}]
        a["try"] += 1
        a["said"] = None

    def _judge(self, live: Live, a: dict, got: dict) -> None:
        if a["left_out"] and got["sound"] is False:       # what did not fit may be what was missing: the whole file, in the same try
            a.update(by="file", thinking=a["thinking"] and a["thinking"] + "\n\n", text="", places=None, left_out=None, finish=None, state="waiting")
            live.lives[a["n"]] += 1
            return self._save(live, a)
        a["check"] = got
        retries = live.head["asked"]["retries"] if a["retries"] is None else a["retries"]
        faulty = got["sound"] is False                 # None: not fully checked, which is nobody's fault
        if faulty and a["try"] <= retries:
            self._next_try(a)
            self._clear(live, a)
            a["state"] = "waiting"
        else:
            tries = [t["figures"] for t in a["earlier"]] + [a["figures"]]
            a.update(state="failed" if faulty else "done", why="faulty" if faulty else None, ended=self.clock(),
                     total={k: sum(f[k] for f in tries) for k in ("tokens", "thinking_tokens", "answer_tokens")} if all(f["tokens"] is not None for f in tries) else None)
            if faulty:
                a["error"] = (f"Still faulty after {a['try'] - 1} {'retry' if a['try'] == 2 else 'retries'}: " if a["try"] > 1 else "Faulty: ") + got["errors"][0]["text"]
        self._save(live, a)

    def _changed(self, column: dict) -> list[str]:
        """What a request cannot carry and is not as it was."""
        was, now = column["was"], self._was(column["model"])
        sent = {*ALIAS_SAMPLING, "reasoning_effort"} & set(was.get("defaults") or {})
        rest = lambda x: {k: v for k, v in (x.get("defaults") or {}).items() if k not in sent}       # noqa: E731
        return [k for k in ("instructions", "adapters", "skills") if (was.get(k) or None) != (now.get(k) or None)] + (["defaults"] if rest(was) != rest(now) else [])

    def _body(self, live: Live, a: dict) -> dict:
        asked, column = live.head["asked"], live.head["columns"][a["column"]]
        defaults = column["was"].get("defaults") or {}
        sampling = {k: v for k, v in defaults.items() if k in ALIAS_SAMPLING}
        if asked["temperature"] is not None:
            sampling["temperature"] = asked["temperature"]
        if sampling.get("temperature") == 0:
            sampling = {k: v for k, v in sampling.items() if k not in GREEDY_DROPS}
        prompt = asked["prompt"] + ("\n\n" + asked["instruction"] if asked["instruction"] else "") + "\n\n" + keywords.line(live.head["keywords"][a["repeat"] - 1])
        parts = [specs.part_of(f["name"], f["type"], self.store.read(live.head["id"], f["file"])) for f in asked["files"]]
        messages = [{"role": "user", "content": [*parts, {"type": "text", "text": prompt}] if parts else prompt}]
        if a["earlier"]:
            last = a["earlier"][-1]
            messages += [{"role": "assistant", "content": last["text"]}, {"role": "user", "content": mends.told(a["said"], last["check"], patches.HOW if a["by"] == "patch" else checks.WHOLE)}]
        effort = column["effort"] or defaults.get("reasoning_effort")
        return {"model": column["model"], "messages": messages, "stream": True, "stream_options": {"include_usage": True}, "tool_choice": "none", **sampling, **({"reasoning_effort": effort} if effort else {})}

    def _ask(self, live: Live, a: dict, run: Run, wanted) -> None:
        column = live.head["columns"][a["column"]]
        if why := self.served(column["model"]):
            raise Refused(f"{column['model']}: {why}")
        changed, spent = self._changed(column), {k: n or 0 for k, n in a["figures"].items()}         # a patch that did not do counts too
        while not self._asked(live, a, run, wanted, changed, spent):
            pass

    def _find_words(self, live: Live, run: Run, wanted) -> bool:
        """Whether it had to ask for them. Before the first answer is asked; one of before there were keywords gets them when something of it is asked again."""
        with live.words:
            if live.head.get("keywords") or not wanted():
                return False
            said, rounds = [], live.head["asked"]["repeats"]
            with self.svc.background.call(run.cancel, "Comparison", self.places) as call:
                with self.cv:
                    if not wanted():
                        return False
                    run.call, call.share, call.by_hand = call, self.setting["when_busy"] == "share", self.paused
                stream(self.host, self.port, self.key(), keywords.request(self.svc.model, live.head["asked"]["prompt"], rounds), call.id, run.cancel, lambda thinking, text: said.append(text))
            with self.cv:
                if not wanted():
                    return False
                run.call = None
                if run.cancel.is_set():
                    raise Trouble("dropped")
                if (found := keywords.sets("".join(said), rounds)) is None:
                    raise Trouble("it gave too few test keywords")
                live.head["keywords"] = found
                self._save(live)
        return True

    def _asked(self, live: Live, a: dict, run: Run, wanted, changed: list[str], spent: dict) -> bool:
        """One request of a try; False when its changes cannot be used and the whole file is to be asked for. `spent`: the tokens of the try so far."""
        with self.svc.background.call(run.cancel, "Comparison", self.places) as call:
            with self.cv:
                if not wanted():
                    return True
                measured = live.head["asked"]["order"] == "measured"
                run.call, call.share, call.alone, call.by_hand = call, self.setting["when_busy"] == "share" and not measured, measured, self.paused
                if measured and a["try"] == 1:
                    on, before = self._measured_on(), live.head["measured_on"]
                    live.head["measured_on"] = {**on, "mixed": before is not None and (before["mixed"] or any(before[k] != on[k] for k in on))}
                    self._save(live)
                a.update(state="reading", started=a["started"] or self.clock(), changed=changed)
                self._save(live, a)
                body = self._body(live, a)
                run.began, run.first = time.monotonic(), None
            finish, usage, timings = stream(self.host, self.port, self.key(), body, call.id, run.cancel, lambda thinking, text: self._add(live, a, run, wanted, thinking, text))
        with self.cv:
            if not wanted():
                return True
            if run.cancel.is_set():
                raise Trouble("dropped")
            run.call = None
            if measured and a["try"] == 1:
                a["speed"] = self._speed(call, run, timings)
                self._touch(live)
            tokens = usage["completion_tokens"]
            thinking = (usage.get("completion_tokens_details") or {}).get("reasoning_tokens", 0)
            for k, n in (("tokens", tokens), ("thinking_tokens", thinking), ("answer_tokens", tokens - thinking), ("prompt_tokens", usage["prompt_tokens"])):
                spent[k] += n
            live.failed.pop(a["n"], None)
            if a["by"] == "patch" and not self._patch(live, a, finish):
                a.update(by="file", thinking=a["thinking"] and a["thinking"] + "\n\n")
                self._save(live, a)
                return False
            a.update(finish=finish, figures=dict(spent))
            run.asks = False
            if live.head["kind"] == "text":
                a.update(state="done", ended=self.clock(), total={k: v for k, v in a["figures"].items() if k != "prompt_tokens"})
            else:
                a["state"] = "checking"
            self._save(live, a)
            return True

    @staticmethod
    def _speed(call, run: Run, timings: dict) -> dict:
        """Of an answer that is written, from the engine's own figures of the stretches in which nothing else ran."""
        rate = round(call.tokens / call.ms * 1000, 1) if call.tokens and call.ms > 0 else None
        why = None if rate is not None else "It was never alone at the engine while it wrote" if call.interrupted else "The engine gave no time for it"
        return {"rate": rate, "why": why, "interrupted": call.interrupted, "first_s": (run.first or {}).get("s"), "read": timings.get("prompt_n"), "reused": timings.get("cache_n")}

    @staticmethod
    def _patch(live: Live, a: dict, finish: str) -> bool:
        """Puts the changes that were written into the file of the try before; False when they cannot be used."""
        kind, wrote = live.head["kind"], a["patch"]
        if patches.blocks(wrote) == [] and checks.is_whole(wrote, kind):
            a.update(by="file", patch="", text=wrote)
            live.lives[a["n"]] += 1                 # what was told as a patch is told once more, as the text
            return True
        got = patches.patched(checks.file_of(a["earlier"][-1]["text"], kind)[0], wrote) if finish == "stop" else None
        if got is not None:
            a.update(text=checks.fenced(got[0], kind), places=got[1], left_out=got[2])
        return got is not None

    def _add(self, live: Live, a: dict, run: Run, wanted, thinking: str, text: str) -> None:
        with self.cv:
            if not wanted() or run.cancel.is_set():
                raise Trouble("dropped")
            if run.first is None:
                still = run.call is None or run.call.interrupted or run.call.stood or run.call.since is not None
                run.first = {"s": None if still else round(time.monotonic() - run.began, 2)}
            a["thinking"] += thinking
            a["patch" if a["by"] == "patch" else "text"] += text
            a["state"] = "writing"
            if (now := time.monotonic()) - run.saved >= SAVE_S:
                run.saved = now
                self.store.save_answer(live.head["id"], a)
            self._touch(live, a)

    # -- live --
    def events(self, ident: str):
        """(seq, event, data) as they come, the whole comparison first; None: nothing for a while. KeyError before the first when there is none."""
        with self.cv:
            live = self._live(ident)
        return self._events(live)

    def _events(self, live: Live):
        seen, told = -1, None                           # `told`: of each answer (its life, its try, how much of each of its TEXTS, what else is said of it)
        now = lambda: [(live.lives[a["n"]], a["try"], [len(a[k]) for k in TEXTS], self._answer(live, a, False)) for a in live.answers]     # noqa: E731
        while True:
            out = []
            with self.cv:
                newest = lambda: max(live.at, *live.seqs)       # noqa: E731
                if told is not None and not self.cv.wait_for(lambda: self.closing or live.gone or newest() > seen, ALIVE_S):
                    out = [None]
                elif self.closing:
                    return
                elif live.gone:
                    out = [(live.at, "gone", {})]
                elif told is None or len(told) != len(live.answers) or any(a["try"] not in (t[1], t[1] + 1) or a["try"] == t[1] + 1 and live.lives[a["n"]] != t[0] + 1 for a, t in zip(live.answers, told)):
                    seen, told = newest(), now()                # at the start, when an alias was added, and when more has happened than changes can say
                    out = [(seen, "snapshot", {"comparison": self._whole(live)})]
                else:
                    if live.at > seen:
                        out.append((live.at, "comparison", {"comparison": self._whole(live, False)}))
                    for a, (life, attempt, sizes, view) in zip(live.answers, told):
                        n = a["n"]
                        if live.seqs[n] <= seen:
                            continue
                        cleared = live.lives[n] != life
                        if cleared and a["try"] == attempt + 1:         # the end of the try before it
                            out += self._more(live, n, a["earlier"][-1], sizes)
                        if cleared:
                            out.append((live.seqs[n], "answer", {"answer": self._answer(live, a, False), "cleared": True}))
                        out += self._more(live, n, a, [0] * len(TEXTS) if cleared else sizes)
                        if not cleared and self._answer(live, a, False) != view:
                            out.append((live.seqs[n], "answer", {"answer": self._answer(live, a, False), "cleared": False}))
                    out.sort(key=lambda x: x[0])
                    seen, told = newest(), now()
            yield from out
            if out and out[-1] is not None and out[-1][1] == "gone":
                return
            time.sleep(TELL_S)

    @staticmethod
    def _more(live: Live, n: int, a: dict, sizes: list[int]) -> list[tuple]:
        """The event with what came of the texts of a try behind `sizes`, if anything."""
        more = {k: a[k][size:] for k, size in zip(TEXTS, sizes)}
        return [(live.seqs[n], "text", {"n": n, **more})] if any(more.values()) else []
