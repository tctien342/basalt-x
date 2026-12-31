"""The one entry of the server: `Infinity.turn` takes the messages of a request and gives those to send, and the fold that is due as `Work`. No threads: the caller takes the steps
of the work when it likes, one after the other, and may stop between any two."""
from __future__ import annotations

import hashlib
import secrets
import sqlite3
from collections import OrderedDict
from contextlib import suppress
from dataclasses import dataclass, field

from . import fold, history, machine, render, search, summary, tree
from .budget import Budget, budget
from .store import Lost, Store

LEASE = 600.0               # seconds without a step after which another request goes on with a fold
TRIES = 2                   # replies the model may give for one piece
KNOWN = 200_000             # messages whose size is remembered


@dataclass
class Turn:
    messages: list                          # to send
    work: "Work | None" = None              # a fold to go on with in the background
    sync: bool = False                      # the messages do not fit: the work comes first (`Infinity.settle`)
    fold: dict | None = None                # for `context_fold`
    lanes: dict | None = None               # for GET /v1/context/<conversation>
    problem: str = ""                       # why Infinity cannot work here; the messages are then as they came
    notice: str = ""                        # for the user: the rules take more than their share
    tokens: int = 0                         # of the messages, without the fixed part


@dataclass
class _Talk:
    lead: list
    rows: list
    rest: list
    keys: list
    sizes: list = field(default_factory=list)       # tokens of each turn with what goes along with it
    tail: int = 0                                   # of `rest`
    tools: bool = True                              # whether the request has the two tools: else nothing names them


class Infinity:
    """`count(text)`: tokens. `hide(text)`: without the owner's keys (serve/workspace.py). `read(message)`: the messages that the model reads for this one, when the server
    adds something to it; they are only counted. `tell(text)`: a line for the server's log, without a word of the conversation."""

    def __init__(self, store: Store, count, hide=str, read=lambda message: [message], tell=lambda text: None):
        self.store, self.hide, self.read, self.tell, self.owner = store, hide, read, tell, secrets.token_hex(6)
        self.count, self._sizes, self._states, self._clips, self._texts = count, OrderedDict(), OrderedDict(), OrderedDict(), OrderedDict()

    @staticmethod
    def _once(known: OrderedDict, key, make, most: int):
        """What `make` gave for this key the last time."""
        if (got := known.get(key)) is None:
            got = known[key] = make()
            if len(known) > most:
                known.popitem(last=False)
        return got

    @staticmethod
    def _key(message: dict) -> bytes:
        now = hashlib.sha256(f"{message.get('role')}\0{history.pictures(message)}\0{history.packed(message.get('tool_calls'))}".encode("utf-8", "replace"))
        ours = history.packed({k: v for k, v in message.items() if k[:1] == "_"})         # what the server wrote at it
        for text in (*history.texts(message), message.get("reasoning_content") or message.get("reasoning") or "", ours):
            now.update(b"\0" + str(text).encode("utf-8", "replace"))
        return now.digest()

    def _size(self, message: dict) -> int:
        return self._once(self._sizes, self._key(message), lambda: sum(render.message_size(m, self.count) for m in self.read(message)), KNOWN)

    def _clipped(self, message: dict, seq: int, limits: tuple, tools: bool = True) -> dict:
        if self._size(message) <= min(limits):
            return message
        got = self._once(self._clips, (self._key(message), seq, limits, tools), lambda: ((got if tools else render.unnamed(got)) if (got := render.clipped(message, seq, limits, self.count)) is not message else got,), 1000)[0]
        return message if got == message else got

    def _text(self, state: render.State, tools: bool = True) -> tuple[str, int, dict]:
        """(the notes, their tokens, the tokens of each lane)"""
        def make():
            text = render.ledger(state, self.count) if tools else render.unnamed(render.ledger(state, self.count))
            return text, self.count(text) + render.MESSAGE, {k: render.lines_size(v, self.count) for k, v in render.parts(state, self.count).items()}, state
        return self._once(self._texts, (id(state), tools), make, 32)[:3]

    def _talk(self, messages: list, tools: bool = True) -> _Talk:
        lead, rows, rest = history.turns(messages)
        talk = _Talk(lead, rows, rest, history.digests(rows), tools=tools)
        talk.sizes = [sum(map(self._size, (*t.before, t.message))) for t in rows]
        talk.tail = sum(map(self._size, rest))
        return talk

    def _state(self, row: dict) -> render.State:
        """States never change: the last ones stay in memory."""
        return self._once(self._states, row["id"], lambda: self.store.state(row), 32)

    def _kids(self, n: tree.Node) -> list:
        return [k if isinstance(k, tree.Node) else self.store.nodes([k])[0] for k in n.kids]

    def _take(self, talk: _Talk, b: Budget) -> tuple[render.State | None, render.State | None, int]:
        """(the state for this history, the one it takes the place of if this is its first turn, the turns it needs)."""
        rows = [r for r in self.store.renders(talk.keys, None, machine.USABLE) if r["cut"] < len(talk.rows)]
        if not rows:
            return None, None, 0
        behind = lambda r: sum(talk.sizes[r["cut"]:]) + talk.tail
        row = next((r for r in rows if r["base"] == b.base), None)
        if row is None or behind(row) > b.due and row["cut"] < rows[0]["cut"]:      # one made for another base: what leaves most word for word, else the shortest
            row = next((r for r in reversed(rows) if behind(r) <= b.tail), rows[0])
        state = self._state(row)
        if row["base"] != b.base:
            state = render.fit(state, b, self.count, self._kids)
            with suppress(sqlite3.OperationalError):        # it is made again then
                self.store.made(talk.keys, state, row["upto"], b.fixed)
        elif row["state"] == "ready":
            before = next((r for r in rows if r["id"] != row["id"] and r["base"] == b.base), None)
            try:
                self.store.go(row, machine.move("ready", "swapped"))
                return state, self._state(before) if before else render.State(0, b.base), row["upto"]
            except (Lost, sqlite3.OperationalError):
                pass
        return state, None, row["upto"]

    def _tokens(self, talk: _Talk, state: render.State | None) -> tuple[int, int]:
        """(tokens of the notes, of what is there word for word)."""
        if state is None or not any(state.limits):
            return 0, sum(talk.sizes) + talk.tail
        kept = sum(sum(self._size(self._clipped(m, i, state.limits, talk.tools)) for m in (*t.before, t.message)) if talk.sizes[i] > min(state.limits) else talk.sizes[i]
                   for i, t in enumerate(talk.rows[state.cut:], state.cut))
        return self._text(state, talk.tools)[1] if state.cut else 0, kept + talk.tail

    def _view(self, talk: _Talk, state: render.State) -> list:
        return render.view(talk.lead, talk.rows, talk.rest, state, self._text(state, talk.tools)[0], lambda m, seq, limits: self._clipped(m, seq, limits, talk.tools))

    def turn(self, messages: list, base: int, fixed: int, tools: bool = True) -> Turn:
        """`messages`: a request's whole history in the form of serve/prepare.py, `fixed`: tokens of the system text and the tools. `tools`: whether
        `TOOLS` are among them; the fold that is due reads ahead what a next request of the same kind gets."""
        try:
            b = budget(base, fixed)
        except ValueError as exc:
            return Turn(messages, problem=str(exc))
        talk = self._talk(messages, tools)
        if not talk.rows:
            return Turn(messages)
        broken = ""
        try:
            self.store.append(talk.keys, talk.rows)
        except sqlite3.OperationalError as exc:         # a full disk: what is there can still be read, and the next request brings the messages again
            broken = f"the notes cannot be written: {exc}"
        whole, state, was = sum(talk.sizes) + talk.tail, None, None
        if whole > b.due:
            state, was, _ = self._take(talk, b)
        notes, kept = self._tokens(talk, state)
        size, info = notes + kept, None
        out = messages if state is None else self._view(talk, state)
        turn = Turn(out, tokens=size, lanes=self._lanes(state, b, notes, kept))
        if was is not None:
            turn.fold = _info("swapped", sum(self._tokens(talk, was)), size, state)
        if state and self._text(state)[2]["pins"] > b.pins:
            turn.notice = f"The user's rules take more than their {b.pins:,} tokens of the context; none was left out."
        turn.notice = turn.notice or broken
        turn.sync = size > b.hard
        if kept <= b.due and not turn.sync:
            return turn
        try:
            turn.work = None if broken else self._work(talk, state, b, out, size, turn.sync)
        except sqlite3.OperationalError as exc:
            broken = turn.notice = f"the notes cannot be written: {exc}"
        if turn.work:
            turn.fold = _info("sync" if turn.sync else machine.SHOWN[turn.work.row["state"]], size, 0, state)
        elif turn.sync:
            turn.problem = broken or f"the messages take {size:,} tokens, {b.hard:,} fit, and nothing more can be folded"
        elif turn.fold is None and self._going(talk, state, b):
            turn.fold = _info("folding", size, 0, state)
        return turn

    def _going(self, talk: _Talk, state, b: Budget) -> dict | None:
        """The fold that is under way behind the present cut."""
        at = state.cut if state else 0
        return next((r for r in self.store.renders(talk.keys, b.base, machine.WORKING) if r["cut"] > at or r["job"]["limits"] != list(state.limits if state else (0, 0))), None)

    def _work(self, talk: _Talk, state, b: Budget, shown: list, size: int, now: bool) -> "Work | None":
        """A new fold, or one whose worker is gone. None: somebody is at it, or it was given up at this very cut."""
        if row := self._going(talk, state, b):
            if not now and row["owner"] == self.owner and self.store.clock() - row["at"] < LEASE:
                return None
            try:
                row = self.store.go(row, row["state"], owner=self.owner)
            except Lost:
                return None
            return Work(self, talk, state, b, shown, size, row)
        lo = state.cut if state else 0
        cut, limits = fold.plan(talk.rows, talk.sizes, lo, b)
        if cut == lo and (not now or limits == (state.limits if state else None)):
            return None
        given_up = [r for r in self.store.renders(talk.keys, b.base, ("abort",)) if r["cut"] == cut and r["job"]["limits"] == list(limits)]
        if len(given_up) > now:             # one more try when nothing else is left
            return None
        plain = limits == (b.spill, b.tail)
        job = {"lo": lo, "limits": limits, "ends": fold.pieces(talk.rows, talk.sizes, lo, cut, b), "ledgers": [], "tries": 0, "from_log": 0, "fixed": b.fixed}
        return Work(self, talk, state, b, shown, size, self.store.begin(talk.keys, cut if cut and plain else len(talk.rows), cut, b.base, self.owner, job))

    def settle(self, messages: list, base: int, fixed: int, model=None, tools: bool = True, alone: bool = False) -> Turn:
        """`turn`, with the folds done first that it cannot do without. Without a `model` the notes come from the log at once."""
        for _ in range(4):
            turn = self.turn(messages, base, fixed, tools)
            if not turn.sync or turn.work is None:
                return turn
            turn.work.run(model, alone=alone)
        turn.problem = turn.problem or f"the messages take {turn.tokens:,} tokens after folding"
        return turn

    def _lanes(self, state, b: Budget, notes: int, kept: int) -> dict:
        used, nodes, stored = {"pins": 0, "facts": 0, "flow": 0}, [], 0
        if state:
            said = self._text(state)[2]
            used = {"pins": said["pins"], "facts": said["facts"], "flow": said["flow"] + said["open"]}
            nodes = [{"id": n.name, "level": n.level, "status": n.status, "title": self.hide("; ".join(n.titles)), "tokens": n.tokens, "lo": n.lo, "hi": n.hi - 1} for n in state.flow]
            stored = len(state.store)
        return {"budget": {"pins": b.pins, "facts": b.facts, "flow": b.flow, "tail": b.due, "out": b.out, "total": b.room}, "used": {**used, "tail": kept, "out": 0, "total": notes + kept},
                "nodes": nodes, "archived": stored}

    def look(self, messages: list, base: int | None = None) -> dict | None:
        """The state of a conversation as `Turn.lanes` has it, None when it was never folded. Reads only. `messages` may go on behind what the last request had or end before it:
        the longest beginning that has a state counts. `base`: the one of the alias, when the conversation has states for several."""
        talk = self._talk(messages)
        rows = [r for r in self.store.renders(talk.keys, None, ("swapped",)) if r["cut"]] if talk.rows else []
        row = next((r for r in rows if r["base"] == base), rows[0] if rows else None)
        if row is None:
            return None
        state = self._state(row)
        return self._lanes(state, budget(row["base"], row["job"]["fixed"]), *self._tokens(talk, state))

    # ---- what the model and the user ask for ----

    def search(self, messages: list, query: str) -> dict:
        _, rows, _ = history.turns(messages)
        return search.context_search(self.store, history.digests(rows), query, self.hide)

    def open(self, messages: list, ident: str, limit: int, offset: int = 0, max_tokens: int | None = None) -> dict:
        """`limit`: the most tokens of an answer, `budget(base, fixed).spill`."""
        _, rows, _ = history.turns(messages)
        return search.context_open(self.store, history.digests(rows), rows, ident, self.count, limit, offset, max_tokens, self.hide)

    def forget(self, messages: list, others=()) -> None:
        """`others`: conversations that stay. What they have of this one stays with them."""
        if rows := history.turns(messages)[1]:
            keys = history.digests(rows)
            theirs = {k for o in others for k in history.digests(history.turns(o)[1])}
            self.store.forget(keys, sum(k in theirs for k in keys))
            self._states.clear()


def _info(state: str, before: int, after: int, now: render.State | None) -> dict:
    nodes = (*now.store, *now.flow) if now else ()
    return {"state": state, "before": before, "after": after, "nodes": len(nodes), "levels": max((n.level for n in nodes), default=0)}


class Work:
    """One fold. `step` takes one step and writes it down; `run` takes them all. A `model(request) -> reply` or a `warm(messages)` that raises leaves the fold where it is."""

    def __init__(self, owner: Infinity, talk: _Talk, state, b: Budget, shown: list, size: int, row: dict):
        self.home, self.talk, self.old, self.b, self.shown, self.size, self.row = owner, talk, state, b, shown, size, row
        self.new: render.State | None = None

    @property
    def state(self) -> str:
        return self.row["state"]

    @property
    def info(self) -> dict:
        """For `context_fold`."""
        return _info(machine.SHOWN.get(self.state, self.state), self.size, sum(self.home._tokens(self.talk, self.new)) if self.new else 0, self.new or self.old)

    def _go(self, to: str, **more) -> str:
        self.row = self.home.store.go(self.row, machine.move(self.state, to), **more)
        return to

    def touch(self) -> None:
        """Somebody is still at it, however long the step takes. `store.Lost` as in `step`."""
        self.row = self.home.store.go(self.row, self.state)

    def leave(self) -> None:
        """Nobody is: the next request goes on with it at once. A question that was cut off does not count."""
        job = self.row["job"]
        self.row = self.home.store.go(self.row, self.state, owner="", job={**job, "tries": max(0, job["tries"] - 1)})

    def abort(self, why: str) -> str:
        return self._go("abort", why=why)

    def run(self, model=None, warm=None, alone: bool = False) -> str:
        try:
            while self.state in machine.WORKING:
                self.step(model, warm, alone)
        except Lost:
            return "lost"
        return self.state

    def step(self, model=None, warm=None, alone: bool = False) -> str:
        """The state after it. `store.Lost`: another request goes on with this fold. `alone`: `model` has not read the conversation, so each question brings its part along."""
        job = self.row["job"]
        if self.state == "plan":
            return self._go("summarize")
        if self.state == "summarize":
            done = len(job["ledgers"])
            return self._go("verify") if done == len(job["ends"]) else self._piece(job, job["ends"][done - 1] if done else job["lo"], job["ends"][done], model, alone)
        if self.state == "verify":
            cut = self.row["cut"]
            try:
                self.new = fold.build(self.old, job["ledgers"], self.talk.rows, cut, tuple(job["limits"]), self.b, self.home.count)
                now, before = sum(self.home._tokens(self.talk, self.new)), sum(self.home._tokens(self.talk, self.old))
                if now >= before:
                    raise fold.Refused(f"{now:,} tokens after the fold, {before:,} before")
            except fold.Refused as exc:
                self.new = None
                return self.abort(str(exc))
            return self._go("warm", made=(self.new, self.talk.keys))
        if self.state == "warm":
            self.new = self.new or self.home._state(self.row)
            if warm:
                warm(self.home._view(self.talk, self.new))
            return self._go("ready")
        return self.state

    def _piece(self, job: dict, lo: int, hi: int, model, alone: bool) -> str:
        rows, b, count = self.talk.rows[lo:hi], self.b, self.home.count
        if model is None or job["tries"] >= TRIES:
            ledger = summary.from_log(rows, lo, hi, count, b.node - 100)        # its title and marks stand in the note too
            job = {**job, "from_log": job["from_log"] + 1}
        else:
            tasks, rules = fold.open_tasks(self.old, job["ledgers"]), fold.rules(self.old, job["ledgers"])
            limit, part = min(b.out, 4 * b.node + 2000), f"m{lo}-{hi - 1}"
            wrong = next((r["why"] for r in reversed(job.get("refused", [])) if r["part"] == part), "") if job["tries"] else ""
            spill = lambda text, seq: render.clip(text, b.spill, f"m{seq}", count)
            question = lambda shown: summary.ask(rows, lo, hi, limit, tasks, rules, spill, shown, wrong)
            asked = question(self.shown if self.size <= b.hard and not alone else None)
            if self.size + count(asked["messages"][-1]["content"]) + limit > b.hard + b.out and len(asked["messages"]) > 1:
                asked = question(None)                                      # the index of very many short messages does not fit behind them
            self._go("summarize", job={**job, "tries": job["tries"] + 1})       # before the call: one that never ends counts as well
            job, reply = self.row["job"], ""
            try:
                reply = model(asked)
                ledger = summary.check(reply, rows, lo, hi, count, limit, tasks, rules)
            except (ValueError, TimeoutError) as exc:
                no = {"part": part, "try": job["tries"], "why": " ".join(str(exc).split())[:200] or type(exc).__name__, "tokens": count(reply or "")}
                self.home.tell(f"no use of an answer about {part}, try {no['try']}: {no['why']} ({no['tokens']:,} tokens)")
                self._go("summarize", job={**job, "refused": [*job.get("refused", []), no]})
                if isinstance(exc, TimeoutError):
                    raise
                return self.state
            ledger["facts"] = [*summary.log_facts(rows, lo), *summary.user_facts(rows, lo, ledger), *ledger["facts"]]
        return self._go("summarize", job={**job, "ledgers": [*job["ledgers"], ledger], "tries": 0})
