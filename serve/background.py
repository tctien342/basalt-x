"""The server's own work on the engine (facts, answers for scripts, test reports, the note curator, the dream) that gives way to the owner's requests.

A task makes its call inside `Background.call(cancel)` and sends the call's `id` in the header HEADER; the id names a call of this
process, so no client can pass for one. While a request of the owner runs (`begin` .. `end`), and GO_ON_S after the last one, every call
is held: its batch slot sits out the engine's rounds with all its state (BHOLD), a prompt read gives way (BYIELD), one that has not begun
waits. Then it goes on from the same token. `cancel` is set, and the task asks again later, when the owner needs the slot (the newest
first), after HELD_S, before a sleep, an unload or a change of the adapters, for another model, and on an engine that cannot hold.

An answer of a comparison (`Call.share` set, serve/compare) keeps its text instead: it gives its slot up when a request needs one and goes on in another later, and it may run beside
the owner's requests. It too is dropped after HELD_S, before a sleep and for another model. One whose speed is measured (`Call.alone`) runs only while
nothing else does (`Background.free`): it gives its slot up for whatever comes, and what the engine says of the stretches between is added up in `wrote`.
`Background.limit` holds all that share together to a part of the engine: the engine does it (`tell`; GEN key `aside=1`, src/program/serve/row_budget.hpp), but for the
reading of a prompt, which it does in one go: the next one waits here, before it asks for the control lines, until the last one is paid for (`Call.rests`).

Nobody goes on with such a call, so the engine keeps none of them (`_keep` 0 in Service.run): what one has read stays in its slot, for the next one
with the same start, until a request wants the slot, and goes to no cache. The same for a call with ONCE as its id. Only the read-ahead
(serve/warm.py), which sets no `keep`, is kept."""
from __future__ import annotations

import contextlib
import secrets
import threading
import time

from serve.engine.errors import EngineDied

HEADER = "x-basalt-background"
ONCE = "once"           # the header of a call of the server's own that a request of the owner waits for: it is held by nobody
INSIDE = "inside"       # the header of a decision that a running request waits for: a request like the owner's in all but that a change of the pack does not hold it
AT_ONCE = 3             # calls side by side: the engine has four places, one stays the owner's
GO_ON_S = 1.0           # after the owner's last request: a tool call later an agent's next one is there
QUIET_S = 2.0           # so long nothing else ran before an answer that is measured begins or goes on
HELD_S = 1800.0
PAUSED = "paused, a request is running"
GENERATES = {"/v1/chat/completions", "/v1/messages", "/v1/responses", "/v1/completions", "/api/v1/generate", "/api/extra/generate/stream"}


class Call:
    def __init__(self, hub, cancel: threading.Event, what: str = ""):
        self.hub, self.cancel, self.id = hub, cancel, secrets.token_hex(8)
        self.what = what or "Own work"  # for the page, as the jobs of serve/helper.py are called
        self.svc = None                 # the model that answers it, once the request is there
        self.thread = None              # its request's
        self.since = None               # held since
        self.stood = 0.0                # seconds it was held before that
        self.in_slot = False
        self.held = None                # the batch slot whose answer stands still for the owner (BHOLD)
        self.turn = lambda: None        # the engine's: looks at `waits` and `cancel` again at once
        # An answer the owner will read later (serve/compare/center.py), None for all else. True: it runs beside the requests and stands still only while one
        # waits for a slot or for its prompt's turn; False: it stands still for every request. Either way it keeps its text when it gives its slot up.
        self.share: bool | None = None
        self.by_hand = False            # the owner paused it
        self.needed = lambda: False     # the engine's, of one that shares: a request waits for what this one would take or has
        self.leaving = self.apart = False       # it is to give its slot up; it has, and is not in one again yet
        self.tools: tuple[str, ...] = ()        # the switches of its alias's tools that hold for it (Tools.only); a call that asks for none (tool_choice) needs none
        self.alone = False              # its speed is measured: it stands still for whatever else runs
        self.interrupted = 0            # how often it gave its slot up
        self.clean = False              # the engine's: nothing else ran when this stretch began
        self.tokens, self.ms = 0, 0.0   # written in the clean stretches, and the engine's own time for them

    def holdable(self) -> bool:
        return self.svc is not None and getattr(self.svc.engine, "can_hold", False) is True

    def waits(self) -> bool:
        """Whether it must stand still now; it is dropped when it has for too long."""
        now, still = self.hub.clock(), self.by_hand or (not self.hub.free(self) if self.alone else self.needed() if self.share else self.hub.busy())
        if not still and not self.apart:
            self.stood, self.since = self.stood + (now - self.since if self.since else 0.0), None
            return False
        self.since = self.since or now
        if still and now - self.since >= HELD_S:
            self.cancel.set()
        return still

    @property
    def stands(self) -> str | None:
        """Why it stands still, None when it does not: the owner paused it, a request goes first, or it is measured and something else runs."""
        return None if self.since is None else "hand" if self.by_hand else "busy" if self.alone else "request"

    @property
    def rests(self) -> bool:
        """Whether the limit keeps it still for a prompt that one of those that share has read."""
        return bool(self.share) and not self.alone and self.hub.owes()

    def stood_s(self) -> float:
        return self.stood + (self.hub.clock() - since if (since := self.since) is not None else 0.0)

    def look(self) -> None:
        with contextlib.suppress(EngineDied):       # the call hears of it by itself
            self.turn()

    def drop(self) -> None:
        self.cancel.set()
        self.look()

    def give_up(self) -> None:
        """The owner needs its slot: a call of the server's own is dropped, an answer that will be read goes on later in another one."""
        if self.share is None:
            return self.drop()
        self.interrupted += self.in_slot and not self.leaving
        self.leaving = True
        self.look()

    def wrote(self, last: dict) -> None:
        """The engine's: a stretch is over, `last` are its figures."""
        if self.clean and last and last.get("generated") and last.get("decode_ms"):
            self.tokens, self.ms = self.tokens + int(last["generated"]), self.ms + float(last["decode_ms"])
        self.clean = False

    def pause(self, on: bool) -> None:
        """By hand. It may be long, so its slot is free meanwhile."""
        self.by_hand = on
        if on and self.in_slot:
            self.give_up()
        else:
            self.look()


class Background:
    def __init__(self, clock=time.monotonic):
        self.clock, self.lock, self.calls = clock, threading.Lock(), {}         # {id: Call}, the oldest first
        self.places = threading.Semaphore(AT_ONCE)
        self.owners, self.ended = 0, float("-inf")
        self.uses, self.used_at = 0, float("-inf")      # what else uses the engine now; when something last did, but for the answers that are measured
        self.limit, self.telling = None, threading.Lock()       # {"unit": "percent" | "tokens", "value"} for all that share together, while something else runs
        self.read_s, self.read_at = 0.0, float("-inf")  # the last prompt that one of them read beside something else, in seconds, and when it was read
        self.tenant = lambda: False                     # whether something else computes on the cards (serve/train/runner.py)

    @contextlib.contextmanager
    def call(self, cancel: threading.Event, what: str = "", places: threading.Semaphore | None = None):
        """One call, once one of the places is free (or `cancel` is set). A block inside a block of the same `cancel` is the same call.
        `places`: a task's own instead of the shared ones, for work at night."""
        around = next((c for c in self._all() if c.cancel is cancel), None)
        if around is not None:
            yield around
            return
        call, place, places = Call(self, cancel, what), False, places or self.places
        try:
            while not cancel.is_set() and not (place := places.acquire(timeout=0.2)):
                pass
            with self.lock:
                self.calls[call.id] = call
            self._clear(call)
            yield call
        finally:
            with self.lock:
                self.calls.pop(call.id, None)
                if not call.alone:
                    self.used_at = self.clock()
            if place:
                places.release()

    @contextlib.contextmanager
    def turn(self, cancel: threading.Event, what: str = ""):
        """`call` for a task that asks one thing after another: the block begins when no request of the owner runs."""
        with self.call(cancel, what) as call:
            while call.waits() and not cancel.wait(0.1):
                pass
            yield call

    def of(self, ident: str | None, svc) -> Call | None:
        """The call that a request to `svc` belongs to, None for a request of the owner."""
        call = self.calls.get(ident or "")
        if call is not None:
            call.svc, call.thread = svc, threading.get_ident()
        return call

    def _all(self) -> list[Call]:
        with self.lock:
            return list(self.calls.values())

    def busy(self) -> bool:
        return self.owners > 0 or self.lately()

    def lately(self) -> bool:
        return self.clock() - self.ended < GO_ON_S

    def free(self, but: Call | None = None) -> bool:
        """Whether nothing but this call uses the engine or its cards, and nothing has for QUIET_S."""
        with self.lock:
            busy = self.owners > 0 or self.uses > 0 or any(c is not but and not c.by_hand for c in self.calls.values())
        if self.tenant():
            self.used_at = self.clock()
        return not busy and self.clock() - self.used_at >= QUIET_S

    def tell(self, engine) -> None:
        """The limit, to an engine that can hold to it (INFO aside=1): after each start and wake, for it keeps none, and at a change."""
        if (getattr(engine, "info", None) or {}).get("aside") != 1 or getattr(engine, "asleep", False) is True:
            return
        with self.telling:
            limit = self.limit
            lines = [f"SET aside-{'share' if limit['unit'] == 'percent' else 'tokens'} {limit['value']}"] if limit else ["SET aside-share 0", "SET aside-tokens 0"]
            try:
                for line in lines:
                    engine.set_command(line, timeout=10.0)
            except (EngineDied, TimeoutError, ValueError) as exc:       # late: it is on its way to the engine; ended or asleep: told at the next start
                print(f"[server] warning: the limit of the comparisons: {exc}", flush=True)

    def _beside(self) -> bool:
        """Whether something runs that is not one of those that share."""
        with self.lock:
            return self.owners > 0 or any(c.share is None and c.in_slot and c.since is None for c in self.calls.values())

    def _due(self) -> float:
        """Seconds until the last prompt that was read is paid for; 0 without a limit on the engine's time."""
        limit = self.limit
        return max(0.0, self.read_at + self.read_s * (100 / limit["value"] - 1) - self.clock()) if limit and limit["unit"] == "percent" else 0.0

    def owes(self) -> bool:
        return self._due() > 0 and self._beside()

    def read(self, ms: float) -> None:
        """The engine's: one of those that share has read a prompt for so long. What an earlier one still owes comes on top."""
        if (limit := self.limit) and limit["unit"] == "percent" and self._beside():
            self.read_s, self.read_at = ms / 1000 + self._due() / (100 / limit["value"] - 1), self.clock()

    def _clear(self, by: Call | None = None) -> None:
        """Something comes: an answer that is measured is out of its slot before it reaches the engine."""
        for call in self._all():
            if call.alone and call is not by and call.in_slot:
                call.give_up()

    @contextlib.contextmanager
    def using(self):
        """Work at the engine that is neither a request nor a call (vectors, decisions): it holds nobody but the answers that are measured."""
        with self.lock:
            self.uses += 1
        self._clear()
        try:
            yield
        finally:
            with self.lock:
                self.uses, self.used_at = self.uses - 1, self.clock()

    def begin(self, svc) -> None:
        """A request of the owner to `svc` is there: every call stands still before it is read."""
        with self.lock:
            self.owners += 1
        self._clear()
        for call in self._all():
            if call.svc is svc and call.holdable():
                call.look()
            elif call.svc is not None:          # its model may have to go for this one, or it cannot be held
                call.drop()

    def end(self) -> None:
        with self.lock:
            self.owners, self.ended = self.owners - 1, self.clock()
            self.used_at = self.ended

    def give_way(self) -> None:
        """The calls that cannot be held."""
        for call in self._all():
            if not call.holdable():
                call.cancel.set()

    def drop_all(self) -> None:
        """The server stops for another model: whoever asked asks again after it."""
        for call in self._all():
            call.drop()

    def make_room(self) -> None:
        """A request waits for an adapter's seat, which a call keeps to its end: the newest comparison's answer goes, one at a time, and is asked anew."""
        ours = [c for c in self._all() if c.share is not None and c.svc is not None]
        if ours and not any(c.cancel.is_set() for c in ours):
            ours[-1].drop()

    def drop_held(self, wait_s: float = 3.0) -> None:
        """Before something that a held call must not outlive: they are gone when this returns, or on their way."""
        held = [c for c in self._all() if c.since is not None]
        for call in held:
            call.drop()
        until = time.monotonic() + wait_s
        while held and time.monotonic() < until and any(c.id in self.calls for c in held):
            time.sleep(0.02)

    def aside(self, svc, by_hand: bool = False) -> int:
        """The calls to `svc` that stand still without a slot: they are in nobody's way, and no request waits behind them. `by_hand`: those that the owner paused."""
        return sum(c.svc is svc and c.since is not None and not c.in_slot and (c.by_hand or not by_hand) for c in self._all())

    def threads(self) -> dict:
        """{the thread of its request: call}, as the books of a service name theirs (`st["thread"]`)."""
        return {c.thread: c for c in self._all() if c.thread is not None}

    def held(self, cancels) -> bool:
        """Whether a call with one of these `cancel` events stands still."""
        return any(c.since is not None and c.cancel in cancels for c in self._all())
