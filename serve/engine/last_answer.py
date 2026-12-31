"""What a page shows of a status only the engine knows. The engine answers a command between two steps of its work, so in the middle of a long
prompt the answer can take many seconds; a list of names must not wait for that."""
from __future__ import annotations

import threading
import time

OLD_S = 3.0         # an answer older than this is shown with its age


def aged(body: dict, age: float) -> dict:
    """`body` for a page, with `as_of_s` when what the engine said in it is not of now."""
    return {**body, "as_of_s": round(age)} if age >= OLD_S else body


class LastAnswer:
    """`get()` asks anew (`ask()`, one call at a time) and returns that answer when it comes within `wait_s`, else the one before; the late one
    is there for the next call. Without one before it waits for as long as `ask` does. A failure is raised, and forgets the
    last answer, except that a TimeoutError keeps it: a busy engine is not a stopped one. An answer younger than `fresh_s` is not asked for again."""

    def __init__(self, ask, wait_s: float = 0.3, fresh_s: float = 0.0):
        self._ask, self.wait_s, self.fresh_s = ask, wait_s, fresh_s
        self._lock, self._asking = threading.Lock(), None      # the event of the call under way
        self._answer = self._error = None
        self._at, self._fresh = 0.0, False      # when the answer came; it is as the engine gave it
        self._changes = 0

    def _run(self, done: threading.Event, changes: int) -> None:
        while True:
            try:
                answer, error = self._ask(), None
            except Exception as e:   # noqa: BLE001 - raised by get()
                answer, error = None, e
            with self._lock:
                if changes != self._changes and self._answer is None:       # it may be from before the change, and there is no other
                    changes = self._changes
                    continue
                self._asking = None
                if changes != self._changes:
                    pass                                                    # the one known has the change; the next call asks again
                elif error is None:
                    self._answer, self._error, self._at, self._fresh = answer, None, time.monotonic(), True
                elif not isinstance(error, TimeoutError) or self._answer is None:
                    self._answer, self._error = None, error
            return done.set()

    def begin(self) -> threading.Event:
        """Asks, unless a call is under way, and waits for nothing."""
        with self._lock:
            return self._begin()

    def _begin(self) -> threading.Event:
        done = self._asking
        if done is None:
            done = self._asking = threading.Event()
            threading.Thread(target=self._run, args=(done, self._changes), name="engine-status", daemon=True).start()
        return done

    def look(self) -> tuple:
        """`get()`, and how many seconds ago the engine said it."""
        with self._lock:
            known = self._answer is not None
            if known and self._fresh and time.monotonic() - self._at < self.fresh_s:
                return self._answer, 0.0
            done = self._begin()
        done.wait(self.wait_s if known else None)
        with self._lock:
            if self._error is not None:
                raise self._error
            return self._answer, time.monotonic() - self._at

    def get(self):
        return self.look()[0]

    def change(self, to) -> None:
        """The engine has taken a change: the answer known becomes `to(it)`, and one asked for before the change does not count."""
        with self._lock:
            self._changes += 1
            if self._answer is not None:
                self._answer, self._fresh = to(self._answer), False


    def put(self, answer) -> None:
        """The engine has said this with a change that it took."""
        with self._lock:
            self._changes += 1
            self._answer, self._error, self._at, self._fresh = answer, None, time.monotonic(), False


class PerEngine:
    """The last answer of every engine to `ask(svc)`. Another process of an engine begins without one, and so does a wake (`loaded`)."""

    def __init__(self, ask, fresh_s: float = 0.0):
        self._ask, self.fresh_s = ask, fresh_s
        self._lock, self._of = threading.Lock(), {}     # engine -> (its process, LastAnswer)

    def of(self, svc) -> LastAnswer:
        engine = svc.engine
        gen = getattr(engine, "gen", 0)
        with self._lock:
            if engine not in self._of or self._of[engine][0] != gen:
                self._of[engine] = gen, LastAnswer(lambda: self._ask(svc), fresh_s=self.fresh_s)
            return self._of[engine][1]

    def loaded(self, svc) -> None:
        """The engine has started or woken: it is asked now, before a long prompt keeps it from answering the first look."""
        with self._lock:
            self._of.pop(svc.engine, None)
        self.of(svc).begin()
