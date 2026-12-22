"""A request the engine refuses for LoRA room waits for it: its run is made again when another run ends."""
from __future__ import annotations

import itertools
import threading
import time

from serve.engine.errors import LoraNoRoom

WAIT_S = 120.0      # how long a request waits for room, in all, before its 503
RETRY_S = 5.0       # it is sent again after this long though no run has ended
SETTLE_S = 1.0      # a retry the engine has not answered yet holds the younger ones back this long
BEAT_S = 10.0       # a waiting request yields a heartbeat (None, as the engine's) this often
POLL_S = 0.1        # how often a waiting request looks at its cancel


class RoomWait:
    """The engine runs of one service, and the requests among them that wait for LoRA room, oldest first. A waiting
    request has no run, so it holds no engine slot."""

    def __init__(self, wait_s: float = WAIT_S, retry_s: float = RETRY_S, settle_s: float = SETTLE_S, beat_s: float = BEAT_S):
        self.wait_s, self.retry_s, self.settle_s, self.beat_s = wait_s, retry_s, settle_s, beat_s
        self.cv = threading.Condition()
        self.running = 0                    # engine runs under way
        self.ends = 0                       # runs that ended other than refused: each may have given room back
        self.waiting: dict[int, tuple[int, float]] = {}    # age -> (`ends` when its last try was sent, when it is due anyway)
        self.sent: tuple[int, float] | None = None         # (age, until when) of a retry not answered yet
        self._ages = itertools.count()

    def depth(self) -> int:
        """The requests waiting for room."""
        with self.cv:
            return len(self.waiting)

    def generate(self, start, cancel, stamps: dict | None = None, first: bool = True):
        """The items of `start()` (an engine.generate), None a heartbeat. LoraNoRoom before any token of a `first` run
        (the request has no output yet) makes the run again once another run ends, or after `retry_s`, for `wait_s` in
        all; it is raised at once when no other run is under way. `cancel` ends the wait with nothing more yielded."""
        age, deadline, beat = next(self._ages), None, None
        while True:
            with self.cv:
                self.running += 1
                ends = self.ends
            ended = 1
            try:
                run = start()
                try:
                    for t in run:
                        if first and t is not None:
                            first = False
                            self._answered(age)
                        yield t
                    return
                finally:
                    run.close()
            except LoraNoRoom:
                ended = 0
                now = time.monotonic()
                deadline, beat = deadline or now + self.wait_s, beat or now + self.beat_s
                with self.cv:
                    alone = self.running == 1 and self.ends == ends
                if not first or alone or now >= deadline:
                    raise
            finally:
                with self.cv:
                    self.running -= 1
                    self.ends += ended
                    self._answered(age)
            if stamps is not None:
                stamps.pop("admitted", None)                # it waits again: not admitted yet
            beat = yield from self._wait(age, ends, min(time.monotonic() + self.retry_s, deadline), beat, cancel)
            if beat is None:
                return

    def _answered(self, age: int) -> None:
        """The engine has answered request `age`'s retry (or its run ended): the next waiting one may be sent."""
        with self.cv:
            if self.sent is not None and self.sent[0] == age:
                self.sent = None
            self.cv.notify_all()

    def _wait(self, age: int, ends: int, due: float, beat: float, cancel):
        """Wait until request `age` is the oldest one due for a try, yielding heartbeats from `beat` on; the next beat's
        time, or None when cancelled."""
        with self.cv:
            self.waiting[age] = (ends, due)
        try:
            while not cancel.is_set():
                with self.cv:
                    now = time.monotonic()
                    if (self.sent is None or now >= self.sent[1]) and age == min(
                            (a for a, (seen, at) in self.waiting.items() if seen != self.ends or now >= at), default=None):
                        self.sent = (age, now + self.settle_s)
                        return beat
                    self.cv.wait(POLL_S)
                if time.monotonic() >= beat:
                    beat += self.beat_s
                    yield None
            return None
        finally:
            with self.cv:
                del self.waiting[age]
                self.cv.notify_all()
