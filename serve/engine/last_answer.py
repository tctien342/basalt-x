"""What a page shows of a status only the engine knows. The engine answers a command between two steps of its work, so in the middle of a long
prompt the answer can take many seconds; a list of names must not wait for that."""
from __future__ import annotations

import threading


class LastAnswer:
    """`get()` asks anew (`ask()`, one call at a time) and returns that answer when it comes within `wait_s`, else the one before; the late one
    is there for the next call. Without one before it waits for as long as `ask` does. A failure is raised, and forgets the
    last answer, except that a TimeoutError keeps it: a busy engine is not a stopped one."""

    def __init__(self, ask, wait_s: float = 0.3):
        self._ask, self.wait_s = ask, wait_s
        self._lock, self._asking = threading.Lock(), None      # the event of the call under way
        self._answer = self._error = None

    def _run(self, done: threading.Event) -> None:
        try:
            answer, error = self._ask(), None
        except TimeoutError as e:
            answer, error = self._answer, e if self._answer is None else None
        except Exception as e:   # noqa: BLE001 - raised by get()
            answer, error = None, e
        with self._lock:
            self._answer, self._error, self._asking = answer, error, None
        done.set()

    def get(self):
        with self._lock:
            done = self._asking
            if done is None:
                done = self._asking = threading.Event()
                threading.Thread(target=self._run, args=(done,), name="engine-status", daemon=True).start()
            known = self._answer is not None
        done.wait(self.wait_s if known else None)
        with self._lock:
            if self._error is not None:
                raise self._error
            return self._answer
