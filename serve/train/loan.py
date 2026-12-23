"""The second card on loan to a knowledge pack's job: the engine lends its expert tier there (its `PEER` line, INFO
`peer_lend=1`), stays awake and answers from the main card; afterwards it takes the card back and refills it beside
whatever runs. Only the runner moves the card, under its lock; the state may be read from any thread."""
from __future__ import annotations

import threading
import time

from serve.engine.errors import EngineDied

HOME_S = 30.0               # the engine did not get the card back in this long: something else holds it


class Loan:
    """`state`: "engine" (both cards serve), "lent", or "returning" (the refill runs; answers come from the main card)."""

    def __init__(self, engine):
        self.engine = engine                    # () -> the engine
        self.state = "engine"
        self.card = None                        # the lent card as CUDA_VISIBLE_DEVICES takes it
        self.trouble: str | None = None         # why the card cannot come back
        self.asked_at = None                    # monotonic: the first try to take it back
        self.back = threading.Event()           # set while the engine has both cards
        self.back.set()

    @property
    def out(self) -> bool:
        return self.state != "engine"

    def offered(self) -> bool:
        """Whether this engine lends a card, awake or not."""
        engine = self.engine()
        return hasattr(engine, "peer") and (getattr(engine, "info", None) or {}).get("peer_lend") == 1

    def lend(self) -> None:
        """The card to a trainer. ValueError: the engine refused (a request runs); nothing has changed then."""
        got = self.engine().peer("LEND")
        self.card, self.trouble, self.asked_at, self.state = got["card"], None, None, "lent"
        self.back.clear()

    def step(self) -> None:
        """One step of the way back, once no trainer is on the card; never waits for the refill."""
        if not self.out:
            return
        engine = self.engine()
        if not engine.alive() or getattr(engine, "asleep", False) is True:
            return self._home()                 # its next start takes both cards
        self.asked_at = self.asked_at or time.monotonic()
        try:
            state = engine.peer("HOME" if self.state == "lent" else "")["state"]
        except EngineDied:
            return self._home()
        except (ValueError, TimeoutError) as exc:       # the driver has not freed the trainer's memory yet: asked again
            self.state = "lent"
            if time.monotonic() - self.asked_at >= HOME_S and self.trouble is None:
                self.trouble = f"the second card did not come back to the engine: {str(exc)[:160]}"
                print(f"[server] train: {self.trouble}; answers come from the main card, the engine starts again once it is idle", flush=True)
            return
        if state == "home":
            print(f"[server] train: the second card is the engine's again after {time.monotonic() - self.asked_at:.1f} s", flush=True)
            return self._home()
        self.state = "returning" if state == "returning" else "lent"

    def _home(self) -> None:
        self.state, self.card, self.trouble, self.asked_at = "engine", None, None, None
        self.back.set()
