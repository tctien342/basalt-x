"""Where the time of a decode window goes (`GET|POST /v1/engine/profile`, the Engine page's Profile view): the engine's
`PROFILE` lines (src/models/qwen4exp/serve/window_profile.hpp), with what the server knows about them: the model that
answered, its experts and adapters, and the names of the cards. The number of windows is the most: a measurement that is ended, or whose reply
ends before, gives what it has. The last result stays until the next."""
from __future__ import annotations

import json
import threading
import time

from serve.engine.errors import EngineDied
from serve.engine.last_answer import PerEngine, aged

MOST_WINDOWS = 256
IDLE_S = 300          # a measurement that nobody asks about for so long ends: stamped windows are a little slower


class EngineProfile:
    def __init__(self):
        self.lock = threading.Lock()                # one question or measurement at a time; a look (GET) does not take it
        self.told = PerEngine(self._look)           # what the last look showed
        self.result: dict | None = None
        self.seen: dict = {}          # the request that decoded while this measurement ran
        self.open = False             # a measurement was started and its result is not taken yet
        self.timer: threading.Timer | None = None

    def answer(self, svc, words: int | None = None) -> tuple[int, dict]:
        """`words`: windows to measure (0 ends it), None only asks. `svc`: a running service, or None."""
        def error(status, message):
            return status, {"error": {"type": "server_error" if status >= 500 else "invalid_request_error", "message": message}}
        if svc is None:
            return error(503, "the model is not loaded or is asleep")
        if not (getattr(svc.engine, "info", None) or {}).get("profile"):
            return error(404, "this engine has no profile")
        try:
            if words is None:
                shown, age = self.told.of(svc).look()
            else:
                shown, age = self._look(svc, words), 0.0
                self.told.of(svc).put(shown)
        except (EngineDied, TimeoutError, ValueError) as e:
            return error(503, str(e))
        return (200, aged(shown, age)) if shown.get("available") else error(404, "this model has no profile")

    def _look(self, svc, words: int | None = None) -> dict:
        """Asks the engine, takes a result that is whole, and ends a measurement whose reply is over; what is shown then."""
        with self.lock:
            got = self._ask(svc, words)
            if not got.get("layers"):
                return {"available": False}
            if words:
                self.open, self.seen = True, {}
            elif self.open and got["on"] and got["done"] and not self._note_request(svc):
                got = self._ask(svc, 0)      # the reply is over: it is not mixed with the next one
            self._watch(svc, bool(got["on"]))
            if self.open:
                self._note_request(svc)
                if not got["on"]:
                    self.result, self.open = self._named(svc, got["result"]) if got["result"] else self.result, False
            return {"available": True, "state": "off" if not got["on"] else "running" if got["done"] else "waiting",
                    "want": got["want"], "done": got["done"], "result": self.result}

    @staticmethod
    def _ask(svc, words: int | None = None) -> dict:
        return json.loads(svc.engine.set_command("PROFILE" if words is None else f"PROFILE {words}"))

    def _watch(self, svc, on: bool) -> None:
        if self.timer is not None:
            self.timer.cancel()
            self.timer = None
        if on:
            self.timer = threading.Timer(IDLE_S, self._forgotten, (svc,))
            self.timer.daemon = True
            self.timer.start()

    def _forgotten(self, svc) -> None:
        try:
            self._ask(svc, 0)
        except (EngineDied, TimeoutError, ValueError):
            pass                      # a stopped engine measures nothing

    def _note_request(self, svc) -> bool:
        """Whether a reply is being written; keeps whose it is."""
        rows = [r for r in svc.slot_table()[0] if r["state"] == "decoding" and not r["held"]]
        if rows:
            self.seen = {"model": rows[0]["model"], "expert_mode": rows[0].get("expert_mode"), "adapters": rows[0].get("loras") or []}
        return bool(rows)

    def _named(self, svc, result: dict) -> dict:
        telemetry = getattr(svc, "telemetry", None)
        gpus = {} if telemetry is None else {g.get("index"): g.get("name") for g in telemetry.snapshot()["static"].get("gpus") or []}
        order = getattr(svc, "gpu_indices", None) or []
        names = {"cpu": "CPU", "ssd": "SSD", **{f"gpu{i}": gpus.get(card) for i, card in enumerate(order[:2])}}
        for lane in result["lanes"]:
            lane["name"] = (names.get(lane["id"]) or lane["id"].upper()).replace("NVIDIA GeForce ", "")
        return {"at": time.time(), "model": None, "expert_mode": None, "adapters": [], **self.seen, **result}
