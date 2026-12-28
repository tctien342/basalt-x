"""The device guard (`GET|POST /v1/engine/guard`): it holds every device of the machine just below the heat at which it would slow itself down.

Each device has a temperature to be held. Too warm, and the engine is told to rest a part of the time (its settings `cpu-rest`, `card-rest` and
`ssd-rest`, which cost time and change no answer); cooler, and it runs freely again. The temperature is chosen by itself from what the device says of
its own limit, for RAM also from the heat at which its controller was seen to throttle, or it is the owner's. Fed once a second by the telemetry's
sampler; what is chosen and learnt is kept in `<config>.guard.json`.
"""
from __future__ import annotations

import json
import os
import tempfile
import threading
import time
from pathlib import Path

from serve.engine.errors import EngineDied

MODES = ("auto", "own", "off")
# by kind of device: what of the engine rests, how many degrees below the alarm it is held, and the most rest, in percent of the working time
KINDS = {"ram": ("cpu-rest", 1, 200), "cpu": ("cpu-rest", 4, 200), "gpu": ("card-rest", 4, 200), "ssd": ("ssd-rest", 6, 1000)}
KEYS = tuple(dict.fromkeys(k for k, _, _ in KINDS.values()))
LEAST = 40                      # degrees: an own temperature lower than this could never be held
STEP = 5                        # seconds between two decisions: a module takes minutes to follow
AT_ONCE, OVER_TIME = 4.0, 0.35  # percent of rest a degree too warm: now, and more with each decision
AGAIN = 60                      # seconds after which a rest is sent once more: the engine may have been started anew
SEEN = 0.002                    # the part of its time a channel must stand still to count as throttled
STAYS = 20                      # seconds of throttling below the heat learnt before, after which that was too high


def guard_path_of(settings: str | None) -> str | None:
    return settings.removesuffix(".settings.json") + ".guard.json" if settings else None


def devices_of(now: dict, static: dict) -> list[dict]:
    """What the telemetry reads, one row a device: {"id", "kind", "index", "temp", "alarm", "low", "throttled"}. `low`: from where RAM may throttle."""
    heat, out = now.get("thermals") or {}, []
    alarms = {g.get("index"): g.get("temp_limit") for g in static.get("gpus") or []}
    for g in now.get("gpus") or []:
        why = g.get("throttle") or ""
        out.append({"kind": "gpu", "index": g["index"], "temp": g.get("temp"), "alarm": alarms.get(g["index"]), "throttled": 1.0 if "thermal" in why else 0.0})
    for c in heat.get("cpu") or []:
        out.append({"kind": "cpu", "index": c["cpu"], "temp": c["temp"], "alarm": c.get("limit"), "throttled": c["throttled"] or 0.0})
    for cpu in sorted({c["cpu"] for c in heat.get("ram") or []}):
        mine = [c for c in heat["ram"] if c["cpu"] == cpu and c["temp"] is not None]
        if mine:                                        # the warmest module decides
            top = max(mine, key=lambda c: c["temp"])
            out.append({"kind": "ram", "index": cpu, "temp": top["temp"], "alarm": top.get("limit"), "low": top.get("low"),
                        "throttled": max(c["throttled"] or 0.0 for c in mine)})
    for i, s in enumerate(heat.get("ssd") or []):
        out.append({"kind": "ssd", "index": i, "temp": s["temp"], "alarm": s["limit"], "throttled": 0.0})
    return [{"id": f"{d['kind']}{d['index']}", **d} for d in out]


class DeviceGuard:
    def __init__(self, path: str | None = None, engines=lambda: ()):
        """`engines()`: the engines that take the rests now."""
        self.path, self.engines, self.lock = path, engines, threading.Lock()
        self.chosen: dict[str, dict] = {}       # device -> {"mode", "hold"}; one not named here is on auto
        self.learnt: dict[str, int] = {}        # a RAM device -> the lowest temperature at which it began to throttle
        self.rows: list[dict] = []              # the devices as last seen, with what the guard makes of them
        self.slow: dict[str, float] = {}        # device -> the part of its rest that builds up over time
        self.was: dict[str, float] = {}         # device -> its throttled share a second ago
        self.under: dict[str, int] = {}         # device -> for how many seconds it has throttled below the heat learnt
        self.due = 0.0
        self.sent: dict[str, tuple[int, float]] = {}    # setting -> (its rest, when)
        self.refused = ""
        self.sender: threading.Thread | None = None
        self._load()

    # ---- what is kept
    def _load(self) -> None:
        if not self.path:
            return
        try:
            data = json.loads(Path(self.path).read_text(encoding="utf-8"))
            self.chosen = {k: self._choice(v) for k, v in data.get("devices", {}).items()}
            self.learnt = {k: int(v) for k, v in data.get("learnt", {}).items()}
        except FileNotFoundError:
            pass
        except (OSError, ValueError, AttributeError, TypeError) as e:
            self.chosen, self.learnt = {}, {}
            print(f"[server] warning: device guard: {self.path} is not readable ({e}); every device is on auto", flush=True)

    def _save(self) -> None:
        if not self.path:
            return
        try:
            fd, tmp = tempfile.mkstemp(dir=os.path.dirname(os.path.abspath(self.path)), suffix=".tmp")
            with os.fdopen(fd, "w", encoding="utf-8") as f:
                json.dump({"devices": self.chosen, "learnt": self.learnt}, f, indent=2)
            os.replace(tmp, self.path)
        except OSError as e:
            print(f"[server] warning: device guard: could not write {self.path}: {e}; the change holds until a restart", flush=True)

    @staticmethod
    def _choice(v) -> dict:
        if not isinstance(v, dict) or v.get("mode") not in MODES:
            raise ValueError("mode: expects one of " + ", ".join(MODES))
        if v["mode"] != "own":
            return {"mode": v["mode"]}
        hold = v.get("hold")
        if type(hold) is not int or not LEAST <= hold <= 110:
            raise ValueError(f"hold: expects a whole number of degrees, {LEAST}..110")
        return {"mode": "own", "hold": hold}

    # ---- the control
    def _auto(self, d: dict) -> int | None:
        alarm = min((a for a in (d["alarm"], self.learnt.get(d["id"])) if a), default=None)
        return None if alarm is None else alarm - KINDS[d["kind"]][1]

    def _learn(self, d: dict) -> None:
        """RAM: the controller's marks do not say where it begins, so the first sight of it counts, and a lower heat at
        which it goes on throttling; never below its lower mark."""
        began = self.was.get(d["id"], 1.0) < SEEN <= d["throttled"]
        self.was[d["id"]] = d["throttled"]
        if d["kind"] == "ram" and d["temp"] is not None:
            at = max(d["temp"], (d.get("low") or LEAST) + 1)
            lower = at < self.learnt.get(d["id"], d["alarm"] or 200)
            self.under[d["id"]] = self.under.get(d["id"], 0) + 1 if lower and d["throttled"] >= SEEN and d["temp"] >= at else 0
            if lower and (began or self.under[d["id"]] >= STAYS):
                self.under[d["id"]] = 0
                self.learnt[d["id"]] = at
                print(f"[server] device guard: {d['id']} throttles from {at} C", flush=True)
                self._save()

    def note(self, now: dict, static: dict, at: float) -> None:
        """One second's readings; every few of them the rests are worked out anew."""
        rows = devices_of(now, static)
        with self.lock:
            decide = at >= self.due
            if decide:
                self.due = at + STEP
            before = {d["id"]: d["rest"] for d in self.rows}
            for d in rows:
                self._learn(d)
                choice, most = self.chosen.get(d["id"], {"mode": "auto"}), KINDS[d["kind"]][2]
                auto = self._auto(d)
                hold = None if choice["mode"] == "off" else choice.get("hold", auto)
                d.update(mode=choice["mode"], auto=auto, hold=hold, learnt=self.learnt.get(d["id"]), rest=before.get(d["id"], 0))
                if hold is None or d["temp"] is None:   # nothing to hold, or it cannot be read: it runs freely
                    self.slow[d["id"]] = d["rest"] = 0
                elif decide:
                    off = d["temp"] - hold
                    self.slow[d["id"]] = slow = min(most, max(0.0, self.slow.get(d["id"], 0.0) + OVER_TIME * off))
                    d["rest"] = round(min(most, slow + AT_ONCE * max(0, off)))
            self.rows = rows
            want = {k: max((d["rest"] for d in rows if KINDS[d["kind"]][0] == k), default=0) for k in KEYS}
            idle = self.sender is None or not self.sender.is_alive()
            todo = {k: v for k, v in want.items() if self.sent.get(k, (0, at))[0] != v or v and at - self.sent[k][1] >= AGAIN}
            if todo and idle:                           # the engine answers between two windows: not on the sampler's time
                self.sender = threading.Thread(target=self._send, args=(todo, at), daemon=True)
                self.sender.start()

    def _send(self, todo: dict, at: float) -> None:
        for key, rest in todo.items():
            try:
                for engine in self.engines():
                    engine.set_command(f"SET {key} {rest}")
                self.refused = ""
            except ValueError as e:                     # an engine without this setting: said once a minute, not each second
                self.refused = str(e)
            except (EngineDied, TimeoutError):
                continue                                # tried again with the next readings
            self.sent[key] = (rest, at)

    # ---- the page
    def view(self) -> list[dict]:
        with self.lock:
            return [{k: d.get(k) for k in ("id", "kind", "index", "temp", "alarm", "learnt", "throttled", "mode", "auto", "hold", "rest")} for d in self.rows]

    def get(self) -> tuple[int, dict]:
        return 200, {"devices": self.view(), "refused": self.refused, "least": LEAST}

    def post(self, changes) -> tuple[int, dict]:
        """{device: {"mode": "auto" | "own" | "off", "hold": degrees}}; {"mode": "auto", "forget": true} also forgets what was learnt."""
        if not isinstance(changes, dict) or not changes:
            return 400, {"errors": {"set": "expects {device: {mode, hold}}"}}
        plan, errors = {}, {}
        with self.lock:
            known = {d["id"] for d in self.rows}
            for key, v in changes.items():
                try:
                    if key not in known:
                        raise ValueError("no such device")
                    plan[key] = self._choice(v)
                except ValueError as e:
                    errors[key] = str(e)
            if errors:
                return 400, {"errors": errors}
            for key, choice in plan.items():
                self.chosen.pop(key, None)
                if choice["mode"] != "auto":
                    self.chosen[key] = choice
                if changes[key].get("forget"):
                    self.learnt.pop(key, None)
                self.slow[key] = 0.0
            self._save()
            self.due = 0.0
            for d in self.rows:                         # shown at once; the rest follows with the next readings
                if d["id"] in plan:
                    d.update(mode=plan[d["id"]]["mode"], learnt=self.learnt.get(d["id"]), auto=self._auto(d))
                    d["hold"] = None if d["mode"] == "off" else plan[d["id"]].get("hold", d["auto"])
        return self.get()
