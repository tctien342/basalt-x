"""The console's Engine page: the settings that change while the server runs (`GET|POST /v1/engine/settings`, also the
chat agent's), the expert matrix (`GET /v1/engine/experts`) and the way to the profile (serve/engine_profile.py).

Engine settings are the engine's own table (its `SET` lines, src/program/serve/settings.hpp), the bridge's own are the
nightly dream's schedule, the loop guard's mode and the alias that decides when a decision names none, and the engine's start words are listed beside them for information (`hot: false`). Accepted
changes are kept in `<config>.settings.json` (beside the totals file) and applied again after every start of the engine
or the server, those of the conversation cache already in the start line; the config file is never written."""
from __future__ import annotations

import datetime as dt
import json
import math
import os
import re
import tempfile
import threading
from pathlib import Path

from serve.api.systemone import BUILT_IN      # the default of DECISION_KEY: the config's default arm
from serve.config import secret_name
from serve.engine.errors import EngineDied
from serve.engine.lora import loop_range
from serve.engine.last_answer import PerEngine, aged
from serve.engine_profile import MOST_WINDOWS, EngineProfile
from serve.knowledge import rerank
from serve.totals import totals_path_for_model
from serve.util.ram import meminfo_mib

GROUPS = ("cpu", "draft", "thinking", "loop", "loop-guard", "prompt", "cache", "lora", "notes", "knowledge")
# the group of a start word shown for information; one not named here is "cpu" (CPU and experts)
START_GROUPS = {
    "spec": "draft", "drafter": "draft", "mtp-window": "draft", "target-k-last-layer-num": "thinking",
    "embed-batch": "prompt", "embed-cap": "prompt", "exp": "prompt", "max-context": "cache", "max-running": "cache",
    "kv": "cache", "kv-pool-cells": "cache", "kv-resident": "cache", "prompt-cache": "cache", "lora-r-cap": "lora",
    "lora-arena-mib": "lora",
}
DECISION_KEY = "decision-alias"         # its value is a name; it is read where it is needed (Service.decision_choice)
GUARD_KEY = "loop-guard-mode"           # its value is one of GUARD_MODES, from the least to the most; read at each reply (Service.guard_mode)
GUARD_MODES = ("off", "observe", "full")
NAMED_KEYS = (DECISION_KEY, GUARD_KEY)  # those whose value is a word; every other one is a number
KNOWLEDGE = {                           # (label, help, (default, least, most)); read at each search (`knowledge_sizes`)
    "knowledge-candidates": ("Passages compared", "How many passages a search of the knowledge sources hands to the engine to be put in order. More finds what the first ranking placed low, "
                             "and takes longer to read. As many as are given, or fewer: the first ranking stands and nothing is read.", rerank.CANDIDATES),
    "knowledge-passages": ("Passages given to the model", "How many of them the model gets for a call of its search. More holds the answer more often and fills more of the conversation.", rerank.PASSAGES)}
# The loop: how much a reply has to think for it, by the numbers of loop_level (read at each reply: Service.loop_reply), and what the next start
# of the engine takes (`into_start`). Only for a model with a loop file (`engine.loop_of`).
LOOP_FROM = 1
LOOP = {                                # (label, help, the values)
    "loop-from": ("Names with looping loop", "How much a reply under a name with :looped has to think before it loops: 0 every reply, 1 any thinking, 2 from high, 3 from xhigh, 4 max.", (0, 1, 2, 3, 4)),
    "loop-auto": ("Other names loop by themselves", "From which thinking level a reply under any other name loops too: 0 never, 2 from high, 3 from xhigh, 4 max.", (0, 2, 3, 4)),
    "loop-depth": ("Passes of a looped reply", "How often the middle layers run for each token of a looped reply, for aliases that name no number of their own. 1 is off. "
                   "A number the running engine can do counts at once; a greater one from its next start.", (1, 2, 3)),
    "loop-seats": ("Looped replies at once", "How many conversations can loop at the same time; each takes graphics memory. 0 is the engine's choice. Taken when the engine starts next.", (0, 1, 2, 3, 4))}
LOOP_START = ("loop-depth", "loop-seats")
BRIDGE_KEYS = ("notes-dream-start", "notes-dream-end", "notes-dream-idle-min", DECISION_KEY, GUARD_KEY, *KNOWLEDGE, *LOOP)
READ_KEYS = (DECISION_KEY, GUARD_KEY, *KNOWLEDGE, *LOOP)  # what is stored is what counts: nothing is to be set
# Stored values that the engine starts with, and the table's limits for them (src/program/serve/settings.cpp): it opens its
# caches before the first `SET` and evicts down to what the start line says, and it fills the 2-bit copies of `q2-cache-gib`. Not the other keys: a start value is the most
# that mtp-max-t, target-k-thinking-num and adapt-swaps can be set to until the next start.
START_KEYS = {"conversation-cache-mib": (512, None), "conversation-cache-slots": (1, 64), "conversation-cache-disk-mib": (512, 1 << 22),
              "conversation-cache-disk-queue-mib": (256, 65536), "conversation-idle-seconds": (0, 604800),
              "q2-cache-gib": (0, 1024)}     # (the engine takes no more than all its experts need)
ZERO_KEYS = ("conversation-idle-seconds", "q2-cache-gib")     # those where the config's 0 does not switch the feature off
RAM_KEPT_MIB = 40 * 1024        # conversation-cache-mib: at most the RAM less this, or the config's value when that is more
Q2_KEY = "q2-score"             # in the engine's table when it runs with 2-bit copies of the experts (`missed_q2`)
KEY = re.compile(r"[a-z0-9-]+")


def settings_path_of(config: str | None, model: str | None = None) -> str | None:
    """`<config>.settings.json`, per model when the server has several (like the totals file); no config: nowhere."""
    if not config:
        return None
    path = str(Path(config).with_suffix("")) + ".settings.json"
    return totals_path_for_model(path, model) if model else path


def _number(v) -> bool:
    return isinstance(v, (int, float)) and not isinstance(v, bool) and math.isfinite(v)


def _text(v) -> str:
    return v if isinstance(v, str) else str(int(v)) if v == int(v) else f"{v:.6g}"


def _row(key: str, group: str, label: str, help: str, value, default, **more) -> dict:
    return {"key": key, "group": group, "label": label, "help": help, "type": "int", "value": value, "default": default,
            "min": None, "max": None, "step": None, "unit": "", "choices": None, "source": "engine", "hot": True,
            "note": "", **more}


def _engine_rows(engine) -> list[dict]:
    """Without the rests: the device guard sets those (serve/device_guard.py)."""
    return [_row(**r) for r in json.loads(engine.set_command("SET"))["settings"] if r["group"] != "guard"]


def _taken(answer: str, value):
    """The value that the engine says it runs with now (`OK key value`), as its table writes it."""
    try:
        took = float(answer.split()[2])
        return int(took) if took == int(took) else took
    except (IndexError, ValueError, OverflowError):
        return value


def _running(svc) -> bool:
    return bool(svc.loaded() and getattr(svc.engine, "asleep", False) is not True)


def _usable(svc) -> bool:
    """A running engine that takes `SET` lines (INFO settings=1: an older one would read them as a broken request)."""
    return _running(svc) and bool((getattr(svc.engine, "info", None) or {}).get("settings"))


def _start_rows(words: list[str], skip: set) -> list[dict]:
    """The engine's start words, for information: no paths, no secrets, none that has a hot row."""
    values: dict[str, str | bool] = {}
    i = 0
    while i < len(words):
        word, i = str(words[i]), i + 1
        if not word.startswith("--"):
            continue
        key, value = word[2:], True
        if i < len(words) and not str(words[i]).startswith("--"):
            value, i = str(words[i]), i + 1
        if key == "exp" and key in values:
            value = f"{values[key]},{value}"
        values[key] = value
    rows = []
    for key, value in values.items():
        if key in skip or key == "serve" or secret_name(key) or "/" in str(value) or "\\" in str(value):
            continue
        kind, choices = "bool", None
        if value is not True:
            for kind, cast in (("int", int), ("float", float)):
                try:
                    value = cast(value)
                    break
                except ValueError:
                    pass
            else:
                kind, choices = "choice", [value]
        rows.append(_row(key, START_GROUPS.get(key, "cpu"), key, "Set when the engine starts; a change needs a restart.",
                         value, value, type=kind, choices=choices, hot=False))
    return rows


def loop_level(effort) -> int:
    """How much a thinking reply thinks, for `loop-from` and `loop-auto`: 1 up to medium, 2 high (also when none is named), 3 xhigh, 4 max."""
    return {"minimal": 1, "low": 1, "medium": 1, "xhigh": 3, "max": 4}.get(effort, 2)


def _word(engine, flag: str) -> int | None:
    """The number behind `flag` in the start line of the engine that runs."""
    words = [str(w) for w in (getattr(engine, "spawn", None) or ("", ()))[1]]
    return int(words[words.index(flag) + 1]) if flag in words[:-1] and words[words.index(flag) + 1].isdigit() else None


def loop_seats(engine) -> int:
    """The looped replies it runs at once; its own choice counts as one, the least that can be."""
    return _word(engine, "--loop-seats") or 1


def _loop_rows(engine, stored: dict, seats: int) -> list[dict]:
    """The loop's settings; `seats`: the config's `--loop-seats`. The note of one for the next start says what runs until then."""
    if getattr(engine, "loop_of", None) is None:
        return []
    default = {"loop-from": LOOP_FROM, "loop-auto": 0, "loop-depth": engine.loop_of[0], "loop-seats": seats}
    runs = {"loop-depth": _word(engine, "--loop-depth") or 1, "loop-seats": _word(engine, "--loop-seats") or 0}
    least = loop_range(getattr(engine, "info", None) or {})[0] or runs["loop-depth"]      # M: a request may ask M..D passes of the running engine
    rows = []
    for key, (label, help, values) in LOOP.items():
        value = stored.get(key, default[key])
        value = value if value in values else default[key]
        waits = runs.get(key, value) != value and not (key == "loop-depth" and 2 <= least <= value <= runs[key])
        rows.append(_row(key, "loop", label, help, value, default[key], type="choice", choices=list(values), source="bridge",
                         note=f"The engine runs with {runs[key] or 'its own choice'} until it starts again" if waits else ""))
    return rows


def _clock(hours: float) -> dt.time:
    minutes = round(hours * 60)
    return dt.time(minutes // 60 % 24, minutes % 60)


def _decision_row(svc) -> dict:
    """Which alias decides: the arms of the config, then every listed alias that is served."""
    name, why = svc.decision_choice()
    arms = [a for a in svc.decisions.arms if a != svc.decisions.default]
    names = [n for n, v in svc.decision_aliases().items() if not v.hidden and v.refused is None]
    return _row(DECISION_KEY, "cpu", "Who makes quick decisions",
                "The alias that makes the decisions that name none, with its adapters and its list of experts; not with its instructions, "
                f"notes or tools. {BUILT_IN} is the config's own. The checks of web pages and of the agent's changes, and thinking on Auto, are jobs of the "
                "helper's list, each with a choice of its own.",
                name or BUILT_IN, BUILT_IN, type="choice", source="bridge",
                choices=list(dict.fromkeys([BUILT_IN, *arms, *names, *([name] if name else [])])),
                note=f"{name} cannot decide now ({why}): the built-in one does" if why else "")


def _set_dream(dream, key: str, value) -> None:
    if key == "notes-dream-idle-min":
        dream.idle_min = value
        return
    setattr(dream, "begin" if key == "notes-dream-start" else "until", _clock(value))
    dream.window = f"{dream.begin:%H:%M}-{dream.until:%H:%M}"


class EngineSettings:
    """One model's live settings: what is listed, what a POST changes, and the stored changes."""

    def __init__(self, path: str | None = None):
        self.path, self.lock = path, threading.Lock()      # one change at a time; a listing takes no lock, for a change waits for the engine
        self.stored = self._load()
        self.refused: dict[str, str] = {}      # key -> why its stored value was not applied
        self.defaults: dict[str, float] = {}   # the config's values: of the bridge's own settings and of START_KEYS
        self.told = PerEngine(lambda svc: _engine_rows(svc.engine))         # the engine's rows
        self.matrix = PerEngine(lambda svc: json.loads(svc.engine.set_command("EXPERTS")), fresh_s=1.0)
        self.windows = EngineProfile()
        self.guard_lock, self.guarded = threading.Lock(), {"thinking": 0, "answers": 0, "calls": 0}     # what the loop guard did since the server's start

    def _load(self) -> dict:
        """The overrides file: numbers only (they go into engine lines), but for NAMED_KEYS. A missing or broken one is empty."""
        if not self.path:
            return {}
        try:
            data = json.loads(Path(self.path).read_text(encoding="utf-8"))
            return {k: v for k, v in data.items() if KEY.fullmatch(k) and (isinstance(v, str) if k in NAMED_KEYS else _number(v))}
        except FileNotFoundError:
            return {}
        except (OSError, ValueError, AttributeError) as e:
            print(f"[server] warning: settings: {self.path} is not readable ({e}); no stored setting is applied", flush=True)
            return {}

    def _save(self) -> None:
        if not self.path:
            return
        try:
            fd, tmp = tempfile.mkstemp(dir=os.path.dirname(os.path.abspath(self.path)), suffix=".tmp")
            with os.fdopen(fd, "w", encoding="utf-8") as f:
                json.dump(self.stored, f, indent=2)
            os.replace(tmp, self.path)
        except OSError as e:
            print(f"[server] warning: settings: could not write {self.path}: {e}; the change holds until a restart",
                  flush=True)

    def _refuse(self, key: str, why) -> None:
        self.refused[key] = f"the stored value {_text(self.stored[key])} was not applied: {why}"
        print(f"[server] warning: settings: {key}: {self.refused[key]}", flush=True)

    def _bridge_rows(self, svc) -> list[dict]:
        dream = getattr(svc, "dream", None)
        rows = [_decision_row(svc)] if getattr(svc, "decisions", None) is not None else []
        with self.guard_lock:
            did = dict(self.guarded)
        rows.append(_row(GUARD_KEY, "loop-guard", "Loop guard", "What happens when a reply repeats itself.", self.guard_mode(svc.loop_guard_mode),
                         svc.loop_guard_mode, type="choice", choices=list(reversed(GUARD_MODES)), source="bridge", did=did))
        if getattr(svc, "knowledge", None) is not None:
            rows += [_row(key, "knowledge", label, help, value, default, min=least, max=most, step=1, source="bridge")
                     for (key, (label, help, (default, least, most))), value in zip(KNOWLEDGE.items(), self.knowledge_sizes())]
        rows += _loop_rows(svc.engine, self.stored, self.defaults.get("loop-seats", _word(svc.engine, "--loop-seats") or 0))
        if dream is None:
            return rows
        for key, label, help, value, more in (
                ("notes-dream-start", "Dream window start",
                 f"When the nightly note tidy-up may start ({dream.tz}). A wider window gives it more chances to run.",
                 dream.begin.hour + dream.begin.minute / 60, {"min": 0, "max": 23.75, "step": 0.25, "unit": "h"}),
                ("notes-dream-end", "Dream window end",
                 f"No tidy-up starts after this time ({dream.tz}). It may cross midnight.",
                 dream.until.hour + dream.until.minute / 60, {"min": 0, "max": 23.75, "step": 0.25, "unit": "h"}),
                ("notes-dream-idle-min", "Dream idle wait",
                 "Minutes without a request before the tidy-up starts. Less starts it sooner, between your requests.",
                 dream.idle_min, {"min": 0, "max": 1440, "step": 1, "unit": "min"})):
            rows.append(_row(key, "notes", label, help, value, self.defaults.setdefault(key, value), type="float",
                             source="bridge", **more))
        return rows

    def guard_mode(self, config: str) -> str:
        """The loop guard's mode: the page's, or the config's. A stored word that is no mode does not count."""
        return mode if (mode := self.stored.get(GUARD_KEY)) in GUARD_MODES else config

    def guard_did(self, what: str) -> None:
        """The loop guard closed the thinking of a reply, ended an answer or dropped a private call."""
        with self.guard_lock:
            self.guarded[what] += 1

    def knowledge_sizes(self) -> tuple[int, int]:
        """(passages that a search hands to the second ranking, passages that it gives): KNOWLEDGE. A stored value out of the limits does not count."""
        return tuple(int(v) if least <= (v := self.stored.get(key, default)) <= most else default for key, (_, _, (default, least, most)) in KNOWLEDGE.items())

    def attach(self, svc) -> None:
        """At the server's start: the stored settings of the bridge's own (the engine's follow each engine start)."""
        with self.lock:
            rows = {r["key"] for r in self._bridge_rows(svc)}     # remembers the config's values first
            for key in BRIDGE_KEYS:
                if key not in self.stored or key in READ_KEYS:
                    continue
                if key in rows:
                    _set_dream(svc.dream, key, self.stored[key])
                else:
                    self._refuse(key, "the notes dream is off")

    def other_start(self) -> None:
        """The engine's next start has another start line: its values are the config's from then on."""
        with self.lock:
            for key in (*START_KEYS, "loop-seats"):
                self.defaults.pop(key, None)

    def loop_passes(self, config: int) -> int:
        """The passes of the next start, before the engine says its own; 0: none. `config`: the config's."""
        passes = self.stored.get("loop-depth", config)
        return 0 if passes < 2 else int(passes)

    def _loop_into(self, engine, words: list[str], asked: int) -> list[str]:
        """The start line with the page's passes and seats of the loop; as it is when they are what stands there. The passes are the
        most of the setting `loop-depth` and `asked` (the aliases'), unless the setting is 1 (off); the setting's own when the loop
        file does not take `asked`."""
        if getattr(engine, "loop_of", None) is None:
            return words
        config, args = engine.loop_of
        seats = self.defaults.setdefault("loop-seats", _word(engine, "--loop-seats") or 0)
        want = [int(v) if (v := self.stored.get(key, own)) in LOOP[key][2] else own for key, own in zip(LOOP_START, (config, seats))]
        runs = [_word(engine, "--loop-depth") or 1, _word(engine, "--loop-seats") or 0]
        for depth in dict.fromkeys((max(want[0], asked) if want[0] > 1 else want[0], want[0])):
            if [depth, want[1]] == runs:
                return words
            try:
                loop = args(depth)
                break
            except Exception as e:               # (server.ModelError, a file that is not made for that many passes: the start goes on with the config's)
                why = e
                if depth != want[0]:
                    print(f"[server] warning: settings: no loop with {depth} passes, which an alias asks for: {e}", flush=True)
        else:
            self._refuse("loop-depth" if "loop-depth" in self.stored else "loop-seats", why)
            return words
        self.refused.pop("loop-depth", None)
        kept, i = [], 0
        while i < len(words):                    # each of them has one value
            own = words[i] in ("--loop", "--loop-depth", "--loop-lora", "--loop-seats")
            kept += [] if own else [words[i]]
            i += 2 if own else 1
        return [*kept, *loop, *(["--loop-seats", str(want[1])] if want[1] and loop else [])]

    def into_start(self, engine, asked_passes: int = 0) -> None:
        """Before a start of the engine: the stored START_KEYS replace the config's values in its start line, and the loop gets the
        passes of `loop-depth` or, when more, `asked_passes` (the most an alias names). A value out of
        the limits stays out (`apply_stored` then says why), and so does one for a cache that the config switches off."""
        spawn = getattr(engine, "spawn", None)
        if not spawn:
            return
        words = [str(w) for w in spawn[1]]
        with self.lock:
            for i, word in enumerate(words[:-1]):
                key = word.removeprefix("--")
                if key == word or key not in START_KEYS or not words[i + 1].isdigit():
                    continue
                config = self.defaults.setdefault(key, int(words[i + 1]))
                value, (least, most) = self.stored.get(key, config), START_KEYS[key]
                if most is None:
                    most = max(config, (meminfo_mib("MemTotal") or 0) - RAM_KEPT_MIB)
                off = config == 0 and key not in ZERO_KEYS
                words[i + 1] = _text(value if not off and value == int(value) and least <= value <= most else config)
            words = self._loop_into(engine, words, asked_passes)
        engine.spawn = (spawn[0], words, *spawn[2:])

    def apply_stored(self, engine) -> None:
        """After a start of the engine: its stored settings again. A value it refuses is logged, skipped and reported in
        the row's note; nothing here stops the start."""
        with self.lock:
            stored = [k for k in self.stored if k not in BRIDGE_KEYS]
            for key in stored:
                self.refused.pop(key, None)
            if not stored:
                return
            try:
                if not (getattr(engine, "info", None) or {}).get("settings"):
                    for key in stored:
                        self._refuse(key, "this engine cannot change settings while it runs")
                    return
                for key in stored:
                    try:
                        engine.set_command(f"SET {key} {_text(self.stored[key])}")
                    except ValueError as e:
                        self._refuse(key, e)
            except (EngineDied, TimeoutError) as e:
                print(f"[server] warning: settings: the stored ones were not applied: {e}", flush=True)

    @staticmethod
    def note_missed_q2(engine) -> None:
        """After a start of the engine: whether it takes `missed_q2`, kept among its INFO facts for requests and the alias form."""
        info = getattr(engine, "info", None)
        if info is None:
            return
        there = False
        if info.get("settings"):
            try:
                there = any(r["key"] == Q2_KEY for r in _engine_rows(engine))
            except (EngineDied, TimeoutError, ValueError) as e:
                print(f"[server] warning: settings: the engine's list was not read, missed_q2 stays off: {e}", flush=True)
        engine.info["missed_q2"] = int(there)

    def loaded(self, svc) -> None:
        """After every start and wake of the engine: what it said before is forgotten, and it is asked at once."""
        info = getattr(svc.engine, "info", None) or {}
        for fact, what in (("settings", self.told), ("matrix", self.matrix), ("profile", self.windows.told)):
            if info.get(fact):
                what.loaded(svc)

    def _rows(self, svcs) -> tuple[list[dict], float]:
        """The table, and how many seconds ago the engine said its part of it."""
        live = [s for s in svcs if _usable(s)]
        told, age = self.told.of(live[0]).look() if live else ([], 0.0)
        rows = [dict(r) for r in told]
        rows += self._bridge_rows(svcs[0])
        if live:
            words = getattr(live[0].engine, "spawn", None)
            rows += _start_rows(words[1] if words else [], {r["key"] for r in rows})
        for r in rows:
            r["default"] = self.defaults.get(r["key"], r["default"])     # the engine calls its start value the default
            r["changed"] = r["value"] != r["default"]
            r["note"] = "; ".join(x for x in (r["note"], self.refused.get(r["key"])) if x)
        return sorted(rows, key=lambda r: GROUPS.index(r["group"]) if r["group"] in GROUPS else len(GROUPS)), age

    def experts(self, svcs) -> tuple[int, dict]:
        """The engine's last `EXPERTS` answer, asked for at most about once a second for all viewers. 404: this model or engine has
        no matrix; 503: no running engine to ask now."""
        def error(status, message):
            return status, {"error": {"type": "server_error" if status >= 500 else "invalid_request_error",
                                      "message": message}}
        svc = next((s for s in svcs if _running(s)), None)
        if svc is None:
            return error(503, "the model is not loaded or is asleep")
        if not (getattr(svc.engine, "info", None) or {}).get("matrix"):
            return error(404, "this engine has no expert matrix")
        try:
            matrix, age = self.matrix.of(svc).look()
        except (EngineDied, TimeoutError, ValueError) as e:
            return error(503, str(e))
        return (200, aged(matrix, age)) if matrix.get("layers") else error(404, "this model has no experts")

    def profile(self, svcs, windows=None) -> tuple[int, dict]:
        """`GET|POST /v1/engine/profile`; `windows`: a POST's, how many to measure (0 ends it)."""
        if windows is not None and (type(windows) is not int or not 0 <= windows <= MOST_WINDOWS):
            return 400, {"error": {"type": "invalid_request_error", "message": f"windows: expects a whole number, 0..{MOST_WINDOWS}"}}
        return self.windows.answer(next((s for s in svcs if _running(s)), None), windows)

    def get(self, svcs) -> tuple[int, dict]:
        try:
            rows, age = self._rows(svcs)
            return 200, aged({"settings": rows, "overrides_path": self.path}, age)
        except (EngineDied, TimeoutError, ValueError) as e:
            return 503, {"error": {"type": "server_error", "message": str(e)}}

    @staticmethod
    def _check(row: dict, value):
        """The value to apply, or ValueError with why the row refuses it."""
        if not row["hot"]:
            raise ValueError("needs a restart")
        if value is None:
            return row["default"]
        if row["key"] in NAMED_KEYS:
            if value not in row["choices"]:
                raise ValueError("expects one of " + ", ".join(row["choices"]))
            return value
        if not _number(value):
            raise ValueError("expects a number")
        if row["type"] == "int" and value != int(value):
            raise ValueError("expects a whole number")
        if row["choices"] is not None:
            if value not in row["choices"]:
                raise ValueError("expects one of " + ", ".join(_text(c) for c in row["choices"]))
        elif not row["min"] <= value <= row["max"]:
            raise ValueError(f"expects {_text(row['min'])}..{_text(row['max'])}")
        return value if row["type"] == "float" else int(value)

    def _set(self, svcs, row: dict, value) -> None:
        if row["key"] in READ_KEYS:
            return
        if row["source"] == "bridge":
            _set_dream(svcs[0].dream, row["key"], value)
            return
        live = [s for s in svcs if _usable(s)]
        if not live:
            raise EngineDied("the engine is not running")
        for svc in live:
            took = _taken(svc.engine.set_command(f"SET {row['key']} {_text(value)}"), value)
            self.told.of(svc).change(lambda rows, took=took: [{**r, "value": took} if r["key"] == row["key"] else r for r in rows])

    def post(self, svcs, changes) -> tuple[int, dict]:
        """`{"set": {key: value}}`: all checked first, then applied; a refusal by the engine takes the applied ones back."""
        if not isinstance(changes, dict) or not changes:
            raise ValueError('send {"set": {key: value, ...}}')
        with self.lock:
            try:
                rows = {r["key"]: r for r in self._rows(svcs)[0]}
            except (EngineDied, TimeoutError) as e:
                return 503, {"error": {"type": "server_error", "message": str(e)}}
            plan, errors = [], {}
            for key, value in changes.items():
                try:
                    if key not in rows:
                        raise ValueError("no such setting" if any(map(_usable, svcs)) else
                                         "no such setting while the model is not loaded or is asleep")
                    plan.append((rows[key], self._check(rows[key], value)))
                except ValueError as e:
                    errors[key] = str(e)
            window = {r["key"]: v for r, v in plan}
            if not errors and ("notes-dream-start" in window or "notes-dream-end" in window):
                start, end = (window.get(k, rows[k]["value"]) for k in BRIDGE_KEYS[:2])
                if _clock(start) == _clock(end):
                    errors = {k: "the window's start and end must differ" for k in BRIDGE_KEYS[:2] if k in window}
            if errors:
                return 400, {"errors": errors}
            for i, (row, value) in enumerate(plan):
                try:
                    self._set(svcs, row, value)
                except (ValueError, EngineDied, TimeoutError) as e:
                    # a refused value changed nothing; a late one may still land, so it is taken back too
                    for before, _ in plan[:i if isinstance(e, ValueError) else i + 1]:
                        try:
                            self._set(svcs, before, before["value"])
                        except (ValueError, EngineDied, TimeoutError) as back:
                            print(f"[server] warning: settings: {before['key']} not restored: {back}", flush=True)
                    return 400, {"errors": {row["key"]: str(e)}}
            applied = []
            for row, value in plan:
                key = row["key"]
                if value == row["default"]:
                    self.stored.pop(key, None)
                else:
                    self.stored[key] = value
                self.refused.pop(key, None)
                applied.append({"key": key, "from": row["value"], "to": value})
                print(f"[server] settings: {key} {_text(row['value'])} -> {_text(value)}", flush=True)
            self._save()
            try:
                rows, age = self._rows(svcs)
                return 200, aged({"applied": applied, "settings": rows}, age)
            except (EngineDied, TimeoutError, ValueError) as e:
                return 200, {"applied": applied, "settings": [], "error": str(e)}
