"""The Engine protocol and MockEngine, a scripted engine that needs no GPU."""
from __future__ import annotations

import json
import threading
import time
from typing import Iterator, Protocol

from serve.api.logprobs import LPIDS_KEY, MARK_KEY, WREAD_KEY, TURN_KEY, KEEP_KEY, token as logprob_token
from serve.engine.errors import KvRoomRefused
from serve.engine.process_lines import PreemptClock
from serve.engine.slots import AdmissionQueue
from serve.prompt import PromptText
from serve.util.text import IM_END


class Engine(Protocol):
    max_context: int
    def generate(self, ids: list[int], max_new: int, sampling: dict, cancel: threading.Event, embeddings=None,
                 session: str | None = None, stamps: dict | None = None) -> Iterator[int]: ...


class MockEngine:
    """Replays scripted completions as token ids plus the end-of-turn token; a list gives one script per request, the last repeating.
    `kv_room(ids)`, when given, plays the KV pool for a request: "admit" refuses its prompt (as ERR context_kv_room),
    "grow" ends it after its first token with finish `room` (no room for the conversation to grow), None runs it.
    `preempt(n)` plays the engine's INFO line for `n` slots preempted."""

    def __init__(self, tokenizer, script: str | list[str], max_context: int = 32768, delay_s: float = 0.0,
                 batch: int = 0, route=None, kv_room=None):
        self.tok, self.max_context, self.delay = tokenizer, max_context, delay_s
        # batch >= 2: that many requests generate at once, the rest wait their turn (first come, first served)
        self.batch = batch if batch >= 2 else 0
        self.cv, self.admission, self.busy = threading.Condition(), AdmissionQueue(), 0
        self.route = route                              # prompt ids -> index of the script to answer with
        self.kv_room = kv_room
        self.preempts = PreemptClock()
        self.peak = 0                                   # most requests generating at once
        self.requests: list[tuple[list[int], dict]] = []    # (prompt, sampling) of each request, in arrival order
        end = tokenizer.encode(IM_END, parse_special=True)
        self.scripts = [tokenizer.encode(x, parse_special=True) + end for x in ([script] if isinstance(script, str)
                                                                                 else script)]
        self.script, self.turns = self.scripts[0], 0
        self.last_prompt: list[int] = []
        # the engine's `mark=` as far as a bridge test can see it: the prefixes marked so far (what a slot's checkpoint keeps),
        # and per request how many prompt tokens a kept prefix covered (what the engine would not read again)
        self.checkpoints: list[tuple[int, ...]] = []
        self.reused: list[int] = []
        self.turn: list = []      # per request, its `_turn` / `_keep` (None when absent)
        self.keep: list = []
        self.wread: list = []     # per request, its `_wread` (None when absent)
        self.settings = [       # two rows of the engine's `SET` table, as it lists them (INFO settings=1 turns them on)
            {"key": "light-expert-cpu", "group": "cpu", "label": "Light experts on CPU", "help": "A mock row.",
             "unit": "", "type": "float", "value": 0.75, "default": 0.75, "min": 0, "max": 1, "step": 0.05},
            {"key": "adapt-every", "group": "cpu", "label": "Adapt every", "help": "A mock row.", "unit": "windows",
             "type": "int", "value": 16, "default": 16, "min": 1, "max": 64, "step": 1}]
        self.set_lines: list[str] = []

    def set_command(self, command: str, timeout: float = 120.0) -> str:
        """The engine's `SET` / `SET key value` over `self.settings`, with its refusals as ProcessEngine raises them, and
        fixed `EXPERTS` and `PROFILE` answers (a measurement is whole at the second question)."""
        self.set_lines.append(command)
        if command.startswith("PROFILE"):
            if command != "PROFILE":
                self.profiled = [int(command.split()[1]), 0]
            want, asked = getattr(self, "profiled", [0, 0])
            self.profiled = [want, asked + 1]
            done = want if asked >= 2 else asked
            return json.dumps({"layers": 1, "want": want, "done": done, "on": done < want, "result": None if not done else {
                "windows": done, "ms": 20.0, "rows": 2.0, "tokens": 1.5, "drafted": 1.0,
                "lanes": [{"id": i, "busy": 5.0, "wait": 0.0} for i in ("gpu0", "gpu1", "cpu", "ssd")], "stages": [], "layers": [], "by_rows": []}})
        if command == "EXPERTS":      # 2 layers of 2: one expert each on a card, in RAM, decoded and in the file
            return json.dumps({"layers": 2, "experts": 2, "seq": len(self.set_lines), "home": "AAIDBA==", "heat": "/wABAA==",
                               "counts": {"gpu0": 1, "gpu1": 0, "cpu": 1, "cpu_cached": 1, "disk": 1}, "window_s": 60})
        if command == "SET":
            return json.dumps({"settings": self.settings})
        _, key, text = command.split(" ", 2)
        row = next((r for r in self.settings if r["key"] == key), None)
        if row is None:
            raise ValueError(f"{key}: no such setting while the engine runs")
        value = float(text)
        if not row["min"] <= value <= row["max"]:
            raise ValueError(f"{key}: expects {row['min']}..{row['max']}")
        row["value"] = value if row["type"] == "float" else int(value)
        return f"OK {key} {text}"

    def queue_depth(self) -> int:
        with self.cv:
            return len(self.admission)

    def preempt(self, n: int) -> None:
        """`n` slots preempted from now on (an INFO running=... preempted=n line); each rise counts preemptions."""
        info = getattr(self, "info", {})               # the engine's INFO facts: none until it says one
        rise = max(0, n - int(info.get("preempted") or 0))
        self.info = {**info, "preempted": n, "preemptions": int(info.get("preemptions") or 0) + rise}
        self.preempts.note(n)

    # one script: a session picks no slot
    def generate(self, ids, max_new, sampling, cancel, embeddings=None, session=None, stamps=None):
        if not self.batch:
            if stamps is not None:
                stamps.setdefault("admitted", time.time())
            yield from self._run(ids, max_new, sampling, cancel, embeddings)
            return
        with self.cv:
            ticket = self.admission.join()
            try:
                while not (self.busy < self.batch and self.admission.may_go(ticket)):
                    self.cv.wait(timeout=0.05)
                    if cancel.is_set():
                        return
                self.busy += 1
                self.peak = max(self.peak, self.busy)
                if stamps is not None:
                    stamps.setdefault("admitted", time.time())
            finally:
                self.admission.leave(ticket)
                self.cv.notify_all()
        try:
            yield from self._run(ids, max_new, sampling, cancel, embeddings)
        finally:
            with self.cv:
                self.busy -= 1
                self.cv.notify_all()

    def _run(self, ids, max_new, sampling, cancel, embeddings=None):
        mark = (sampling or {}).get(MARK_KEY)
        if isinstance(ids, PromptText):
            if isinstance(mark, int) and not isinstance(mark, bool) and mark > 0:
                from serve.engine.process import mark_tokens
                mark = mark_tokens(ids, mark)      # the engine's byte offset is a token index of the ids
            ids = ids.ids()          # the raw APIs' prompt: the engine tokenizes
        self.requests.append((list(ids), dict(sampling or {})))
        prompt = tuple(ids)
        self.reused.append(max((len(c) for c in self.checkpoints if prompt[:len(c)] == c), default=0))
        if isinstance(mark, int) and not isinstance(mark, bool) and 0 < mark < len(prompt) and prompt[:mark] not in self.checkpoints:
            self.checkpoints.append(prompt[:mark])
        lpids = (sampling or {}).get(LPIDS_KEY)
        self.turn.append((sampling or {}).get(TURN_KEY))
        self.keep.append((sampling or {}).get(KEEP_KEY))
        self.wread.append((sampling or {}).get(WREAD_KEY))   # accepted, and recorded for tests: the mock reads nothing
        self.last_prompt = list(ids)
        self.last_embeddings = embeddings
        script = self.script
        if self.route:
            script = self.scripts[self.route(list(ids))]
        elif len(self.scripts) > 1:
            script = self.scripts[min(self.turns, len(self.scripts) - 1)]
            self.turns += 1
        self.script = script
        room = self.kv_room(list(ids)) if self.kv_room else None
        if room == "admit":
            raise KvRoomRefused(f"request exceeds the context window: prompt ({len(ids)} tokens) exceeds the context "
                                "the KV pool has room for (mock); requests are never truncated")
        if room == "grow":
            if max_new > 0 and not cancel.is_set():
                yield script[0]
            self.last = {"generated": 1, "prompt_tokens": len(ids), "prompt_ms": 0.0, "decode_ms": 0.0,
                         "finish": "room"}
            return
        for t in script[:max_new]:
            if cancel.is_set():
                return
            if self.delay:
                time.sleep(self.delay)
            if lpids:   # the engine's lpids=: the pick at -0.1, the asked ids in the asked order at -0.5, -1.0, ...
                yield logprob_token(t, (t, -0.1, [(i, -0.5 * (k + 1)) for k, i in enumerate(lpids)]))
            else:
                yield t
