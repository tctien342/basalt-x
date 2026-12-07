"""The Engine protocol and MockEngine, a scripted engine that needs no GPU."""
from __future__ import annotations

import threading
import time
from typing import Iterator, Protocol

from serve.api.logprobs import LPIDS_KEY, MARK_KEY, WREAD_KEY, TURN_KEY, KEEP_KEY, token as logprob_token
from serve.engine.slots import AdmissionQueue
from serve.prompt import PromptText
from serve.util.text import IM_END


class Engine(Protocol):
    max_context: int
    def generate(self, ids: list[int], max_new: int, sampling: dict, cancel: threading.Event, embeddings=None,
                 session: str | None = None) -> Iterator[int]: ...


class MockEngine:
    """Replays scripted completions as token ids plus the end-of-turn token; a list gives one script per request, the last repeating."""

    def __init__(self, tokenizer, script: str | list[str], max_context: int = 32768, delay_s: float = 0.0,
                 batch: int = 0, route=None):
        self.tok, self.max_context, self.delay = tokenizer, max_context, delay_s
        # batch >= 2: that many requests generate at once, the rest wait their turn (first come, first served)
        self.batch = batch if batch >= 2 else 0
        self.cv, self.admission, self.busy = threading.Condition(), AdmissionQueue(), 0
        self.route = route                              # prompt ids -> index of the script to answer with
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

    def queue_depth(self) -> int:
        with self.cv:
            return len(self.admission)

    def generate(self, ids, max_new, sampling, cancel, embeddings=None, session=None):   # one script: a session picks no slot
        if not self.batch:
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
        for t in script[:max_new]:
            if cancel.is_set():
                return
            if self.delay:
                time.sleep(self.delay)
            if lpids:   # the engine's lpids=: the pick at -0.1, the asked ids in the asked order at -0.5, -1.0, ...
                yield logprob_token(t, (t, -0.1, [(i, -0.5 * (k + 1)) for k, i in enumerate(lpids)]))
            else:
                yield t
