"""The answers of an expert list's job (`store.is_list`). A list is measured on what the model itself writes, so rows answered by somebody else are asked
again: their first question goes to the served model with all its experts and with thinking, and its answer takes the place of the row's own. In the job's `data/`:
`rows.jsonl` and `rows-eval.jsonl` are the prepared rows, `answers.jsonl` gets every answer as it comes (a pause or a restart loses only those that are being written), and
`train.jsonl` and `eval.jsonl`, made of both, are what the trainer reads. Stdlib only."""
from __future__ import annotations

import hashlib
import json
import os
import threading
import time
from concurrent.futures import FIRST_COMPLETED, ThreadPoolExecutor, wait
from pathlib import Path

from serve.helper import HERE
from serve.train.evaluate import ANSWER_TOKENS
from serve.train.runner import Cancelled
from serve.train.store import iter_lines, read_lines, write_lines

ASKED, HELD = 200, 30       # prompts that are answered at most, those of the held-back rows among them; rows held back
AT_ONCE = 5                 # at night, of the engine's six places
EFFORT = "medium"
WHOLE = {"expert_mode": "full", "adaptive_k": 0, "expert_prior": "off", "missed_q2": "off"}       # the whole model, whatever the alias has by default
LEAST_TOKENS, ROOM = 256, 64        # an answer with less room is not asked for; what the chat's own marks take
TRIES = 3
ROWS, FILE = {"train": "rows.jsonl", "eval": "rows-eval.jsonl"}, "answers.jsonl"


def question(row: dict) -> list[dict]:
    """The row up to its first question: what comes behind it stands on answers that are not this model's."""
    turns = row["messages"]
    return turns[:next(i for i, m in enumerate(turns) if m["role"] == "user") + 1]


def text_of(messages: list[dict]) -> str:
    return "\n".join((m.get("reasoning_content") or "") + m["content"] for m in messages)


class Rows:
    """`folder`: the job's data. `count(text)` -> tokens. `model`: the alias that answers; `names`: all that the served model goes by here;
    `writer`: who wrote the job's synthetic rows."""

    def __init__(self, folder: Path, config: dict, count, model: str, names, writer: str | None):
        self.folder, self.config, self.count, self.model, self.names, self.writer = Path(folder), config, count, model, set(names), writer
        self.lock = threading.Lock()
        self.done: dict[str, list] = {"train": [], "eval": []}
        self.todo: list[tuple[str, str, list]] = []             # (side, key, question), the held-back ones first
        self.tokens = self.own = self.answered = 0
        kept = {r["key"]: r for r in read_lines(self.folder / FILE)}
        held = list(iter_lines(self.folder / ROWS["eval"]))[:HELD]
        rest, foreign = list(iter_lines(self.folder / ROWS["train"])), []
        if not held:                    # rows that the model wrote are never held back by themselves (data.prepare)
            every = max(2, len(rest) // HELD)
            held, rest = rest[::every][:HELD], [r for i, r in enumerate(rest) if i % every or i // every >= HELD]
        for side, rows in (("eval", held), ("train", rest)):
            for row in rows:
                if not self.is_own(row):
                    foreign.append((side, row))
                elif not self.full(side):
                    self.own += 1
                    self._take(side, row)
        for side, row in foreign[:ASKED]:
            asked = question(row)
            key = hashlib.sha1(json.dumps([self.model, EFFORT, asked], ensure_ascii=False).encode()).hexdigest()
            if key in kept:
                self._answered(side, asked, kept[key])
            else:
                self.todo.append((side, key, asked))

    def is_own(self, row: dict) -> bool:
        """The served model wrote its answers (`by` of a script's ask(), or a synthetic row)."""
        by = row.get("by") or {}
        return by.get("at") == HERE and by.get("model") in self.names or bool(row.get("synthetic")) and self.writer in self.names

    def full(self, side: str) -> bool:
        """As much is there as the job wants to measure."""
        return side == "train" and self.tokens >= self.config["tokens"]

    def _take(self, side: str, row: dict) -> None:
        if side == "train":
            self.tokens += self.count(text_of(row["messages"]))
        self.done[side].append(row)

    def _answered(self, side: str, asked: list, got: dict) -> None:
        self.answered += 1
        if got.get("content") and not self.full(side):
            said = {"role": "assistant", "content": got["content"], **({"reasoning_content": got["thought"]} if got.get("thought") else {})}
            self._take(side, {"messages": [*asked, said], "reasoning_effort": EFFORT, "by": {"model": self.model, "at": HERE, "date": got["date"]}})

    def left(self) -> int:
        """How many prompts are still to be answered at most."""
        return sum(not self.full(side) for side, _, _ in self.todo)

    def told(self) -> dict:
        """For the page: rows with own answers from the start, prompts answered here, and those still to be answered at most."""
        return {"own": self.own, "done": self.answered, "left": self.left()}

    def room(self, asked: list) -> int:
        return min(ANSWER_TOKENS, self.config["max_len"] - self.count(text_of(asked)) - ROOM)

    def add(self, item: tuple, got: dict) -> None:
        """`got`: {"content", "thought"}, or {"none": why there is no answer}, which is kept too: it would be the same again."""
        side, key, asked = item
        got = {"key": key, **got, "date": time.strftime("%Y-%m-%d", time.gmtime())}
        with self.lock:
            with open(self.folder / FILE, "a", encoding="utf-8") as f:
                f.write(json.dumps(got, ensure_ascii=False) + "\n")
                f.flush()
                os.fsync(f.fileno())
            self.todo.remove(item)
            self._answered(side, asked, got)

    def save(self) -> dict:
        """The trainer's files; how many rows they hold."""
        for side, rows in self.done.items():
            write_lines(self.folder / f"{side}.jsonl", rows)
        return {side: len(rows) for side, rows in self.done.items()}


def write(rows: Rows, call, cancel: threading.Event, at_once: int, told) -> None:
    """Ask for every answer that is missing. `call`: evaluate.Caller. A chat holds the calls (serve/background.py); one that is dropped is asked again. Cancelled once
    `cancel` is set. A prompt that fails TRIES times is left out; RuntimeError when that are more than a fifth. `told()` after each answer."""
    places, stop, running, failed = threading.Semaphore(at_once), threading.Event(), set(), []
    items = list(rows.todo)
    most = max(TRIES, len(items) // 5)

    def one(item: tuple) -> None:
        side, _, asked = item
        room, tries = rows.room(asked), 0
        if room < LEAST_TOKENS:
            return rows.add(item, {"none": "the prompt leaves no room for an answer"})
        while not stop.is_set() and not rows.full(side):
            mine = threading.Event()
            running.add(mine)
            try:
                got = call(rows.model, asked, mine, max_tokens=room, effort=EFFORT, temperature=None, extra=WHOLE, places=places)
            except Cancelled:
                stop.wait(1.0)
            except RuntimeError as exc:
                tries += 1
                if tries >= TRIES:
                    failed.append(exc)
                    if len(failed) > most:
                        stop.set()
                    return
                stop.wait(2.0)
            else:
                text = (got.get("content") or "").strip()
                rows.add(item, {"content": text, "thought": got.get("reasoning_content") or ""} if text else
                         {"none": "it was still thinking when its room was used up" if got.get("cut") else "an empty answer"})
                return told()
            finally:
                running.discard(mine)

    finished: list = []
    with ThreadPoolExecutor(at_once, thread_name_prefix="train-answers") as pool:
        todo = {pool.submit(one, item) for item in items}
        while todo:
            done, todo = wait(todo, timeout=0.2, return_when=FIRST_COMPLETED)
            finished += done
            if cancel.is_set() or any(f.exception() for f in done):
                stop.set()
            if stop.is_set():
                for mine in list(running):
                    mine.set()
    for f in finished:
        f.result()
    if cancel.is_set():
        raise Cancelled
    if len(failed) > most:
        raise failed[0]
