"""Slow tools that do not hold the reply up ("async" at a tool or skill made here).

A call that is not over after GRACE_S becomes a job: the model gets its id and goes on. It learns the result in one of three ways:
- it asks (`internal_job`);
- it goes on with calls: a system turn behind the next result says that the job is done (serve/service.py), or, when a client's tool ran in between, one behind the
  last message of the next request (`Board.told`);
- it ends its reply: the reply stays open, the client sees `[job 3fa2c1 is running..... done in 42 s]` in the answer, then the model reads the result and writes on.
That line is for the reader alone: `restored` puts the system turn in its place in the next prompt, so the model never sees it.

Jobs belong to the conversation (the folder of serve/scratch.py). They end with a reply that was stopped, and LEFT_S after one that nobody went on with."""
from __future__ import annotations

import collections
import re
import secrets
import sqlite3
import threading
import time

from serve import mini_batch, scratch
from serve.tool_calls import Event
from serve.tool_prompt import JOB
from serve.uploads import AFTER

GRACE_S, ASK_S = 5.0, 10.0          # seconds: a call that is over by then is no job; how long a question waits for the end
LEFT_S = 900.0                      # what a job may go on without a request of its conversation
MOST = 8                            # jobs of a conversation at a time
SEEN, CHATS = 24, 64                # the last jobs of a conversation that the page can still see, and of how many conversations
DOT_S, SAY_S = 2.0, 30.0
_LINE = re.compile(r"\n*\[jobs? ([0-9a-f]{6})(?:, [0-9a-f]{6})* (?:is|are) running[^\]\n]*\]?\n*")


class Job:
    def __init__(self, tool: str, args: dict, begin):
        self.id, self.tool, self.args, self.stop, self.began, self.ended = secrets.token_hex(3), tool, args, threading.Event(), time.monotonic(), False
        self.run = mini_batch._Job(*begin(self.stop))

    @property
    def over(self) -> bool:
        return not self.run.is_alive() or time.monotonic() >= self.run.until

    @property
    def seconds(self) -> int:
        return round((time.monotonic() if self.run.is_alive() else self.run.ended) - self.began)

    def state(self) -> dict:
        """For the page: nothing is stopped or taken by it."""
        now = "stopped" if self.ended else "running" if not self.over else "failed" if self.run.is_alive() or self.run.error or "error" in (self.run.row or {}) else "done"
        return {"id": self.id, "tool": self.tool, "state": now, "seconds": self.seconds}

    def row(self) -> dict:
        """What a call that waited would have got."""
        if self.run.is_alive():
            self.stop.set()
            return {"error": self.run.late}
        return {"error": self.run.error} if self.run.error else self.run.row

    def shown(self) -> dict:
        return {"expr": f"job {self.id}", **self.row()}


def said(done: list[Job], running: list[Job]) -> str:
    """What the system tells the model of jobs that are over."""
    lines = [f"Job {j.id} ({j.tool}) is done after {j.seconds} s. Its result: {mini_batch.packed([j.row()])[1:-1]}" for j in done]
    return "\n".join(lines + ([f"Still running: {', '.join(j.id for j in running)}."] if running else []))


class Board:
    """The jobs of all conversations. `runs` (magic_call.Runs, on the disk) keeps what was told behind the messages after an answer, under the digest of the conversation
    up to that answer: later requests read the same, also after a restart."""

    def __init__(self, runs):
        self.lock, self.chats, self.timers, self.runs = threading.RLock(), {}, {}, runs
        self.seen: collections.OrderedDict[str, collections.deque] = collections.OrderedDict()

    def states(self, ident: str) -> list[dict]:
        """The last jobs of a conversation as the page shows them, the newest first."""
        with self.lock:
            return [job.state() for job in reversed(self.seen.get(ident, ()))]

    def told(self, place, messages: list) -> list:
        """The messages of a request with what ended since the last reply behind them, and what earlier requests were told in its place."""
        jobs = Jobs(self, place).open()
        if not messages:
            return messages
        ends: list[int] = []
        digests = scratch._digests(messages, ends)[1][::-1]
        news = Jobs(self, place).news() if jobs and digests and messages[-1].get("role") != "assistant" else None
        heard = {ident: kept["said"] for ident, kept in self.runs.some([f"told-{d}" for d in digests]).items()}
        if news:
            ident = f"told-{digests[-1]}"
            heard[ident] = "\n".join(filter(None, (heard.get(ident), news[1])))
            try:
                self.runs.put({"id": ident, "said": heard[ident]})
            except sqlite3.Error as exc:        # this request is told all the same
                print(f"[server] warning: the end of a job is not kept: {str(exc)[:120]}", flush=True)
        if not heard:
            return messages
        out = list(messages)
        for digest, end in zip(digests, ends):
            at = end + 1
            while at < len(out) and out[at].get("role") != "assistant":
                at += 1
            if (text := heard.get(f"told-{digest}")) and at > end + 1:
                out[at - 1] = {**out[at - 1], AFTER: [*out[at - 1].get(AFTER, ()), text]}
        return out

    def end(self, ident: str) -> None:
        with self.lock:
            for job in self.chats.pop(ident, ()):
                job.ended = not job.over
                job.stop.set()
            if timer := self.timers.pop(ident, None):
                timer.cancel()


class Jobs:
    """The jobs of the conversation of one reply."""

    def __init__(self, board: Board, place):
        self.board, self.place = board, place
        if board.chats and (ident := place.known()) in board.chats:
            place.ident = ident         # so that the reply hands the folder on, whether it uses it or not

    def came_back(self) -> "Jobs":
        """A reply of the conversation runs again: its jobs need not end."""
        with self.board.lock:
            if timer := self.board.timers.pop(self.place.ident, None):
                timer.cancel()
        return self

    def open(self) -> list[Job]:
        """Those whose result the model does not have."""
        with self.board.lock:
            return list(self.board.chats.get(self.place.ident, ()))

    def running(self) -> list[Job]:
        return [j for j in self.open() if not j.over]

    def start(self, tool: str, args: dict, begin) -> Job:
        if len(self.open()) >= MOST:
            raise ValueError(f"{MOST} jobs are open already: wait for one to end")
        ident = self.place._find()
        job = Job(tool, args, begin)
        with self.board.lock:
            self.board.chats.setdefault(ident, []).append(job)
            self.board.seen.setdefault(ident, collections.deque(maxlen=SEEN)).append(job)
            self.board.seen.move_to_end(ident)
            while len(self.board.seen) > CHATS:
                self.board.seen.popitem(last=False)
        return job

    def take(self, job: Job) -> bool:
        """The model gets the result now. False: it has it already."""
        with self.board.lock:
            jobs = self.board.chats.get(self.place.ident, [])
            if job not in jobs:
                return False
            jobs.remove(job)
            if not jobs:
                self.board.chats.pop(self.place.ident)
            return True

    def news(self) -> tuple[list[Job], str] | None:
        """(the jobs that ended, what to tell the model of them)."""
        done = [j for j in self.open() if j.over and self.take(j)]
        return (done, said(done, self.running())) if done else None

    def back(self, jobs: list[Job]) -> None:
        """There was no room to tell of them: the next request does."""
        with self.board.lock:
            self.board.chats.setdefault(self.place.ident, []).extend(jobs)

    def left(self, stopped: bool) -> None:
        """The reply is over."""
        ident = self.place.ident
        with self.board.lock:
            if not self.board.chats.get(ident):
                return
            if stopped:
                return self.board.end(ident)
            if timer := self.board.timers.pop(ident, None):
                timer.cancel()
            timer = self.board.timers[ident] = threading.Timer(LEFT_S, self.board.end, (ident,))
            timer.daemon = True
            timer.start()

    # what the model calls

    def call(self, tool: str, args: dict, begin, stop) -> tuple:
        """As `Session.start` answers: the call's row when it is over soon, else its job."""
        job = self.start(tool, args, begin)

        def work() -> dict:
            self._wait(job, GRACE_S, stop)
            return job.row() if job.over and self.take(job) else self._runs(job)
        return work, time.monotonic() + GRACE_S + 5, f"{tool} failed", f"{tool} did not start in time"

    def ask(self, args: dict, stop) -> tuple:
        ident = args.get("job")
        job = next((j for j in self.open() if j.id == ident), None)
        if job is None:
            raise ValueError("no such job is open: the system told you its result already, or it was ended, as by a restart of the server. If you have no result of it, call the tool again")

        def work() -> dict:
            self._wait(job, ASK_S, stop)
            if not job.over:
                return self._runs(job)
            return {"job": job.id, **job.row()} if self.take(job) else {"job": job.id, "error": "its result was told already"}
        return work, time.monotonic() + ASK_S + 5, f"{JOB} failed", f"{JOB} did not answer in time"

    @staticmethod
    def _wait(job: Job, seconds: float, stop) -> None:
        until = time.monotonic() + seconds
        while not job.over and time.monotonic() < until and not stop.is_set():
            job.run.join(0.1)

    @staticmethod
    def _runs(job: Job) -> dict:
        return {"job": job.id, "status": "running", "seconds": job.seconds, "note": "the system tells you the result when it is done", "summary": f"job {job.id} is running"}


# the reply that waits


def waiting(jobs: Jobs, cancel, clock=time.monotonic):
    """The line in the answer while jobs run, a dot every DOT_S. All are waited for: the model writes on once."""
    ids, began, last, told = [j.id for j in jobs.open()], clock(), clock(), 0
    yield "event", Event("content", f"\n\n[job{'s' if len(ids) > 1 else ''} {', '.join(ids)} {'are' if len(ids) > 1 else 'is'} running.")
    while (runs := jobs.running()) and not cancel.is_set():
        runs[0].run.join(0.25)
        if clock() - last < DOT_S:
            continue
        last, text = clock(), "."
        if (part := int((last - began) // SAY_S)) > told:
            told, text = part, f". {_long(part * SAY_S)} "
        yield "event", Event("content", text)
    if not cancel.is_set():
        yield "event", Event("content", f" done in {_long(max(j.seconds for j in jobs.open()))}]\n\n")


def _long(seconds: float) -> str:
    minutes, rest = divmod(int(seconds), 60)
    return " ".join(x for x in (f"{minutes} min" if minutes else "", f"{rest} s" if rest or not minutes else "") if x)


def keep(runs, done: list[Job], text: str, shown: str) -> None:
    """What stands in the place of the line that names these jobs. `shown`: their record in the thinking."""
    for job in done:                    # the line begins with one of them
        runs.put({"id": f"job-{job.id}", "said": text, "shown": shown.strip()})


def restored(messages: list[dict], runs) -> list[dict]:
    """The messages with an answer cut in two where its line stood, the system's words between them, as the model saw it."""
    out = []
    for m in messages:
        content, cut = m.get("content") if isinstance(m, dict) and m.get("role") == "assistant" else None, False
        while isinstance(content, str) and (line := _LINE.search(content)):
            before, content, kept = content[:line.start()], content[line.end():], runs.get(f"job-{line[1]}")
            if kept is None:            # the wait was cut off, or it is long ago
                content = "\n\n".join(filter(None, (before, content)))
                m = {**m, "content": content}
                continue
            thought, cut = m.get("reasoning_content") or "", True
            at = thought.find(kept["shown"]) if kept["shown"] else -1
            first, rest = (thought[:at], thought[at + len(kept["shown"]):]) if at >= 0 else (thought, "")
            out.append({"role": "assistant", "content": before, "reasoning_content": first.rstrip("\n"), AFTER: [kept["said"]]})
            m = {**m, "content": content, "reasoning_content": rest.lstrip("\n")}
        if not cut or content or m["reasoning_content"] or m.get("tool_calls"):        # else the model wrote nothing after it
            out.append(m)
    return out
