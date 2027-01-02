"""What the runs in the sandbox folder of a conversation use, for the page's Sandbox panel (serve/api/folder.py): read from the scope (cgroup v2) that each run of serve/sandbox.py is
in, while the run is waited for. Runs in one folder at a time are one stretch of work: their use is added up. Only the stretch that goes on and the last one are kept, and only in memory.

A run without a scope of its own, or one that was over before it was read, has no figures: nothing is said of it then, and no zero. What is remembered is the last work of a second or more."""
from __future__ import annotations

import collections
import contextlib
import os
import threading
import time

CGROUP = "/sys/fs/cgroup"
KEPT = 64                   # folders
SHORT_S = 1.0               # a stretch of work under this is not remembered as the last one: an `ls` says nothing, and is often over before it is read
_lock = threading.Lock()
_folders: collections.OrderedDict[str, "_Work"] = collections.OrderedDict()


def _read(path: str) -> str:
    with open(path) as f:
        return f.read()


def _most(text: str) -> int | None:
    return None if text.startswith("max") else int(text)


def _scope(pid: int) -> str | None:
    """The cgroup of a run; None before systemd-run has moved into it: until then it is in ours."""
    name = _read(f"/proc/{pid}/cgroup").rpartition("0::")[2].strip()
    return CGROUP + name if name.endswith(".scope") and name != _read("/proc/self/cgroup").rpartition("0::")[2].strip() else None


class Run:
    def __init__(self, work: "_Work", pid: int):
        self.work, self.pid, self.path, self.read = work, pid, None, False
        self.cpu, self.memory, self.peak, self.processes, self.cpus, self.room = 0.0, 0, 0, 0, None, None

    def look(self) -> None:
        """A few small files. What was read before stays when the scope is gone, or not there yet."""
        with _lock, contextlib.suppress(OSError, ValueError, IndexError):
            if self.path is None:
                if (path := _scope(self.pid)) is None:
                    return
                quota, period = _read(f"{path}/cpu.max").split()
                self.cpus, self.room, self.path = None if quota == "max" else int(quota) / int(period), _most(_read(f"{path}/memory.max")), path
            cpu, memory = int(_read(f"{self.path}/cpu.stat").split()[1]) / 1e6, int(_read(f"{self.path}/memory.current"))
            peak, processes = int(_read(f"{self.path}/memory.peak")), _read(f"{self.path}/cgroup.procs").count("\n")
            if processes:           # else it has ended, and its memory is given back
                self.memory, self.processes = memory, processes
            self.cpu, self.peak, self.read = cpu, peak, True
            self.work.peak = max(self.work.peak, peak, sum(r.memory for r in self.work.runs))

    def end(self) -> None:
        with _lock:
            self.work.leave(self)


class _Work:
    """One folder's."""

    def __init__(self):
        self.runs: list[Run] = []
        self.last: dict | None = None
        self.began, self.cpu, self.peak, self.read = 0.0, 0.0, 0, False

    def enter(self, pid: int) -> Run:
        if not self.runs:
            self.began, self.cpu, self.peak, self.read = time.monotonic(), 0.0, 0, False
        self.runs.append(run := Run(self, pid))
        return run

    def leave(self, run: Run) -> None:
        self.runs.remove(run)
        self.cpu, self.read = self.cpu + run.cpu, self.read or run.read
        if not self.runs:
            if self.read and (seconds := time.monotonic() - self.began) >= SHORT_S:
                self.last = {"cpu": round(self.cpu, 2), "peak": self.peak, "seconds": round(seconds, 2)}

    def now(self) -> dict | None:
        runs = [r for r in self.runs if r.read]
        if not runs:
            return None
        cpus, room = [r.cpus for r in runs], [r.room for r in runs]
        return {"at": round(time.monotonic(), 3), "began": round(self.began, 3), "cpu": round(self.cpu + sum(r.cpu for r in runs), 3), "memory": sum(r.memory for r in runs),
                "processes": sum(r.processes for r in runs), "cpus": None if None in cpus else sum(cpus), "room": None if None in room else sum(room)}


def begin(folder: str, pid: int) -> Run:
    """A run began in `folder`. The caller calls `look` now and then, and `end` at the end."""
    with _lock:
        work = _folders.setdefault(folder, _Work())
        _folders.move_to_end(folder)
        for name in [n for n, w in _folders.items() if not w.runs and w is not work][:max(0, len(_folders) - KEPT)]:
            del _folders[name]
        return work.enter(pid)


def of(folder: str) -> dict | None:
    """{"now": what its runs use, or None, "last": what the last work of a second or more in it used, or None}; None: nothing is known. Looked up at this moment."""
    with _lock:
        work = _folders.get(folder)
        runs = list(work.runs) if work else []
    if work is None:
        return None
    for run in runs:
        run.look()
    with _lock:
        now = work.now()
        return {"now": now, "last": work.last} if now or work.last else None
