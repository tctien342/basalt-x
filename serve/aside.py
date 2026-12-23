"""A step over many rows in a process of its own. One process runs the Python of one thread at a time, so such a step inside the server holds up the chats' streams.
`call` starts `python -m serve.aside`, gives it the step's name and its arguments, and serves the functions that the step may call back here (a download, a question to a
model): JSON lines over its pipes. A step is `step(there, **args)`, and `there(name, ...)` is such a call. The process ends with its step, and with the server. Stdlib only."""
from __future__ import annotations

import importlib
import itertools
import json
import os
import queue
import selectors
import subprocess
import sys
import threading
from concurrent.futures import ThreadPoolExecutor

from serve import ROOT

THREADS = 32                        # calls served at once: a script's workers, each with a question, and what ends them
KINDS = ("serve.prepare:ScriptError", "serve.train.data:DataError")     # errors that stay what they are on the other side


def _named(name: str):
    module, name = name.split(":")
    return getattr(importlib.import_module(module), name)


def _failure(exc: Exception) -> dict:
    kind = next((k for k in KINDS if isinstance(exc, _named(k))), None)
    return {"failed": str(exc) if kind else f"{type(exc).__name__}: {exc}", "kind": kind}


def _value(got: dict):
    if "failed" in got:
        raise (_named(got["kind"]) if got["kind"] else RuntimeError)(got["failed"])
    return got["value"]


def call(step: str, args: dict, served: dict, stop=lambda: False):
    """What `step` ("module:function") returns. `served`: {name: function} for it; one called "end" is called last and makes those return that still wait. `stop()` is looked at every second."""
    pool, lock = ThreadPoolExecutor(THREADS, "aside"), threading.Lock()
    proc = subprocess.Popen([sys.executable, "-m", "serve.aside"], cwd=ROOT, stdin=subprocess.PIPE, stdout=subprocess.PIPE, start_new_session=True)

    def say(x: dict) -> None:
        line = json.dumps(x).encode() + b"\n"
        with lock:
            try:
                proc.stdin.write(line)
                proc.stdin.flush()
            except (OSError, ValueError):
                pass                                # it has ended, which is read below

    def serve(n: int, name: str, given: list) -> None:
        try:
            got = {"value": served[name](*given)}
        except Exception as exc:
            got = _failure(exc)
        say({"n": n, **got})
    try:
        say({"step": step, "args": args})
        out, buffer = proc.stdout.fileno(), b""
        with selectors.DefaultSelector() as wait:
            wait.register(out, selectors.EVENT_READ)
            while True:
                if stop():
                    raise _named(KINDS[1])("stopped")
                if not wait.select(1.0):
                    continue
                if not (data := os.read(out, 1 << 16)):
                    raise RuntimeError(f"the process for the rows ended (status {proc.wait()})")
                *whole, buffer = (buffer + data).split(b"\n")
                for line in whole:
                    message = json.loads(line)
                    if "n" not in message:
                        return _value(message)
                    pool.submit(serve, message["n"], message["name"], message["given"])
    finally:
        proc.kill()                                 # a script's workers end with it (bwrap --die-with-parent)
        served.get("end", bool)()
        pool.shutdown(wait=True)
        proc.wait()
        for pipe in (proc.stdin, proc.stdout):
            try:
                pipe.close()
            except OSError:
                pass


class There:
    """The server, for a step: `there(name, ...)` calls what it serves, from any thread."""

    def __init__(self, to):
        self.to, self.lock, self.numbers, self.boxes = to, threading.Lock(), itertools.count(), {}

    def say(self, x: dict) -> None:
        line = json.dumps(x).encode() + b"\n"
        with self.lock:
            self.to.write(line)
            self.to.flush()

    def __call__(self, name: str, *given):
        n, box = next(self.numbers), queue.SimpleQueue()
        self.boxes[n] = box
        self.say({"n": n, "name": name, "given": given})
        return _value(box.get())

    def listen(self, lines) -> None:
        for line in lines:
            got = json.loads(line)
            self.boxes.pop(got["n"]).put(got)
        os._exit(1)                                 # the server is gone


def main() -> None:
    os.nice(10)
    there, lines = There(os.fdopen(os.dup(1), "wb")), os.fdopen(os.dup(0), "rb")
    os.dup2(os.open(os.devnull, os.O_RDONLY), 0)
    os.dup2(2, 1)                                   # a print cannot stand between the lines
    want = json.loads(lines.readline())
    threading.Thread(target=there.listen, args=(lines,), daemon=True).start()
    try:
        got = {"value": _named(want["step"])(there, **want["args"])}
    except Exception as exc:
        got = _failure(exc)
    there.say(got)
    os._exit(0)


if __name__ == "__main__":
    main()
