"""The engine's start ahead of the server's own checks.

Before it can name the engine's command line the server reads its config, asks the engine for its plan and sets up the
adapters, notes and training: about six seconds in which the engine could load. `keep` writes the command of a start that
reached READY to `<config>.start.json`; at the next start `begin` runs that command at once, before the server's own
imports, and `take` hands the running process to the ProcessEngine whose command is the same, word for word, with the same
environment. Any difference (another adapter, a changed setting) ends the early engine and the start goes its ordinary way,
so the checks decide as they always did. Nothing here imports the rest of the server: `begin` runs in the first
milliseconds.
"""
from __future__ import annotations

import hashlib
import json
import os
import socket
import subprocess
import threading
import time
from pathlib import Path

from serve.engine import lifeline
from serve.engine.process_lines import frame_pipes, pump_lines, rotate_log, stamped_writer

_early: "Early | None" = None


class Early:
    """An engine that is starting: its process, its log (each stderr line stamped as it comes) and where this start's lines begin."""

    def __init__(self, spawn: tuple):
        engine_bin, args, cwd, log, env = spawn
        self.spawn, self.at = spawn, time.monotonic()
        rotate_log(log)
        self.log = open(log, "a", encoding="utf-8")
        self.log_start = os.path.getsize(log)
        self.proc = lifeline.popen([engine_bin, "--serve", *args], cwd=cwd, stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                                   stderr=subprocess.PIPE, text=True, encoding="utf-8", errors="replace", bufsize=1, env=env)
        frame_pipes(self.proc, True)
        self.err_pump = threading.Thread(target=pump_lines, args=(self.proc.stderr, stamped_writer(self.log)), daemon=True)
        self.err_pump.start()

    def end(self) -> None:
        try:
            self.proc.kill()
            self.proc.wait(timeout=60)                  # its cards and RAM are free again before another engine starts
        except (OSError, subprocess.TimeoutExpired):
            pass
        self.err_pump.join(timeout=5)
        self.log.close()


def path_of(config: str) -> Path:
    return Path(config).with_suffix(".start.json")


def _config_of(argv: list[str]) -> str | None:
    """The --config file of the server's command line."""
    for i, word in enumerate(argv):
        if word == "--config" and i + 1 < len(argv):
            return argv[i + 1]
        if word.startswith("--config="):
            return word.partition("=")[2]
    return None


def _digest(config: str) -> str:
    """The config file and, with `server.model-choice`, the model in use (serve/model_choice.py): after a change the engine of the
    model before must not start."""
    try:
        chosen = json.loads(Path(config).with_suffix(".model.json").read_text(encoding="utf-8")).get("model")
    except (OSError, ValueError, AttributeError):
        chosen = None
    return hashlib.sha256(Path(config).read_bytes() + (chosen or "").encode()).hexdigest()


def keep(argv: list[str], spawn: tuple, host: str, port: int) -> None:
    """After READY: the command of this start, for the next one with the same server command line and config file. Of the
    environment only what the server set itself is written down."""
    config = _config_of(argv)
    engine_bin, args, cwd, log, env = spawn
    if not config or not log:
        return
    here = dict(os.environ)
    env = here if env is None else env
    record = {"argv": argv, "config": _digest(config), "engine_bin": engine_bin, "args": args, "cwd": cwd, "log": log,
              "env": {k: v for k, v in env.items() if here.get(k) != v}, "unset": [k for k in here if k not in env],
              "host": host, "port": port}
    path = path_of(config)
    tmp = path.with_suffix(".tmp")
    try:
        with open(os.open(tmp, os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o600), "w", encoding="utf-8") as f:
            json.dump(record, f, indent=1)
        os.replace(tmp, path)
    except OSError as e:                                # a folder that cannot be written: the next start is an ordinary one
        print(f"[server] warning: {path} was not written ({e}): the next start does not start the engine ahead", flush=True)


def _port_free(host: str, port: int) -> bool:
    """Whether the server can listen: a second server on a busy port must not start an engine beside the first one's."""
    try:
        family, kind, proto, _, address = socket.getaddrinfo(host or None, port, type=socket.SOCK_STREAM, flags=socket.AI_PASSIVE)[0]
        with socket.socket(family, kind, proto) as s:
            s.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
            s.bind(address)
        return True
    except OSError:
        return False


def begin(argv: list[str]) -> None:
    """Start the engine as the last start did, if the server is started as it was then; else do nothing."""
    global _early
    config = _config_of(argv)
    if not config or not lifeline.LINUX:
        return
    try:
        r = json.loads(path_of(config).read_text(encoding="utf-8"))
        if r["argv"] != argv or r["config"] != _digest(config) or not _port_free(r["host"], r["port"]):
            return
        env = {k: v for k, v in {**os.environ, **r["env"]}.items() if k not in r["unset"]}
        _early = Early((r["engine_bin"], r["args"], r["cwd"], r["log"], env))
    except (OSError, ValueError, KeyError, TypeError):
        return                                          # no such record, or one that cannot be used: the ordinary start


def log_start(log: str) -> int | None:
    """Where the lines of an engine that is already starting begin in its log; None for no such engine."""
    early = _early
    return early.log_start if early is not None and early.spawn[3] == log else None


def take(spawn: tuple) -> Early | None:
    """The early engine for the first start of the server's engine; None, and that engine ended, when it is not the same start."""
    global _early
    early, _early = _early, None
    if early is None:
        return None
    mine, theirs = [list(map(str, x[1])) for x in (early.spawn, spawn)]
    if early.proc.poll() is not None:
        why = "it ended"                                # the ordinary start says why
    elif (early.spawn[0], early.spawn[2], early.spawn[3]) != (spawn[0], spawn[2], spawn[3]):
        why = "another engine or log"
    elif mine != theirs:
        why = f"{next((b for a, b in zip([*mine, ''], [*theirs, '']) if a != b), 'its last words')} is new"
    elif early.spawn[4] != (dict(os.environ) if spawn[4] is None else spawn[4]):
        why = "another environment"
    else:
        print(f"[server] engine   started {time.monotonic() - early.at:.1f} s ahead of these checks", flush=True)
        return early
    early.end()
    print(f"[server] engine   the start ahead of the checks is not used ({why})", flush=True)
    return None
