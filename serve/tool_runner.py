"""Runs the server's own tools (serve/system_tools.py): Python code with a function `run(...)`, in the jail of serve/sandbox.py (kind "sandbox"), in
the same jail with the network (kind "net") or, by `HostRunner`, with the machine's commands, network and files as the user `basalt-tools` sees them (kind "system"). That user has no login, no groups and a home
of its own; `serve/tools_user.sh` makes it. Every run is a process scope of its own, with the limits for time, memory and CPU that its tool sets, or none, and is ended as a whole.
The engine goes first: a run has a small share when the CPUs are busy, and is the first to be ended when the machine has no memory left.
Nothing of the server's environment reaches it. More rights exist only where root wrote them into SUDOERS on the machine; no route writes that file.
Stdlib only."""
from __future__ import annotations

import contextlib
import fcntl
import json
import os
import pwd
import resource
import secrets
import shutil
import signal
import subprocess
import threading
import time

from serve.sandbox import KIT as KIT_DIR, Sandbox, _drain, _first_to_go, _Keep

USER = "basalt-tools"
SETUP = "serve/tools_user.sh"
SUDOERS = "/etc/sudoers.d/basalt-tools"     # absent by default
KIT = f"{KIT_DIR}/bin"                       # node, bun, uv, python with packages, fetch: serve/tools_kit.sh
PYTHON = f"{KIT_DIR}/py/bin/python"         # what run() is in: the kit's, with its packages; without the kit the system's
TASKS, CONCURRENCY = 256, 16                # against a tool that starts itself again and again; runs at once
FILE_MIB = 512                              # npx, uvx and bunx load packages
AGAIN_S = 30.0                              # so long a failed trial run counts
RESULT_MAX = 3584                           # bytes of a result
TALK_MAX = 48 << 20                         # bytes of a script, and of what it gives back: a tool's state goes along with both
ENDED = "the server ended it: the reply is over"

# The script of a run. What the tool and its commands print goes to stderr, the log; stdout gets one line of JSON and then the result, cut to `keep` bytes.
_HARNESS = '''import json, os, subprocess, sys, traceback
class Done:
    def __init__(self, out, err, code):
        self.out, self.err, self.code = out, err, code
    def __str__(self):
        return self.out
def sh(cmd, timeout=None):
    got = subprocess.run(list(cmd) if isinstance(cmd, (list, tuple)) else ["/bin/bash", "-c", cmd], stdin=subprocess.DEVNULL, capture_output=True, text=True, errors="replace", timeout=timeout)
    return Done(got.stdout, got.stderr, got.returncode)
def changes(name, was, now, may, most):
    text = {k: json.dumps(v, ensure_ascii=False, allow_nan=False) for k, v in now.items()}
    if not all(isinstance(k, str) and 0 < len(k) <= 200 for k in text):
        raise TypeError(f"the keys of {name} are texts of 1 to 200 characters")
    new, gone = {k: json.loads(t) for k, t in text.items() if was.get(k) != t}, [k for k in was if k not in text]
    if (new or gone) and not may:
        raise PermissionError(f"this tool may only read {name}")
    if new and sum(len(k.encode()) + len(t.encode("utf-8", "replace")) for k, t in text.items()) > most:
        raise ValueError(f"{name} would hold more than {most >> 20} MiB")
    return {"set": new, "gone": gone} if new or gone else None
def main(code, args, keep, shell, stores):
    to = os.dup(1)
    os.dup2(2, 1)
    space, text = {"__name__": "__tool__", **({"sh": sh} if shell else {})}, b""
    held = {name: json.loads(kept) for name, (kept, _, _) in stores.items()}
    was = {name: {k: json.dumps(v, ensure_ascii=False) for k, v in kept.items()} for name, kept in held.items()}
    space.update(held)
    try:
        exec(compile(code, "<tool>", "exec"), space)
        if not callable(space.get("run")):
            raise NameError("the code has no function run(...)")
        got = space["run"](**args)
        head = {"json": not isinstance(got, str), "cut": 0, "kept": {name: changes(name, was[name], held[name], may, most) for name, (_, may, most) in stores.items()}}
        text = (got if isinstance(got, str) else json.dumps(got, ensure_ascii=False, allow_nan=False)).encode("utf-8", "replace")
        if len(text) > keep:
            head["cut"], half = len(text) - keep, keep // 2
            text = text[:half].decode("utf-8", "ignore").encode() + f"\\n… {head['cut']} bytes cut …\\n".encode() + text[-half:].decode("utf-8", "ignore").encode()
    except BaseException as exc:
        traceback.print_exc()
        lines = [f.lineno for f in traceback.extract_tb(exc.__traceback__) if f.filename == "<tool>"]
        if isinstance(exc, SyntaxError) and exc.filename == "<tool>":
            lines.append(exc.lineno)
        head = {"error": f"{type(exc).__name__}: {exc.msg if isinstance(exc, SyntaxError) else exc}"[:200], "line": lines[-1] if lines else None}
    for stream in (sys.stdout, sys.stderr):
        stream.flush()
    with os.fdopen(to, "wb") as out:
        out.write(json.dumps(head, ensure_ascii=False).encode("utf-8", "replace") + b"\\n" + text)
    os._exit(0)
'''


def script(code: str, args: dict, keep: int, shell: bool, stores: dict | None = None, env: dict[str, str] | None = None) -> str:
    """`stores`: name in the code -> (what it holds as JSON text, whether the tool may change it, the most bytes). `env`: added to the environment, also of what the tool starts."""
    return f"{_HARNESS}{f'os.environ.update({env!r}){chr(10)}' if env else ''}main({code!r}, {args!r}, {keep}, {shell}, {stores or {}!r})\n"


def run_tool(runner, code: str, args: dict, timeout: float | None, stop: threading.Event | None = None, memory_mib: int | None = None, cpus: float | None = None,
             stores: dict | None = None, keep: int = RESULT_MAX, tmp: str | None = None, env: dict[str, str] | None = None) -> dict:
    """`run(**args)` of `code` by `runner`, a HostRunner or a Sandbox with these limits already (None: no limit) -> {"ok", "result", "stdout": what it printed, "error", "line", "ms", "cut": bytes left out,
    "kept": {name: {"set": {key: value}, "gone": [key]} or None} of `stores` after a run that ended well}."""
    host = isinstance(runner, HostRunner)
    text = script(code, args, keep, runner.shell, stores, env)
    got = runner.run(text, timeout, stop, memory_mib, cpus) if host else runner.run(text, timeout=timeout, stop=stop, **({"tmp": tmp} if tmp else {}))
    first, _, rest = (got.get("stdout") or "").partition("\n")
    try:
        head = json.loads(first)
        result = json.loads(rest) if head.get("json") and not head["cut"] else rest
    except (ValueError, AttributeError, KeyError):
        head, result = {}, None
    error = head.get("error") or got.get("error") or (None if head else "it ended without a result")
    return {"ok": error is None, "result": result if error is None else None, "stdout": (got.get("stderr") or "").strip(), "error": error, "line": head.get("line"),
            "ms": got.get("ms") or 0, "cut": head.get("cut") or 0, "kept": (head.get("kept") or {}) if error is None else {}}


class HostRunner(Sandbox):
    """`prefix`: the command that a run is started with in place of the scope and the change of user, for tests."""

    shell = True

    def __init__(self, prefix: list[str] | None = None, home: str | None = None):
        super().__init__(mem_mib=None, tmp_mib=0, concurrency=CONCURRENCY, cpus=None, stdout_cap=TALK_MAX, stderr_cap=4096, max_code=TALK_MAX)
        self.cpu_s = float("inf")           # the scope's share and the time limit hold it, not a sum of seconds
        self.prefix, self.home, self._tried = prefix, home, float("-inf")

    def problem(self) -> str | None:
        """Why no such tool can run now. A machine that was set up since is noticed without a restart."""
        with self._lock:
            if self._checked and (self._problem is None or time.monotonic() - self._tried < AGAIN_S):
                return self._problem
            self._problem = self._check()
            self._checked, self._tried = True, time.monotonic()
            return self._problem

    def _check(self) -> str | None:
        if self.prefix is None:
            if os.geteuid() != 0:
                return f"the server does not run as root, so it cannot become the user {USER}"
            for tool in ("systemd-run", "systemctl", "setpriv"):
                if not shutil.which(tool):
                    return f"{tool} is missing on this machine"
            try:
                self.home = pwd.getpwnam(USER).pw_dir
            except KeyError:
                return f"the user {USER} is missing: run {SETUP} on the machine"
            if not os.path.isdir(self.home):
                return f"the home of {USER} is missing: run {SETUP} on the machine"
        got = self._exec(script("def run(): return 2", {}, RESULT_MAX, True), 10.0)
        return None if got["stdout"].endswith("\n2") else "a trial run failed: " + (got["error"] or got["stderr"] or "no output").strip()[:150]

    def run(self, code: str, timeout: float | None = None, stop: threading.Event | None = None, memory_mib: int | None = None, cpus: float | None = None) -> dict:
        began, wall = time.monotonic(), float(timeout or "inf")
        if not self._turn(max(0.0, wall - 1), stop):
            return self._fail("too many tools run at once; try again")
        try:
            return self._exec(code, max(1.0, wall - (time.monotonic() - began)), stop, memory_mib, cpus)
        finally:
            self._sem.release()

    def _start(self, unit: str, wall: float, memory_mib: int | None = None, cpus: float | None = None) -> list[str]:
        if self.prefix is not None:
            return self.prefix
        limits = (*([f"MemoryMax={memory_mib}M"] if memory_mib else []), "MemorySwapMax=0", *([f"CPUQuota={100 * cpus:.0f}%"] if cpus else []), "CPUWeight=1", f"TasksMax={TASKS}",
                  *([f"RuntimeMaxSec={int(wall) + 5}"] if wall != float("inf") else []))
        return ["systemd-run", "--scope", "--quiet", "--collect", f"--unit={unit}", *(w for x in limits for w in ("-p", x)), "--",
                "setpriv", f"--reuid={USER}", f"--regid={USER}", "--clear-groups", *([] if os.path.exists(SUDOERS) else ["--no-new-privs"]), "--"]

    def _limits(self) -> None:
        os.umask(0o077)
        _first_to_go()
        for res, most in ((resource.RLIMIT_FSIZE, FILE_MIB << 20), (resource.RLIMIT_NOFILE, 4096), (resource.RLIMIT_CORE, 0)):
            resource.setrlimit(res, (most, most))

    def _end(self, proc, unit: str) -> None:
        """Everything of the run: its process group, and what left the group but not the scope."""
        with contextlib.suppress(ProcessLookupError, PermissionError):
            os.killpg(proc.pid, signal.SIGKILL)
        if self.prefix is None:
            with contextlib.suppress(OSError, subprocess.TimeoutExpired):
                subprocess.run(["systemctl", "kill", "--signal=SIGKILL", f"{unit}.scope"], capture_output=True, timeout=5, env=self._host_env())
        proc.wait()

    def _exec(self, code: str, wall: float, stop: threading.Event | None = None, memory_mib: int | None = None, cpus: float | None = None) -> dict:
        unit, data = f"basalt-tool-{secrets.token_hex(6)}", code.encode("utf-8", errors="replace")
        host = self._host_env()
        env = {**host, "PATH": f"{KIT}:{host['PATH']}", "HOME": self.home or "/", "USER": USER, "LOGNAME": USER, "SHELL": "/bin/bash", "PYTHONDONTWRITEBYTECODE": "1"}
        rfd, wfd = os.pipe()
        try:
            with os.fdopen(wfd, "wb", buffering=0) as pipe:
                fcntl.fcntl(pipe, fcntl.F_SETPIPE_SZ, max(len(data), 4096))      # the whole script fits: the write never blocks
                pipe.write(data)
            began = time.monotonic()
            proc = subprocess.Popen([*self._start(unit, wall, memory_mib, cpus), PYTHON if os.access(PYTHON, os.X_OK) else "/usr/bin/python3", "-s", "-P", "-X", "utf8", "-"], stdin=rfd, stdout=subprocess.PIPE, stderr=subprocess.PIPE,
                                    start_new_session=True, preexec_fn=self._limits, cwd=self.home or "/", env=env)
        except OSError as exc:
            return self._fail(f"it could not be started: {exc}"[:200])
        finally:
            os.close(rfd)
        out, err = _Keep(self.stdout_cap), _Keep(4 * self.stderr_cap)
        readers = [threading.Thread(target=_drain, args=(s.fileno(), k), daemon=True) for s, k in ((proc.stdout, out), (proc.stderr, err))]
        for t in readers:
            t.start()
        late = stopped = False
        while proc.poll() is None and not late and not stopped:
            with contextlib.suppress(subprocess.TimeoutExpired):
                proc.wait(timeout=min(0.1, max(0.01, began + wall - time.monotonic())))
            late, stopped = time.monotonic() >= began + wall, stop is not None and stop.is_set()
        cut_off = proc.poll() is None
        elapsed = time.monotonic() - began
        self._end(proc, unit)
        for t in readers:
            t.join(2)
        proc.stdout.close()
        proc.stderr.close()
        done = self._result(proc.returncode, out, err, cut_off and late, elapsed)
        got = {**done, "error": f"killed: memory limit {memory_mib} MiB" if memory_mib else "killed: the machine ran out of memory"} if (done["error"] or "").startswith("killed: memory limit") else done
        return {**got, "ok": False, "error": ENDED} if cut_off and not late else got
