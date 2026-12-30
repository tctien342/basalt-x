"""Chat templates that somebody typed, rendered in a process with limits.

A template is a program: nested loops can run for hours, a doubled text can fill the memory, and Jinja's own sandbox has had holes. So none but the original runs in
the server: `Box` keeps ONE process that stays (serve/template_worker.py), in the jail of serve/sandbox.py where the machine has it, else a plain process without
environment and with the same limits. A render is a message there and back, a fraction of a millisecond beside the copying of the text, and no process is made
for a request. One that takes too long is killed, and the next render starts another process (about 0.2 s).

`Remote` stands where a compiled Jinja template would (ChatTemplate.template), so the model's own renderer around it stays as it is."""
from __future__ import annotations

import base64
import contextlib
import io
import json
import os
import resource
import select
import subprocess
import sys
import threading
import time
import zipfile
from pathlib import Path

from serve.engine import lifeline
from serve.sandbox import Sandbox
from serve.template_env import TemplateRequestError

MEMORY_MIB = 1024
SECONDS = 5.0                   # one render; a long chat of 1M tokens takes about 0.2 s
START_S = 20.0
LEAST = 2_000_000               # characters a prompt may always have; above that 4 times what the template was given
_HERE = Path(__file__).parent


class Fault(ValueError):
    """A template that did not render. `kind`: `refused` (its own raise_exception), `syntax`, `error`, `slow`, `gone` (the process ended or cannot be started);
    the last two are no answer to this conversation alone."""

    def __init__(self, kind: str, message: str, line: int | None = None):
        super().__init__(message)
        self.kind, self.line = kind, line


def _code() -> str:
    return (_HERE / "template_env.py").read_text(encoding="utf-8") + "\n\n" + (_HERE / "template_worker.py").read_text(encoding="utf-8")


def _with_jinja() -> str:
    """The same for the jail, whose user cannot read the server's packages: Jinja comes along, packed into the text."""
    import jinja2
    import markupsafe
    packed = io.BytesIO()
    with zipfile.ZipFile(packed, "w", zipfile.ZIP_DEFLATED) as z:
        for package in (jinja2, markupsafe):
            for path in sorted(Path(package.__file__).parent.glob("*.py")):
                z.write(path, f"{package.__name__}/{path.name}")
    text = base64.b64encode(packed.getvalue()).decode()
    return f"import base64, sys\nopen('/tmp/jinja.zip', 'wb').write(base64.b64decode('{text}'))\nsys.path.insert(0, '/tmp/jinja.zip')\n{_code()}"


def _limits() -> None:
    for what, most in ((resource.RLIMIT_AS, MEMORY_MIB << 20), (resource.RLIMIT_FSIZE, 0), (resource.RLIMIT_NOFILE, 16), (resource.RLIMIT_CORE, 0)):
        resource.setrlimit(what, (most, most))


def _plain() -> subprocess.Popen:
    import jinja2
    path = os.path.dirname(os.path.dirname(jinja2.__file__))
    return subprocess.Popen([sys.executable, "-I", "-c", f"import sys; sys.path.insert(0, {path!r})\n{_code()}"], stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                            stderr=subprocess.DEVNULL, env={"LANG": "C.UTF-8"}, cwd="/", start_new_session=True, preexec_fn=_limits)


class Box:
    """One process and one render at a time in it; the others wait. `jailed`: False for the plain process, True for the jail or none, None: the jail where there is one."""

    jail: Sandbox | None = None                     # tried once, for all of them
    trying = threading.Lock()

    def __init__(self, seconds: float = SECONDS, jailed: bool | None = None):
        self.seconds, self.jailed, self.lock, self.proc = seconds, jailed, threading.Lock(), None

    def _start(self) -> subprocess.Popen:
        with Box.trying:
            if Box.jail is None:
                Box.jail = Sandbox(cpu_s=float("inf"), wall_s=None, mem_mib=MEMORY_MIB, tmp_mib=1, cpus=None, max_code=1 << 20)
            why = Box.jail.problem() if self.jailed is not False else "not asked for"
        if why is None:
            code = _with_jinja()                        # (the jail ends with the thread that starts it, and a request's thread ends with the request)
            return lifeline.lasting(lambda: Box.jail.open(code))[0]
        if self.jailed:
            raise OSError(why)
        return _plain()

    def close(self) -> None:
        with self.lock:
            self._end()

    def _end(self) -> None:
        proc, self.proc = self.proc, None
        if proc is not None:
            Sandbox.kill(proc)
            for pipe in filter(None, (proc.stdin, proc.stdout, proc.stderr)):
                with contextlib.suppress(OSError):
                    pipe.close()

    def _read(self, size: int, until: float) -> bytes:
        out, fd = bytearray(), self.proc.stdout.fileno()
        while len(out) < size:
            if not select.select([fd], [], [], max(0.0, until - time.monotonic()))[0]:
                raise TimeoutError
            if not (part := os.read(fd, min(size - len(out), 1 << 20))):
                raise EOFError
            out += part
        return bytes(out)

    def _ask(self, job: dict, most: int, seconds: float) -> tuple[dict, bytes]:
        body = json.dumps(job).encode()
        self.proc.stdin.write(len(body).to_bytes(8, "big") + body)
        self.proc.stdin.flush()
        until = time.monotonic() + seconds
        size = int.from_bytes(self._read(8, until), "big")
        if not 8 <= size <= 4 * most + (64 << 20):
            raise EOFError
        got = self._read(size, until)
        at = 8 + int.from_bytes(got[:8], "big")
        return json.loads(got[8:at]), got[at:]

    def run(self, sha: str, source: str, given: dict | None = None, trace: bool = False, seconds: float | None = None) -> tuple[str, list]:
        """(the prompt, its pieces when `trace`) of a template with `given`; without that it is only compiled. Fault."""
        seconds = self.seconds if seconds is None else seconds
        most = LEAST if given is None else LEAST + 4 * _size(given)
        job = {"sha": sha, "most": most, **({"with": given} if given is not None else {}), **({"trace": True} if trace else {})}
        with self.lock:
            for again in (False, True):
                try:
                    if self.proc is None:
                        self.proc = self._start()
                        try:                                        # the start is not the template's time
                            self._ask({"sha": "", "most": 0}, 0, START_S)
                        except TimeoutError:
                            raise OSError("no answer") from None
                    said, text = self._ask(job, most, seconds)
                    if said.get("unknown"):
                        said, text = self._ask({**job, "source": source}, most, seconds)
                    break
                except TimeoutError:
                    self._end()
                    raise Fault("slow", f"it takes more than {seconds:g} seconds") from None
                except (OSError, EOFError, ValueError) as exc:
                    self._end()
                    if again:
                        raise Fault("gone", "it needs too much memory, or its process could not be started" + (f" ({exc})" if str(exc) else "")) from None
        if "kind" in said:
            raise Fault(str(said["kind"]), str(said["message"]), said["line"] if isinstance(said.get("line"), int) else None)
        return text.decode("utf-8", "surrogatepass"), said.get("pieces") or []


def _size(value) -> int:
    if isinstance(value, str):
        return len(value)
    if isinstance(value, dict):
        return sum(len(k) + _size(v) for k, v in value.items())
    return sum(map(_size, value)) if isinstance(value, (list, tuple)) else 8


def _given(message):
    """A message as the template is given it: no picture's bytes or address, and none of the server's own marks (`_...`)."""
    if not isinstance(message, dict):
        return message
    out = {k: v for k, v in message.items() if not k.startswith("_")}
    if isinstance(parts := out.get("content"), list):
        out["content"] = [{**p, "source": ""} if isinstance(p, dict) and p.get("type") in ("image", "video") else p for p in parts]
    return out


class Remote:
    """A template's `render`, done in `box`. With `trace` the last render stays here: `text`, `pieces` ([characters, line, message] of each part) and `given`."""

    def __init__(self, sha: str, source: str, box: Box, trace: bool = False):
        self.sha, self.source, self.box, self.trace, self.text, self.pieces, self.given = sha, source, box, trace, "", [], {}

    def render(self, **given) -> str:
        given = {**given, "messages": [_given(m) for m in given.get("messages") or ()]}
        text, pieces = self.box.run(self.sha, self.source, given, self.trace)
        if self.trace:
            self.text, self.pieces, self.given = text, pieces, given
        return text


__all__ = ["Box", "Fault", "Remote", "TemplateRequestError"]
