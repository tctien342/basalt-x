"""Hardened runner for short model-written Python scripts (stdlib only; see tools/sandbox/README.md).

Each run is a fresh process chain: [systemd-run --scope | taskset] -> setpriv (uid basalt-sbx, no_new_privs) -> bwrap
(all namespaces unshared, read-only /usr + venv, size-capped tmpfs /tmp, no network, no host files) -> python -s -P (not -I: -E would drop PYTHONHASHSEED).
The caller is expected to run as root. `Sandbox.problem()` says why the sandbox is unusable (None when usable)."""
import contextlib
import fcntl
import glob
import os
import pwd
import re
import resource
import shutil
import signal
import stat
import subprocess
import threading
import time

from serve import usage

USER = "basalt-sbx"
SCRIPT = "/opt/main.py"                     # not in /tmp, which may be a folder with a main.py of the model's own
KIT = "/opt/basalt-tools"    # node, bun, uv, python with packages, fetch: serve/tools_kit.sh
TASKS_MAX = 32      # per scope: bwrap x2 + python + a few threads; a fork bomb stops here
NPROC = 1024        # backstop only: RLIMIT_NPROC counts every task of kuid 999 on the *host* (measured: ~130 already),
#                     so a small value breaks exec; the real fork-bomb guard is the scope's TasksMax (see README)
_LINE = re.compile(r'File "/opt/main\.py", line (\d+)')


class _Keep:
    """Bounded view of a stream: the first `cap` bytes, the last bytes (trimmed to <= 2*cap), the total size."""

    def __init__(self, cap):
        self.cap, self.head, self.tail, self.total = cap, bytearray(), bytearray(), 0

    def feed(self, b):
        self.total += len(b)
        if len(self.head) < self.cap:
            self.head += b[:self.cap - len(self.head)]
        self.tail += b
        if len(self.tail) > 2 * self.cap:
            del self.tail[:-self.cap]


def _drain(fd, keep):
    try:
        while True:
            b = os.read(fd, 65536)
            if not b:
                return
            keep.feed(b)
    except OSError:
        pass


def _first_to_go():
    """When the machine runs out of memory the kernel ends this process and what it starts before anything else."""
    with contextlib.suppress(OSError), open("/proc/self/oom_score_adj", "w") as f:
        f.write("1000")


def _second_threads():
    """The CPUs this process may use that are not the first thread of their core; none where a core has one thread."""
    out = set()
    for cpu in os.sched_getaffinity(0):
        with contextlib.suppress(OSError, ValueError), open(f"/sys/devices/system/cpu/cpu{cpu}/topology/thread_siblings_list") as f:
            if int(re.match(r"\d+", f.read())[0]) != cpu:
                out.add(cpu)
    return out


def _text(b):
    return bytes(b).decode("utf-8", errors="replace")


class Sandbox:
    tasks, shell = TASKS_MAX, False      # `shell`: the tools made here find sh() in it (serve/tool_runner.py)

    def __init__(self, venv="/opt/basalt-sandbox/venv", *, cpu_s=10, wall_s=15, mem_mib=1024, tmp_mib=64,
                 concurrency=4, wait_s=30, stdout_cap=4096, stderr_cap=1536, max_code=65536, cpus=2, background=False):
        self.venv, self.cpu_s, self.wall_s, self.mem_mib, self.tmp_mib = venv, cpu_s, wall_s, mem_mib, tmp_mib
        self.wait_s, self.stdout_cap, self.stderr_cap, self.max_code, self.cpus = wait_s, stdout_cap, stderr_cap, max_code, cpus
        self.background = background     # everything else on the machine goes first
        self.concurrency = concurrency
        self._sem = threading.Semaphore(concurrency)
        self._lock = threading.Lock()
        self._checked = False
        self._problem = None
        self.confinement = None          # "systemd-run" | "taskset" | "none", set by problem()
        self.stand_in_null = False       # host /dev/null is not a character device (seen on CT100): see _argv
        self._prefix = []

    # ---- startup check ----
    def problem(self):
        with self._lock:
            if not self._checked:
                self._problem = self._check()
                self._checked = True
            return self._problem

    def _check(self):
        if os.geteuid() != 0:
            return "sandbox needs root (setpriv to the sandbox user)"
        for tool in ("bwrap", "setpriv"):
            if not shutil.which(tool):
                return f"{tool} not found (run tools/sandbox/install.sh)"
        try:
            pwd.getpwnam(USER)
        except KeyError:
            return f"system user {USER} missing (run tools/sandbox/install.sh)"
        if not os.access(os.path.join(self.venv, "bin", "python"), os.X_OK):
            return f"venv {self.venv} missing (run tools/sandbox/install.sh)"
        self.stand_in_null = not stat.S_ISCHR(os.stat("/dev/null").st_mode)
        scope = ["systemd-run", "--scope", "--quiet", "--collect", *(["-p", f"MemoryMax={self.mem_mib + self.tmp_mib}M"] if self.mem_mib else []),
                 "-p", "MemorySwapMax=0", *(["-p", f"CPUQuota={100 * self.cpus:.0f}%"] if self.cpus else []), "-p", f"TasksMax={self.tasks}", *(["-p", "CPUWeight=1"] if self.background else []), *self._ends(), "--"]
        self.confinement, self._prefix = "none", []
        if shutil.which("systemd-run"):
            try:
                if subprocess.run(scope + ["true"], capture_output=True, timeout=10, env=self._host_env()).returncode == 0:
                    self.confinement, self._prefix = "systemd-run", scope
            except (OSError, subprocess.TimeoutExpired):
                pass
        if self.confinement == "none" and self.cpus and shutil.which("taskset"):
            cpus = sorted(os.sched_getaffinity(0))[-max(1, int(self.cpus)):]
            self.confinement, self._prefix = "taskset", ["taskset", "-c", ",".join(map(str, cpus))]
        r = self._exec("import sys; print(1 + 1)", 10.0)
        if not r["ok"] or r["stdout"].strip() != "2":
            return "trial run failed: " + (r["error"] or r["stderr"] or "no output").strip()[:150]
        return None

    def _ends(self):
        """More options for the scope."""
        return []

    @staticmethod
    def _host_env():
        return {"PATH": "/usr/sbin:/usr/bin:/sbin:/bin", "LANG": "C.UTF-8"}

    def limited(self, mem_mib, cpus, max_code=65536, stdout_cap=4096):
        """The same jail with these limits, None for none, and no time limit but the caller's. What else runs on the machine goes first."""
        return type(self)(self.venv, cpu_s=float("inf"), wall_s=None, mem_mib=mem_mib, tmp_mib=self.tmp_mib, concurrency=16, wait_s=float("inf"), stdout_cap=stdout_cap,
                       stderr_cap=self.stderr_cap, max_code=max_code, cpus=cpus, background=True)

    # ---- public run ----
    def run(self, code, timeout=None, stop=None, tmp=None):
        """`tmp`: a folder of the jail's user that is its /tmp and stays (serve/scratch.py); without it /tmp is empty and goes with the run."""
        t0 = time.monotonic()
        if not code or not code.strip():
            return self._fail("empty code")
        if len(code.encode("utf-8", errors="replace")) > self.max_code:
            return self._fail(f"code exceeds {self.max_code} bytes")
        # a queued run waits for a free sandbox, but never past its caller's time (less ~1 s left to run in)
        wait = self.wait_s if timeout is None else max(0.0, min(self.wait_s, timeout - 1.0))
        if not self._turn(wait, stop):
            return self._fail("sandbox busy: no free sandbox in time; run fewer python items at once or retry")
        try:
            most = float("inf") if self.wall_s is None else self.wall_s
            wall = most if timeout is None else min(most, timeout - (time.monotonic() - t0))
            if wall < 0.5:
                return self._fail("no time budget left for python; compute directly")
            return self._exec(code, wall, stop, tmp)
        finally:
            self._sem.release()

    def _turn(self, wait, stop):
        """A free place within `wait` seconds (inf: whenever), or False, also when `stop` is set first."""
        end = time.monotonic() + wait
        while not self._sem.acquire(timeout=max(0.0, min(end - time.monotonic(), 0.25))):
            if time.monotonic() >= end or (stop is not None and stop.is_set()):
                return False
        return True

    def syntax(self, code):
        """serve.py_repair.check of `code` with the sandbox's own interpreter: compile-checked (never run) and, when a
        deterministic repair makes it compile, the repaired code. {"code", "repaired"} | {"error", "repaired"} | {"unchecked"}."""
        from serve import py_repair
        return py_repair.check(code, os.path.join(self.venv, "bin", "python"))

    @staticmethod
    def _fail(error):
        return {"ok": False, "exit": None, "stdout": "", "stderr": "", "error": error, "ms": 0,
                "timed_out": False, "killed": False, "truncated": False}

    # ---- one process chain ----
    def _argv(self, rfd, nfd, tmp=None):
        env = ["PATH", "/usr/bin", "HOME", "/tmp", "LANG", "C.UTF-8", "PYTHONHASHSEED", "0", "OMP_NUM_THREADS", "1",
               "OPENBLAS_NUM_THREADS", "1", "MKL_NUM_THREADS", "1", "PYTHONDONTWRITEBYTECODE", "1"]
        python, more_env, more = self._more()
        env += more_env
        setenv = [a for i in range(0, len(env), 2) for a in ("--setenv", env[i], env[i + 1])]
        return self._prefix + [
            "setpriv", f"--reuid={USER}", f"--regid={USER}", "--clear-groups", "--no-new-privs", "--",
            "bwrap", "--unshare-all", "--die-with-parent", "--new-session", "--cap-drop", "ALL", "--clearenv", *setenv,
            "--ro-bind", "/usr", "/usr", "--symlink", "usr/lib", "/lib", "--symlink", "usr/lib64", "/lib64",
            "--symlink", "usr/bin", "/bin", "--ro-bind", "/etc/ld.so.cache", "/etc/ld.so.cache",
            "--ro-bind", "/etc/localtime", "/etc/localtime", "--ro-bind", self.venv, self.venv, *more,
            "--proc", "/proc", "--dev", "/dev", *(["--bind", tmp, "/tmp"] if tmp else ["--size", str(self.tmp_mib << 20), "--tmpfs", "/tmp"]), "--chdir", "/tmp",
            "--ro-bind-data", str(rfd), SCRIPT, *(["--ro-bind-data", str(nfd), "/dev/null"] if nfd else []),
            "--remount-ro", "/",     # the root tmpfs too: only /tmp is writable
            python, "-s", "-P", "-X", "utf8", SCRIPT]

    def _more(self):
        """(the python, what is added to the environment, what is added to bwrap's options)"""
        return os.path.join(self.venv, "bin", "python"), [], []

    def _limits(self):
        if self.background:
            os.nice(19)
            _first_to_go()
        for res, soft, hard in (*(((resource.RLIMIT_CPU, self.cpu_s, self.cpu_s + 1),) if self.cpu_s != float("inf") else ()),
                                *(((resource.RLIMIT_AS, self.mem_mib << 20, self.mem_mib << 20),) if self.mem_mib else ()),
                                (resource.RLIMIT_NPROC, NPROC, NPROC), (resource.RLIMIT_FSIZE, 16 << 20, 16 << 20),
                                (resource.RLIMIT_NOFILE, 64, 64), (resource.RLIMIT_CORE, 0, 0)):
            resource.setrlimit(res, (soft, hard))

    def _launch(self, code, tmp=None):
        """The chain running `code`, its three streams pipes. OSError when it cannot be started."""
        rfd, wfd = os.pipe()
        nfd = None
        try:
            data = code.encode("utf-8", errors="replace")
            fcntl.fcntl(wfd, fcntl.F_SETPIPE_SZ, max(len(data), 4096))     # the whole script fits: the write never blocks
            os.write(wfd, data)
            os.close(wfd)
            if self.stand_in_null:       # a regular /dev/null would be bound in as is (readable host junk): empty stand-in
                nfd, w = os.pipe()
                os.close(w)
            return subprocess.Popen(self._argv(rfd, nfd, tmp), stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                                    stderr=subprocess.PIPE, start_new_session=True,
                                    pass_fds=(rfd,) + ((nfd,) if nfd else ()), preexec_fn=self._limits,
                                    env=self._host_env())
        finally:
            os.close(rfd)
            if nfd:
                os.close(nfd)

    # ---- a process that stays (serve/prepare.py) ----
    def open(self, code):
        """(the process, `said()`: the end of its stderr so far). The caller talks over its stdin and stdout, keeps the time and must `kill` it; the other limits hold."""
        proc, err = self._launch(code), _Keep(self.stderr_cap)
        reader = threading.Thread(target=_drain, args=(proc.stderr.fileno(), err), daemon=True)
        reader.start()

        def said():
            reader.join(1)
            return _text(err.tail)
        return proc, said

    @staticmethod
    def kill(proc):
        """End the whole chain, if it has not ended by itself. The pipes stay open for whoever reads them."""
        if proc.poll() is None:
            try:
                os.killpg(proc.pid, signal.SIGKILL)
            except ProcessLookupError:
                pass
            proc.wait()

    def _exec(self, code, wall, stop=None, tmp=None):
        out, err = _Keep(self.stdout_cap), _Keep(4 * self.stderr_cap)
        start = time.monotonic()
        try:
            proc = self._launch(code, tmp)
        except OSError as e:
            return self._fail(f"sandbox launch failed: {e}"[:200])
        proc.stdin.close()               # EOF at once, not the host's /dev/null
        readers = [threading.Thread(target=_drain, args=(proc.stdout.fileno(), out), daemon=True),
                   threading.Thread(target=_drain, args=(proc.stderr.fileno(), err), daemon=True)]
        for t in readers:
            t.start()
        used = usage.begin(tmp, proc.pid) if tmp and self.confinement == "systemd-run" else None
        wall_hit, deadline = False, start + wall
        for t in readers:                      # EOF on both pipes = the whole pid namespace is gone (no polling delay)
            while t.is_alive() and time.monotonic() < deadline and not (stop is not None and stop.is_set()):
                t.join(max(0.0, min(deadline - time.monotonic(), 0.25)))
                if used:            # also at the very end: the scope goes with its last process
                    used.look()
        stopped = stop is not None and stop.is_set()
        try:
            proc.wait(timeout=0.01 if stopped else min(max(0.01, deadline - time.monotonic()), threading.TIMEOUT_MAX))
        except subprocess.TimeoutExpired:
            wall_hit = True
            try:        # bwrap --die-with-parent, its pid namespace and the scope end whatever is left
                os.killpg(proc.pid, signal.SIGKILL)
            except ProcessLookupError:
                pass
            proc.wait()
            for t in readers:
                t.join(2)
        elapsed = time.monotonic() - start
        if used:
            used.end()
        proc.stdout.close()
        proc.stderr.close()
        return self._result(proc.returncode, out, err, wall_hit, elapsed)

    def _result(self, rc, out, err, wall_hit, elapsed):
        stdout, truncated = _text(out.head), out.total > self.stdout_cap
        if truncated:
            half = self.stdout_cap // 2
            cut = out.total - 2 * half
            stdout = _text(out.head[:half]) + f"\n… {cut} bytes cut …\n" + _text(out.tail[-half:])
        stderr = _text(err.tail)
        if len(stderr) > self.stderr_cap:
            stderr = "…" + stderr[-self.stderr_cap:]
        sig = rc - 128 if rc > 128 else -rc if rc < 0 else 0
        cpu_hit = sig == signal.SIGXCPU or (sig == signal.SIGKILL and not wall_hit and elapsed >= self.cpu_s)
        timed_out = wall_hit or cpu_hit
        killed = bool(sig) and not timed_out and sig in (signal.SIGKILL, signal.SIGTERM, signal.SIGSEGV, signal.SIGBUS,
                                                         signal.SIGABRT)
        ok = rc == 0 and not timed_out and not killed
        error = None
        if timed_out:
            error = f"timed out after {elapsed:.1f} s (CPU or wall limit); make it faster or smaller"
        elif killed:
            error = (f"killed: memory limit {self.mem_mib} MiB" if sig in (signal.SIGKILL, signal.SIGTERM)    # OOM of the scope
                     else f"killed: signal {sig}")
        elif not ok:
            lines = stderr.strip().splitlines()
            # the error line: last unindented line that is not a traceback header (forked children can interleave)
            last = next((x.strip() for x in reversed(lines) if x[:1] not in " \t" and not x.startswith("Traceback")),
                        lines[-1].strip() if lines else "")
            line_no = _LINE.findall(stderr)
            if line_no and last:
                error = f"{last} (line {line_no[-1]})"
                if "MemoryError" in last:
                    error += f"; memory limit {self.mem_mib} MiB"
            else:
                error = f"exit {rc}" + (f": {last}" if last else "")
            error = error if len(error) <= 200 else error[:199] + "…"
        return {"ok": ok, "exit": rc, "stdout": stdout, "stderr": stderr, "error": error, "ms": int(elapsed * 1000),
                "timed_out": timed_out, "killed": killed, "truncated": truncated}


class NetSandbox(Sandbox):
    """The jail with the machine's network: the files of the machine stay hidden, but the internet, the local network and every service of this machine, the
    engine's own API too, can be reached. It finds the programs of KIT (serve/tools_kit.sh) where they are installed; else the jail's python alone."""
    tasks, shell = 256, True

    def __init__(self, *args, tmp_mib=512, **kw):          # packages that npx and uvx load land in /tmp
        super().__init__(*args, tmp_mib=tmp_mib, **kw)

    def _more(self):
        python, env, more = super()._more()
        for path in ("/etc/resolv.conf", "/etc/hosts", "/etc/nsswitch.conf", "/etc/ssl", "/etc/alternatives"):
            more += ["--ro-bind-try", os.path.realpath(path), path]
        if os.access(f"{KIT}/py/bin/python", os.X_OK):
            python = f"{KIT}/py/bin/python"
            env += ["PATH", f"{KIT}/bin:/usr/bin", "PYTHONPATH", ":".join(glob.glob(f"{self.venv}/lib/python3*/site-packages"))]
            more += ["--ro-bind", KIT, KIT]
        return python, env, ["--share-net", *more]

    def _limits(self):
        """Memory is the scope's alone: node and bun reserve far more addresses than they use."""
        os.nice(19)
        _first_to_go()
        for res, most in ((resource.RLIMIT_NPROC, NPROC), (resource.RLIMIT_FSIZE, self.tmp_mib << 20), (resource.RLIMIT_NOFILE, 4096), (resource.RLIMIT_CORE, 0)):
            resource.setrlimit(res, (most, most))


class BrowserSandbox(Sandbox):
    """The jail with the browser of `folder` (serve/compare/check.py) in it and no network. Memory is the scope's alone, as in NetSandbox. It works only when a CPU has nothing else to
    do, and on the second threads of the cores: the engine's expert pool keeps to the first ones. The scope ends by itself soon after `wall_s`, whatever became of the caller."""
    tasks, folder, there = 512, "", "/opt/browser"      # `there`: where the jail has it

    def __init__(self, *args, **kw):
        super().__init__(*args, **kw)
        self.second = _second_threads()

    def _more(self):
        python, env, more = super()._more()
        return python, env, [*more, "--ro-bind-try", "/etc/fonts", "/etc/fonts", "--ro-bind", self.folder, self.there]

    def _ends(self):
        return ["-p", f"RuntimeMaxSec={self.wall_s + 10:.0f}", "-p", "TimeoutStopSec=2"] if self.wall_s else []

    def _limits(self):
        NetSandbox._limits(self)
        with contextlib.suppress(OSError, AttributeError):
            os.sched_setscheduler(0, os.SCHED_IDLE, os.sched_param(0))
            if len(self.second) >= (self.cpus or 1):
                os.sched_setaffinity(0, self.second)
