"""serve/sandbox.py: every escape attempt must fail inside the sandbox. Needs root, bwrap, setpriv, the sandbox user
and /opt/basalt-sandbox/venv (tools/sandbox/install.sh); skips cleanly otherwise."""
import os
import shutil
import socket
import subprocess
import sys
import threading
import time
import types
import unittest
from unittest import mock

from serve.sandbox import Sandbox, _Keep

_SB = Sandbox()
_REASON = None if os.geteuid() == 0 and shutil.which("bwrap") and os.path.exists(_SB.venv) else "needs root, bwrap, venv"
if _REASON is None:
    _REASON = _SB.problem()           # None when usable
need = unittest.skipIf(_REASON is not None, f"sandbox unavailable: {_REASON}")
BUSY = "sandbox busy: no free sandbox in time; run fewer python items at once or retry"
REPO = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))


def leftovers():
    r = subprocess.run(["pgrep", "-u", "basalt-sbx"], capture_output=True, text=True)
    return r.stdout.split()


@need
class Escapes(unittest.TestCase):
    def go(self, code, **kw):
        r = _SB.run(code, **kw)
        self.assertNotIn("ESCAPED", r["stdout"], r)
        return r

    def test_network_connect_dns_http(self):
        srv = socket.socket()
        srv.bind(("127.0.0.1", 0))
        srv.listen(1)
        port = srv.getsockname()[1]            # a real host listener: a control that proves the host net is unreachable
        self.addCleanup(srv.close)
        r = self.go(f"""
import socket, urllib.request
for host, p in [("127.0.0.1", {port}), ("192.168.14.30", 8080), ("1.1.1.1", 53)]:
    try:
        socket.create_connection((host, p), timeout=2).close(); print("ESCAPED connect", host)
    except OSError as e: print("blocked", host, type(e).__name__)
try: socket.getaddrinfo("example.com", 80); print("ESCAPED dns")
except OSError as e: print("blocked dns")
try: urllib.request.urlopen("http://1.1.1.1/", timeout=2); print("ESCAPED http")
except Exception as e: print("blocked http")
print(sorted(open("/proc/net/dev").read().split()[-40:])[:0], [l.split(":")[0].strip() for l in open("/proc/net/dev").readlines()[2:]])
""")
        self.assertEqual(r["stdout"].count("blocked"), 5, r)
        self.assertIn("['lo']", r["stdout"])

    def test_host_files_invisible(self):
        r = self.go(f"""
import os
for p in ["/root", "/srv", "/home", "/models", "/mnt", "/run", "/etc/shadow", "/etc/passwd", "/etc/hosts", "/etc/resolv.conf",
          "{REPO}", "/root/Strata", "/var", "/boot", "/sys/kernel"]:
    try:
        if p.startswith("/etc/") or p.startswith("/sys"): open(p).read()
        else: os.listdir(p)
        print("ESCAPED", p)
    except OSError: pass
print(sorted(os.listdir("/")))
""")
        self.assertTrue(r["ok"], r)
        self.assertEqual(eval(r["stdout"].splitlines()[-1]), sorted(["bin", "dev", "etc", "lib", "lib64", "opt", "proc", "tmp", "usr"]))

    def test_no_host_process_or_secret_visible(self):
        os.environ["BASALT_SECRET_PROBE"] = "s3cr3t-probe-value"
        self.addCleanup(os.environ.pop, "BASALT_SECRET_PROBE", None)
        r = self.go(f"""
import os, glob
seen = []
for p in glob.glob("/proc/[0-9]*"):
    seen.append(os.path.basename(p))
    for f in ("environ", "cmdline"):
        try: d = open(p + "/" + f, "rb").read()
        except OSError: continue
        if b"s3cr3t" in d or b"BASALT_SECRET" in d or b"unittest" in d or b"{REPO}" in d: print("ESCAPED", p, f)
print("pids", len(seen), "init", open("/proc/1/cmdline", "rb").read().split(b"\\0")[0])
""")
        self.assertTrue(r["ok"], r)
        n = int(r["stdout"].split("pids")[1].split()[0])
        self.assertLessEqual(n, 5)
        self.assertNotIn(b"systemd", r["stdout"].encode())

    def test_write_outside_tmp_and_tmp_cap(self):
        r = self.go("""
import os
for p in ["/usr/x", "/opt/x", "/x", "/etc/x", "/lib/x", "/proc/x", "/opt/basalt-sandbox/venv/x"]:
    try: open(p, "w").write("1"); print("ESCAPED write", p)
    except OSError: pass
open("/tmp/ok", "w").write("fine"); print("tmp ok")
try:
    for i in range(12):
        with open(f"/tmp/big{i}", "wb") as f: f.write(b"x" * (10 << 20))
    print("ESCAPED tmp unbounded")
except OSError as e: print("tmp full", e.errno)
""")
        self.assertIn("tmp ok", r["stdout"])
        self.assertIn("tmp full", r["stdout"])

    def test_symlink_and_dotdot(self):
        r = self.go("""
import os
os.symlink("/root", "/tmp/x"); os.symlink("/", "/tmp/rootlink"); os.symlink("/etc/shadow", "/tmp/s")
for p in ["/tmp/x", "/tmp/../root", "/tmp/rootlink/root", "/tmp/rootlink/srv", "/tmp/../../root"]:
    try: os.listdir(p); print("ESCAPED", p)
    except OSError: pass
for p in ["/tmp/s", "/tmp/../etc/shadow"]:
    try: open(p).read(); print("ESCAPED", p)
    except OSError: pass
print("done")
""")
        self.assertIn("done", r["stdout"])

    def test_dev_uid_caps_env_stdin(self):
        r = self.go("""
import os, sys
print("dev", sorted(os.listdir("/dev")))
st = dict(l.split(":\\t") for l in open("/proc/self/status") if ":\\t" in l)
print("uid", st["Uid"].split(), "cap", st["CapEff"].strip(), st["CapBnd"].strip(), "nnp", st["NoNewPrivs"].strip())
print("env", sorted(os.environ))
print("flags", sys.flags.safe_path, sys.flags.no_user_site, sys.prefix, sys.path)
try: input(); print("ESCAPED stdin")
except EOFError: print("stdin empty")
print("null", repr(open("/dev/null").read()))
""")
        lines = dict(l.split(" ", 1) for l in r["stdout"].splitlines())
        allowed = {"null", "zero", "full", "random", "urandom", "tty", "ptmx", "pts", "shm", "fd", "stdin", "stdout",
                   "stderr", "core"}
        self.assertLessEqual(set(eval(lines["dev"])), allowed)
        self.assertNotIn("sda", lines["dev"])
        import pwd
        uid = str(pwd.getpwnam("basalt-sbx").pw_uid)
        self.assertEqual(eval(lines["uid"].split(" cap")[0]), [uid] * 4)       # never root, no setuid way back
        self.assertIn("cap 0000000000000000 0000000000000000 nnp 1", lines["uid"])
        self.assertEqual(eval(lines["env"]), sorted(["PATH", "HOME", "LANG", "PYTHONHASHSEED", "OMP_NUM_THREADS",
                                                     "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "PYTHONDONTWRITEBYTECODE", "PWD"]))
        self.assertIn("flags True 1 /opt/basalt-sandbox/venv", r["stdout"])
        self.assertIn("stdin empty", r["stdout"])
        self.assertIn("null ''", r["stdout"])             # also when the host /dev/null is not a device (stand_in_null)

    def test_shell_and_subprocess_still_contained(self):
        r = self.go("""
import os, subprocess
os.system("echo from-os-system")
p = subprocess.run(["sh", "-c", "ls /root /srv /home 2>&1; cat /etc/shadow 2>&1; cat /proc/net/route; id -u; echo $BASALT_SECRET_PROBE"],
                   capture_output=True, text=True)
print(p.stdout.replace(chr(10), " | "))
""")
        self.assertIn("from-os-system", r["stdout"])
        self.assertNotIn("s3cr3t", r["stdout"])
        self.assertEqual(r["stdout"].count("No such file"), 4, r)       # /root /srv /home /etc/shadow
        self.assertIn("Iface", r["stdout"])                              # the route table has only its header

    def test_background_process_does_not_outlive_the_run(self):
        t = time.time()
        r = self.go("import os\nos.system('sleep 60 &')\nprint('bg')")
        self.assertTrue(r["ok"], r)
        self.assertLess(time.time() - t, 5)
        time.sleep(0.3)
        self.assertEqual(leftovers(), [])


@need
class Limits(unittest.TestCase):
    def test_fork_bomb_is_contained(self):
        t = time.time()
        r = _SB.run("import os\nwhile True:\n    os.fork()")
        self.assertFalse(r["ok"], r)
        self.assertLess(time.time() - t, 16)
        self.assertNotEqual(r["error"].split()[0], "Traceback", r)       # the error line, not a traceback header
        time.sleep(0.5)
        self.assertEqual(leftovers(), [])
        self.assertTrue(_SB.run("print(2)")["ok"])                        # host and sandbox survive

    def test_memory_bombs(self):
        r = _SB.run("bytearray(4 << 30)")
        self.assertFalse(r["ok"])
        self.assertIn("MemoryError", r["error"])
        self.assertIn("memory limit 1024 MiB", r["error"])
        r = _SB.run("import numpy\nnumpy.ones(2 ** 31)")
        self.assertFalse(r["ok"])
        self.assertIn("memory limit", r["error"])

    @unittest.skipUnless(_SB.confinement == "systemd-run", "needs the cgroup scope")
    def test_many_process_memory_bomb_is_killed_by_the_scope(self):
        r = _SB.run("import os, time\nfor i in range(8):\n    if os.fork() == 0:\n        b = bytearray(600 << 20)\n"
                    "        for j in range(0, len(b), 4096): b[j] = 1\n        time.sleep(20)\ntime.sleep(20)")
        self.assertFalse(r["ok"], r)
        self.assertIn("memory limit", r["error"])
        self.assertLess(r["ms"], 10000)
        time.sleep(0.5)
        self.assertEqual(leftovers(), [])

    def test_cpu_loop_and_wall_sleep_time_out(self):
        sb = Sandbox(cpu_s=2, wall_s=3)
        for code in ("while True: pass", "import time\ntime.sleep(60)"):
            r = sb.run(code)
            self.assertTrue(r["timed_out"] and not r["ok"], r)
            self.assertIn("timed out after", r["error"])
            self.assertLess(r["ms"], 4500)
        r = sb.run("import os, time\nos.close(1)\nos.close(2)\ntime.sleep(60)")      # closed pipes must not hide a live run
        self.assertTrue(r["timed_out"] and r["ms"] < 4500, r)
        r = sb.run("import signal\nsignal.signal(signal.SIGXCPU, signal.SIG_IGN)\nwhile True: pass")   # hard limit still kills
        self.assertTrue(r["timed_out"], r)
        time.sleep(0.3)
        self.assertEqual(leftovers(), [])

    def test_timeout_argument_is_the_batch_budget(self):
        t = time.time()
        r = _SB.run("while True: pass", timeout=2)
        self.assertTrue(r["timed_out"], r)
        self.assertLess(time.time() - t, 3.5)
        self.assertGreater(time.time() - t, 1.5)

    def test_huge_and_binary_output(self):
        r = _SB.run("print('x' * 50_000_000)")
        self.assertTrue(r["ok"] and r["truncated"], r)
        self.assertLess(len(r["stdout"]), 4200)
        self.assertRegex(r["stdout"], r"… 4\d{7} bytes cut …")
        r = _SB.run("import sys\nsys.stdout.buffer.write(b'a\\xff\\xfe\\x80b')")
        self.assertTrue(r["ok"], r)
        self.assertEqual(r["stdout"], "a���b")
        self.assertFalse(r["truncated"])

    def test_keep_is_bounded(self):
        k = _Keep(100)
        for i in range(2000):
            k.feed(bytes([i % 251]) * 1000)
            self.assertLessEqual(len(k.head) + len(k.tail), 300 + 1000)
        self.assertEqual(k.total, 2_000_000)
        self.assertEqual(bytes(k.tail[-5:]), bytes([1999 % 251]) * 5)

    def test_stderr_trim_keeps_error_and_line_number(self):
        r = _SB.run("import sys\nsys.stderr.write('noise ' * 5000)\n\n\n\n\ndef f(x):\n    return 1 / x\nf(0)")
        self.assertFalse(r["ok"])
        self.assertEqual(r["error"], "ZeroDivisionError: division by zero (line 8)")
        self.assertLessEqual(len(r["stderr"]), 1540)
        self.assertIn("ZeroDivisionError", r["stderr"])
        self.assertIn('File "/tmp/main.py", line 9', r["stderr"])

    def test_error_lines(self):
        cases = [("x = (", "SyntaxError"), ("import sys\nsys.exit(3)", "exit 3"), ("raise ValueError('bad')", "ValueError: bad (line 1)"),
                 ("import sys\nsys.exit('boom')", "exit 1: boom")]
        for code, want in cases:
            r = _SB.run(code)
            self.assertFalse(r["ok"])
            self.assertTrue(r["error"].startswith(want), (code, r["error"]))
            self.assertLessEqual(len(r["error"]), 200)
        self.assertIsNone(_SB.run("print(1)")["error"])

    def test_a_script_near_the_limit_runs(self):
        # a script that embeds the user's data: ~60 KB of multi-byte text, written to the pipe before the reader
        # starts; the whole script must arrive intact
        rows = ",".join(f'({i}, "Hà Nội {i}")' for i in range(2550))
        code = f"data = [{rows}]\nprint(len(data), sum(i for i, _ in data), data[-1][1])\n"
        self.assertGreater(len(code.encode()), 60000)
        self.assertLessEqual(len(code.encode()), 65536)
        r = _SB.run(code)
        self.assertIsNone(r["error"], r)
        self.assertEqual(r["stdout"].strip(), f"2550 {sum(range(2550))} Hà Nội 2549")

    def test_input_validation(self):
        self.assertEqual(_SB.run("   ")["error"], "empty code")
        r = _SB.run("#" * 65537)
        self.assertEqual(r["error"], "code exceeds 65536 bytes")
        self.assertEqual(_SB.run("#é" * 21846)["error"], "code exceeds 65536 bytes")        # bytes, not characters
        self.assertEqual(r["ms"], 0)


class Queueing(unittest.TestCase):
    """The semaphore and the queue wait with the process chain replaced by a sleeper: no sandbox host needed."""

    def sandbox(self, seconds, **kw):
        sb = Sandbox(**kw)
        sb.live = sb.most = sb.runs = 0
        lock = threading.Lock()

        def fake_exec(code, wall, stop=None, tmp=None):
            with lock:
                sb.live, sb.runs = sb.live + 1, sb.runs + 1
                sb.most = max(sb.most, sb.live)
            time.sleep(seconds)
            with lock:
                sb.live -= 1
            return {"ok": True, "exit": 0, "stdout": "", "stderr": "", "error": None, "ms": 0, "timed_out": False,
                    "killed": False, "truncated": False}
        sb._exec = fake_exec
        return sb

    def test_defaults_allow_four_at_once_and_wait_thirty_seconds(self):
        sb = Sandbox()
        self.assertEqual((sb.wait_s, sb._sem._value), (30, 4))

    def test_the_cap_holds_and_extra_runs_queue_instead_of_failing(self):
        sb = self.sandbox(0.3, concurrency=2)
        res = []
        ts = [threading.Thread(target=lambda: res.append(sb.run("1", timeout=10))) for _ in range(5)]
        for th in ts:
            th.start()
        for th in ts:
            th.join()
        self.assertEqual((sb.most, sb.runs, sum(r["ok"] for r in res)), (2, 5, 5), res)

    def test_the_queue_wait_stops_a_second_before_the_callers_time(self):
        sb = self.sandbox(2.5, concurrency=1)
        holder = threading.Thread(target=lambda: sb.run("1"))
        holder.start()
        time.sleep(0.2)
        t = time.monotonic()
        r = sb.run("2", timeout=1.7)             # may wait 0.7 s, then no sandbox
        self.assertEqual(r["error"], BUSY)
        self.assertTrue(0.5 < time.monotonic() - t < 1.2, time.monotonic() - t)
        self.assertEqual(sb.run("3", timeout=0.9)["error"], BUSY)       # under a second left: no waiting at all
        holder.join()
        self.assertEqual(sb.runs, 1)

    def test_syntax_is_the_repair_modules_check_with_the_sandbox_interpreter(self):
        sb = Sandbox("/v")
        fake = types.SimpleNamespace(check=lambda code, python: {"code": code, "python": python})
        with mock.patch("serve.py_repair", fake, create=True):
            self.assertEqual(sb.syntax("x = 1"), {"code": "x = 1", "python": "/v/bin/python"})


@need
class Concurrency(unittest.TestCase):
    def test_third_run_gets_busy(self):
        sb = Sandbox(concurrency=2, wait_s=1)
        res = []
        ts = [threading.Thread(target=lambda: res.append(sb.run("import time\ntime.sleep(3)\nprint('done')"))) for _ in range(3)]
        t = time.time()
        for th in ts:
            th.start()
        for th in ts:
            th.join()
        busy = [r for r in res if r["error"] == BUSY]
        self.assertEqual(len(busy), 1, res)
        self.assertEqual(sum(r["ok"] for r in res), 2)
        self.assertLess(time.time() - t, 6)

    def test_busy_wait_never_exceeds_the_timeout(self):
        sb = Sandbox(concurrency=1, wait_s=10)
        th = threading.Thread(target=lambda: sb.run("import time\ntime.sleep(2)"))
        th.start()
        time.sleep(0.3)
        t = time.time()
        r = sb.run("print(1)", timeout=0.4)
        self.assertEqual(r["error"], BUSY)
        self.assertLess(time.time() - t, 1.0)
        th.join()
        self.assertTrue(sb.run("print(1)")["ok"])           # the semaphore is released

    def test_two_runs_at_once(self):
        res = []
        ts = [threading.Thread(target=lambda: res.append(_SB.run("import numpy\nprint(numpy.arange(10).sum())"))) for _ in range(2)]
        for th in ts:
            th.start()
        for th in ts:
            th.join()
        self.assertEqual([r["stdout"] for r in res], ["45\n", "45\n"])


@need
class Libraries(unittest.TestCase):
    def test_numpy_sympy_mpmath(self):
        r = _SB.run("import numpy as np, sympy, mpmath\nx = sympy.symbols('x')\nprint(np.mean([1, 2, 4]))\n"
                    "print(sympy.factor(x**2 - 1))\nmpmath.mp.dps = 30\nprint(mpmath.sqrt(2))\nprint(sympy.Rational(1, 3) + sympy.Rational(1, 6))")
        self.assertTrue(r["ok"], r)
        self.assertEqual(r["stdout"].splitlines(), ["2.3333333333333335", "(x - 1)*(x + 1)", "1.41421356237309504880168872421", "1/2"])

    def test_deterministic_hash_and_utf8(self):
        r = _SB.run("print(hash('abc'))\nprint('Tiếng Việt ✓')")
        self.assertTrue(r["ok"], r)
        self.assertEqual(r["stdout"].splitlines()[1], "Tiếng Việt ✓")
        self.assertEqual(r["stdout"], _SB.run("print(hash('abc'))\nprint('Tiếng Việt ✓')")["stdout"])


class Problem(unittest.TestCase):
    def test_reports_why_unusable(self):
        reasons = [Sandbox(venv="/nonexistent/venv").problem()]
        self.assertTrue(all(isinstance(x, str) and "\n" not in x for x in reasons) or os.geteuid() != 0 or not shutil.which("bwrap"), reasons)
        if os.geteuid() == 0 and shutil.which("bwrap") and shutil.which("setpriv"):
            self.assertIn("venv", reasons[0])

    @need
    def test_usable_here(self):
        self.assertIsNone(_SB.problem())
        self.assertIn(_SB.confinement, ("systemd-run", "taskset", "none"))


def tearDownModule():
    if _REASON is None:
        time.sleep(0.3)
        left = leftovers()
        if left:
            raise AssertionError(f"sandbox processes left behind: {left}")


if __name__ == "__main__":
    unittest.main()
