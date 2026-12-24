"""The runner of the server's own tools (serve/tool_runner.py): what a run gives back, its limits and its end. The system kind runs with a stand-in for the scope and
the change of user; the jail and the scope themselves are tried where the machine has them."""
from __future__ import annotations

import os
import subprocess
import tempfile
import threading
import time
import unittest
from pathlib import Path
from unittest import mock

from serve import tool_runner
from serve.sandbox import Sandbox
from serve.tool_runner import HostRunner, run_tool


class Host(unittest.TestCase):
    def setUp(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.home = folder.name
        self.box = HostRunner(prefix=["env"], home=self.home)

    def run_it(self, code, args=None, timeout=10.0, stop=None):
        return run_tool(self.box, code, args or {}, timeout, stop)

    def test_the_result_is_apart_from_what_is_printed(self):
        got = self.run_it('def run(name, n):\n    print("working")\n    sh("echo loud; echo quiet >&2")\n    return {"hello": name, "n": n + 1}', {"name": "Hồ <b>'\"\\\n", "n": 1})
        self.assertEqual((got["ok"], got["result"], got["error"], got["line"], got["cut"]), (True, {"hello": "Hồ <b>'\"\\\n", "n": 2}, None, None, 0))
        self.assertEqual(got["stdout"], "working")
        self.assertEqual(self.run_it("import os\ndef run():\n    os.system('echo from a command')\n    return 'text'")["stdout"], "from a command")
        self.assertEqual(self.run_it("def run(): return '{\"a\": 1}'")["result"], '{"a": 1}')      # a text stays a text

    def test_sh_takes_a_list_or_a_line_and_answers_out_err_code(self):
        got = self.run_it('def run():\n    a, b = sh(["echo", "a b;c"]), sh("echo x | tr x y; echo bad >&2; exit 3")\n    return [a.out, str(b), b.err, b.code]')
        self.assertEqual(got["result"], ["a b;c\n", "y\n", "bad\n", 3])
        self.assertIn("TimeoutExpired", self.run_it('def run(): return sh("sleep 5", timeout=0.2)')["error"])

    def test_an_error_names_the_line_of_the_code(self):
        for code, error, line in (("def run():\n    x = 1\n    return x / 0", "ZeroDivisionError: division by zero", 3), ("def run(:", "SyntaxError: ", 1), ("x = 1", "no function run", None),
                                  ("import json\ndef run():\n    return json.loads('{')", "JSONDecodeError", 3), ("def run(): return {1, 2}", "TypeError: Object of type set", None),
                                  ("import sys\ndef run():\n    sys.exit('no')", "SystemExit: no", 3), ("def run(): return float('nan')", "ValueError", None)):
            got = self.run_it(code)
            self.assertFalse(got["ok"], code)
            self.assertIn(error, got["error"])
            self.assertEqual(got["line"], line, code)
        self.assertEqual(self.run_it("import os\ndef run(): os._exit(0)")["error"], "it ended without a result")

    def test_a_long_result_is_cut_in_the_middle(self):
        got = self.run_it("def run(): return 'ầ' * 100000")
        self.assertTrue(got["ok"])
        self.assertGreater(got["cut"], 290_000)
        self.assertIn("bytes cut", got["result"])
        self.assertLess(len(got["result"].encode()), 4096)
        self.assertIsInstance(self.run_it("def run(): return list(range(100000))")["result"], str)

    def test_nothing_of_the_servers_environment_reaches_it(self):
        with mock.patch.dict(os.environ, {"HF_TOKEN": "sekret"}):
            got = self.run_it("import os\ndef run(): return [dict(os.environ), os.getcwd(), os.listdir('/proc/self/fd')]")["result"]
        self.assertNotIn("sekret", str(got))
        self.assertLessEqual(set(got[0]), {"PATH", "LANG", "HOME", "USER", "LOGNAME", "SHELL", "PYTHONDONTWRITEBYTECODE", "LC_CTYPE", "PWD", "SHLVL", "_"})
        self.assertEqual((got[0]["HOME"], got[1]), (self.home, os.path.realpath(self.home)))
        self.assertLessEqual(len(got[2]), 5)

    def test_the_whole_run_ends_at_its_time_and_when_the_reply_is_over(self):
        code = "def run():\n    sh('sleep 30 & echo $! > pid; wait')"
        began = time.monotonic()
        got = self.run_it(code, timeout=1.0)
        self.assertIn("timed out", got["error"])
        self.assertLess(time.monotonic() - began, 5)
        self.gone()
        stop, out = threading.Event(), []
        t = threading.Thread(target=lambda: out.append(self.run_it(code, timeout=20.0, stop=stop)))
        t.start()
        while not (Path(self.home, "pid").exists() and Path(self.home, "pid").read_text().strip()):
            time.sleep(0.02)
        stop.set()
        t.join(5)
        self.assertEqual(out[0]["error"], tool_runner.ENDED)
        self.gone()

    def gone(self):
        pid = Path(self.home, "pid")
        for _ in range(100):
            state = subprocess.run(["ps", "-o", "stat=", "-p", pid.read_text().strip()], capture_output=True, text=True).stdout.strip()
            if not state or state.startswith("Z"):
                break
            time.sleep(0.02)
        else:
            self.fail("a child of the run is still there")
        pid.unlink()

    def test_what_a_finished_run_leaves_behind_is_ended_too(self):
        got = self.run_it("def run():\n    sh('sleep 30 >/dev/null 2>&1 & echo $! > pid')\n    return 'done'")
        self.assertEqual(got["result"], "done")
        self.gone()

    def test_so_many_at_once(self):
        self.box._sem = threading.Semaphore(0)
        self.assertIn("too many tools", self.run_it("def run(): return 1", timeout=1.2)["error"])


class Setup(unittest.TestCase):
    def test_a_missing_user_is_the_reason_and_is_noticed_later(self):
        box = HostRunner()
        with mock.patch.object(os, "geteuid", lambda: 0), mock.patch.object(tool_runner.shutil, "which", lambda t: t), mock.patch.object(tool_runner.pwd, "getpwnam", side_effect=KeyError):
            self.assertIn("basalt-tools is missing: run serve/tools_user.sh", box.problem())
            self.assertIn("missing", run_tool(box, "def run(): return 1", {}, 5) and box.problem())
        box._tried, box.prefix = float("-inf"), ["env"]
        self.assertIsNone(box.problem())

    def test_the_command_drops_every_right_unless_root_wrote_a_sudoers_file(self):
        box = HostRunner()
        with mock.patch.object(tool_runner.os.path, "exists", lambda p: False):
            words = box._start("u", 15.0, 1024, 2)
        for w in ("--scope", "MemoryMax=1024M", "MemorySwapMax=0", "CPUQuota=200%", "TasksMax=256", "RuntimeMaxSec=20", "--reuid=basalt-tools", "--clear-groups", "--no-new-privs"):
            self.assertIn(w, words)
        with mock.patch.object(tool_runner.os.path, "exists", lambda p: p == "/etc/sudoers.d/basalt-tools"):
            self.assertNotIn("--no-new-privs", box._start("u", 15.0))
        free = " ".join(box._start("u", float("inf")))
        self.assertIn("CPUWeight=1", free)
        for w in ("MemoryMax", "CPUQuota", "RuntimeMaxSec"):
            self.assertNotIn(w, free)


@unittest.skipUnless(os.geteuid() == 0 and Sandbox().problem() is None, "needs root and the sandbox")
class Jail(unittest.TestCase):
    def test_the_sandbox_kind_has_no_network_no_files_and_no_sh(self):
        box = Sandbox()
        got = run_tool(box, "import os, socket, numpy\ndef run(n):\n    print('log')\n    return [n * 2, os.path.exists('/root'), [i for _, i in socket.if_nameindex()], 'sh' in globals()]", {"n": 4}, 10)
        self.assertEqual((got["result"], got["stdout"]), ([8, False, ["lo"], False], "log"))
        got = run_tool(box, "def run():\n    return 1 / 0", {}, 10)
        self.assertEqual((got["error"], got["line"]), ("ZeroDivisionError: division by zero", 2))
        self.assertIn("timed out", run_tool(box, "def run():\n    while True: pass", {}, 1.5)["error"])
        free = box.limited(None, None)
        self.assertIsNone(free.problem())
        self.assertEqual(run_tool(free, "def run():\n    return [len(bytearray(1500 << 20)) >> 20, open('/proc/self/oom_score_adj').read().strip()]", {}, None)["result"], [1500, "1000"])
        got = run_tool(box.limited(None, None, 1 << 20, 1 << 20), "def run():\n    state['x']['y'] += 1\n    del state['z']\n    return 1", {}, None, stores={"state": ('{"x": {"y": 1}, "z": 0}', True, 1000)})
        self.assertEqual(got["kept"], {"state": {"set": {"x": {"y": 2}}, "gone": ["z"]}})
        self.assertIn("MemoryError", run_tool(box.limited(256, 1), "def run():\n    return len(bytearray(1500 << 20))", {}, None)["error"])
        stop, out = threading.Event(), []
        t = threading.Thread(target=lambda: out.append(run_tool(free, "import time\ndef run(): time.sleep(60)", {}, None, stop)))
        t.start(); time.sleep(0.5); stop.set(); t.join(5)
        self.assertFalse(t.is_alive() or out[0]["ok"])
        self.assertTrue(run_tool(box, "x = 1  # " + "é" * 16000 + "\ndef run(): return 1", {}, 10)["ok"])       # code of the largest size fits


if __name__ == "__main__":
    unittest.main()
