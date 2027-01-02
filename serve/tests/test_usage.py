"""What the runs of a conversation's sandbox use (serve/usage.py)."""
import os
import shutil
import tempfile
import threading
import time
import unittest
from unittest import mock

from serve import usage
from serve.sandbox import USER, Sandbox

BURN = """import os, time
pid, end = os.fork(), time.time() + %s
held = b"" if pid == 0 else bytearray(os.urandom(1 << 20)) * %d
while time.time() < end: pass
if pid: os.waitpid(pid, 0)
"""


class Made(unittest.TestCase):
    """With a cgroup made of plain files."""

    def setUp(self):
        home = tempfile.TemporaryDirectory()
        self.addCleanup(home.cleanup)
        self.at = home.name
        for patch in (mock.patch.object(usage, "_scope", lambda pid: f"{self.at}/{pid}" if os.path.isdir(f"{self.at}/{pid}") else None), mock.patch.object(usage, "_folders", type(usage._folders)()), mock.patch.object(usage, "SHORT_S", 0.0)):
            patch.start()
            self.addCleanup(patch.stop)

    def scope(self, pid, cpu_s, memory, peak, cpus="200000 100000", room="1000", processes=3):
        os.makedirs(f"{self.at}/{pid}", exist_ok=True)
        for name, text in {"cpu.stat": f"usage_usec {int(cpu_s * 1e6)}\nuser_usec 0\n", "cpu.max": cpus, "memory.current": f"{memory}\n", "memory.peak": f"{peak}\n", "memory.max": f"{room}\n", "cgroup.procs": "7\n" * processes}.items():
            with open(f"{self.at}/{pid}/{name}", "w") as f:
                f.write(text)

    def test_two_runs_are_added_up_and_the_last_work_is_kept(self):
        self.scope(1, 2.0, 300, 400)
        self.scope(2, 1.0, 50, 60, processes=2)
        one, two = usage.begin("/a", 1), usage.begin("/a", 2)
        now = usage.of("/a")["now"]
        self.assertEqual([now[k] for k in ("cpu", "memory", "processes", "cpus", "room")], [3.0, 350, 5, 4.0, 2000])
        two.end()
        self.assertEqual((usage.of("/a")["now"]["cpu"], usage.of("/a")["now"]["memory"], usage.of("/a")["last"]), (3.0, 300, None))
        self.scope(1, 2.5, 100, 500, processes=0)           # its last moment: the memory is given back
        one.look()
        shutil.rmtree(f"{self.at}/1")
        one.look()
        one.end()
        got = usage.of("/a")
        self.assertEqual((got["now"], got["last"]["cpu"], got["last"]["peak"]), (None, 3.5, 500))

    def test_no_limit_and_no_figures(self):
        self.scope(1, 1.0, 5, 5, cpus="max 100000", room="max")
        run = usage.begin("/a", 1)
        self.assertEqual([usage.of("/a")["now"][k] for k in ("cpus", "room")], [None, None])
        with mock.patch.object(usage, "SHORT_S", 1.0):
            run.end()
        self.assertIsNone(usage.of("/a"))                    # too short to be remembered
        usage.begin("/a", 9).end()                           # over before it was read: no zeros
        self.assertIsNone(usage.of("/a"))
        self.assertIsNone(usage.of("/b"))

    def test_only_some_folders_are_kept_and_all_at_work(self):
        self.scope(1, 1.0, 5, 5)
        usage.begin("/at-work", 1)
        for i in range(usage.KEPT + 5):
            usage.begin(f"/{i}", 9).end()
        self.assertEqual(len(usage._folders), usage.KEPT)
        self.assertEqual(usage.of("/at-work")["now"]["memory"], 5)


@unittest.skipUnless(os.geteuid() == 0 and shutil.which("systemd-run"), "needs root and systemd")
class Real(unittest.TestCase):
    def test_a_run_in_a_scope(self):
        box = Sandbox(mem_mib=512, tmp_mib=64)
        if box.problem() or box.confinement != "systemd-run":
            self.skipTest("no scopes here")
        with tempfile.TemporaryDirectory() as home:
            os.chmod(home, 0o711)
            tmp = f"{home}/x"
            os.mkdir(tmp, 0o700)
            shutil.chown(tmp, USER, USER)
            got = []
            work = threading.Thread(target=lambda: got.append(box.run(BURN % (1.5, 100), tmp=tmp)))
            work.start()
            time.sleep(1.0)
            now = usage.of(tmp)["now"]
            work.join()
            last = usage.of(tmp)["last"]
        self.assertTrue(got[0]["ok"], got)
        self.assertEqual((now["cpus"], now["room"]), (2.0, 576 << 20))
        self.assertGreater(now["memory"], 100 << 20)
        self.assertGreaterEqual(now["processes"], 2)
        self.assertGreater(last["peak"], 100 << 20)
        self.assertLess(last["peak"], 200 << 20)
        self.assertTrue(0.5 < last["cpu"] < 3.5, last)
        self.assertTrue(1.4 < last["seconds"] < 6, last)


if __name__ == "__main__":
    unittest.main()
