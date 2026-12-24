"""A step in a process of its own (serve/aside.py): what goes both ways, errors, and that nothing is left when it is stopped or the server is gone."""
import json
import os
import signal
import subprocess
import sys
import tempfile
import threading
import time
import unittest
from concurrent.futures import ThreadPoolExecutor

from serve import ROOT, aside, blocks, prepare
from serve.tests.test_sandbox import _SB, need
from serve.tests.test_train import until
from serve.train.data import DataError

# two blocks, both at work for ever: the first gives one row on and stays with the second, the other stays with the one it got
ENDLESS = blocks.checked({"blocks": [{"text": f"def prepare_rows(rows):\n    while {when}: pass\n    return rows", "batch": 1, "workers": 1} for when in ("rows[0]['n'] == 2", "True")]})


# -- steps, run in the other process --
def many(there, count):
    print("not a line of ours")
    with ThreadPoolExecutor(8) as pool:
        return [os.getpid(), list(pool.map(lambda n: there("double", n), range(count)))]


def refused(there, name):
    return there(name)


def ends(there):
    os._exit(3)


def waits(there):
    there("pid", os.getpid())
    there("wait")


def scripted(there, lent):
    there("pid", os.getpid())
    return list(prepare.runner(there, lent)([{"n": 1}, {"n": 2}]))


def alive(pid):
    try:
        return open(f"/proc/{pid}/stat").read().rsplit(")", 1)[1].split()[0] != "Z"
    except OSError:
        return False


def below(pid):
    """The processes under `pid`, their children included."""
    parents = {}
    for name in filter(str.isdigit, os.listdir("/proc")):
        try:
            parents.setdefault(int(open(f"/proc/{name}/stat").read().rsplit(")", 1)[1].split()[1]), []).append(int(name))
        except OSError:
            pass
    found, todo = [], [pid]
    while todo:
        new = parents.get(todo.pop(), [])
        found, todo = found + new, todo + new
    return found


class Aside(unittest.TestCase):
    def call(self, step, served={}, stop=lambda: False, **args):
        return aside.call(f"serve.tests.test_aside:{step}", args, served, stop)

    def test_each_answer_goes_to_its_call(self):
        pid, got = self.call("many", {"double": lambda n: 2 * n}, count=300)
        self.assertEqual(got, [2 * n for n in range(300)])
        self.assertNotEqual(pid, os.getpid())
        self.assertFalse(alive(pid))

    def test_errors_stay_what_they_are(self):
        for error, kind, text in ((prepare.ScriptError("a"), prepare.ScriptError, "^a$"), (DataError("b"), DataError, "^b$"), (OSError("c"), RuntimeError, "OSError: c")):
            def fails():
                raise error
            with self.assertRaisesRegex(kind, text):
                self.call("refused", {"it": fails}, name="it")
        with self.assertRaisesRegex(RuntimeError, r"ended \(status 3\)"):
            self.call("ends")

    def test_stop_ends_what_waits(self):
        pids, over = [], threading.Event()
        with self.assertRaisesRegex(DataError, "stopped"):
            self.call("waits", {"pid": pids.append, "wait": over.wait, "end": over.set}, lambda: bool(pids))
        self.assertFalse(alive(pids[0]))

    @need
    def test_nothing_is_left_of_a_script(self):
        """Stopped, and when the server is killed: neither the process nor the script's workers under it."""
        tmp, seen = tempfile.TemporaryDirectory(), []
        self.addCleanup(tmp.cleanup)
        lent, served = prepare.Scripts(tmp.name, _SB).lent(ENDLESS, os.path.join(tmp.name, "job"))
        workers = lambda pid: len(got := below(pid)) >= 6 and got           # a worker is three processes: bwrap twice and its Python
        def stop():
            seen[1:] = workers(seen[0]) or [] if seen else []
            return len(seen) > 1
        with self.assertRaisesRegex(DataError, "stopped"):
            self.call("scripted", {**served, "pid": seen.append}, stop, lent=lent)
        until(lambda: not any(map(alive, seen)), "the workers' end", 5)
        with tempfile.NamedTemporaryFile() as note:
            code = ("import json, sys; from serve import aside\n"
                    "def pid(n):\n    with open(sys.argv[1], 'w') as f: f.write(str(n))\n"
                    "aside.call('serve.tests.test_aside:scripted', {'lent': json.loads(sys.argv[2])}, {'pid': pid})")
            server = subprocess.Popen([sys.executable, "-c", code, note.name, json.dumps(lent)], cwd=ROOT)
            pid = int(until(lambda: open(note.name).read(), "the step"))
            under = until(lambda: workers(pid), "the workers")
            time.sleep(0.2)
            server.send_signal(signal.SIGKILL)
            server.wait()
            until(lambda: not any(map(alive, [pid, *under])), "the end of all", 5)


if __name__ == "__main__":
    unittest.main()
