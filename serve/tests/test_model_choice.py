"""One chosen model out of several (serve/model_choice.py): the kept choice, the trial of a new one, and the change in a real server process."""
import json
import os
import signal
import subprocess
import sys
import tempfile
import threading
import time
import unittest
import urllib.error
import urllib.request
from pathlib import Path
from types import SimpleNamespace
from unittest import mock

from serve import model_choice
from serve.engine.errors import ServerStarting
from serve.router import Router
from serve.startup import Registry
from serve.tests.support import free_port

ROOT = Path(__file__).resolve().parents[2]


class Svc:
    def __init__(self, loading=False):
        self.background, self.booting, self.loading, self.model = mock.Mock(), False, loading, "A"


class Kept(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.dir = Path(tmp.name)
        for n in "ab":
            (self.dir / f"{n}.basalt").write_bytes(b"x" * 10)
        self.keep = self.dir / "experts"
        self.state = self.dir / "c.model.json"

    def choice(self, keep=("a",)):
        settings = [(SimpleNamespace(alias=n.upper(), model=str(self.dir / f"{n}.basalt")), [],
                     ["--resident-keep", str(self.keep)] if n in keep else [], []) for n in "ab"]
        return model_choice.ModelChoice(str(self.dir / "c.json"), settings)

    def kept(self):
        return json.loads(self.state.read_text())

    def registry(self, **svc):
        r = Registry([("X", "x")])
        r.slots[0].svc = SimpleNamespace(**{"boot_error": None, "loading": False, "loaded": lambda: True, **svc})
        return r

    def test_the_first_entry_without_a_kept_choice_or_with_one_that_is_gone(self):
        self.assertEqual(self.choice().name, "A")
        self.state.write_text('{"model": "gone"}')
        self.assertEqual(self.choice().name, "A")
        self.state.write_text("not json")
        self.assertEqual(self.choice().name, "A")

    def test_a_trial_that_loads_is_the_choice(self):
        self.state.write_text('{"model": "B", "before": "A"}')
        c = self.choice()
        self.assertEqual((c.name, c.index, c.trial), ("B", 1, True))
        self.assertFalse(c.look(self.registry(loading=True)))
        self.assertTrue(c.trial)
        c.look(self.registry())
        self.assertEqual((c.trial, self.kept()), (False, {"model": "B"}))
        self.assertFalse(c.after(1))                    # a later end is no reason to go back

    def test_a_trial_that_fails_goes_back_and_says_why(self):
        self.state.write_text('{"model": "B", "before": "A"}')
        c = self.choice()
        c.look(self.registry(boot_error=RuntimeError("no memory"), loaded=lambda: False))
        self.assertTrue(c.after(1))
        after = self.choice()
        self.assertEqual((after.name, after.trial), ("A", False))
        failed = after.get()["failed"]
        self.assertEqual((failed["model"], failed["why"]), ("B", "no memory"))
        self.assertFalse(after.after(1))                # the model before fails too: the server ends, no loop

    def test_a_trial_that_was_killed_goes_back_at_the_next_start_and_a_stopped_one_goes_on(self):
        self.state.write_text('{"model": "B", "before": "A"}')
        self.assertFalse(self.choice().after(0))        # the owner stopped it
        self.assertEqual(self.choice().name, "B")       # this one is killed
        self.assertEqual(self.choice().name, "A")

    def leave(self, c, to="B"):
        c.router = Router([Svc()])
        status, _ = c.begin(to)
        self.assertEqual(status, 200)
        self.assertTrue(c.leaving.wait(5))

    def test_a_change_gives_the_experts_ram_back_unless_the_same_file_is_used(self):
        self.keep.write_bytes(b"e")
        c = self.choice()
        self.leave(c)
        self.assertTrue(self.keep.exists())             # not before the engine has ended
        self.assertTrue(c.after(0))
        self.assertFalse(self.keep.exists())
        self.assertEqual(self.kept(), {"model": "B", "before": "A"})

    def test_a_term_during_the_change_stops_the_server(self):
        c = self.choice()
        self.leave(c)
        with mock.patch.object(signal, "getsignal", return_value=signal.SIG_IGN):
            self.assertFalse(c.after(0))

    def test_a_change_waits_for_the_running_request_takes_no_new_one_and_can_be_taken_back(self):
        c = self.choice()
        svc = Svc()
        c.router = router = Router([svc])
        turn = router.join(svc)
        self.assertEqual(c.begin("B")[1]["switching"]["requests"], 1)
        self.assertEqual(c.begin("B")[0], 409)
        until = time.time() + 5
        while not router.held and time.time() < until:
            time.sleep(0.01)
        with self.assertRaises(ServerStarting):
            router.wait(router.join(svc), 0)
        self.assertFalse(c.leaving.is_set())
        self.assertIsNone(c.begin("A")[1]["switching"])
        while router.held and time.time() < until:
            time.sleep(0.01)
        self.assertTrue(router.wait(router.join(svc), 0))
        router.leave(turn)
        self.assertFalse(c.leaving.is_set())

    def test_what_cannot_be_chosen(self):
        c = self.choice()
        svc = Svc(loading=True)
        c.router = Router([svc])
        self.assertEqual(c.begin("C")[0], 404)
        self.assertEqual(c.begin("B")[0], 409)          # still loading
        svc.loading = False
        (self.dir / "b.basalt").unlink()
        self.assertEqual(c.begin("B")[0], 409)


# the server, but the model "Broken" does not pass its checks
BREAKS = """import sys
from serve import model_choice, server
real = server.build_model
def build(a, *rest):
    if a.alias == "Broken":
        raise server.ModelError("a broken model")
    return real(a, *rest)
server.build_model = build
sys.exit(model_choice.run(server.main))
"""


@unittest.skipIf(os.name == "nt", "exec in place")
class InAProcess(unittest.TestCase):
    """The whole change with stand-in engines: one process id from the first model to the last."""

    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        d = Path(tmp.name)
        for n in ("a", "b", "broken"):
            (d / f"{n}.basalt").write_bytes(b"")
        self.keep = d / "experts"
        self.keep.write_bytes(b"e")
        conf = d / "c.json"
        conf.write_text(json.dumps({"version": 2, "server": {"model-choice": True}, "models": [
            {"model": "a.basalt", "alias": "A", "resident-keep": str(self.keep)}, {"model": "b.basalt", "alias": "B"},
            {"model": "broken.basalt", "alias": "Broken"}]}))
        run = d / "run.py"
        run.write_text(BREAKS)
        self.port = free_port()
        self.p = subprocess.Popen([sys.executable, str(run), "--mock-engine", "--config", str(conf), "--port", str(self.port)],
                                  cwd=ROOT, env={**os.environ, "PYTHONPATH": str(ROOT)}, stdout=subprocess.PIPE,
                                  stderr=subprocess.STDOUT, text=True)
        self.addCleanup(self.p.stdout.close)
        self.addCleanup(self.p.wait)
        self.addCleanup(self.p.kill)
        self.log = []
        threading.Thread(target=lambda: self.log.extend(self.p.stdout), daemon=True).start()

    def ask(self, path, body=None):
        req = urllib.request.Request(f"http://127.0.0.1:{self.port}{path}", None if body is None else json.dumps(body).encode(),
                                     {"Content-Type": "application/json"})
        with urllib.request.urlopen(req, timeout=10) as r:
            return json.load(r)

    def until(self, what):
        end = time.time() + 20
        while time.time() < end and self.p.poll() is None:
            try:
                got = self.ask("/v1/model-choice")
                if what(got):
                    return got
            except (OSError, ValueError):
                pass
            time.sleep(0.1)
        self.fail("".join(self.log)[-3000:])

    def change(self, name):
        end = time.time() + 20
        while True:
            try:
                return self.ask("/v1/model-choice", {"model": name})
            except urllib.error.HTTPError as e:         # 409: the start's checks are not over
                if e.code != 409 or time.time() > end:
                    raise
                time.sleep(0.1)

    def test_there_and_back_and_a_model_that_does_not_start(self):
        first = self.until(lambda g: g["model"] == "A" and not g["trial"])
        self.assertEqual([m["name"] for m in first["models"]], ["A", "B", "Broken"])
        chat = {"model": "A", "messages": [{"role": "user", "content": "hi"}], "max_tokens": 4}
        self.assertEqual(self.ask("/v1/chat/completions", chat)["model"], "A")
        self.change("B")
        self.until(lambda g: g["model"] == "B" and not g["trial"])
        self.assertFalse(self.keep.exists())
        self.assertEqual([m["id"] for m in self.ask("/v1/models")["data"]], ["B"])
        self.assertEqual(self.ask("/v1/chat/completions", chat)["model"], "B")      # no request changes the model
        self.change("Broken")
        back = self.until(lambda g: g["model"] == "B" and g["failed"])
        self.assertEqual((back["failed"]["model"], back["failed"]["why"]), ("Broken", "a broken model"))
        self.assertIsNone(self.p.poll())
        self.p.send_signal(signal.SIGTERM)
        self.assertEqual(self.p.wait(20), 0)


if __name__ == "__main__":
    unittest.main()
