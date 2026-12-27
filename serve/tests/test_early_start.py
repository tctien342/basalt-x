"""The engine started ahead of the server's checks (serve/engine/early_start.py), over a scripted engine."""
import contextlib
import io
import json
import os
import socket
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

from serve.engine import early_start
from serve.engine.process import ProcessEngine

ENGINE = f"""#!{sys.executable}
import os, sys
open(os.environ["STARTS"], "a").write(" ".join(sys.argv[1:]) + "\\n")
print("basalt serve: hello from the engine", file=sys.stderr, flush=True)
print("INFO stop=1", flush=True)
print("READY 4096 stop", flush=True)
for line in sys.stdin:
    if line.startswith("QUIT"):
        break
"""


@unittest.skipUnless(sys.platform.startswith("linux"), "the early start is Linux only")
class EarlyStart(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.dir = Path(tmp.name)
        self.bin, self.starts, self.config = self.dir / "engine", self.dir / "starts", self.dir / "serve.json"
        self.bin.write_text(ENGINE)
        self.bin.chmod(0o755)
        self.config.write_text("{}")
        self.starts.write_text("")
        with socket.socket() as s:
            s.bind(("127.0.0.1", 0))
            self.port = s.getsockname()[1]
        self.argv = ["--config", str(self.config), "--port", str(self.port)]
        self.env = {**os.environ, "STARTS": str(self.starts), "CUDA_VISIBLE_DEVICES": "0"}
        self.log = str(self.dir / "engine.log")
        self.addCleanup(self.drop)

    def drop(self):
        if early_start._early is not None:
            early_start._early.end()
            early_start._early = None

    def spawn(self, *args):
        return (str(self.bin), ["--model", "m", *args], None, self.log, self.env)

    def keep(self):
        early_start.keep(self.argv, self.spawn(), "127.0.0.1", self.port)

    def engine(self, *args):
        out = io.StringIO()
        with contextlib.redirect_stdout(out):
            engine = ProcessEngine(*self.spawn(*args))
        self.addCleanup(engine.close)
        self.assertTrue(engine.alive())
        return engine, out.getvalue()

    def started(self):
        return self.starts.read_text().splitlines()

    def test_the_same_command_is_the_same_process(self):
        self.keep()
        early_start.begin(self.argv)
        early = early_start._early
        self.assertEqual(early_start.log_start(self.log), 0)
        engine, said = self.engine()
        self.assertIs(engine.proc, early.proc)
        self.assertEqual(self.started(), ["--serve --model m"])
        self.assertIn("ahead of these checks", said)
        self.assertEqual((engine.max_context, engine.can_stop, engine.log_start), (4096, True, 0))
        engine.close()
        self.assertIn("hello from the engine", Path(self.log).read_text())

    def test_another_command_ends_it(self):
        self.keep()
        early_start.begin(self.argv)
        early = early_start._early
        engine, said = self.engine("--lora", "new")
        self.assertIsNotNone(early.proc.poll())
        self.assertIsNot(engine.proc, early.proc)
        self.assertEqual(self.started()[-1], "--serve --model m --lora new")
        self.assertIn("--lora is new", said)

    def test_another_environment_ends_it(self):
        self.keep()
        early_start.begin(self.argv)
        early = early_start._early
        self.env = {**self.env, "CUDA_VISIBLE_DEVICES": "1"}
        engine, said = self.engine()
        self.assertIsNot(engine.proc, early.proc)
        self.assertIn("another environment", said)

    def test_an_early_engine_that_ended_is_started_again(self):
        self.keep()
        early_start.begin(self.argv)
        early_start._early.proc.kill()
        early_start._early.proc.wait()
        self.assertIn("it ended", self.engine()[1])

    def test_no_start_when_the_server_is_started_otherwise(self):
        self.keep()
        early_start.begin([*self.argv, "--lazy"])
        self.config.write_text('{"other": 1}')
        early_start.begin(self.argv)
        self.assertIsNone(early_start._early)

    def test_no_start_of_the_model_before_a_change(self):
        choice = self.config.with_suffix(".model.json")
        choice.write_text('{"model": "a"}')
        self.keep()
        choice.write_text('{"model": "b", "before": "a"}')      # what serve/model_choice.py writes before the program starts again
        early_start.begin(self.argv)
        self.assertIsNone(early_start._early)
        choice.write_text('{"model": "a"}')
        early_start.begin(self.argv)
        self.assertIsNotNone(early_start._early)

    def test_no_start_on_a_busy_port_or_without_a_record(self):
        early_start.begin(self.argv)
        self.keep()
        with socket.socket() as s:
            s.bind(("127.0.0.1", self.port))
            s.listen()
            early_start.begin(self.argv)
        self.assertIsNone(early_start._early)
        early_start.path_of(str(self.config)).write_text("[]")
        early_start.begin(self.argv)
        self.assertIsNone(early_start._early)

    def test_the_record_holds_only_the_environment_the_server_set(self):
        with mock.patch.dict(os.environ, {"MY_TOKEN": "secret"}):
            self.env["MY_TOKEN"] = "secret"
            self.keep()
        path = early_start.path_of(str(self.config))
        self.assertNotIn("secret", path.read_text())
        self.assertEqual(json.loads(path.read_text())["env"]["CUDA_VISIBLE_DEVICES"], "0")
        self.assertEqual(path.stat().st_mode & 0o777, 0o600)


if __name__ == "__main__":
    unittest.main()
