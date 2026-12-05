"""The bridge's dispatch record: the native command each request runs (GEN, SGEN, BGEN) and the slot it numbered.

The scripted engine of `serve.tests.test_parallel` speaks GEN / SGEN / BGEN / BT / BDONE / BADM behind the real
`ProcessEngine`. The record belongs to the request's own thread, so the tests run each request on its own thread and
read the engine from the test thread while it runs."""
import subprocess
import sys
import tempfile
import threading
import time
import unittest
from pathlib import Path
from unittest import mock

from serve.engine.errors import EngineDied
from serve.engine.process import ProcessEngine
from serve.tests.test_parallel import FAKE_BATCH


class Request:
    """One request on its own thread: what the engine says of it is scoped to that thread's ident."""

    def __init__(self, engine, text, max_tokens=96, cancel=None):
        self.engine, self.text, self.max_tokens = engine, text, max_tokens
        self.cancel, self.ident, self.tokens, self.error = cancel or threading.Event(), None, [], None
        self.thread = threading.Thread(target=self.run, daemon=True)

    def run(self):
        self.ident = threading.get_ident()       # before the engine is asked, so the test can look for it at once
        try:
            for t in self.engine.generate(list(self.text.encode()), self.max_tokens, {}, self.cancel):
                if t is not None:
                    self.tokens.append(t)
        except BaseException as e:               # noqa: BLE001 - asserted by the test that expects it
            self.error = e

    def start(self):
        self.thread.start()
        while self.ident is None:
            time.sleep(0.001)
        return self

    def join(self, timeout=60):
        self.thread.join(timeout)
        return self


class Dispatch(unittest.TestCase):
    """The real ProcessEngine in front of the scripted engine; no HTTP layer, so the rows are the engine's own."""

    def start(self, slots, *flags):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        script = Path(self.tmp.name) / "fake_engine.py"
        script.write_text(FAKE_BATCH, encoding="utf-8")
        real = subprocess.Popen
        extra = ["--max-running", str(slots), *flags]
        with mock.patch.object(subprocess, "Popen",
                               lambda cmd, **kw: real([sys.executable, str(script), *cmd[1:]], **kw)):
            self.engine = ProcessEngine("basalt", extra)
        self.addCleanup(self.engine.unload)

    def wait(self, what, pred, timeout=60):
        deadline = time.time() + timeout
        while time.time() < deadline:
            got = pred()
            if got:
                return got
            time.sleep(0.01)
        raise AssertionError(f"timed out waiting for {what}")

    def rows(self):
        """The engine's own slots: (owner thread, decode mode, native slot) each."""
        return [(r["owner"], r["decode_mode"], r["native_slot"]) for r in self.engine.slot_view()]

    def mode_of(self, ident):
        """What the engine says of that request thread, without the record's own time."""
        got = self.engine.dispatch_of(ident)
        return {k: got[k] for k in ("decode_mode", "native_slot")} if got else None

    def busy(self):
        return [r for r in self.rows() if r[0] is not None]

    def assert_rowless(self):
        self.assertEqual(self.busy(), [], "no slot is running a request")
        self.assertEqual([r for r in self.rows() if r[1] or r[2] is not None], [],
                         "an idle slot names no command: what ran there before is not the slot's")
        self.assertEqual([r for r in self.engine.slot_view() if r["dispatch_at"] is not None], [],
                         "an idle slot carries no record's time either")

    def test_a_run_in_a_slot_reports_its_command_and_its_numbered_slot(self):
        self.start(2, "--continuous", "--multi", "1")     # every request runs in a slot; a window is one token
        req = Request(self.engine, "hello LONGREPLY").start()
        got = self.wait("the run to be recorded", lambda: self.engine.dispatch_of(req.ident))
        self.assertEqual(got["decode_mode"], "BGEN")
        slot = got["native_slot"]
        self.assertIsInstance(slot, int)         # BGEN numbers its slot
        self.assertEqual(self.rows()[slot], (req.ident, "BGEN", slot))
        self.assertEqual([r for r in self.busy() if r[1]], [self.rows()[slot]])   # its own row only
        req.join()
        self.assertIsNone(req.error)
        self.assertIsNone(self.engine.dispatch_of(req.ident), "a finished request runs no command")
        self.assert_rowless()

    def test_a_lone_request_over_the_whole_engine_numbers_no_slot(self):
        self.start(2, "--multi", "1")            # no continuous batching: a lone request is a solo GEN
        req = Request(self.engine, "hello LONGREPLY").start()
        started = time.time()
        got = self.wait("the solo run", lambda: self.engine.dispatch_of(req.ident))
        self.assertEqual({k: got[k] for k in ("decode_mode", "native_slot")}, {"decode_mode": "GEN", "native_slot": None})
        self.assertLessEqual(started, got["dispatch_at"])       # the record says when it was written
        self.assertLessEqual(got["dispatch_at"], time.time())
        self.assertEqual(self.busy(), [], "GEN runs over the whole engine: no slot row owns it")
        req.join()
        self.assertIsNone(self.engine.dispatch_of(req.ident))

    def test_a_solo_run_in_its_own_slot_reports_SGEN_there(self):
        self.start(2, "--slot0solo", "--soloany", "--multi", "1")   # a lone request runs solo on its own slot
        req = Request(self.engine, "hello LONGREPLY").start()
        got = self.wait("the solo run in a slot", lambda: self.engine.dispatch_of(req.ident))
        self.assertEqual(got["decode_mode"], "SGEN")
        slot = got["native_slot"]
        self.assertIn(slot, (0, 1))              # SGEN numbers the slot it runs on
        self.assertEqual(self.rows()[slot], (req.ident, "SGEN", slot))
        req.join()
        self.assertIsNone(self.engine.dispatch_of(req.ident))
        self.assert_rowless()

    def test_two_requests_report_their_own_command_and_slot(self):
        self.start(2, "--continuous", "--multi", "1")
        first = Request(self.engine, "first LONGREPLY").start()
        second = Request(self.engine, "second LONGREPLY").start()

        def both():
            rows = self.rows()
            return rows if len([r for r in rows if r[0] is not None]) == 2 and all(r[1] == "BGEN" for r in self.busy()) else None
        rows = self.wait("both requests in their own slots", both)
        owners = {r[0]: i for i, r in enumerate(rows) if r[0] is not None}
        self.assertEqual(set(owners), {first.ident, second.ident})
        for req in (first, second):
            slot = owners[req.ident]
            self.assertEqual(rows[slot], (req.ident, "BGEN", slot), "each row is its own request's")
            self.assertEqual(self.mode_of(req.ident), {"decode_mode": "BGEN", "native_slot": slot})
            self.assertIsNotNone(self.engine.slot_view()[slot]["dispatch_at"])
        self.assertEqual(len(set(owners.values())), 2, "two requests, two slots")
        for req in (first, second):
            req.join()
            self.assertIsNone(req.error)
        self.assertIsNone(self.engine.dispatch_of(first.ident))
        self.assertIsNone(self.engine.dispatch_of(second.ident))
        self.assert_rowless()

    def test_a_slot_reused_by_the_next_request_reports_that_one(self):
        self.start(2, "--continuous", "--multi", "1")
        first = Request(self.engine, "first LONGREPLY").start()
        self.wait("the first run", lambda: self.engine.dispatch_of(first.ident))
        first.join()
        # the OS may hand the next request's thread the ident this one had, so the records themselves are the honest
        # check: a finished request leaves none, whichever slot its row goes to next
        self.assertEqual(self.engine.dispatch, {}, "a finished request leaves no record behind")
        second = Request(self.engine, "first LONGREPLY").start()
        got = self.wait("the second run", lambda: self.engine.dispatch_of(second.ident))
        slot = got["native_slot"]
        self.assertEqual((got["decode_mode"], self.rows()[slot]), ("BGEN", (second.ident, "BGEN", slot)))
        second.join()
        self.assertEqual(self.engine.dispatch, {})
        self.assert_rowless()

    def test_a_record_whose_slot_another_request_took_answers_nothing(self):
        """A record left behind by a request that finished is not that request's dispatch any more."""
        self.start(2, "--continuous", "--multi", "1")
        req = Request(self.engine, "hello LONGREPLY").start()
        slot = self.wait("the run in a slot", lambda: self.engine.dispatch_of(req.ident))["native_slot"]
        with self.engine.slot_cv:
            self.engine.dispatch[987654] = ("BGEN", slot, time.time())   # as a finished request's thread would leave it
        self.assertIsNone(self.engine.dispatch_of(987654))
        self.assertEqual(self.rows()[slot], (req.ident, "BGEN", slot), "the row stays its live request's")
        req.join()

    def test_a_cancelled_run_reports_no_command(self):
        self.start(2, "--continuous", "--multi", "1")
        req = Request(self.engine, "hello LONGREPLY", cancel=threading.Event()).start()
        self.wait("the run in a slot", lambda: self.engine.dispatch_of(req.ident))
        req.cancel.set()
        req.join()
        self.assertIsNone(self.engine.dispatch_of(req.ident))
        self.assert_rowless()

    def test_a_run_the_engine_killed_reports_no_command(self):
        # the first window over two slots ends the engine: both requests fail without a BDONE of their own
        self.start(2, "--continuous", "--fail-window", "--multi", "1")
        both = [Request(self.engine, text).start() for text in ("first LONGREPLY", "second LONGREPLY")]
        for req in both:
            req.join()
            self.assertIsInstance(req.error, EngineDied)
            self.assertIsNone(self.engine.dispatch_of(req.ident), "a run that failed owns no command")
        self.assert_rowless()


if __name__ == '__main__':
    unittest.main()
