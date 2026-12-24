"""Waiting requests whose prompts are read in one run (the engine's INFO joint_rows=N): the bridge's side, on the fake engine of test_parallel."""
import threading
import time
import unittest
from unittest import mock

from serve.tests import test_parallel
from serve.tests.test_parallel import ParallelCase

# ride=1 with nothing decoding: the slot waits with its rows unread (YIELDED at what it held), and the next read takes every waiting slot along
RIDE = '''        if bslot is not None and riders and len(ids) > 200 and slot not in aside:      # too long for company: it lets them go first
            aside.add(slot); log.write(f"ASIDE {slot}\\n"); log.flush()
            print(f"YIELDED {slot} 0 1", flush=True); print(f"DONE 0 {len(ids)} 5.0 0.0 cancel 0 0 0", flush=True); print(f"BADM {slot} 0", flush=True)
            continue
        if bslot is not None and "ride=1" in f and not active and "--norides" not in args:
            log.write(f"RIDE {slot}\\n"); log.flush()
            riders.append(slot)
            print(f"YIELDED {slot} 0", flush=True); print(f"DONE 0 {len(ids)} 5.0 0.0 cancel 0 0 0", flush=True); print(f"BADM {slot} 0", flush=True)
            continue
        log.write(f"READ {slot} with {sorted(set(riders) - {slot})}\\n"); log.flush()
        riders.clear()
        toks = reply(ids)
'''
FAKE = test_parallel.FAKE_BATCH.replace("        toks = reply(ids)\n", RIDE).replace("standing = set()", "riders = []\naside = set()\nstanding = set()") \
    .replace('INFO engine=0.0.1"', 'INFO engine=0.0.1 joint_rows=6143 continuous=1"')


class JointReads(ParallelCase):
    def setUp(self):
        self.assertNotEqual(FAKE, test_parallel.FAKE_BATCH)
        patch = mock.patch.object(test_parallel, "FAKE_BATCH", FAKE)
        patch.start()
        self.addCleanup(patch.stop)

    def at_once(self, texts):
        """Every text asked for while the control lines are taken, so all of them wait; their replies in order."""
        out = [None] * len(texts)

        def go(i, t):
            out[i] = self.chat(t, max_tokens=16)["choices"][0]["message"]["content"]
        self.engine.ctl.acquire()
        threads = [threading.Thread(target=go, args=x) for x in enumerate(texts)]
        for th in threads:
            th.start()
        end = time.monotonic() + 10
        while self.engine.waiting < min(len(texts), self.engine.batch) and time.monotonic() < end:
            time.sleep(0.02)
        self.engine.ctl.release()
        for th in threads:
            th.join(20)
        self.assertFalse(any(th.is_alive() for th in threads), "a request stalled")
        self.assertEqual(out, ["ok, done."] * len(texts))
        self.assertFalse(any(self.engine.slot_busy))
        self.assertFalse(self.engine.ctl.locked())
        return [x for x in self.log.read_text().splitlines() if x.startswith(("RIDE", "READ"))]

    def test_requests_that_wait_together_are_read_together(self):
        self.start(4)
        log = self.at_once([f"question {i} " * 8 for i in range(4)])
        self.assertEqual([x.split()[0] for x in log[:4]], ["RIDE"] * 3 + ["READ"], log)
        self.assertEqual(len(eval(log[3].split("with ")[1])), 3, log)
        self.assertEqual(sum(x.startswith("READ") for x in log), 4, log)      # then each one's own admission

    def test_a_lone_request_reads(self):
        self.start(4)
        self.chat("alone " * 8, max_tokens=16)
        self.assertFalse(any(x.startswith("RIDE") for x in self.log.read_text().splitlines()))

    def test_requests_sent_a_moment_apart(self):
        self.start(4)
        with mock.patch.object(type(self.engine), "RIDE_WAIT_S", 1.0):   # (5 ms in use: too short for a sure test)
            threads = [threading.Thread(target=self.chat, args=(f"question {i} " * 8,), kwargs={"max_tokens": 16}) for i in range(2)]
            for th in threads:
                th.start()
                time.sleep(0.2)
            for th in threads:
                th.join(20)
        log = [x for x in self.log.read_text().splitlines() if x.startswith(("RIDE", "READ"))]
        self.assertEqual([x.split()[0] for x in log], ["RIDE", "READ", "READ"], log)

    def test_a_long_prompt_lets_those_that_wait_go_first(self):
        self.start(4)
        with mock.patch.object(type(self.engine), "RIDE_WAIT_S", 1.0):
            threads = [threading.Thread(target=self.chat, args=("x" * n,), kwargs={"max_tokens": 16}) for n in (150, 250)]
            for th in threads:
                th.start()
                time.sleep(0.2)
            for th in threads:
                th.join(20)
        self.assertFalse(any(th.is_alive() for th in threads))
        log = [x.split() for x in self.log.read_text().splitlines() if x.startswith(("RIDE", "READ", "ASIDE"))]
        self.assertEqual([x[0] for x in log], ["RIDE", "ASIDE", "READ", "READ"], log)
        self.assertEqual((log[2][1], log[3][1]), (log[0][1], log[1][1]), log)          # the short one, then the long one
        self.assertFalse(any(self.engine.slot_busy) or self.engine.ctl.locked())

    def test_switched_off_nobody_waits(self):
        self.start(4)
        self.engine.info["joint_rows"] = 0             # SET prompt-joint-rows 0: the engine's INFO line
        with mock.patch.object(type(self.engine), "RIDE_WAIT_S", 60.0):
            log = self.at_once([f"question {i} " * 8 for i in range(4)])
        self.assertEqual([x.split()[0] for x in log], ["READ"] * 4, log)

    def test_the_last_free_slot_reads(self):
        self.start(2)
        log = self.at_once([f"question {i} " * 8 for i in range(5)])
        self.assertEqual([x.split()[0] for x in log[:2]], ["RIDE", "READ"], log)

    def test_unequal_lengths_do_not_stall(self):
        for lengths in ((4, 9, 30, 100), (100, 4), (10, 21, 43, 87), (30, 30, 4, 4)):
            with self.subTest(lengths=lengths):
                self.start(4)
                self.at_once([f"q{i} " * n for i, n in enumerate(lengths)])
                self.tearDown()

    def test_an_engine_that_reads_it_at_once(self):
        with mock.patch.object(test_parallel, "FAKE_BATCH", FAKE.replace('"--norides" not in args', "False")):
            self.start(4)
            log = self.at_once([f"question {i} " * 8 for i in range(4)])
        self.assertEqual([x.split()[0] for x in log], ["READ"] * 4, log)

    def test_a_cancelled_rider_leaves_the_others(self):
        self.start(4)
        cancel, got, real = threading.Event(), [], self.engine._take_control

        def take(c, plen, **kw):
            if kw.get("rider") is not None and c is cancel:
                cancel.set()                       # its client leaves while it waits for the others' read
            return real(c, plen, **kw)
        ids = list(b"cancel me " * 8)
        self.engine.ctl.acquire()
        with mock.patch.object(self.engine, "_take_control", take):
            a = threading.Thread(target=lambda: got.extend(t for t in self.engine.generate(ids, 16, None, cancel) if t is not None))
            a.start()
            time.sleep(0.5)
            res = []
            b = threading.Thread(target=lambda: res.append(self.chat("stays " * 16, max_tokens=16)["choices"][0]["message"]["content"]))
            b.start()
            end = time.monotonic() + 10
            while self.engine.waiting < 2 and time.monotonic() < end:
                time.sleep(0.02)
            self.engine.ctl.release()
            a.join(20)
            b.join(20)
        self.assertFalse(a.is_alive() or b.is_alive())
        self.assertEqual((res, got), (["ok, done."], []))
        self.assertTrue(cancel.is_set())
        self.assertFalse(any(self.engine.slot_busy))
        self.assertFalse(self.engine.ctl.locked())


if __name__ == "__main__":
    unittest.main()
