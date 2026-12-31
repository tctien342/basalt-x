"""An answer that the owner reads later (serve/compare) beside their requests: it shares the engine or stands still, and keeps its text when a request needs its slot."""
import threading
import time
import types
import unittest

from serve import background
from serve.engine.process_batch import goes_on
from serve.tests.test_background import LONG, Held
from serve.train.runner import Runner


class Books(unittest.TestCase):
    def setUp(self):
        self.now = 100.0
        self.hub = background.Background(lambda: self.now)
        self.svc = types.SimpleNamespace(engine=types.SimpleNamespace(can_hold=True))

    def test_one_that_shares_stands_still_only_when_it_is_in_the_way(self):
        with self.hub.call(threading.Event()) as call:
            call.share, needed = True, [False]
            call.needed = lambda: needed[0]
            self.hub.of(call.id, self.svc)
            self.hub.begin(self.svc)
            self.assertFalse(call.waits())
            needed[0] = True
            self.assertTrue(call.waits())
            call.share, needed[0] = False, False            # changed while it runs
            self.assertTrue(call.waits())
            self.hub.end()
            self.now += background.GO_ON_S
            self.assertFalse(call.waits())
            call.by_hand = True
            self.assertTrue(call.waits())

    def test_one_that_gave_its_slot_up_stands_still_until_it_has_another(self):
        with self.hub.call(threading.Event()) as call:
            call.share = call.apart = True
            self.assertFalse(call.waits())
            self.assertIsNotNone(call.since)
            call.apart = False
            call.waits()
            self.assertIsNone(call.since)

    def test_a_seat_is_taken_from_the_newest_comparison_and_from_no_other_work(self):
        events = [threading.Event() for _ in range(3)]
        with self.hub.call(events[0]) as a, self.hub.call(events[1]) as b, self.hub.call(events[2]) as c:
            for call in (a, b, c):
                self.hub.of(call.id, self.svc)
            a.share = b.share = True
            self.hub.make_room()
            self.hub.make_room()                            # one at a time
            self.assertEqual([e.is_set() for e in events], [False, True, False])


class Counted(unittest.TestCase):
    def test_the_trainer_counts_one_that_runs_beside_a_request(self):
        hub = background.Background(lambda: 100.0)
        runner = types.SimpleNamespace(in_flight=lambda: 3, background=hub)
        svc = types.SimpleNamespace(engine=types.SimpleNamespace(can_hold=True))
        with hub.call(threading.Event()) as own, hub.call(threading.Event()) as answer:
            answer.share = True
            for call in (own, answer):
                hub.of(call.id, svc)
            hub.begin(svc)
            self.assertEqual(Runner.at_work(runner), 2)     # the request and the answer; the server's own work stands still
            answer.since = 100.0
            self.assertEqual(Runner.at_work(runner), 1)
            hub.end()


class GoesOn(unittest.TestCase):
    def test_what_held_for_the_thinking_ends_with_it(self):
        s = {"temperature": 0.6, "thinking_temperature": 1.0, "think_close": 9, "_think_wide": 9, "_loop_guard_wire": ("on", 1, 9, 8), "_think_hold": (50, 9, 8, 0)}
        self.assertEqual(goes_on(s, [1, 2, 9, 3]), {"temperature": 0.6, "think_close": 9, "_loop_guard_wire": ("on", 0, 9, 8)})
        self.assertEqual(goes_on(s, [1, 2, 3]), {**s, "_think_hold": (47, 9, 8, 0)})
        self.assertEqual(goes_on({"temperature": 0.0}, [1]), {"temperature": 0.0})


class Shared(Held):
    """Held's own tests are not run again here: see `load_tests`."""

    def compare(self, text="hello LONGREPLY", share=True):
        """A comparison's answer on its own thread; what it said lands in self.got."""
        cancel, there = threading.Event(), threading.Event()
        self.cancels.append(cancel)
        calls = self.__dict__.setdefault("calls", [])

        def run():
            try:
                with self.hub.call(cancel, "Comparison") as call:
                    call.share = share
                    calls.append(call)
                    there.set()
                    self.got.append(self.caller("basalt", [{"role": "user", "content": text}], cancel, max_tokens=64)["content"])
            except Exception as exc:
                self.got.append(exc)
        thread = threading.Thread(target=run)
        thread.start()
        there.wait(5)
        self.addCleanup(thread.join, 20)
        return thread

    def owners(self, *texts):
        threads = [threading.Thread(target=self.chat, args=(t,)) for t in texts]
        for t in threads:
            t.start()
            self.addCleanup(t.join, 20)
        return threads

    def begins(self):
        return [x for x in self.lines() if x.startswith("BGEN")]

    def test_it_writes_on_beside_a_request(self):
        self.begin(3)
        thread = self.compare()
        self.runs()
        self.chat("hi")
        thread.join(10)
        self.assertEqual(self.got, [LONG])
        self.assertEqual([x.split()[0] for x in self.lines()], ["BGEN", "BGEN"])       # never held

    def test_it_gives_its_slot_up_and_goes_on_with_the_same_text(self):
        self.begin(2)
        thread = self.compare()
        self.runs()
        time.sleep(0.2)
        began, owners = time.monotonic(), self.owners("a LONGREPLY", "b LONGREPLY")
        self.until(lambda: len(self.begins()) == 3)
        self.assertLess(time.monotonic() - began, 0.6)              # both requests are in the engine: none waited for the answer
        self.assertTrue(self.calls[0].apart and self.calls[0].since and thread.is_alive())
        for t in owners:
            t.join(20)
        thread.join(20)
        self.assertEqual(self.got, [LONG])                          # as undisturbed: nothing lost, nothing twice
        sizes = [int(x.split()[2]) for x in self.begins()]
        self.assertEqual(len(sizes), 4, self.lines())
        self.assertGreater(sizes[3], sizes[0])                      # it went on behind what it had written
        self.assertEqual((self.engine.slot_busy, self.engine.backgrounds, self.engine.admission.waiters, self.engine.admission.room), ([False, False], [], [], []))

    def test_the_newest_goes_first_and_no_request_waits_behind_one(self):
        self.begin(3)
        threads = [self.compare() for _ in range(3)]
        self.runs(3)
        order = list(self.engine.backgrounds)
        began, owner = time.monotonic(), self.owners("a LONGREPLY")
        self.until(lambda: len(self.begins()) == 4)
        self.assertLess(time.monotonic() - began, 0.6)
        self.assertEqual([c.apart for c in order], [False, False, True])
        more = self.owners("b LONGREPLY", "c LONGREPLY", "d", "e", "f")
        for t in (*owner, *more):
            t.join(30)
        done = time.monotonic()
        for t in threads:
            t.join(30)
        self.assertGreater(time.monotonic(), done)
        self.assertEqual(self.got, [LONG] * 3)
        sizes = [int(x.split()[2]) for x in self.begins()]
        asked = min(sizes[:3])
        self.assertTrue(all(n <= asked for n in sizes[3:9]), sizes)     # the six requests, before any answer goes on

    def test_a_prompt_that_is_read_gives_way(self):
        self.begin(2)
        thread = self.compare("LONGREPLY " + "x" * 2000)
        self.until(lambda: self.lines())
        self.chat("hi")
        thread.join(20)
        self.assertEqual(self.got, [LONG])
        self.assertEqual([x.split()[0] for x in self.lines()][:3], ["BGEN", "YIELD", "BGEN"])

    def test_a_half_read_prompt_gives_its_slot_up_too(self):
        self.begin(2)
        first = self.compare()
        self.runs()
        second = self.compare("LONGREPLY " + "x" * 3000)
        self.until(lambda: len(self.begins()) == 2)
        owners = self.owners("a LONGREPLY", "b LONGREPLY")
        began = time.monotonic()
        self.until(lambda: len(self.begins()) >= 4)
        self.assertLess(time.monotonic() - began, 1.5)
        for t in (*owners, first, second):
            t.join(30)
        self.assertEqual(self.got, [LONG] * 2)
        self.assertEqual((self.engine.slot_busy, self.engine.backgrounds), ([False, False], []))

    def test_a_read_in_one_chunk_is_stopped(self):
        self.begin(2)
        thread = self.compare("LONGREPLY ONECHUNK")
        self.until(lambda: self.lines())
        time.sleep(0.1)
        began, owner = time.monotonic(), self.owners("hi")
        self.until(lambda: len(self.begins()) == 2)
        self.assertLess(time.monotonic() - began, 2.0)              # in the engine, not after the 3 s of the read
        owner[0].join(20)
        thread.join(20)
        self.assertEqual(self.got, [LONG])

    def test_pause_stands_still_in_its_slot_and_gives_it_up_when_it_is_needed(self):
        self.begin(2)
        thread = self.compare(share=False)
        self.runs()
        self.chat("hi")
        self.assertIn("BHOLD 0", self.lines())
        self.until(lambda: "BGO 0" in self.lines())
        for t in self.owners("a LONGREPLY", "b LONGREPLY"):
            t.join(20)
        self.assertTrue(self.calls[0].apart and thread.is_alive())
        thread.join(20)
        self.assertEqual(self.got, [LONG])

    def test_paused_by_hand_it_holds_no_slot(self):
        self.begin(2)
        thread = self.compare()
        self.runs()
        time.sleep(0.1)
        self.calls[0].pause(True)
        self.until(lambda: self.engine.slot_busy == [False, False])
        time.sleep(0.6)
        self.assertTrue(thread.is_alive() and len(self.begins()) == 1)
        self.calls[0].pause(False)
        thread.join(10)
        self.assertEqual(self.got, [LONG])

    def test_share_and_pause_change_while_it_runs(self):
        self.begin(2)
        thread = self.compare()
        self.runs()
        self.hub.begin(self.svc)
        time.sleep(0.1)
        self.assertNotIn("BHOLD 0", self.lines())
        self.calls[0].share = False
        self.calls[0].look()
        self.until(lambda: "BHOLD 0" in self.lines())
        self.calls[0].share = True
        self.calls[0].look()
        self.until(lambda: "BGO 0" in self.lines())
        self.hub.end()
        thread.join(10)
        self.assertEqual(self.got, [LONG])

    def test_the_servers_own_work_is_dropped_as_before_beside_one(self):
        self.begin(2)
        self.ask()
        self.runs(1)
        thread = self.compare()
        self.runs(2)
        for t in self.owners("a LONGREPLY", "b LONGREPLY"):
            t.join(20)
        thread.join(20)
        self.assertEqual([c.is_set() for c in self.cancels], [True, False])

    def test_dropped_while_it_has_no_slot(self):
        self.begin(2)
        thread = self.compare()
        self.runs()
        owners = self.owners("a LONGREPLY", "b LONGREPLY")
        self.until(lambda: self.calls[0].apart)
        self.calls[0].drop()
        thread.join(5)
        self.assertFalse(thread.is_alive())
        for t in owners:
            t.join(20)
        self.assertEqual((self.engine.slot_busy, self.engine.backgrounds, self.engine.admission.waiters), ([False, False], [], []))


def load_tests(loader, tests, pattern):
    suite = unittest.TestSuite(loader.loadTestsFromTestCase(c) for c in (Books, Counted, GoesOn))
    suite.addTests(Shared(name) for name in vars(Shared) if name.startswith("test_"))
    return suite


if __name__ == "__main__":
    unittest.main()
