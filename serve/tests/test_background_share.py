"""An answer that the owner reads later (serve/compare) beside their requests: it shares the engine or stands still, and keeps its text when a request needs its slot."""
import subprocess
import sys
import threading
import time
import types
import unittest
from unittest import mock

from serve import background
from serve.engine.process_batch import goes_on
from serve.service_status import ServiceStatus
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


class Rate(unittest.TestCase):
    def test_after_a_pause_it_is_over_the_time_of_writing(self):
        now = [100.0]
        hub = background.Background(lambda: now[0])
        books = types.SimpleNamespace(background=hub, status_lock=threading.Lock(), status={}, rate=[], _stands=ServiceStatus._stands, _stood=ServiceStatus._stood, _rate_of=ServiceStatus._rate_of)
        with hub.call(threading.Event()) as call:
            hub.of(call.id, None)
            call.share, call.by_hand = True, True
            call.waits()
            now[0] += 50                            # before its first token
            call.by_hand = False
            call.waits()
            st = {"busy": True, "generated": 200, "first_token": time.time() - 110, "stood": call.stood_s(), "thread": threading.get_ident()}
            books.live_reqs = {1: (st, [])}
            call.by_hand = True
            call.waits()
            now[0] += 100
            self.assertEqual((ServiceStatus._tok_s(books), ServiceStatus._tok_s_mean(books)), (0, 0))
            call.by_hand = False
            call.waits()
            self.assertAlmostEqual(ServiceStatus._tok_s(books), 20.0, 0)
            self.assertAlmostEqual(ServiceStatus._tok_s_mean(books), 20.0, 0)


class Limit(unittest.TestCase):
    def test_a_read_is_paid_for_before_the_next_one(self):
        now, svc = [100.0], types.SimpleNamespace(engine=types.SimpleNamespace(can_hold=True))
        hub = background.Background(lambda: now[0])
        with hub.call(threading.Event()) as answer, hub.call(threading.Event()) as own:
            answer.share = True
            hub.limit = {"unit": "percent", "value": 10}
            hub.read(5000.0)
            hub.begin(svc)
            self.assertFalse(answer.rests)              # nothing ran beside it when it was read
            hub.read(5000.0)
            self.assertEqual((answer.rests, own.rests, hub._due()), (True, False, 45.0))
            now[0] += 36
            hub.read(1000.0)                            # what is owed comes on top
            self.assertAlmostEqual(hub._due(), 18.0)
            hub.limit = {"unit": "percent", "value": 50}
            self.assertAlmostEqual(hub._due(), 2.0)     # the limit as it is now
            for limit in (None, {"unit": "tokens", "value": 1}):
                hub.limit = limit
                self.assertFalse(answer.rests)
            hub.limit = {"unit": "percent", "value": 10}
            self.assertTrue(answer.rests)
            answer.alone = True
            self.assertFalse(answer.rests)
            answer.alone = False
            hub.end()
            self.assertFalse(answer.rests)              # alone at the engine
            own.in_slot = True
            self.assertTrue(answer.rests)               # the server's own work is something else too
            own.since = 1.0
            self.assertFalse(answer.rests)
            hub.begin(svc)
            now[0] += 18.1
            self.assertFalse(answer.rests)

    def test_what_the_engine_is_told(self):
        hub, told = background.Background(), []
        engine = types.SimpleNamespace(info={}, set_command=lambda line, timeout: told.append(line))
        hub.limit = {"unit": "percent", "value": 10}
        hub.tell(engine)
        hub.tell(types.SimpleNamespace())
        self.assertEqual(told, [])                      # one that does not know it
        engine.info = {"aside": 1}
        for limit in (hub.limit, {"unit": "tokens", "value": 12}, None):
            hub.limit = limit
            hub.tell(engine)
        self.assertEqual(told, ["SET aside-share 10", "SET aside-tokens 12", "SET aside-share 0", "SET aside-tokens 0"])
        engine.asleep = True
        hub.tell(engine)
        self.assertEqual(len(told), 4)
        engine.asleep = False
        for exc in (ValueError("no"), TimeoutError("late"), background.EngineDied("gone")):
            engine.set_command = mock.Mock(side_effect=exc)
            hub.tell(engine)                            # the server goes on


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
            answer.by_hand, runner.in_flight = True, lambda: 2     # the owner paused it: it is not in flight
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

    def test_paused_by_hand_it_is_not_at_work(self):
        self.begin(3)
        threads = [self.compare() for _ in range(2)]
        self.runs(2)
        self.until(lambda: all(st.get("first_token") for st, _ in self.svc.live_reqs.values()) and len(self.svc.live_reqs) == 2)
        self.assertEqual((self.svc.run_state()["state"], self.svc.slot_stats()["active"]), ("generating", 2))
        for call in self.calls:
            call.pause(True)
        self.until(lambda: self.svc.slot_stats()["paused"] == 2)
        nothing = {"total": 3, "system": 0, "aside": 2, "paused": 2, "active": 0, "queue_depth": 0}
        run = self.svc.run_state()
        self.assertEqual((self.svc.slot_stats(), run["state"], run["tok_s"], run["elapsed_s"], self.svc.live_line(time.time()), self.svc._tok_s(), self.svc._tok_s_mean()), (nothing, "idle", None, None, None, 0, 0))
        self.assertEqual({k: self.svc.scheduler()[k] for k in ("running", "queued", "preempted")}, dict.fromkeys(("running", "queued", "preempted"), 0))
        rows, queue = self.svc.slot_table()
        self.assertEqual(([r["state"] for r in rows], [q["paused"] for q in queue], self.svc.metrics()["live"]["queued"]), (["idle"] * 3, ["hand"] * 2, 0))
        self.assertEqual([r["paused"] for r in self.svc.monitor.snapshot()["requests"]], ["hand"] * 2)
        owner = self.owners("a LONGREPLY")[0]
        self.until(lambda: self.svc.run_state()["state"] == "generating")
        rows, queue = self.svc.slot_table()
        self.assertEqual((self.svc.slot_stats(), [r["background"] for r in rows if r["is_processing"]], len(queue)), ({**nothing, "active": 1}, [None], 2))
        self.until(lambda: self.svc.live_line(time.time()))
        self.assertEqual(self.svc.live_line(time.time()).count(" tg="), 1)
        owner.join(20)
        for call in self.calls:
            call.pause(False)
        for t in threads:
            t.join(20)
        self.assertEqual(self.got, [LONG] * 2)

    def test_one_that_a_request_holds_waits_in_the_queue(self):
        self.begin(2)
        thread = self.compare(share=False)
        self.runs()
        self.calls[0].give_up()
        with self.engine.ctl:                       # it cannot go on
            self.until(lambda: self.svc.slot_stats()["aside"] == 1)
            stats = self.svc.slot_stats()
            self.assertEqual((stats["paused"], stats["queue_depth"], stats["active"], [q["paused"] for q in self.svc.slot_table()[1]]), (0, 1, 0, ["request"]))
            self.assertEqual(self.svc.run_state()["state"], "idle")
        thread.join(20)
        self.assertEqual(self.got, [LONG])

    def test_an_idle_engine_lets_go_of_what_was_paused_by_hand(self):
        self.begin(2)
        self.compare()
        self.runs()
        self.svc.last_request_at = time.time() - 100
        self.svc._let_go(50)
        self.assertFalse(self.cancels[0].is_set())  # it is at work
        self.calls[0].pause(True)
        self.until(lambda: self.svc.slot_stats()["paused"] == 1)
        self.svc._let_go(1000)
        self.assertFalse(self.cancels[0].is_set())  # not idle for so long
        self.svc._let_go(50)
        self.until(lambda: not self.svc.live_reqs)

    def limited(self, slots=3, **kw):
        self.begin(slots, aside=True, **kw)
        self.hub.limit = {"unit": "percent", "value": 10}
        self.hub.tell(self.engine)
        self.addCleanup(self.stop_all)

    def stop_all(self):
        for cancel in self.cancels:
            cancel.set()

    def owe(self, seconds=1000.0):
        self.hub.read_s, self.hub.read_at = seconds, self.hub.clock()

    def test_only_a_comparisons_answers_are_marked(self):
        self.limited()
        sent, send = [], self.engine._send
        self.engine._send = lambda line, **kw: (sent.append(line), send(line, **kw))[1]
        self.chat("hi")
        for share in (True, False):                     # one that stands still for requests may share later
            self.compare(share=share).join(20)
        self.ask().join(20)
        self.assertEqual([" aside=1 " in x for x in sent if x.startswith("BGEN")], [False, True, True, False])
        self.engine.proc.kill()                         # a new one knows nothing of it
        self.engine.proc.wait()
        real, script = subprocess.Popen, str(self.log.parent / "fake_engine.py")
        with mock.patch.object(subprocess, "Popen", lambda cmd, **kw: real([sys.executable, script, *cmd[1:]], **kw)):
            self.chat("hi")
        self.assertEqual([x.split()[0] for x in self.lines() if x != "BYIELD"][-2:], ["SET", "BGEN"])       # before any request
        self.assertEqual(self.lines().count("SET aside-share 10"), 2)

    def test_an_engine_without_it_is_told_nothing(self):
        self.begin(3)
        sent, send = [], self.engine._send
        self.engine._send = lambda line, **kw: (sent.append(line), send(line, **kw))[1]
        self.hub.limit = {"unit": "percent", "value": 10}
        self.hub.begin(self.svc)
        self.owe()
        self.compare().join(20)                         # and nothing waits
        self.hub.end()
        self.assertEqual(self.got, [LONG])
        self.assertFalse([x for x in sent if x.startswith("SET") or "aside" in x])

    def test_the_next_prompt_waits_and_no_request_behind_it(self):
        self.limited()
        self.hub.begin(self.svc)                        # a request that runs on
        first = self.compare()
        self.until(lambda: self.hub.read_s > 0)         # the engine's own time for it
        self.assertLess(self.hub.read_s, 1.0)
        first.join(20)
        self.owe()
        second = self.compare("hello again LONGREPLY")
        time.sleep(0.4)
        self.assertEqual((len(self.begins()), self.calls[1].in_slot, self.calls[1].rests), (1, False, True))
        self.assertEqual([self.chat(t)["choices"][0]["message"]["content"] for t in ("hi", "and " * 300)], ["ok, done."] * 2)
        self.assertEqual((len(self.begins()), second.is_alive()), (3, True))
        self.assertEqual(self.svc._tok_s(), 0)
        self.hub.limit = {"unit": "tokens", "value": 10}        # holds at once
        self.until(lambda: self.calls[1].in_slot)
        second.join(20)
        self.hub.end()
        self.assertEqual(self.got, [LONG] * 2)

    def test_of_two_that_wait_one_goes(self):
        self.limited()
        self.hub.begin(self.svc)
        self.owe()
        threads = [self.compare(f"hello {i} LONGREPLY") for i in "ab"]
        time.sleep(0.4)
        self.assertEqual(self.begins(), [])
        with mock.patch.object(self.hub, "read", lambda ms: self.owe()):
            self.owe(0.0)
            self.until(lambda: len(self.begins()) == 1)
            time.sleep(0.5)
            self.assertEqual((len(self.begins()), sum(c.in_slot for c in self.calls)), (1, 1))
        self.hub.end()                                  # nothing else runs: at once
        for t in threads:
            t.join(20)
        self.assertEqual((self.got, len(self.begins()), self.engine.slot_busy), ([LONG] * 2, 2, [False] * 3))

    def test_a_word_comes_while_it_waits(self):
        self.limited()
        self.hub.begin(self.svc)
        self.owe()
        thread, clock = self.compare(), time.monotonic
        time.sleep(0.3)
        shift = types.SimpleNamespace(**{**vars(time), "monotonic": lambda: clock() + 20 * (clock() % 1 > 0.5)})
        with mock.patch("serve.engine.process_batch.time", shift):
            time.sleep(1.1)
        self.assertEqual((self.begins(), thread.is_alive()), ([], True))
        self.calls[0].drop()
        thread.join(20)
        self.assertEqual((self.engine.waiting, self.engine.slot_busy), (0, [False] * 3))
        self.hub.end()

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
