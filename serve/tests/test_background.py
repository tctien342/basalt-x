"""The server's own calls stand still while a request of the owner runs, and go on from the same token (serve/background.py)."""
import inspect
import json
import threading
import time
import types
import unittest
import urllib.request
from unittest import mock

from serve import background, dream
from serve.tests.test_parallel import ParallelCase
from serve.train.evaluate import Caller
from serve.train.runner import Cancelled

LONG = "ok, " + "la " * 15 + "done."


class Books(unittest.TestCase):
    def setUp(self):
        self.now = 100.0
        self.hub = background.Background(lambda: self.now)
        self.svc = types.SimpleNamespace(engine=types.SimpleNamespace(can_hold=True))

    def test_it_waits_during_a_request_and_a_second_after_the_last(self):
        cancel = threading.Event()
        with self.hub.call(cancel) as call:
            self.assertFalse(call.waits())
            self.hub.of(call.id, self.svc)
            self.hub.begin(self.svc)
            self.hub.begin(self.svc)
            self.hub.end()
            self.assertTrue(call.waits() and self.hub.held({cancel}))
            self.hub.end()
            self.assertTrue(call.waits())                       # an agent's next request may be there at once
            self.now += background.GO_ON_S
            self.assertFalse(call.waits() or self.hub.held({cancel}))
        self.assertFalse(cancel.is_set() or self.hub.calls)

    def test_it_is_dropped_after_half_an_hour(self):
        cancel = threading.Event()
        with self.hub.call(cancel) as call:
            self.hub.begin(self.svc)
            call.waits()
            self.now += background.HELD_S - 1
            call.waits()
            self.assertFalse(cancel.is_set())
            self.now += 1
            call.waits()
            self.assertTrue(cancel.is_set())

    def test_what_cannot_be_held_is_dropped(self):
        old, other, on_its_way = types.SimpleNamespace(engine=types.SimpleNamespace(can_hold=False)), types.SimpleNamespace(engine=self.svc.engine), None
        for svc, asked, gone in ((self.svc, self.svc, False), (old, old, True), (other, self.svc, True), (on_its_way, self.svc, True)):
            cancel = threading.Event()
            with self.hub.call(cancel) as call:
                if svc is not None:
                    self.hub.of(call.id, svc)
                self.hub.begin(asked)
                self.hub.give_way()                             # what the arrival does in the runner
                self.hub.end()
            self.assertEqual(cancel.is_set(), gone)

    def test_blocks_of_one_call_are_one_call(self):
        cancel = threading.Event()
        with self.hub.call(cancel) as a:
            with self.hub.call(cancel) as b:
                self.assertIs(a, b)
            self.assertEqual(list(self.hub.calls), [a.id])

    def test_three_at_once_whatever_the_task(self):
        inside, most, lock, go = [], [], threading.Lock(), threading.Event()

        def task():
            with self.hub.call(threading.Event()):
                with lock:
                    inside.append(1)
                    most.append(len(inside))
                go.wait(5)
                with lock:
                    inside.pop()
        threads = [threading.Thread(target=task) for _ in range(5)]
        for t in threads:
            t.start()
        time.sleep(0.3)
        self.assertEqual(len(inside), background.AT_ONCE)
        go.set()
        for t in threads:
            t.join(5)
        self.assertEqual((len(most), max(most)), (5, background.AT_ONCE))

    def test_the_next_question_of_a_task_waits_for_the_owner(self):
        self.hub.clock, order = time.monotonic, []
        self.hub.begin(self.svc)

        def task():
            with self.hub.turn(threading.Event()):
                order.append("task")
        with mock.patch.object(background, "GO_ON_S", 0.1):
            thread = threading.Thread(target=task)
            thread.start()
            time.sleep(0.3)
            order.append("owner")
            self.hub.end()
            thread.join(5)
        self.assertEqual(order, ["owner", "task"])

    def test_nobody_else_can_pass_for_one(self):
        self.assertIsNone(self.hub.of("1", self.svc))
        self.assertIsNone(self.hub.of(None, self.svc))


class Held(ParallelCase):
    def begin(self, slots=2, **kw):
        self.start(slots, continuous=True, multi=1, ready=8192, **kw)
        self.hub = self.svc.background
        self.caller = Caller(types.SimpleNamespace(call=self.hub.call), "127.0.0.1", self.httpd.server_address[1])
        self.got, self.cancels = [], []

    def ask(self, text="hello LONGREPLY"):
        """A call of the server's own on its own thread; its reply, or the exception, lands in self.got."""
        cancel = threading.Event()
        self.cancels.append(cancel)

        def run():
            try:
                self.got.append(self.caller("basalt", [{"role": "user", "content": text}], cancel, max_tokens=64)["content"])
            except Exception as exc:
                self.got.append(exc)
        thread = threading.Thread(target=run)
        thread.start()
        self.addCleanup(thread.join, 20)
        return thread

    def lines(self):
        return self.log.read_text().splitlines()

    def until(self, what, seconds=10.0):
        end = time.time() + seconds
        while not what():
            self.assertLess(time.time(), end, self.lines())
            time.sleep(0.005)

    def runs(self, n=1):
        self.until(lambda: sum(b.in_slot for b in self.engine.backgrounds) == n)

    def test_an_answer_stands_still_and_goes_on(self):
        self.begin()
        thread = self.ask()
        self.runs()
        time.sleep(0.2)
        with mock.patch.object(background, "GO_ON_S", 0.3):
            self.assertEqual(self.chat("hi")["choices"][0]["message"]["content"], "ok, done.")
            self.assertTrue(self.hub.held(self.cancels) and thread.is_alive())
            self.assertEqual([r["held"] for r in self.svc.slot_table()[0]], [True, False])
            ended = time.monotonic()
            self.until(lambda: any(x.startswith("BGO") for x in self.lines()))
            self.assertGreater(time.monotonic() - ended, 0.2)
            self.assertFalse(any(r["held"] for r in self.svc.slot_table()[0]))
            thread.join(10)
        self.assertEqual(self.got, [LONG])                      # as without a pause
        words = [x.split()[0] for x in self.lines()]
        self.assertEqual(words, ["BGEN", "BHOLD", "BGEN", "BGO"])       # held before the owner's request reached the engine
        self.assertEqual(self.engine.slot_busy, [False, False])

    def test_one_that_waits_for_the_control_lines_lets_a_longer_request_of_the_owner_pass(self):
        self.begin()
        owner = threading.Thread(target=self.chat, args=("and " * 300,))
        with mock.patch.object(background, "GO_ON_S", 0.3):
            with self.engine.ctl:
                thread = self.ask()
                self.until(lambda: self.engine.waiting == 1)
                owner.start()
                self.until(lambda: self.engine.waiting == 2)
            owner.join(20)
            thread.join(20)
        self.assertEqual(self.got, [LONG])
        sizes = [int(x.split()[2]) for x in self.lines() if x.startswith("BGEN")]
        self.assertEqual(len(sizes), 2, self.lines())
        self.assertGreater(sizes[0], sizes[1])                  # the owner's first, though the other's is much shorter

    def test_its_silence_is_no_fault(self):
        self.begin()
        self.engine.silence_s = 1.0
        with mock.patch.object(background, "GO_ON_S", 2.5):
            thread = self.ask()
            self.runs()
            self.chat("hi")
            thread.join(10)
        self.assertEqual(self.got, [LONG])

    def test_a_read_gives_way_and_goes_on(self):
        self.begin()
        thread = self.ask("LONGREPLY " + "x" * 2000)
        self.until(lambda: self.lines())
        self.chat("hi")
        thread.join(20)
        self.assertEqual(self.got, [LONG])
        words = [x.split()[0] for x in self.lines()]
        self.assertEqual(words, ["BGEN", "YIELD", "BGEN", "BGEN"])

    def test_a_read_in_one_chunk_is_stopped_and_done_again(self):
        self.begin()
        thread = self.ask("LONGREPLY ONECHUNK")
        self.until(lambda: self.lines())
        time.sleep(0.1)
        began = time.monotonic()
        self.chat("hi")
        self.assertLess(time.monotonic() - began, 2.0)          # not after the 3 s of the read
        thread.join(20)
        self.assertEqual(self.got, [LONG])
        self.assertEqual([x.split()[0] for x in self.lines()], ["BGEN", "HALT", "BGEN", "BGEN"])
        self.assertEqual((self.engine.slot_busy, self.engine.backgrounds), ([False, False], []))

    def test_the_owner_takes_the_slot_of_the_newest(self):
        self.begin(3)
        first = self.ask()
        self.runs(1)
        second = self.ask()
        self.runs(2)
        began, owner = time.monotonic(), [threading.Thread(target=self.chat, args=(f"hi {n} LONGREPLY",)) for n in range(2)]
        for t in owner:
            t.start()
        self.until(lambda: sum(x.startswith("BGEN") for x in self.lines()) == 4)
        self.assertLess(time.monotonic() - began, 0.4)          # both are in the engine
        for t in owner:
            t.join(20)
        self.assertLess(time.monotonic() - began, 5)
        second.join(10)
        self.assertIsInstance(self.got[0], Cancelled)           # asked again later by its task
        self.assertEqual([c.is_set() for c in self.cancels], [False, True])
        first.join(10)
        self.assertEqual(self.got[1:], [LONG])

    def test_a_note_task_is_held_too(self):
        """The curator's and the dream's `ask` (serve/dream.py), without any part of the training."""
        self.begin()
        ask = dream.http_ask("127.0.0.1", self.httpd.server_address[1], "basalt", max_tokens=64, effort="none", hub=self.hub)
        thread = threading.Thread(target=lambda: self.got.append(ask([{"role": "user", "content": "hello LONGREPLY"}], {"type": "object"}, threading.Event())["content"]))
        thread.start()
        self.runs()
        self.chat("hi")
        thread.join(10)
        self.assertEqual(self.got, [LONG])
        self.assertEqual([x.split()[0] for x in self.lines()], ["BGEN", "BHOLD", "BGEN", "BGO"])

    def test_a_held_one_ends_before_a_change_that_it_must_not_outlive(self):
        self.begin()
        self.ask()
        self.runs()
        self.hub.begin(self.svc)
        self.until(lambda: self.hub.held(self.cancels))
        began = time.monotonic()
        self.hub.drop_held()
        self.assertLess(time.monotonic() - began, 2)
        self.assertFalse(self.hub.calls)
        self.hub.end()
        self.until(lambda: self.engine.slot_busy == [False, False])
        self.assertEqual(self.chat("hi")["choices"][0]["message"]["content"], "ok, done.")

    def test_a_client_cannot_mark_its_own_request(self):
        self.begin()
        self.ask()
        self.runs()
        body = {"model": "basalt", "messages": [{"role": "user", "content": "hi"}], "max_tokens": 8, "reasoning_effort": "none"}
        req = urllib.request.Request(self.base + "/v1/chat/completions", data=json.dumps(body).encode(),
                                     headers={"Content-Type": "application/json", background.HEADER: "1"})
        urllib.request.urlopen(req, timeout=30).read()
        self.assertIn("BHOLD 0", self.lines())

    def test_the_cache_keeps_no_call_of_the_servers_own(self):
        """Nobody goes on with one, so the engine is told `keep=0`, on every pass; the owner's requests and the read-ahead are kept."""
        self.begin()
        seen, generate = [], self.engine.generate

        def spy(ids, max_new, sampling, *args, **kw):
            seen.append((sampling or {}).get("_keep"))
            return generate(ids, max_new, sampling, *args, **kw)
        spy.__signature__ = inspect.signature(generate)
        self.engine.generate = spy
        self.ask("hello").join(10)
        self.assertEqual((len(self.got), set(seen)), (1, {0}))
        seen.clear()
        ask = dream.http_ask("127.0.0.1", self.httpd.server_address[1], "basalt", max_tokens=64, effort="none")     # as the note search does
        ask([{"role": "user", "content": "hi"}], {"type": "object"}, threading.Event())
        self.assertEqual(set(seen), {0})
        seen.clear()
        self.chat("hi")
        with self.hub.turn(threading.Event()) as call:          # as serve/warm.py does
            call.svc = self.svc
            self.svc.request_ctx.background = call
            try:
                list(self.svc.run([1, 2, 3], False, [], 1, {"temperature": 0.0}, threading.Event()))
            finally:
                del self.svc.request_ctx.background
        self.assertEqual(set(seen), {None})


if __name__ == "__main__":
    unittest.main()
