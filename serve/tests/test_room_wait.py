"""A request the engine refuses for LoRA room waits for it (serve/room_wait.py): no GPU, fake runs and the mock engine."""
import threading
import time
import types
import unittest
from pathlib import Path

from serve.engine.errors import AdapterNoRoom, LoraNoRoom
from serve.engine.mock import MockEngine
from serve.engine.process_lines import request_err
from serve.frontend import ChatTemplate
from serve.room_wait import RoomWait
from serve.service import Service
from serve.util.text import ByteTokenizer

ROOT = Path(__file__).resolve().parents[2]
FULL = "lora: model_busy: no room for adapter x (full)"


def until(test):
    end = time.monotonic() + 10
    while not test():
        if time.monotonic() > end:
            raise AssertionError("timed out")
        time.sleep(0.005)


class Arena:
    """Room for one run: a run that comes while another holds it is refused."""

    def __init__(self):
        self.held, self.log, self.calls = threading.Lock(), [], 0

    def start(self, name, gate):
        def run():
            self.calls += 1
            if not self.held.acquire(blocking=False):
                raise request_err(FULL)
            try:
                self.log.append(name)
                yield 1
                gate.wait(10)
                yield 2
            finally:
                self.held.release()
        return run


class Waiting(unittest.TestCase):
    def setUp(self):
        self.arena, self.gate = Arena(), threading.Event()

    def holding(self, **times):
        """A RoomWait with one run under way that holds the arena until self.gate is set and it is drained."""
        self.room = RoomWait(**{"retry_s": 60.0, **times})
        self.holder = self.room.generate(self.arena.start("holder", self.gate), threading.Event())
        self.assertEqual(next(self.holder), 1)

    def waiter(self, name, gate, cancel=None):
        out = []
        thread = threading.Thread(target=lambda: out.extend(
            self.room.generate(self.arena.start(name, gate), cancel or threading.Event())), daemon=True)
        thread.start()
        return thread, out

    def end_holder(self):
        self.gate.set()
        self.assertEqual(list(self.holder), [2])

    def finish(self, thread):
        thread.join(10)
        self.assertFalse(thread.is_alive())

    def test_only_the_lora_refusal_is_one_to_wait_for(self):
        self.assertIsInstance(request_err(FULL), LoraNoRoom)
        loop = request_err("loop: model_busy: the snapshot scratch on CUDA0: full")
        self.assertIs(type(loop), AdapterNoRoom)

    def test_refused_then_served_when_another_run_ends(self):
        self.holding()
        done = threading.Event()
        done.set()
        thread, out = self.waiter("late", done)
        until(lambda: self.room.depth() == 1)
        self.assertEqual((self.room.running, out), (1, []))             # it waits with no run
        self.end_holder()
        self.finish(thread)
        self.assertEqual((out, self.room.running, self.room.depth()), ([1, 2], 0, 0))

    def test_sent_again_without_an_end(self):
        """The room may come back with no run ending: it is sent again after retry_s."""
        self.holding(retry_s=0.05)
        cancel = threading.Event()
        thread, _ = self.waiter("late", self.gate, cancel)
        until(lambda: self.arena.calls >= 4)
        cancel.set()
        self.finish(thread)

    def test_several_waiting_go_oldest_first(self):
        self.holding()
        waiters = []
        for i in range(3):
            gate = threading.Event()
            waiters.append((gate, *self.waiter(i, gate)))
            until(lambda: self.room.depth() == i + 1)
        self.end_holder()
        for i, (gate, thread, out) in enumerate(waiters):
            until(lambda: len(self.arena.log) == i + 2 and self.room.depth() == 2 - i)
            gate.set()
            self.finish(thread)
            self.assertEqual(out, [1, 2])
        self.assertEqual(self.arena.log, ["holder", 0, 1, 2])

    def test_cancel_ends_the_wait(self):
        self.holding()
        cancel = threading.Event()
        thread, out = self.waiter("late", self.gate, cancel)
        until(lambda: self.room.depth() == 1)
        cancel.set()
        self.finish(thread)
        self.assertEqual((out, self.room.depth(), self.room.running), ([], 0, 1))

    def test_a_consumer_that_leaves_at_a_heartbeat(self):
        self.holding(beat_s=0.05)
        run = self.room.generate(self.arena.start("late", self.gate), threading.Event())
        self.assertIsNone(next(run))
        run.close()
        self.assertEqual((self.room.depth(), self.room.running), (0, 1))

    def test_the_limit(self):
        self.holding(wait_s=0.3, retry_s=0.1)
        began = time.monotonic()
        with self.assertRaises(LoraNoRoom):
            list(self.room.generate(self.arena.start("late", self.gate), threading.Event()))
        self.assertGreaterEqual(time.monotonic() - began, 0.3)
        self.assertEqual((self.room.depth(), self.room.running), (0, 1))

    def test_final_at_once_when_nothing_else_runs(self):
        room = RoomWait()
        self.arena.held.acquire()
        with self.assertRaises(LoraNoRoom):
            list(room.generate(self.arena.start("only", self.gate), threading.Event()))
        self.assertEqual((self.arena.calls, room.running), (1, 0))

    def test_no_retry_after_output(self):
        self.holding()
        calls = []

        def run():
            calls.append(1)
            yield 7
            raise request_err(FULL)

        with self.assertRaises(LoraNoRoom):
            list(self.room.generate(run, threading.Event()))
        with self.assertRaises(LoraNoRoom):     # a later pass of a reply that has output
            list(self.room.generate(self.arena.start("pass", self.gate), threading.Event(), first=False))
        self.assertEqual((len(calls), self.arena.calls), (1, 2))        # the holder and that pass, once each

    def test_a_waiting_request_is_not_admitted(self):
        self.holding()
        stamps, cancel = {}, threading.Event()

        def run():
            stamps["admitted"] = 1.0
            raise request_err(FULL)
            yield

        thread = threading.Thread(target=lambda: list(self.room.generate(run, cancel, stamps)), daemon=True)
        thread.start()
        until(lambda: self.room.depth() == 1)
        self.assertEqual(stamps, {})
        cancel.set()
        self.finish(thread)


class ArenaEngine(MockEngine):
    """The mock with room for one run at a time; a run waits for `gate` before it writes."""

    def __init__(self, tokenizer):
        super().__init__(tokenizer, "ok", max_context=4096, batch=4)
        self.held, self.gate, self.refused = threading.Lock(), threading.Event(), 0

    def generate(self, ids, max_new, sampling, cancel, embeddings=None, session=None, stamps=None):
        if not self.held.acquire(blocking=False):
            self.refused += 1
            raise request_err(FULL)
        try:
            self.gate.wait(10)
            yield from super().generate(ids, max_new, sampling, cancel, embeddings, session, stamps)
        finally:
            self.held.release()


class Paths(unittest.TestCase):
    """Every path to the engine waits: chat, raw completions, decisions."""

    def setUp(self):
        tok = ByteTokenizer()
        self.engine = ArenaEngine(tok)
        self.svc = Service(self.engine, tok, ChatTemplate.from_file(ROOT / "serve/chat_template.jinja"), model_name="M")

    def refused_then_served(self, ask):
        out = []

        def chat():
            out.append([*self.svc.run(self.svc.tok.encode("hi"), False, None, 8, {}, threading.Event())][-1])

        first = threading.Thread(target=chat, daemon=True)
        first.start()
        until(self.engine.held.locked)
        second = threading.Thread(target=lambda: out.append(ask()), daemon=True)
        second.start()
        until(lambda: self.svc.lora_room.depth() == 1)
        self.assertEqual(self.svc.slot_stats(), {"total": 4, "system": 0, "aside": 0, "active": 1, "queue_depth": 1})
        self.engine.gate.set()
        for thread in (first, second):
            thread.join(10)
            self.assertFalse(thread.is_alive())
        self.assertEqual((len(out), self.engine.refused), (2, 1))
        return out[-1]

    def test_chat(self):
        kind, done = self.refused_then_served(
            lambda: [*self.svc.run(self.svc.tok.encode("yo"), False, None, 8, {}, threading.Event())][-1])
        self.assertEqual((kind, done["finish"], done["completion_tokens"]), ("done", "stop", 3))

    def test_raw(self):
        kind, done = self.refused_then_served(
            lambda: [*self.svc.run_raw(self.svc.tok.encode("yo"), 8, {}, threading.Event())][-1])
        self.assertEqual((kind, done["finish"], done["completion_tokens"]), ("done", "stop", 2))

    def test_decision(self):
        prompt = types.SimpleNamespace(system="Judge.", rest="Is it?", ids=[65, 66], mark=False)
        reply = self.refused_then_served(
            lambda: self.svc.decide(prompt, [], threading.Event(), None, {}, "M", "/v1/systemone"))
        self.assertEqual(sorted(reply.lp), [65, 66])


if __name__ == "__main__":
    unittest.main()
