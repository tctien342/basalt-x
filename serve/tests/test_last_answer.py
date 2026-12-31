"""serve/engine/last_answer.py, and the LoRA library's page reads while the engine is busy."""
import threading
import time
import unittest

from serve.engine import lora_library as ll
from serve.engine.last_answer import LastAnswer
from serve.tests import test_ple_packs


class Asked(unittest.TestCase):
    def setUp(self):
        self.free, self.say = threading.Event(), 1
        self.free.set()
        self.last = LastAnswer(self.ask, wait_s=0.1)
        self.addCleanup(self.free.set)

    def ask(self):
        self.free.wait(20)
        if isinstance(self.say, Exception):
            raise self.say
        return self.say

    def test_new_while_free_and_the_last_one_while_busy(self):
        self.assertEqual(self.last.get(), 1)
        self.say = 2
        self.assertEqual(self.last.get(), 2)
        self.free.clear()
        self.say, t = 3, time.monotonic()
        self.assertEqual([self.last.get(), self.last.get()], [2, 2])
        self.assertLess(time.monotonic() - t, 2)
        self.free.set()
        time.sleep(0.05)
        self.assertEqual(self.last.get(), 3)

    def test_a_change_counts_at_once_and_an_answer_from_before_it_does_not(self):
        self.last.get()
        self.free.clear()
        self.assertEqual(self.last.get(), 1)                            # asked, not answered yet
        self.last.change(lambda known: known + 10)
        self.free.set()                                                 # now it says 1, as it was before the change
        self.last._asking and self.last._asking.wait(5)
        self.say = 12
        self.assertEqual(self.last._answer, 11)
        self.assertEqual(self.last.get(), 12)
        fresh = LastAnswer(self.ask, wait_s=0.1, fresh_s=60)
        fresh.get()
        self.say = 13
        self.assertEqual(fresh.get(), 12)
        fresh.change(lambda known: known)
        self.assertEqual(fresh.get(), 13)

    def test_a_change_before_the_first_answer_has_it_asked_again(self):
        self.free.clear()
        said = iter((1, 2))
        last = LastAnswer(lambda: (self.free.wait(20), next(said))[1])
        done = last.begin()
        last.change(lambda known: known)
        self.free.set()
        done.wait(5)
        self.assertEqual(last._answer, 2)

    def test_failures(self):
        self.say = TimeoutError("busy")
        self.assertRaises(TimeoutError, self.last.get)                  # nothing to show instead
        self.say = 1
        self.assertEqual(self.last.get(), 1)
        self.say = TimeoutError("busy")
        self.assertEqual(self.last.get(), 1)
        self.say = ValueError("asleep")
        self.assertRaises(ValueError, self.last.get)
        self.say = TimeoutError("busy")
        self.assertRaises(TimeoutError, self.last.get)                  # an answer from before the stop is not shown


class Busy(unittest.TestCase):
    """The lists of a library whose engine reads a long prompt."""

    def setUp(self):
        case = test_ple_packs.Library()
        case.setUp()
        self.addCleanup(case.doCleanups)
        self.lib, self.packs, self.engine, self.path = case.lib, case.packs, case.engine, case.path
        self.lib._clock = lambda: 1e9

    def test_lists_do_not_wait(self):
        free, engine = threading.Event(), self.engine
        free.set()
        self.addCleanup(free.set)
        for name in ("lora_command", "pack_command"):
            real = getattr(engine, name)
            setattr(engine, name, lambda *a, real=real: (free.wait(20), real(*a))[1])
        reads = (self.lib.aliases, self.lib.describe, self.packs.describe)
        before = [r() for r in reads]
        self.assertTrue(before[1]["engine_up"])
        free.clear()
        t = time.monotonic()
        self.assertEqual([r() for r in reads], before)
        self.assertLess(time.monotonic() - t, 5)

    def test_prime_waits_for_the_engine(self):
        lib = ll.LoraLibrary(self.path, self.engine)
        real, self.engine.lora_command = self.engine.lora_command, lambda *a: (_ for _ in ()).throw(ValueError("asleep"))
        lib.prime(every_s=0.02)
        time.sleep(0.1)
        self.assertIsNone(lib._shown._answer)
        self.engine.lora_command = real
        for _ in range(200):
            if lib._shown._answer:
                break
            time.sleep(0.01)
        self.assertTrue(lib._shown._answer)


if __name__ == "__main__":
    unittest.main()
