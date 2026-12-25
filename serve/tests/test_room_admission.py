"""KV-room ordering independent of the bridge's native subprocess."""
import unittest

from serve.engine.slots import AdmissionQueue


class RoomAdmissionTests(unittest.TestCase):
    def setUp(self):
        self.queue = AdmissionQueue()
        self.head, self.first, self.second = (self.queue.arrive() for _ in range(3))
        self.queue.room_refused(self.head, 0)

    def test_two_backfills_and_unproductive_attempt_only_once(self):
        q = self.queue
        self.assertTrue(q.room_may_ask(self.first, 0, False))
        self.assertFalse(q.room_may_ask(self.second, 0, False))
        q.room_refused(self.first, 0)
        self.assertFalse(q.room_may_ask(self.first, 0, False))
        self.assertTrue(q.room_may_ask(self.second, 0, False))
        q.room_leave(self.second)
        self.assertFalse(q.room_may_ask(self.head, 0, False))

    def test_head_probes_first_after_each_slot_end(self):
        q = self.queue
        self.assertTrue(q.room_may_ask(self.first, 0, False))
        self.assertFalse(q.room_may_ask(self.first, 1, False))
        self.assertTrue(q.room_may_ask(self.head, 1, False))
        q.room_refused(self.head, 1)
        self.assertTrue(q.room_may_ask(self.first, 1, False))

    def test_cancel_promotes_refused_backfill_without_a_slot_end(self):
        q = self.queue
        q.room_refused(self.first, 0)
        q.room_leave(self.head)
        self.assertTrue(q.room_may_ask(self.first, 0, False))
        self.assertFalse(q.room_may_ask(self.second, 0, False))

    def test_head_gets_a_terminal_answer_if_all_slots_are_idle(self):
        q = self.queue
        self.assertFalse(q.room_may_ask(self.first, 0, True))
        self.assertTrue(q.room_may_ask(self.head, 0, True))


class LongPrefixRoutingTests(unittest.TestCase):
    def test_profile_validated_long_tail_beats_stale_owner(self):
        from types import SimpleNamespace
        from serve.engine.process import ProcessEngine

        engine = SimpleNamespace(slot_order=[0, 1], slot_busy=[False, False],
                                 slot_owner={0: (False, "mine"), 1: (False, "other")},
                                 slot_held=[0, 30_000], slot_used=[0, 1], ucen_artifact="test")
        engine.slots_for = lambda affinity: engine.slot_order
        pick = lambda matches, session: ProcessEngine.pick_slot(engine, matches, 32_000, session)
        self.assertEqual(pick([0, 30_000], (False, "mine")), 1)
        self.assertEqual(pick([0, 0], (True, "mine")), 0)  # PMATCH for the other profile reports no match
        self.assertEqual(pick([0, 100], (False, "mine")), 0)
