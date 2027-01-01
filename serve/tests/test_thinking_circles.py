"""Circles in changing words: a word that piles up, and what the reply does with it. No GPU, weights or model."""
import unittest

from serve import thinking_circles as tc
from serve.service_core import REASONING_WRAP_UP
from serve.service_think import AROUND
from serve.tests.test_call_again import ok
from serve.tests.test_loop_turn import CUT, REST, Loops

WAYS = "small large odd even prime round near far old new left right first last high low wide thin dark light".split()
START = "Each cow has a weight and the sum must stay below the limit.\nSo sort them first. "
PILE = "".join(f"Maybe 15,000,000 is too {w}? " for w in WAYS * 3)
THINK = START + PILE


def found(text, circles=None, code=False):
    """The place in the text where the circles are seen, or None."""
    circles = circles or tc.Circles()
    return next((i for i, c in enumerate(text, 1) if circles.token(c, i, True, code)), None)


class Count(unittest.TestCase):
    def test_a_word_that_piles_up_and_where_it_began(self):
        circles = tc.Circles()
        at = found(THINK, circles)
        self.assertEqual(THINK[:at].count("15,000,000"), tc.PILE + 1)           # the first one in the line does not count
        self.assertEqual(THINK[:circles.at], START)
        self.assertTrue(circles.token("x", at + 1, True, False))                # until the reply has a clean place to stop

    def test_no_circles(self):
        for name, text in (("too far apart", "".join(f"{'then ' * 9}15,000,000 {w}. " for w in WAYS * 3)),
                           ("short words and numbers", "".join(f"Is the sum 150 or {w}? " for w in WAYS * 6)),
                           ("a table", "".join(f"| invalid | 15,000,000 | {w} |\n" for w in WAYS * 6)),
                           ("a list of steps", "".join(f"- the parent of node {i}\n" for i in range(200)))):
            with self.subTest(name):
                self.assertIsNone(found(text))
        self.assertIsNone(found(THINK, code=True))

    def test_leaving_the_thinking_begins_anew(self):
        circles = tc.Circles()
        half = START + PILE[:len(PILE) // 2]
        self.assertIsNone(found(half, circles))
        circles.token("x", 1, False, False)
        self.assertIsNone(found(half, circles))


class Reply(Loops):
    def circling(self, *script, mode="full"):
        svc = self.replies(*script)
        svc.loop_guard_mode = mode
        return self.body(svc=svc)

    def wrote(self, i):
        return self.engine_read(i)[len(self.engine_read(i - 1)):]

    def test_it_goes_back_to_where_it_began_and_goes_on(self):
        body = self.circling(ok(THINK), REST)
        self.assertEqual(self.wrote(1), START + "\n\n" + AROUND)
        msg = body["choices"][0]["message"]
        self.assertEqual((msg["content"], self.counts()), ("It is 15.", (1, 0, 0)))
        self.assertIn(THINK[:300], msg["reasoning_content"])                    # what the client saw stays
        self.assertIn("the repeated part was dropped", msg["reasoning_content"])

    def test_a_second_time_it_is_closed(self):
        body = self.circling(ok(THINK), ok(START + PILE), "It is 15.")
        self.assertTrue(self.wrote(2).endswith(REASONING_WRAP_UP))
        self.assertNotIn("15,000,000", self.wrote(2))
        self.assertEqual((body["choices"][0]["message"]["content"], self.counts()), ("It is 15.", (2, 0, 0)))

    def test_once_in_a_reply_with_the_engines_loops(self):
        self.circling(CUT, ok(THINK), "It is 15.")
        self.assertTrue(self.wrote(1).endswith(AROUND))
        self.assertTrue(self.wrote(2).endswith(REASONING_WRAP_UP))

    def test_a_pile_from_the_first_word_leaves_nothing_of_it(self):
        self.circling(ok(PILE), REST)
        self.assertEqual(self.wrote(1), "\n\n" + AROUND)

    def test_only_in_full(self):
        for mode in ("observe", "off"):
            body = self.circling(ok(THINK + REST), mode=mode)
            self.assertEqual((len(self.engine.requests), body["choices"][0]["message"]["content"]), (1, "It is 15."))

    def test_the_answer_is_not_watched(self):
        self.circling(ok("So.\n</think>\n\n" + THINK))
        self.assertEqual(len(self.engine.requests), 1)


if __name__ == "__main__":
    unittest.main()
