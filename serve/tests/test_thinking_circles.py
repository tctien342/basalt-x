"""Circles in changing words: a word that piles up, the judge's answer (scripted), and what the reply does with it. No GPU, weights or model."""
import json
import threading
import time
import unittest
from types import SimpleNamespace
from unittest import mock

from serve import thinking_circles as tc
from serve.helper import HELPER, Away
from serve.service_core import REASONING_WRAP_UP
from serve.service_think import AROUND
from serve.tests.test_call_again import ok
from serve.tests.test_loop_turn import CUT, REST, Loops
from serve.tests.test_qwen4_loop_guard import Tok

WAYS = "small large odd even prime round near far old new left right first last high low wide thin dark light".split()
START = "Each cow has a weight and the sum must stay below the limit.\nSo sort them first. "
PILE = "".join(f"Maybe 15,000,000 is too {w}? " for w in WAYS)
THINK = START + PILE


def words(text, circles, code=False):
    """Feeds `text` piece by piece -> the place in it where the circles were said, or None."""
    for i, c in enumerate(text):
        if circles.token(c, i + 1, True, code):
            return i + 1
    return None


class Said:
    """A judge that says `yes` after `later` tokens more, and keeps what it was asked."""

    def __init__(self, *answers):
        self.answers, self.asked = list(answers), []

    def __call__(self, *args):
        self.asked.append(args[-1])
        out = tc.Answer()
        out.yes = self.answers.pop(0) if self.answers else False
        return out


class Alarm(unittest.TestCase):
    def test_a_word_that_piles_up_and_where_it_began(self):
        judge = Said(True)
        circles = tc.Circles(judge)
        at = words(THINK, circles)
        self.assertEqual(THINK[:at].count("15,000,000"), tc.PILE)
        self.assertEqual(THINK[:circles.at], START)
        self.assertTrue(THINK[:at].startswith(judge.asked[0]) or judge.asked[0] in THINK[:at])

    def test_the_judge_reads_the_last_words(self):
        text = tc.end_of(Tok(), "x" * 500 + " " + THINK)
        self.assertTrue(THINK.endswith(text) and tc.TOKENS - 12 < len(text) < tc.TOKENS, text)
        self.assertEqual(tc.end_of(Tok(), "all of it"), "all of it")

    def test_no_alarm(self):
        for text in ("".join(f"{'then ' * 9}15,000,000 {w}. " for w in WAYS),        # too far apart
                     "".join(f"Is the sum 150 or {w}? " for w in WAYS * 2)):            # short words and numbers
            judge = Said()
            words(text, tc.Circles(judge))
            self.assertEqual(judge.asked, [])
        judge = Said()
        words(THINK, tc.Circles(judge), code=True)
        self.assertEqual(judge.asked, [])

    def test_the_same_word_must_pile_up_clearly_more_and_there_are_few_questions(self):
        judge = Said()
        words(PILE * 3, tc.Circles(judge))
        self.assertEqual(len(judge.asked), 2)                 # at 16 and at 24, as it stands 25 to 30 times in the window after that
        judge = Said()
        words(" ".join(f"{w}ness " * 30 + "and so on " * 50 for w in WAYS), tc.Circles(judge))
        self.assertEqual(len(judge.asked), tc.MOST)

    def test_a_yes_for_a_pile_it_has_left_counts_no_more(self):
        late = tc.Answer()
        circles = tc.Circles(lambda text: late)
        self.assertIsNone(words(THINK, circles))
        self.assertIsNone(words("Now count the pairs of each kind. " * 20, circles))
        late.yes = True
        self.assertIsNone(words("And so the answer is found. ", circles))

    def test_leaving_the_thinking_ends_the_question(self):
        late = tc.Answer()
        circles = tc.Circles(lambda text: late)
        words(THINK, circles)
        circles.token("x", 1, False, False)
        late.yes = True
        self.assertFalse(circles.token("x", 2, True, False))


class Reply(Loops):
    def circling(self, judge, *script, mode="full", **kw):
        svc = self.replies(*script)
        svc.loop_guard_mode = mode
        with mock.patch.object(tc, "ask", judge):
            return self.body(svc=svc, **kw)

    def wrote(self, i):
        return self.engine_read(i)[len(self.engine_read(i - 1)):]

    def test_yes_goes_back_to_where_it_began_and_goes_on(self):
        body = self.circling(Said(True), ok(THINK + PILE), REST)
        self.assertEqual(self.wrote(1), START + "\n\n" + AROUND)
        msg = body["choices"][0]["message"]
        self.assertEqual((msg["content"], self.counts()), ("It is 15.", (1, 0, 0)))
        self.assertIn(THINK[:300], msg["reasoning_content"])                # what the client saw stays
        self.assertIn("the repeated part was dropped", msg["reasoning_content"])

    def test_no_unsure_late_or_nobody_changes_nothing(self):
        judge = Said(False, False)
        body = self.circling(judge, ok(THINK + REST))
        self.assertEqual((len(judge.asked), len(self.engine.requests), body["choices"][0]["message"]["content"]), (1, 1, "It is 15."))
        self.assertEqual(body["choices"][0]["message"]["reasoning_content"].strip(), (THINK + "So 15.").strip())

    def test_a_second_time_it_is_closed(self):
        body = self.circling(Said(True, True), ok(THINK), ok(THINK), "It is 15.")
        self.assertTrue(self.wrote(2).endswith(REASONING_WRAP_UP))
        self.assertNotIn("15,000,000", self.wrote(2))
        self.assertEqual((body["choices"][0]["message"]["content"], self.counts()), ("It is 15.", (2, 0, 0)))

    def test_once_in_a_reply_with_the_engines_loops(self):
        self.circling(Said(False, True), CUT, ok(THINK), "It is 15.")       # the loop is an alarm too
        self.assertTrue(self.wrote(1).endswith(AROUND))
        self.assertTrue(self.wrote(2).endswith(REASONING_WRAP_UP))

    def test_a_pile_from_the_first_word_leaves_nothing_of_it(self):
        self.circling(Said(True), ok(PILE), REST)
        self.assertEqual(self.wrote(1), "\n\n" + AROUND)

    def test_only_in_full(self):
        for mode in ("observe", "off"):
            judge = Said(True)
            self.circling(judge, ok(THINK + REST), mode=mode)
            self.assertEqual((judge.asked, len(self.engine.requests)), ([], 1))

    def test_the_answer_is_not_watched(self):
        judge = Said(True)
        self.circling(judge, ok("So.\n</think>\n\n" + THINK))
        self.assertEqual((judge.asked, len(self.engine.requests)), ([], 1))

    def test_the_reply_does_not_wait_for_an_answer(self):
        go = threading.Event()
        svc = self.replies(ok(THINK + REST))
        svc.decides, svc.decisions, svc.engine.decides_apart = lambda *a: (go.wait(5), {"circles": 1.0})[1], object(), lambda: True
        began = time.monotonic()
        body = self.body(svc=svc)
        self.assertLess(time.monotonic() - began, 4)
        go.set()                                            # the reply has ended meanwhile
        self.assertEqual((body["choices"][0]["message"]["content"], len(self.engine.requests)), ("It is 15.", 1))


class Judge(unittest.TestCase):
    def svc(self, p=0.9, slot=4, helper=None, public=False, away=0.0):
        self.seen = []

        def decides(text, questions):
            self.seen.append("decision")
            if isinstance(p, Exception):
                raise p
            return {"circles": p}

        class Near:
            def public(self):
                return public

            def __call__(near, messages, cancel, **kw):
                self.seen.append("helper")
                if isinstance(helper, Exception):
                    raise helper
                return {"content": helper}
        return SimpleNamespace(tok=Tok(), engine=SimpleNamespace(decides_apart=lambda: slot is not None), decides=decides, decisions=object(),
                               helper=SimpleNamespace(endpoint=lambda: Near() if helper is not None else None, away={HELPER: away}))

    def asked(self, **kw):
        out = tc.Answer()
        tc._work(self.svc(**kw), "text", out)
        return out.yes, self.seen

    def test_who_is_asked_and_what_counts(self):
        yes, no = json.dumps({"verdict": "circles"}), json.dumps({"verdict": "progress"})
        for name, kw, want in (
                ("a clear yes", {}, (True, ["decision"])), ("unsure", {"p": 0.7}, (False, ["decision"])), ("no", {"p": 0.1, "helper": yes}, (False, ["decision"])),
                ("no pass without a slot and no slot of its own: a chat would wait", {"slot": None, "helper": yes}, (True, ["helper"])),
                ("no decision now", {"p": RuntimeError("503"), "helper": yes}, (True, ["decision", "helper"])),
                ("a decision that took too long", {"p": TimeoutError(), "helper": yes}, (False, ["decision"])),
                ("the helper says no", {"slot": None, "helper": no}, (False, ["helper"])),
                ("unsure", {"slot": None, "helper": json.dumps({"verdict": "unsure"})}, (False, ["helper"])),
                ("no JSON", {"slot": None, "helper": "circles"}, (False, ["helper"])),
                ("it does not answer", {"slot": None, "helper": Away("off")}, (False, ["helper"])),
                ("known to be away", {"slot": None, "helper": yes, "away": time.monotonic() + 60}, (False, [])),
                ("outside the own network", {"slot": None, "helper": yes, "public": True}, (False, [])),
                ("nobody", {"slot": None}, (False, []))):
            with self.subTest(name):
                self.assertEqual(self.asked(**kw), want)

    def test_too_late(self):
        with mock.patch.object(tc, "WAIT_S", -1.0):
            self.assertEqual(self.asked(), (False, ["decision"]))

    def test_the_decision_is_a_question_the_server_takes(self):
        from serve.api.systemone import parse_questions
        (q,) = parse_questions({"questions": tc.QUESTION})
        self.assertEqual((q.id, q.type), ("circles", "noul"))


if __name__ == "__main__":
    unittest.main()
