"""Private calls that a client sends back in the thinking (serve/private_calls.py)."""
import unittest

from serve import private_calls
from serve.magic_call import Runs
from serve.mini_batch import TOOL_NAME, notice
from serve.tests.test_thinking_batch import calc, frame, joined, run, service

ROWS = [{"id": "a", "expr": "6*7", "value": "42"}]
BODY = '{"calls":[{"id":"a","tool":"internal_calculate","expr":"6*7"}]}'


class Restored(unittest.TestCase):
    def setUp(self):
        self.runs = Runs()

    def test_calls_stand_where_their_records_stood(self):
        one, two = (private_calls.keep(self.runs, notice(ROWS, n), BODY, ROWS) for n in (15, 14))
        self.assertNotEqual(one, two)
        call = {"function": {"name": "bash", "arguments": {}}}
        sent = [{"role": "user", "content": one}, {"role": "assistant", "content": "Hi", "reasoning_content": "First." + one + "Then." + two + "So.", "tool_calls": [call]}]
        user, a, ra, b, rb, last = private_calls.restored(sent, self.runs, True)
        self.assertEqual(user["content"], one)                                      # a user's text is theirs
        self.assertEqual([a["reasoning_content"], b["reasoning_content"], last["reasoning_content"]], ["First.", "Then.", "So."])
        self.assertEqual(a["tool_calls"], [{"function": {"name": TOOL_NAME, "arguments": {"calls": [{"id": "a", "tool": "internal_calculate", "expr": "6*7"}]}}}])
        self.assertIn("42", ra["content"])
        self.assertEqual((ra["role"], rb["role"], last["content"], last["tool_calls"]), ("tool", "tool", "Hi", [call]))
        self.assertIn(one.strip(), sent[1]["reasoning_content"])                    # the request's own messages are as they were

    def test_what_is_gone_or_changed_is_marked(self):
        kept = private_calls.keep(self.runs, notice(ROWS), BODY, ROWS)
        for text, runs, offered in ((kept, Runs(), True), (kept, self.runs, False), (kept.replace("42", "43"), self.runs, True), (notice(ROWS), self.runs, True)):
            (got,) = private_calls.restored([{"role": "assistant", "content": "", "reasoning_content": text}], runs, offered)
            self.assertIn("**🧮 Tools, run by the server, real results** · 1/1 ok", got["reasoning_content"])

    def test_through_the_service(self):
        svc, engine = service(["Hm.\n" + frame(calc("a", "17*23")), "Good.</think>391", "Fine.</think>Yes."])
        ask = [{"role": "user", "content": "17*23?"}]
        _, evs, _ = run(svc, ask, {"reasoning_effort": "high"})
        run(svc, [*ask, {"role": "assistant", "content": "391", "reasoning_content": joined(evs, "reasoning")}, {"role": "user", "content": "Sure?"}], {"reasoning_effort": "high"})
        first, second = (svc.tok.decode(engine.requests[i][0]) for i in (1, 2))
        self.assertNotIn("🧮", second)
        for text in (first, second):
            self.assertEqual(text.count("<function=" + TOOL_NAME), 1, text[-900:])
            self.assertIn('"value":"391"', text.replace(" ", ""))
