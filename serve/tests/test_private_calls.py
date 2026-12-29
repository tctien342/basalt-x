"""Private calls that a client sends back in the thinking (serve/private_calls.py)."""
import threading
import unittest
from pathlib import Path

from serve import private_calls
from serve.magic_call import Runs
from serve.mini_batch import TOOL_NAME, notice
from serve.models.qwen import Qwen
from serve.prompt import PromptText
from serve.service import Service
from serve.tests.test_thinking_batch import MockEngine, Tok, calc, frame, joined, run, service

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


class WordForWord(unittest.TestCase):
    """The next request begins with all that the engine holds of the reply before, so it reads none of it again."""

    def go(self, *replies, as_text=False):
        tok, dialect = Tok(), Qwen()
        source = (Path(__file__).parents[1] / "chat_template.jinja").read_text()
        engine = MockEngine(tok, [*replies, "Fine.\n</think>\n\nYes."], max_context=65536)
        svc = Service(engine, tok, dialect.template(source), dialect=dialect)
        svc.mini_tools_helper, svc.answer_room = True, 0
        first = [{"role": "user", "content": "17*23?"}]
        if as_text:                 # as a real engine gets it: it counts the tokens, the server only guesses
            ids, thinking, cap = svc.prepare(first, None, {}, 2048, mini=True)
            ids = PromptText(tok, tok.decode(ids))
            evs = [x for kind, x in svc.run(ids, thinking, None, cap, {}, threading.Event()) if kind == "event"]
        else:
            _, evs, _ = run(svc, first, {})
        thought, said = joined(evs, "reasoning"), joined(evs, "content")
        run(svc, [*first, {"role": "assistant", "content": said, "reasoning_content": thought}, {"role": "user", "content": "Sure?"}], {})
        held = tok.decode(list(engine.requests[len(replies) - 1][0])) + replies[-1]
        return held, tok.decode(engine.requests[len(replies)][0]), thought

    def test_a_call_after_the_thinking_and_one_inside_it(self):
        after, inside = "I look.\n</think>\n\n" + frame(calc("a", "17*23")), "So.\n\n" + frame(calc("b", "391+1"))
        for replies in ((after, " 391.\n</think>\n\n391"), (inside, " 392.\n</think>\n\n392"), (after, inside, " both.\n</think>\n\n391, 392")):
            for as_text in (False, True):
              with self.subTest(calls=len(replies) - 1, as_text=as_text):
                held, asked, thought = self.go(*replies, as_text=as_text)
                self.assertTrue(asked.startswith(held + "<|im_end|>\n<|im_start|>user\nSure?"), asked[len(held) - 900:])
                self.assertEqual(asked.count("<think>\nThe result:"), len(replies) - 1)
                self.assertIn("The result:", thought)
                self.assertNotIn("held-", asked)

    def test_answer_text_before_the_call_is_not_said_twice(self):
        _, asked, _ = self.go("Hm.\n</think>\n\nOne moment.\n\n" + frame(calc("a", "17*23")), " 391.\n</think>\n\n391")
        self.assertEqual(asked.count("One moment."), 1)
        self.assertIn('"value":"391"', asked.replace(" ", ""))

    def test_spans_behind_the_mark_move(self):
        m = {"reasoning_content": "held-1", private_calls.HELD: "longer text"}
        self.assertEqual(private_calls.put_back("ab held-1|cd", [(0, 1), (10, 12)], [10], [m], "|"), ("ab longer textcd", [(0, 1), (14, 16)], [14]))


class Clock:
    now = 0.0

    def __call__(self):
        return self.now


class WaitingLine(unittest.TestCase):
    def test_one_line_that_goes_before_the_model_reads_it(self):
        clock = Clock()
        line, said = private_calls.Waiting(clock), []
        for what, until in (("Writing a tool call", 4), ("Running bash: python3 bench.py", 40)):
            while clock.now < until:
                said.append(line.tick(what))
                clock.now += 0.5
        text = "".join(said) + line.over()
        self.assertRegex(text, r"^\n\n⏳ Writing a tool call ·+ Running bash: python3 bench\.py ·+ 30 s ·+\n$")
        kept = private_calls.keep(Runs(), notice(ROWS), BODY, ROWS)
        (m,) = private_calls.restored([{"role": "assistant", "content": "", "reasoning_content": "Hm." + text + kept}], Runs(), False)
        self.assertNotIn("⏳", m["reasoning_content"])
        self.assertTrue(m["reasoning_content"].startswith("Hm.\n\n**🧮 Tools, run by the server"), m["reasoning_content"][:80])

    def test_a_short_wait_says_nothing(self):
        clock = Clock()
        line = private_calls.Waiting(clock)
        self.assertEqual(line.tick("Running a tool"), "")
        clock.now = 0.9
        self.assertEqual((line.tick("Running a tool"), line.over()), ("", ""))

    def test_what_runs(self):
        self.assertEqual(private_calls.running(BODY), "Running calculate: 6*7")
        self.assertEqual(private_calls.running('{"calls":[{"tool":"internal_bash","command":"cat <<E\\n`x`\\nE"},{"tool":"internal_read","path":"a"}]}'), "Running 2 tools: bash, read")
        self.assertEqual(private_calls.running("{"), "Running a tool")
        self.assertNotIn("\n", private_calls.running('{"calls":[{"tool":"internal_bash","command":"a\\nb `c`"}]}'))

    def test_pings_when_the_reader_is_shown_nothing(self):
        clock = Clock()

        def run():
            for _ in range(25):
                clock.now += 1
                yield "ping", None
            return "rows"
        got, it = [], private_calls.told(run(), private_calls.Waiting(clock), "Running a tool", False, 10.0)
        while True:
            try:
                got.append(next(it))
            except StopIteration as over:
                self.assertEqual(over.value, "rows")
                break
        self.assertEqual(got, [("ping", None)] * 2)
