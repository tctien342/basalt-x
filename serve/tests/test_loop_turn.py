"""A thinking that goes round in circles: the loop is dropped, a sentence says so and the thinking goes on, once in a reply; then, or without room, it is closed."""
import json
import threading
import unittest
from types import SimpleNamespace

from serve.api.anthropic import anthropic_collect
from serve.api.openai import openai_collect
from serve.engine.process_slots import EngineSlots
from serve.frontend import openai_to_messages
from serve.service_core import REASONING_WRAP_UP
from serve.service_think import AROUND, in_code, without_loop
from serve.tests.test_call_again import WRITE, Again, calc, frame, ok
from serve.tests import test_thinking_templates as templates
from serve.tests.test_qwen4_loop_guard import PassEngine, Tok
from serve.tests.test_tool_jobs import ASK
from serve.util.text import IM_END

START = "The sum of 7 and 8 is asked, so add them. "
ROUND = "Is fifteen 15? "
LOOP = START + ROUND * 20
CUT = (LOOP, "loop_close", (len(ROUND), len(ROUND) * 6))        # the guard saw the last six; the cut finds the rest
REST = "So 15.\n</think>\n\nIt is 15."
RECORD = r"\n\n\*\*🧮 Tools\*\* · the thinking repeated itself, so the repeated part was dropped · [0-9a-f]{12}\n\n"


class Loops(Again):
    def replies(self, *script):
        script = [x if isinstance(x, tuple) else ok(x) for x in script]
        svc = super().replies(*(x[:2] for x in script))
        spans, real = [x[2] if len(x) > 2 else None for x in script], self.engine.generate

        self.caps = []

        def generate(*args, **kw):
            span = spans.pop(0)
            self.caps.append(args[1])
            yield from real(*args, **kw)
            self.engine.last = {**self.engine.last, "loop_span": span}
        self.engine.generate = generate
        return svc

    def body(self, *script, **kw):
        return openai_collect(self.ask("openai", *script, tools=kw.pop("tools", ()), **kw))

    def stays(self, text):
        """What the model goes on from: near the start of the loop (the cut looks at 32 tokens at a time) with one round."""
        self.assertTrue(text.startswith(START[:-32]), text)
        self.assertLessEqual(text.count("fifteen"), 2, text)


class GoesOn(Loops):
    def test_once_and_then_the_answer(self):
        for api in ("openai", "anthropic"):
            for stream in (True, False):
                with self.subTest(api=api, stream=stream):
                    out = self.ask(api, CUT, REST, tools=(), stream=stream)
                    first, second = self.engine_read(0), self.engine_read(1)
                    self.assertTrue(second.startswith(first) and second.endswith("\n\n" + AROUND))
                    self.stays(second[len(first):-len("\n\n" + AROUND)])
                    self.assertEqual(self.counts(), (1, 0, 0))
                    written = len(LOOP) + len("\n\n" + AROUND) + len("So 15.\nIt is 15.")
                    if api == "openai":
                        body = openai_collect(out)
                        (choice,), usage = body["choices"], body["usage"]
                        msg = choice["message"]
                        self.assertEqual((msg["content"], choice["finish_reason"]), ("It is 15.", "stop"))
                        self.assertRegex(msg["reasoning_content"], "^" + LOOP.replace("?", r"\?").strip() + " ?" + RECORD + r"\s*" + AROUND + r"So 15\.")      # what was seen stays
                        self.assertGreaterEqual(usage["completion_tokens"], written)         # and all that was written counts
                        self.assertNotIn("reasoning_wrap_up", usage["completion_tokens_details"])
                    else:
                        msg = anthropic_collect(out)
                        self.assertEqual([b["text"] for b in msg["content"] if b["type"] == "text"], ["It is 15."])
                        self.assertGreaterEqual(msg["usage"]["output_tokens"], written)

    def test_the_limit_counts_what_was_dropped(self):
        self.body(CUT, REST)
        self.assertEqual(self.caps[1], self.caps[0] - len(LOOP) - len("\n\n" + AROUND))

    def test_a_second_loop_closes_the_thinking(self):
        body = self.body(CUT, CUT, "It is 15.")
        second, third = self.engine_read(1), self.engine_read(2)
        self.assertTrue(third.startswith(second) and third.endswith(REASONING_WRAP_UP))
        self.stays(third[len(second):-len(REASONING_WRAP_UP)])
        self.assertEqual((body["choices"][0]["message"]["content"], self.counts()), ("It is 15.", (2, 0, 0)))
        self.assertEqual(body["usage"]["completion_tokens_details"]["reasoning_wrap_up"], "loop")

    def test_without_room_it_is_closed_at_once(self):
        svc = self.replies(CUT, "It is 15.")
        svc.reasoning_budget = lambda *a, **kw: len(LOOP) + 500           # 512 are asked for
        body = self.body(svc=svc)
        self.assertTrue(self.engine_read(1).endswith(REASONING_WRAP_UP))
        self.assertEqual((len(self.engine.requests), body["choices"][0]["message"]["content"]), (2, "It is 15."))
        svc = self.replies(CUT, REST)
        svc.reasoning_budget = lambda *a, **kw: len(LOOP) + 520
        self.body(svc=svc)
        self.assertTrue(self.engine_read(1).endswith(AROUND))
        svc = self.replies(CUT, "It is 15.")                                  # and the answer keeps its room
        svc.answer_room = 4096 - len(LOOP) - 500
        self.body(svc=svc)
        self.assertTrue(self.engine_read(1).endswith("</think>\n\n"))

    def test_answer_now_goes_before_it(self):
        svc = self.replies(CUT, "It is 15.")
        ids, thinks, cap = svc.prepare(ASK, [], {}, 4096, mini=True)
        live = SimpleNamespace(answer_now=threading.Event(), thinking=True, no_steer="not here", state="", id="x")
        for kind, x in svc.run(ids, thinks, [], cap, {}, threading.Event(), live=live):
            if kind == "event" and x.kind == "reasoning" and not live.answer_now.is_set():
                live.answer_now.set()
        self.assertNotIn(AROUND, self.engine_read(1))

    def test_an_engine_that_does_not_say_how_long_the_loop_is(self):
        self.body((LOOP, "loop_close", None), "It is 15.")
        self.assertEqual(self.engine_read(1), self.engine_read(0) + LOOP + "\n</think>\n\n")

    def test_the_console_hears_of_it_where_it_happened(self):
        chunks = self.ask("openai", CUT, REST, tools=(), console=True)
        at = [i for i, c in enumerate(chunks) if "loop_guard" in c]
        self.assertEqual([chunks[i]["loop_guard"] for i in at], ["thinking"])
        before = "".join(c["choices"][0]["delta"].get("reasoning_content") or "" for c in chunks[:at[0]] if c["choices"])
        self.assertEqual(before.strip(), LOOP.strip())

    def test_one_token_again_and_again_on_an_engine_without_the_guard(self):
        svc = self.replies(START + "a" * 400, REST)
        self.engine.info = {}
        self.body(svc=svc)
        text = self.engine_read(1)[len(self.engine_read(0)):]
        self.assertTrue(text.endswith(AROUND) and text.count("a" * 8) == 0, text)

    def test_in_a_code_block_the_block_is_closed_first(self):
        code = "Look at what this prints, line by line and in order:\n```\nfirst line of the output\n"
        self.body((code + "0, " * 200, "loop_close", (3, 300)), REST)
        text = self.engine_read(1)[len(self.engine_read(0)):]
        self.assertTrue(text.endswith("\n```\n\n" + AROUND) and not in_code(text), text)

    def test_a_private_call_before_and_behind_it(self):
        body = self.body("Add.\n</think>\n\n" + frame(calc("a", "7+8")), CUT, "So.\n</think>\n\n" + frame(calc("b", "15*2")), "Fine.\n</think>\n\nIt is 15.")
        self.assertIn('"value":"15"', self.engine_read(1))
        self.assertTrue(self.engine_read(2).startswith(self.engine_read(1)) and self.engine_read(2).endswith(AROUND))
        self.assertIn('"value":"30"', self.engine_read(3))
        self.assertEqual(body["choices"][0]["message"]["content"], "It is 15.")


class Led(templates.Base):
    """With a thinking template: its phase goes on, and its limit counts as the room."""
    def test_a_loop_in_a_phase(self):
        for most, around in ((3000, True), (400, False)):
            with self.subTest(total_cap=most):
                templates.tt.LIBRARY.save("two", {**templates.TWO, "total_cap": most, "cap_grace": 0})
                engine = PassEngine(Tok(), [(LOOP, "loop_close"), ("Then 15.</think>\n\nIt is 15." + IM_END if around else "It is 15." + IM_END, None)])
                engine.max_context, real = 65536, engine.generate

                def generate(*args, **kw):
                    yield from real(*args, **kw)
                    engine.last = {**engine.last, "loop_span": (len(ROUND), len(ROUND) * 6)}
                engine.generate = generate
                svc, _ = self.service(engine=engine)
                text, marks, _ = self.run_one(svc, {"thinking_template": "two"})
                second = engine.tok.decode(engine.passes[1][0])
                self.assertEqual((second.endswith(AROUND), text["content"]), (around, "It is 15."))
                self.assertEqual([m["kind"] for m in marks], ["start", "done"])


class NextTurn(Loops):
    def goes_on(self, *script, tools=(), edit=None):
        svc = self.replies(*script, "Hm.\n</think>\n\nYes.")
        msg = openai_collect(self.ask("openai", tools=tools, svc=svc))["choices"][0]["message"]
        held = self.engine_read(-1) + script[-1] + IM_END
        rows = [*ASK, edit(msg) if edit else msg, *({"role": "tool", "tool_call_id": c["id"], "content": "ok"} for c in msg.get("tool_calls", ()))]
        rows += [] if msg.get("tool_calls") else [{"role": "user", "content": "Nice?"}]
        self.ask("openai", tools=tools, svc=svc, messages=openai_to_messages({"messages": rows})[0])
        return held, self.engine_read(-1)

    def test_nothing_is_read_again_and_the_loop_does_not_come_back(self):
        call = "<tool_call>\n<function=write>\n<parameter=path>\na.html\n</parameter>\n<parameter=text>\nx\n</parameter>\n</function>\n</tool_call>"
        for name, tools, script in (("it went on", (), (CUT, REST)), ("twice", (), (CUT, CUT, "It is 15.")), ("twice, and a private call in the answer", (), (CUT, CUT, frame(calc("a", "7+8")), "It is 15.")), ("behind a call", (), ("Add.\n</think>\n\n" + frame(calc("a", "7+8")), CUT, REST)),
                                    ("a call of the client behind it", (WRITE,), (CUT, "So.\n</think>\n\n" + call))):
            with self.subTest(name):
                held, prompt = self.goes_on(*script, tools=tools)
                self.assertTrue(prompt.startswith(held), f"\n--- held ---\n{held[-900:]}\n--- asked ---\n{prompt[-1500:]}")

    def test_where_the_client_changed_the_thinking_it_stands_as_it_came(self):
        _, prompt = self.goes_on(CUT, REST, edit=lambda m: {**m, "reasoning_content": m["reasoning_content"].replace("The sum", "A sum")})
        self.assertIn("A sum", prompt)
        self.assertIn(AROUND.strip(), prompt)
        self.assertNotIn("🧮", prompt)
        self.assertNotIn("tool call repeated", prompt)


class TheCut(unittest.TestCase):
    def test_it_finds_where_the_loop_began(self):
        ids = [*range(1000), *(i % 7 + 5000 for i in range(700))]
        stay, _ = without_loop(SimpleNamespace(token_bytes=lambda i: b"x"), ids, 7, 70)
        self.assertTrue(1000 - 32 <= stay - 7 <= 1000, stay)
        block = list(range(2000, 4000))                         # a long one: its first copy stays
        stay, _ = without_loop(SimpleNamespace(token_bytes=lambda i: b"x"), [*range(1000), *block, *block, *block], 2000, 6000)
        self.assertTrue(3000 - 32 <= stay <= 3000, stay)

    def test_a_character_stays_whole(self):
        ids = Tok().encode("đ" * 40)
        stay, text = without_loop(Tok(), ids, 3, len(ids))
        self.assertEqual((stay, text), (2, "đ"))

    def test_the_line_of_the_engine(self):
        slots = SimpleNamespace(last={"decode_ms": 0}, _slot_result=EngineSlots._slot_result)
        line = "BDONE 0 19590 stop 5.0 1 2 3 4 5 6 7"
        for more, cause, span in ((" loop_close 16 129", "loop_close", (16, 129)), (" loop_close", "loop_close", None), (" loop_stop", "loop_stop", None), (" think_hold", "think_hold", None)):
            with self.subTest(more=more):
                last = EngineSlots._bdone_last(slots, (line + more).split(), base={"decode_ms": 0})
                self.assertEqual((last["loop_guard"], last["loop_span"]), (cause, span))


if __name__ == "__main__":
    unittest.main()
