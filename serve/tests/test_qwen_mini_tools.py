"""The private internal_mini_batch helper and max thinking on the Qwen dialect (Flash-Next, `serve/chat_template.jinja`):
the capabilities the dialects declare (`mini_turns`, `max_thinking`), the tool-result turn FN's template writes, and that
Qwen4's turn text is unchanged. No engine, no pack."""
from __future__ import annotations

import json
import threading
import unittest
from pathlib import Path

from serve import frontend, mini_batch
from serve.engine.mock import MockEngine
from serve.frontend import openai_to_messages
from serve.models import Dialect
from serve.models.qwen import Qwen
from serve.models.qwen4 import Qwen4
from serve.prompt import REPLY_KEY
from serve.service import Service, _MaxThinkingIds, _MaxThinkingText
from serve.tests.test_thinking_batch import FakeSandbox, calc, frame, joined
from serve.util.text import ByteTokenizer

TEMPLATE = Path(__file__).resolve().parents[1] / "chat_template.jinja"
WIDTHS = (1, 2, 3, 7, 100_000)


class Tok(ByteTokenizer):
    SPECIALS = ByteTokenizer.SPECIALS + ["<think>", "</think>", "<tool_call>", "</tool_call>"]


def service(scripts, enabled=True, box=None):
    tok, dialect = Tok(), Qwen()
    engine = MockEngine(tok, scripts, max_context=16384)
    svc = Service(engine, tok, frontend.ChatTemplate.from_file(TEMPLATE), dialect=dialect)
    svc.mini_tools_helper, svc.mini_sandbox = enabled, box
    svc.answer_room = 0
    return svc, engine


def run(svc, messages, kwargs, tools=None, cap=2048):
    mini = svc.mini_tools_on(None, tools, kwargs)
    ids, thinking, cap = svc.prepare(messages, tools, kwargs, cap, mini=mini)
    out = list(svc.run(ids, thinking, tools, cap, {}, threading.Event()))
    return ids, [x for kind, x in out if kind == "event"], out[-1][1]


class Capabilities(unittest.TestCase):
    def test_qwen_dialects_have_the_helper_and_max_thinking_others_do_not(self):
        self.assertEqual(Qwen().mini_turns, mini_batch.QWEN_TURNS)
        self.assertEqual(Qwen4().mini_turns, mini_batch.QWEN4_TURNS)
        self.assertTrue(Qwen().max_thinking and Qwen4().max_thinking)
        self.assertIsNone(Dialect.mini_turns)
        self.assertFalse(Dialect.max_thinking)
        from serve.models.gemma4 import Gemma4
        self.assertIsNone(Gemma4().mini_turns)
        self.assertFalse(Gemma4().max_thinking)

    def test_qwen4_turn_text_is_what_it_was(self):
        self.assertEqual(mini_batch.QWEN4_TURNS.open, "<|im_end|>\n<|im_start|>tool\n")
        self.assertEqual(mini_batch.QWEN4_TURNS.close + mini_batch.QWEN4_TURNS.answer,
                         "\n<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n")
        self.assertEqual(Qwen4().reasoning_close, "</think>")

    def test_a_dialect_without_turns_gets_no_helper(self):
        svc, _ = service(["OK"])
        svc.dialect = Dialect()
        self.assertIsNone(svc.dialect.mini_turns)


class Parser(unittest.TestCase):
    def parse(self, text, width, tools=()):
        p = Qwen().parser(True, list(tools), True)
        p.mini = True
        evs = []
        for i in range(0, len(text), width):
            evs += p.feed(text[i:i + width])
        return p, evs + p.finish()

    def test_a_call_in_the_thinking_or_after_it_is_private_at_every_split(self):
        for text, source in (("Checking.\n" + frame(calc("a", "6*7")), "reasoning"),
                             ("Plan.\n</think>\n\n" + frame(calc("a", "6*7")), "content")):
            for width in WIDTHS:
                with self.subTest(width=width, source=source):
                    p, evs = self.parse(text, width)
                    calls = [e for e in evs if e.kind == "mini_batch"]
                    self.assertEqual(len(calls), 1)
                    self.assertEqual(json.loads(calls[0].text), {"calls": [calc("a", "6*7")]})
                    self.assertEqual(p.mini_from, source)
                    self.assertNotIn(mini_batch.TOOL_NAME, joined(evs, "reasoning") + joined(evs, "content"))


    def test_a_text_of_the_working_folder_written_by_its_own_name_stays_as_it_is(self):
        for old, new in (('"a"', "5"), ("true", '{"a": "b\\d"}'), ("[1]", 'x = "\\n"\n  y')):
            text = ("Changing it.\n<tool_call>\n<function=internal_edit>\n<parameter=path>\n/tmp/a.json\n</parameter>\n"
                    f"<parameter=old>\n{old}\n</parameter>\n<parameter=new>\n{new}\n</parameter>\n</function>\n</tool_call>")
            p = Qwen().parser(True, [], True)
            p.mini, p.mini_items = True, ("internal_edit",)
            call = [e for e in p.feed(text) + p.finish() if e.kind == "mini_batch"]
            with self.subTest(old=old):
                self.assertEqual(json.loads(call[0].text), {"calls": [{"id": "n1", "tool": "internal_edit", "path": "/tmp/a.json", "old": old, "new": new}]})
        self.assertNotIn("old", mini_batch.item_fields("own_tool")["properties"])        # another tool's fields are read as before


class Continuation(unittest.TestCase):
    def test_results_extend_the_exact_ids_in_the_template_s_tool_turn(self):
        first = "Checking.\n" + frame(calc("a", "2+3"), calc("b", "a*2"))
        for effort in ("xhigh", "max"):
            with self.subTest(effort=effort):
                svc, engine = service([first, "Verified.\n</think>\n\n10"])
                ids, evs, done = run(svc, [{"role": "user", "content": "compute"}], {"reasoning_effort": effort})
                self.assertEqual(joined(evs, "content"), "10")
                self.assertTrue(joined(evs, "reasoning").rstrip().endswith("Verified."))
                self.assertIn("🧮 Tools** · 2/2 ok", joined(evs, "reasoning"))
                (a, _), (b, sampling) = engine.requests
                expected = a + svc.tok.encode(first, parse_special=True)
                self.assertEqual(b[:len(expected)], expected)
                suffix = svc.tok.decode(b[len(expected):])
                self.assertTrue(suffix.startswith("\n</think>\n\n<|im_end|>\n<|im_start|>user\n<tool_response>\n[{"), suffix)
                self.assertIn('"value":"10"', suffix)
                self.assertTrue(suffix.endswith("\n</tool_response><|im_end|>\n<|im_start|>assistant\n<think>\n"), suffix)
                self.assertEqual(sampling[REPLY_KEY], len(a))
                # only max asks for the wide expert routing; xhigh is the template's own level
                wide = svc.tok.encode("</think>", parse_special=True)
                self.assertEqual(len(wide), 1)
                self.assertEqual(sampling.get("_think_wide"), wide[0] if effort == "max" else None)

    def test_the_template_renders_the_same_turn_from_history(self):
        # the private turn is the text the template itself writes for a call and its result
        template = frontend.ChatTemplate.from_file(TEMPLATE)
        tail = template.render([
            {"role": "user", "content": "q"},
            {"role": "assistant", "content": "", "tool_calls": [
                {"id": "c", "type": "function", "function": {"name": "f", "arguments": {}}}]},
            {"role": "tool", "tool_call_id": "c", "content": "RES"}], add_generation_prompt=True)
        turn = mini_batch.QWEN_TURNS
        self.assertIn(turn.open + "RES" + turn.close, "<|im_end|>\n" + tail.split("</tool_call>", 1)[1])

    def test_a_call_after_the_thinking_resumes_without_a_second_close(self):
        first = "Plan.\n</think>\n\n" + frame(calc("a", "6*7"))
        svc, engine = service([first, "Now I know.\n</think>\n\n42"])
        _, evs, _ = run(svc, [{"role": "user", "content": "Compute."}], {"reasoning_effort": "high"})
        (a, _), (b, sampling) = engine.requests
        suffix = svc.tok.decode(b[len(a) + len(svc.tok.encode(first, parse_special=True)):])
        self.assertTrue(suffix.startswith("<|im_end|>\n<|im_start|>user\n<tool_response>\n"), suffix)
        self.assertEqual(joined(evs, "content").strip(), "42")
        self.assertNotIn("_think_wide", sampling)           # high is not max

    def test_the_ninth_call_is_answered_with_the_thinking_closed_and_the_budget_trailer_counts(self):
        call = "More.\n" + frame(calc("a", "1"))
        svc, engine = service([call] * (mini_batch.MAX_BATCHES + 1) + ["The answer is 1."])
        _, evs, done = run(svc, [{"role": "user", "content": "Loop."}], {"reasoning_effort": "high"}, cap=8192)
        self.assertEqual(len(engine.requests), mini_batch.MAX_BATCHES + 2)
        (a, _), (b, _) = engine.requests[-2], engine.requests[-1]
        self.assertTrue(svc.tok.decode(b[len(a):]).endswith("<|im_start|>assistant\n<think>\n\n</think>\n\n"))
        text = svc.tok.decode(engine.requests[-1][0])
        self.assertIn("budget: 15 of 16 helper calls left in this reply\n</tool_response>", text)
        self.assertEqual(joined(evs, "content"), "The answer is 1.")
        self.assertEqual(done["finish"], "stop")

    def test_python_items_run_in_parallel_in_one_batch(self):
        box = FakeSandbox(stdout="391\n")
        first = "Checking.\n" + frame({"id": "p", "tool": "internal_python", "code": "print(17*23)"},
                                      {"id": "q", "tool": "internal_python", "code": "print(1)"})
        svc, engine = service([first, "Matches.\n</think>\n\n391"], box=box)
        _, evs, _ = run(svc, [{"role": "user", "content": "17*23?"}], {"reasoning_effort": "high"})
        self.assertEqual(sorted(code for code, _ in box.calls), ["print(1)", "print(17*23)"])
        self.assertIn("2 python in parallel", joined(evs, "reasoning"))
        self.assertEqual(joined(evs, "content"), "391")

    def test_a_python_item_over_64_kib_is_refused_not_run(self):
        box = FakeSandbox(stdout="x\n")
        svc, engine = service(["Go.\n" + frame({"id": "p", "tool": "internal_python", "code": "#" * (mini_batch.MAX_CODE + 1)}),
                               "Ok.\n</think>\n\nfine"], box=box)
        run(svc, [{"role": "user", "content": "go"}], {"reasoning_effort": "high"})
        self.assertEqual(box.calls, [])

    def test_the_leading_prompt_is_a_fixed_prefix_and_thinking_off_is_unchanged(self):
        svc, _ = service(["OK"])
        render = lambda msgs, kw: svc.tok.decode(svc.prepare(msgs, None, kw, 512, mini=svc.mini_tools_on(None, None, kw))[0])
        one = [{"role": "system", "content": "Fixed."}, {"role": "user", "content": "First."}]
        two = one + [{"role": "assistant", "content": "One."}, {"role": "user", "content": "Second."}]
        a, b = render(one, {"reasoning_effort": "high"}), render(two, {"reasoning_effort": "high"})
        self.assertEqual(a.split("First.")[0], b.split("First.")[0])
        self.assertEqual(a.count(mini_batch.INSTRUCTIONS) + a.count(mini_batch.INSTRUCTIONS_PYTHON), 1)
        self.assertNotIn(mini_batch.TOOL_NAME, render(one, {"enable_thinking": False}))


class MaxThinking(unittest.TestCase):
    def test_only_max_is_max_thinking_xhigh_stays_the_templates_level(self):
        svc, _ = service(["OK"])
        for effort, is_max in (("low", False), ("medium", False), ("high", False), ("xhigh", False), ("max", True), ("maximum", True)):
            with self.subTest(effort=effort):
                messages, tools, kwargs = openai_to_messages(
                    {"messages": [{"role": "user", "content": "2+2?"}], "reasoning_effort": effort})
                ids, _, _ = svc.prepare(messages, tools, kwargs, 64)
                self.assertEqual(isinstance(ids, (_MaxThinkingIds, _MaxThinkingText)), is_max)
                level = {"low": "low", "medium": "medium"}.get(effort, "xhigh")   # max renders as the template's xhigh
                prompt = svc.tok.decode(list(ids.ids() if hasattr(ids, "ids") else ids))
                self.assertIn(f"Reasoning effort is set to {level}.", prompt) if level != "medium" else None

    def test_thinking_off_is_never_max(self):
        svc, _ = service(["OK"])
        messages, tools, kwargs = openai_to_messages(
            {"messages": [{"role": "user", "content": "2+2?"}], "reasoning_effort": "max", "chat_template_kwargs": {"enable_thinking": False}})
        ids, _, _ = svc.prepare(messages, tools, kwargs, 64)
        self.assertNotIsInstance(ids, (_MaxThinkingIds, _MaxThinkingText))


if __name__ == "__main__":
    unittest.main()
