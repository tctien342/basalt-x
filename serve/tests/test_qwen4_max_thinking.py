"""Qwen4 max effort leaves answer room without extending the HTTP completion cap."""
import threading
import unittest

from serve.api.openai import openai_chunks, openai_collect
from serve.engine.mock import MockEngine
from serve.frontend import openai_to_messages
from serve.models.qwen4 import Qwen4
from serve.prompt import CTX_SLACK, REPLY_KEY, PromptText
from serve.service import Service
from serve.util.text import ByteTokenizer, IM_END


class Tok(ByteTokenizer):
    SPECIALS = ByteTokenizer.SPECIALS + ["<think>", "</think>"]


class BudgetEngine(MockEngine):
    THOUGHT = "Review the facts. " * 16
    ANSWER = "Four."

    def __init__(self, tok, *, takes_text, room, thought=None):
        super().__init__(tok, "x", max_context=4096)
        self.takes_text = takes_text
        self.room = room
        self.thought = self.THOUGHT if thought is None else thought
        self.passes = []
        self.wide = []   # each pass's `think_wide` wire key
        self.soft_stops = 0

    def generate(self, ids, max_new, sampling, cancel, embeddings=None, session=None, stop_soon=None, loop=False):
        if isinstance(ids, PromptText):
            assert ids.n is None  # GENT, not pre-tokenized by the bridge
            prompt = self.tok.encode(ids.text, parse_special=True)
            self.max_context = len(prompt) + CTX_SLACK + self.room
            max_new = ids.settle(len(prompt), max_new, self.max_context)
            yield None  # PT before the first token
        else:
            prompt = list(ids)
        assert len(prompt) + CTX_SLACK + max_new <= self.max_context
        self.passes.append((prompt, max_new, sampling.get(REPLY_KEY)))
        self.wide.append(sampling.get("_think_wide"))
        out = self.ANSWER + IM_END
        if not self.tok.decode(prompt).endswith("</think>"):
            out = self.thought + "</think>" + out
        tokens = self.tok.encode(out, parse_special=True)[:max_new]
        for i, token in enumerate(tokens):
            yield token
            # A soft stop can keep a full window; it must not spend max effort's reserved answer room.
            if (i + 1) % 7 == 0 and stop_soon.is_set():
                self.soft_stops += 1
                return


class Qwen4MaxThinking(unittest.TestCase):
    def generate(self, fields, cap, *, room=None, thought=None, server_effort=None, info=None, looped=False):
        request = {"messages": [{"role": "user", "content": "2+2?"}], **fields}
        tok, dialect = Tok(), Qwen4()
        engine = BudgetEngine(tok, takes_text=room is not None, room=room, thought=thought)
        engine.info = dict(info or {})
        svc = Service(engine, tok, dialect.template(""), dialect=dialect, fit_max_tokens=room is not None)
        if looped:
            svc.request_adapter = lambda: {"loop": True}
        svc.reasoning_effort = server_effort
        messages, tools, kwargs = openai_to_messages(request)
        ids, thinking, total = svc.prepare(messages, tools, kwargs, cap)
        body = openai_collect(openai_chunks(svc, request, ids, thinking, tools, total, threading.Event()))
        return body, engine

    def assert_split(self, body, engine, *, first_cap, thought, answer_cap):
        self.assertEqual(len(engine.passes), 2, "thinking must close and continue into the answer")
        first, second = engine.passes
        self.assertIn("Reasoning effort is set to xhigh.", engine.tok.decode(first[0]))
        self.assertEqual(first[1:], (first_cap, None))
        self.assertEqual(second[1:], (answer_cap, len(first[0])))
        self.assertEqual(second[0], first[0] + engine.tok.encode(thought + "</think>", parse_special=True))
        choice = body["choices"][0]
        self.assertEqual(choice["message"]["reasoning_content"], thought)
        self.assertEqual(choice["message"]["content"], engine.ANSWER)
        self.assertEqual(choice["finish_reason"], "stop")
        self.assertEqual(body["usage"]["completion_tokens"], len(thought) + 7)  # close, 'Four.', EOS

    def test_xhigh_is_the_template_level_and_max_is_the_servers_own(self):
        from serve.service import _MaxThinkingIds, _MaxThinkingText
        tok, dialect = Tok(), Qwen4()
        svc = Service(BudgetEngine(tok, takes_text=False, room=None), tok, dialect.template(""), dialect=dialect)
        for effort, is_max in (("high", False), ("xhigh", False), ("max", True), ("maximum", True)):
            with self.subTest(effort=effort):
                messages, tools, kwargs = openai_to_messages(
                    {"messages": [{"role": "user", "content": "2+2?"}], "reasoning_effort": effort})
                ids, _thinking, _total = svc.prepare(messages, tools, kwargs, 64)
                level = "high" if effort == "high" else "xhigh"
                self.assertIn(f"Reasoning effort is set to {level}.", tok.decode(list(ids)))
                self.assertEqual(isinstance(ids, (_MaxThinkingIds, _MaxThinkingText)), is_max)

    def test_max_with_short_total_keeps_a_complete_answer(self):
        body, engine = self.generate({"reasoning_effort": "max"}, 20)
        self.assert_split(body, engine, first_cap=10, thought=engine.THOUGHT[:10], answer_cap=9)

    def test_max_prompt_text_uses_context_clipped_total_and_preserves_answer_room(self):
        for cap in (1000, None):
            with self.subTest(cap=cap):
                fields = {"chat_template_kwargs": {"reasoning_effort": "maximum"}}
                body, engine = self.generate(fields, cap, room=192)
                self.assert_split(body, engine, first_cap=192, thought=engine.THOUGHT[:96], answer_cap=95)
                self.assertEqual(engine.soft_stops, 0)

    def test_answer_stops_at_total_cap_including_the_inserted_close(self):
        body, engine = self.generate({"reasoning_effort": "max"}, 10)
        self.assertEqual([item[1] for item in engine.passes], [5, 4])
        choice = body["choices"][0]
        self.assertEqual(choice["message"]["content"], "Four")
        self.assertEqual(choice["finish_reason"], "length")
        self.assertEqual(body["usage"]["completion_tokens"], 10)

    def test_explicit_thinking_cap_does_not_replace_total(self):
        body, engine = self.generate({"thinking_budget_tokens": 8}, 100, server_effort="max")
        self.assert_split(body, engine, first_cap=8, thought=engine.THOUGHT[:8], answer_cap=91)

    def test_high_short_request_still_decodes_natural_close_and_answer_in_one_pass(self):
        body, engine = self.generate({"reasoning_effort": "high"}, 20, thought="Adding 2+2.")
        [(prompt, cap, reply)] = engine.passes
        self.assertEqual((cap, reply), (20, None))
        self.assertIn("Reasoning effort is set to high.", engine.tok.decode(prompt))
        choice = body["choices"][0]
        self.assertEqual(choice["message"]["reasoning_content"], "Adding 2+2.")
        self.assertEqual(choice["message"]["content"], engine.ANSWER)
        self.assertEqual(choice["finish_reason"], "stop")
        self.assertEqual(body["usage"]["completion_tokens"], 18)

    def test_think_wide_goes_on_the_thinking_pass_only_without_max_loop(self):
        close = Tok().encode("</think>", parse_special=True)[0]
        for info in ({}, {"loop": 2}):
            with self.subTest(info=info):
                _, engine = self.generate({"reasoning_effort": "max"}, 20, info=info)
                self.assertEqual(engine.wide, [close, None])

    def test_split_max_sends_think_wide_on_every_pass(self):
        close = Tok().encode("</think>", parse_special=True)[0]
        body, engine = self.generate({"reasoning_effort": "max"}, 20, info={"loop": 2, "max_loop": 1})
        self.assertEqual(engine.wide, [close, close])   # the answer part runs split too
        self.assertEqual(body["choices"][0]["message"]["content"], engine.ANSWER)

    def test_split_max_leaves_other_efforts_and_looped_requests_alone(self):
        close = Tok().encode("</think>", parse_special=True)[0]
        _, engine = self.generate({"reasoning_effort": "high"}, 20, thought="Adding 2+2.", info={"loop": 2, "max_loop": 1})
        self.assertEqual(engine.wide, [None])           # not max: no key at all
        _, engine = self.generate({"reasoning_effort": "max"}, 20, info={"loop": 2, "max_loop": 1}, looped=True)
        self.assertEqual(engine.wide, [close, None])    # `:looped` keeps wide K while it thinks

    def test_max_with_explicit_opt_out_still_uses_the_whole_cap(self):
        body, engine = self.generate({"reasoning_effort": "max", "reasoning_budget_tokens": 0}, 20)
        [(_, cap, reply)] = engine.passes
        self.assertEqual((cap, reply), (20, None))
        self.assertEqual(body["choices"][0]["finish_reason"], "length")
