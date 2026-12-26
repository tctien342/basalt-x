"""What a private tool gives back takes room of the context, not of the client's limit (Service.run, serve/service_think.py)."""
from __future__ import annotations

import json
import tempfile
import threading
import unittest
from pathlib import Path
from unittest import mock

from serve import mini_batch
from serve.api.openai import openai_chunks, openai_collect
from serve.engine.mock import MockEngine
from serve.models.qwen4 import Qwen4
from serve.prompt import CTX_SLACK, PromptText
from serve.service import Service
from serve.service_core import ANSWER_RESERVE_MIN
from serve.tests import test_thinking_batch
from serve.tests.test_thinking_batch import Tok, calc, frame
from serve.util.text import IM_END

CALL = "Look it up.\n" + frame(calc("a", "6*7"))
ANSWER = "Done.</think>\n\nThe answer is 42." + IM_END


def words(n):
    """`n` tokens of thinking that repeat no token and close nothing."""
    return ("abcdefghij klmnopqrs tuvwxyz " * (n // 29 + 1))[:n]


class Passes(MockEngine):
    """One script per pass (a pass its cap cut goes on where only that prompt grew), and the engine's refusal of a prompt
    and cap that pass the context."""

    def __init__(self, tok, scripts, max_context):
        super().__init__(tok, "x", max_context=max_context)
        self.info = {"continuous": 1, "logit_bias": 1, "slot_bias": 1}
        self.todo, self.caps, self.prompts, self.pictures = list(scripts), [], [], []
        self.rest = (None, None)        # the prompt that a cut pass goes on from, and what it had still to write

    def generate(self, ids, max_new, sampling, cancel, embeddings=None, session=None):
        if isinstance(ids, PromptText):                 # the engine tokenizes, and clips the cap where the request lets it
            max_new = ids.settle(len(ids.ids()), max_new, self.max_context)
            ids = ids.ids()
        if len(ids) + max_new + CTX_SLACK > self.max_context:
            raise ValueError(f"context_overflow: {len(ids)} + {max_new} > {self.max_context}")
        self.prompts.append(list(ids))
        self.caps.append(max_new)
        self.pictures.append(embeddings)
        script = self.rest[1] if self.rest[1] and list(ids) == self.rest[0] else self.tok.encode(self.todo.pop(0), parse_special=True)
        out = script[:max_new]
        self.rest = (list(ids) + out, script[max_new:])
        yield from out
        self.last = {"finish": "length" if len(out) == max_new else "stop", "generated": len(out)}


class Room(unittest.TestCase):
    def service(self, scripts, context):
        tok = Tok()
        self.engine = Passes(tok, scripts, context)
        svc = Service(self.engine, tok, Qwen4().template(""), dialect=Qwen4())
        svc.mini_tools_helper = True
        return svc

    def results(self, size, images=()):
        def running(*_args, **_kw):
            yield from ()
            return [{"id": "a", "value": "r" * size, **({"images": list(images)} if images else {})}]
        return mock.patch.object(mini_batch, "running", running)

    def reply(self, scripts, limit, *, context=65536, size=2500, prompt=100, images=(), more=None, emb=None, req=None):
        """(content, finish, tokens written) of a reply whose every private call gives `size` tokens of results."""
        svc = self.service(scripts, context)
        if more is not None:
            svc.more_pictures, svc.embeddings.path = more, emb
        svc.request_ctx.prepared = {"mini": ""}
        ids = svc.tok.encode("p" * prompt)
        with self.results(size, images):
            body = openai_collect(openai_chunks(svc, dict(req or {}), ids, True, [], limit or context - CTX_SLACK - len(ids),
                                                threading.Event()))
        choice = body["choices"][0]
        return choice["message"]["content"].strip(), choice["finish_reason"], body["usage"]["completion_tokens"]

    def test_results_leave_the_clients_limit_alone(self):
        # seen live: a limit of 6,000 and two searches of 2,500 tokens ended "length" with no answer
        content, finish, written = self.reply([words(700) + CALL, words(700) + CALL, words(1500) + ANSWER], 6000)
        self.assertEqual((content, finish), ("The answer is 42.", "stop"))
        self.assertEqual(len(self.engine.prompts), 3)
        self.assertGreater(written, 2900)
        self.assertEqual(self.engine.tok.decode(self.engine.prompts[-1]).count("r" * 2500), 2)     # both went in whole

    def test_thinking_that_never_ends_is_closed_with_the_answers_reserve_left(self):
        # what the calls wrote counts against the thinking's share, not the answer's
        content, finish, written = self.reply([words(700) + CALL, words(700) + CALL, words(9000), "42." + "!" * 9000], 6000)
        self.assertEqual(finish, "length")
        self.assertEqual(written, 6000)
        self.assertTrue(content.startswith("42."))
        self.assertGreaterEqual(len(content), 1500)             # 6,000 // 4
        self.assertLess(len(content), 1600)

    def test_a_context_nearly_full_cuts_the_limit_and_keeps_the_reserve(self):
        # 100 + about 850 written + 2,500 of results: about 1,500 of the context are left for a limit of 6,000
        for context, seen in ((8000, True), (4300, True), (3700, False)):
            with self.subTest(context=context):
                scripts = [words(700) + CALL, words(9000), "42." + "!" * 9000]
                content, finish, _ = self.reply(scripts, min(6000, context - CTX_SLACK - 100), context=context)
                self.assertEqual(finish, "length")
                self.assertTrue(content.startswith("42."), content[:40])
                self.assertGreaterEqual(len(content), ANSWER_RESERVE_MIN - 64)
                last = self.engine.tok.decode(self.engine.prompts[1])
                self.assertEqual("r" * 2500 in last, seen)       # else the error stands in their place
                self.assertEqual("do not fit" in last, not seen)

    def test_an_unset_limit_is_the_rest_of_the_context(self):
        content, finish, _ = self.reply([words(700) + CALL, "Done.</think>" + "!" * 9000], 0, context=9000)
        self.assertEqual(finish, "length")
        held = self.engine.rest[0]                              # all the engine holds at the end
        self.assertEqual(len(held) + CTX_SLACK, 9000)
        self.assertEqual(len(content), len(held) - len(self.engine.prompts[1]) - len("Done.") - 1)

    def test_a_small_limit_still_counts_what_is_written(self):
        call = frame(calc("a", "1"))
        limit = len(Tok().encode(call, parse_special=True)) + 10    # below the reserve: the call is dropped, the reply answers
        content, finish, written = self.reply([call, "x</think>", "42" + "!" * 900], limit)
        self.assertEqual(finish, "length")
        self.assertEqual(written, limit)
        self.assertTrue(content.startswith("42"), content)
        content, finish, written = self.reply(["x</think>" + "!" * 900], 20)       # too small to split: no reserve
        self.assertEqual((finish, written), ("length", 20))

    def test_a_long_call_that_a_budgets_cap_cut_is_dropped_too(self):
        # the opener is of the pass before: the reply goes on before it and answers
        rest = "<function=internal_mini_batch>\n<parameter=calls>\n" + "y" * 9000
        content, finish, _ = self.reply([words(297) + "\n<tool_call>\n", rest, "zzz", "42." + IM_END], 6000,
                                        req={"reasoning_budget_tokens": 300})
        self.assertEqual((content, finish), ("42.", "stop"))
        self.assertTrue(self.engine.tok.decode(self.engine.prompts[-2]).endswith(words(297) + "\n"))   # then the budget closes

    def test_pictures_go_in_only_with_the_results_that_hold_them(self):
        for context, fits in ((8000, True), (2200, False)):
            with self.subTest(context=context), tempfile.TemporaryDirectory() as folder:
                new = Path(folder) / "new.emb"
                old = Path(folder) / "old.emb"
                new.write_bytes(b"x")
                old.write_bytes(b"x")
                content, finish, _ = self.reply([words(700) + CALL, ANSWER], 2000, context=context, size=20, images=[b"p"], emb=old,
                                                more=lambda _old, _new: (new, [7] * 900))
                self.assertEqual((content, finish), ("The answer is 42.", "stop"))
                self.assertEqual([7] * 900 == [t for t in self.engine.prompts[1] if t == 7], fits)
                self.assertEqual(self.engine.pictures, [old, new if fits else old])
                self.assertFalse(new.exists())                  # removed at the reply's end, or at once

    def test_every_api_answers_after_two_searches(self):
        asked = [{"role": "user", "content": "hi"}]
        for path, req in (("/v1/chat/completions", {"messages": asked, "max_tokens": 6000}),
                          ("/v1/messages", {"messages": asked, "max_tokens": 6000, "thinking": {"type": "enabled", "budget_tokens": 5000}}),
                          ("/v1/responses", {"input": "hi", "max_output_tokens": 6000, "reasoning": {"effort": "high"}})):
            for text in (False, True):          # the prompt as ids, and as a text the engine tokenizes
                self.check_api(path, req, text)

    def check_api(self, path, req, text):
        with self.subTest(path=path, text=text), self.results(2500):
            svc = self.service([words(700) + CALL, words(700) + CALL, words(9000), "42." + IM_END], 65536)
            self.engine.takes_text = text
            status, payload = test_thinking_batch.Http().post(svc, path, {"model": svc.model, **req})
            self.assertEqual(status, 200, payload)
            body = json.loads(payload)
            self.assertEqual(len(self.engine.prompts), 4)
            if path.endswith("completions"):
                choice = body["choices"][0]
                said, end = choice["message"]["content"], choice["finish_reason"] == "stop"
            elif path.endswith("messages"):
                said, end = "".join(b.get("text", "") for b in body["content"]), body["stop_reason"] == "end_turn"
            else:
                said = "".join(c.get("text", "") for item in body["output"] if item["type"] == "message" for c in item["content"])
                end = body["status"] == "completed"
            self.assertEqual((said.strip(), end), ("42.", True))
            usage = body["usage"]
            written = usage.get("completion_tokens", usage.get("output_tokens"))
            self.assertTrue(4000 < written <= 4600, written)        # what the model wrote, none of the results


if __name__ == "__main__":
    unittest.main()
