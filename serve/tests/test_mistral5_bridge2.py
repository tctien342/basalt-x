"""The bridge's Mistral 5 defects found by the s1 window (r-gates "list of defects"): the answer room and a call written
after the thinking budget's close, the call opener's ban and its wire key, the engine mark of a context milestone line.
Scripted engines, no GPU (the EMB stale-STOP fix is a native test, src/program/serve/embed_stop_test.cpp)."""
from __future__ import annotations

import http.client
import json
import re
import threading
import unittest

from serve.api.logit_bias import REQUEST_KEY as BIAS_KEY
from serve.engine.mock import MockEngine
from serve.engine.process import ProcessEngine
from serve.handler import serve
from serve.models.mistral5 import Mistral5
from serve.prompt import PromptText
from serve.service import Service
from serve.tests.test_mistral5_features import HIGH, READ, USER, Script, Tok, calc, frame, joined, marked, parse, run, service
from serve.tests.test_notes import store

CAP = 8000
LINE = re.compile(r"\[context: [\d,]+ / [\d,]+ tokens used")
BIG_CALL = "[TOOL_CALLS]engine_mini_batch[ARGS]" + '{"calls": [' + "x" * 3000   # past the call token limit, never closes


def after_close(passes, tools):
    """A 8000-token cap whose thinking runs to the budget, then `passes` (the answer's passes)."""
    svc, engine = service(["word " * 1300, *passes])
    svc.answer_room = "auto"
    _, evs, done, log = run(svc, USER, dict(HIGH), tools=tools, cap=CAP)
    return svc, engine, evs, done, log


class CallAfterTheBudgetClose(unittest.TestCase):
    def test_a_call_that_opens_in_the_answer_runs(self):
        for tools in (None, [READ]):
            with self.subTest(client_tools=bool(tools)):
                _, engine, evs, done, log = after_close(["I will check first. " + frame(calc("a", "6*7")), "The answer is 42."], tools)
                self.assertIn("thinking budget reached", log)
                self.assertIn("called in the answer", log)
                self.assertNotIn("loop guard", log)                  # the first call token is not an overrun of the answer's room
                self.assertEqual(len(engine.requests), 3)
                self.assertEqual(done["finish"], "stop")
                self.assertIn("The answer is 42.", joined(evs, "content"))

    def test_a_call_that_eats_the_answer_room_is_dropped_and_the_reply_still_answers(self):
        for tools in (None, [READ]):
            with self.subTest(client_tools=bool(tools)):
                _, engine, evs, done, log = after_close(["I will check first. " + BIG_CALL, "The answer is 42."], tools)
                self.assertIn("loop guard: the private call ran", log)
                self.assertEqual(done["finish"], "stop")             # not `length` with only the preamble
                self.assertEqual(joined(evs, "content").strip(), "I will check first. The answer is 42.")
                self.assertEqual((engine.requests[-1][1].get(BIAS_KEY) or {}).get(engine.call), -100.0)

    def test_the_reserve_still_drops_a_call_that_opened_in_the_thinking_with_room_to_spare(self):
        svc, _ = service([])
        svc.answer_room = "auto"
        reserve = svc.answer_reserve(CAP)
        self.assertTrue(svc.into_answer_reserve(CAP, CAP - reserve + 1, CAP - 100))        # into the reserve
        self.assertFalse(svc.into_answer_reserve(CAP, CAP - reserve, CAP - 100))
        self.assertFalse(svc.into_answer_reserve(CAP, CAP - reserve - 1, reserve))        # opened in the answer: its first tokens
        self.assertFalse(svc.into_answer_reserve(CAP, CAP - reserve // 2, reserve))       # ... up to half of its room
        self.assertTrue(svc.into_answer_reserve(CAP, CAP - reserve // 2 + 1, reserve))


class OpenerBan(unittest.TestCase):
    def test_the_ban_is_said_and_sent_without_client_tools_only(self):
        for tools in (None, [READ]):
            with self.subTest(client_tools=bool(tools)):
                svc, engine = service(["word " * 200, "The answer is 42."])
                _, evs, done, log = run(svc, USER, dict(HIGH), tools=tools, sampling={"reasoning_budget_tokens": 60})
                self.assertEqual("the private call opener is banned" in log, not tools)
                bias = engine.requests[-1][1].get(BIAS_KEY) or {}
                self.assertEqual(bias.get(engine.call), None if tools else -100.0)

    def test_an_engine_without_logit_bias_is_reported_not_banned(self):
        svc, _ = service(["word " * 200, "The answer is 42."], info={"context": 4096})
        _, _, _, log = run(svc, USER, dict(HIGH), sampling={"reasoning_budget_tokens": 60})
        self.assertIn("the private call opener is NOT banned", log)

    def test_the_ban_reaches_the_engine_line_as_the_real_tokens_id(self):
        # the ids the real tokenizer gives (the model file's: [TOOL_CALLS] 9, [THINK] 34, [/THINK] 35, [ARGS] 32)
        keys = ProcessEngine.sampling_keys({BIAS_KEY: {9: -100.0, 34: -100.0}})
        self.assertIn(" logit_bias=9:-100,34:-100", keys)


class Plain(str):
    """A scripted pass written as ordinary text: the model spelling a control token out instead of writing the token."""


class PlainScript(Script):
    def generate(self, ids, max_new, sampling, cancel, embeddings=None, session=None, **kw):
        if not self.passes or not isinstance(self.passes[0], Plain):
            yield from super().generate(ids, max_new, sampling, cancel, embeddings, session, **kw)
            return
        self.requests.append((ids.ids() if isinstance(ids, PromptText) else list(ids), dict(sampling or {})))
        toks = self.tok.encode(str(self.passes.pop(0)), parse_special=False)
        assert toks.count(self.call) == 0
        yield from toks[:max_new]
        yield self.tok.encode("</s>", parse_special=True)[0]
        self.last = {"finish": "stop", "loop_guard": None}


class PlainTextIsNotACall(unittest.TestCase):
    CALL_TEXT = "[TOOL_CALLS]engine_mini_batch[ARGS]" + '{"calls": [{"id": "a", "tool": "calculate", "expr": "6*7"}]}'

    def test_the_parser_reads_the_tokens_not_the_text_that_spells_them(self):
        for width in (1, 3, 100_000):
            for state_text in ("thinking " + self.CALL_TEXT, "[/THINK]answer " + self.CALL_TEXT):
                with self.subTest(width=width, text=state_text[:12]):
                    p, evs = parse(state_text, width, raw=True)
                    self.assertFalse(any(e.kind in ("mini_batch", "tool_call", "tool_start") for e in evs))
                    self.assertEqual(joined(evs, "reasoning") + joined(evs, "content"),
                                     state_text.replace("[/THINK]", ""))
                    _, evs = parse(state_text, width)                       # the same with the tokens
                    self.assertTrue(any(e.kind == "mini_batch" for e in evs))

    def test_a_plain_text_call_after_the_budget_close_is_the_answers_text(self):
        for tools in (None, [READ]):
            with self.subTest(client_tools=bool(tools)):
                tok, dialect = Tok(), Mistral5()
                engine = PlainScript(tok, ["word " * 200, Plain("I will check. " + self.CALL_TEXT)])
                svc = Service(engine, tok, dialect.template(""), dialect=dialect)
                svc.mini_tools_helper = True
                svc.answer_room = 0
                _, evs, done, log = run(svc, USER, dict(HIGH), tools=tools, sampling={"reasoning_budget_tokens": 60})
                self.assertNotIn("mini batch 1", log)
                self.assertEqual([e.kind for e in evs if e.kind in ("mini_batch", "tool_call")], [])
                self.assertEqual(joined(evs, "content"), "I will check. " + self.CALL_TEXT)
                self.assertEqual(done["finish"], "stop")


class Counting(Script):
    """A text engine: it counts the prompt (one token a byte, a control token one) like the engine would."""
    takes_text = True

    def generate(self, ids, max_new, sampling, cancel, embeddings=None, session=None, **kw):
        if isinstance(ids, PromptText):
            ids.set_counted(len(self.tok.encode(ids.text, parse_special=True)), max_new)
            yield None
            self.marks.append(sampling.get("_mark"))
            ids = ids.ids()
        yield from super().generate(ids, max_new, sampling, cancel, embeddings, session, **kw)


class ContextLineMark(unittest.TestCase):
    CTX = 20000

    def make(self):
        tok, dialect = Tok(), Mistral5()
        engine = Counting(tok, ["ok"], max_context=self.CTX)
        engine.marks = []
        svc = Service(engine, tok, dialect.template(""), dialect=dialect)
        svc.mini_tools_helper = True
        svc.answer_room = 0
        svc.notes = store()
        svc.request_context = lambda: self.CTX
        return svc, engine

    def prepare(self, svc, size):
        messages = [{"role": "user", "content": "q" * size}]
        mini = svc.mini_tools_on(None, None, HIGH)
        return svc.prepare(messages, None, dict(HIGH), 64, mini=mini)

    def test_a_milestone_line_marks_the_generation_prompt_start(self):
        svc, engine = self.make()
        prompt = self.prepare(svc, 100)[0]
        self.assertIsNone(LINE.search(prompt.text))                      # under the first milestone (30%)
        self.assertNotIn("block_mark", svc.request_ctx.prepared)
        prompt = self.prepare(svc, 4500)[0]
        self.assertIsNotNone(LINE.search(prompt.text))
        k0 = prompt.body.rindex("[THINK]")
        mark = svc.request_ctx.prepared["block_mark"]
        self.assertEqual(mark, len(prompt.body[:k0].encode("utf-8")))
        self.assertIn(k0, prompt.cuts)                                   # tokenized afresh there, so the mark is a token boundary
        list(svc.run(prompt, True, None, 64, {}, threading.Event()))
        self.assertEqual(engine.marks, [mark])                           # the engine gets `_mark` for its `mark=`


class NotesEmbedRoute(unittest.TestCase):
    def post(self, svc, body):
        httpd = serve(svc, port=0)
        try:
            c = http.client.HTTPConnection("127.0.0.1", httpd.server_address[1], timeout=30)
            c.request("POST", "/notes/embed", json.dumps(body), {"Content-Type": "application/json"})
            r = c.getresponse()
            return r.status, json.loads(r.read())
        finally:
            httpd.shutdown()
            httpd.server_close()

    def test_an_engine_without_an_embed_command_answers_503_not_a_dropped_connection(self):
        svc, _ = service([])
        svc.notes = store()
        status, body = self.post(svc, {"texts": ["a note"]})
        self.assertEqual(status, 503)
        self.assertIn("no embed command", body["error"]["message"])
        self.assertEqual(body["error"]["type"], "server_error")


if __name__ == "__main__":
    unittest.main()
