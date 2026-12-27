"""The server's private helper call on the Mistral 5 dialect: its reading at every split, the turns the server writes
around the results, and a whole reply with a scripted engine. No engine, no CUDA."""
from __future__ import annotations

import contextlib
import io
import json
import threading
import unittest

from serve import mini_batch
from serve.engine.mock import MockEngine
from serve.models.mistral5 import _ARGS, _CALL, Mistral5, Mistral5Parser
from serve.prompt import PromptText
from serve.service import Service
from serve.util.text import ByteTokenizer

WIDTHS = (1, 2, 3, 7, 100_000)
HIGH = {"reasoning_effort": "high"}
READ = {"name": "read_file", "description": "Read a file", "parameters": {
    "type": "object", "properties": {"path": {"type": "string"}}, "required": ["path"]}}
CLIENT = '[TOOL_CALLS]read_file[ARGS]{"path": "a.txt"}'


class Tok(ByteTokenizer):
    SPECIALS = ByteTokenizer.SPECIALS + [
        "<s>", "</s>", "[INST]", "[/INST]", "[SYSTEM_PROMPT]", "[/SYSTEM_PROMPT]", "[AVAILABLE_TOOLS]", "[/AVAILABLE_TOOLS]",
        "[TOOL_RESULTS]", "[/TOOL_RESULTS]", "[MODEL_SETTINGS]", "[/MODEL_SETTINGS]", "[THINK]", "[/THINK]", "[TOOL_CALLS]",
        "[ARGS]", "[IMG]"]


def calc(expr):
    return {"id": "a", "tool": "internal_calculate", "expr": expr}


def frame(*calls, name=mini_batch.TOOL_NAME):
    return f"[TOOL_CALLS]{name}[ARGS]" + json.dumps({"calls": list(calls)})


def parse(text, width, *, mini=True, tools=(READ,), items=(), marked=True):
    """Fed as the service feeds it: each control token as one mark."""
    p = Mistral5Parser(tools=list(tools), marked=marked)
    p.mini, p.mini_items = mini, items
    if marked:
        text = text.replace("[TOOL_CALLS]", _CALL).replace("[ARGS]", _ARGS)
    evs = []
    for i in range(0, len(text), width):
        evs += p.feed(text[i:i + width])
    return p, evs + p.finish()


def joined(evs, kind):
    return "".join(e.text or "" for e in evs if e.kind == kind)


class Parser(unittest.TestCase):
    def each(self, text, **kw):
        for marked in (True, False):
            for width in WIDTHS:
                with self.subTest(width=width, marked=marked):
                    yield parse(text, width, marked=marked, **kw)

    def test_a_call_in_the_thinking_runs_and_is_never_shown(self):
        for name in (mini_batch.TOOL_NAME, mini_batch.OLD_TOOL_NAME):
            for p, evs in self.each("[THINK]Checking.\n" + frame(calc('}{"[]'), name=name)):
                self.assertEqual([e.kind for e in evs if e.kind != "reasoning"], ["mini_batch"])
                self.assertEqual(json.loads(evs[-1].text), {"calls": [calc('}{"[]')]})
                self.assertEqual(joined(evs, "reasoning"), "Checking.\n")
                self.assertEqual((p.state, p.mini_from), ("reasoning", "reasoning"))

    def test_a_call_before_the_answer_runs_also_with_no_client_tool(self):
        for tools in ((READ,), ()):
            for p, evs in self.each("[THINK]Done.[/THINK]" + frame(calc("6*7")), tools=tools):
                self.assertEqual([e.kind for e in evs], ["reasoning"] * (len(evs) - 1) + ["mini_batch"])
                self.assertEqual(p.mini_from, "content")

    def test_after_a_client_call_it_is_dropped(self):
        for _, evs in self.each("[THINK]Plan.[/THINK]" + CLIENT + frame(calc("1")) + CLIENT):
            self.assertEqual([e.call.name for e in evs if e.kind == "tool_call"], ["read_file"] * 2)
            self.assertFalse([e for e in evs if e.kind == "mini_batch"])
            self.assertNotIn("internal_", joined(evs, "content"))

    def test_an_items_own_name_is_private_unless_a_client_tool_has_it(self):
        text = '[THINK]x[/THINK][TOOL_CALLS]get_note[ARGS]{"ids": ["a#1"]}'
        for _, evs in self.each(text, items=("internal_get_note",)):
            (ev,) = [e for e in evs if e.kind == "mini_batch"]
            self.assertEqual(json.loads(ev.text), {"calls": [{"id": "n1", "tool": "internal_get_note", "ids": ["a#1"]}]})
        for _, evs in self.each(text, items=("internal_get_note",), tools=({"name": "get_note"},)):
            self.assertEqual([e.call.name for e in evs if e.kind == "tool_call"], ["get_note"])

    def test_a_mention_in_the_thinking_stays_text(self):
        for _, evs in self.each("[THINK]see [TOOL_CALLS]foo[ARGS]{} and [TOOL_CALLS]internal_x here[/THINK]answer"):
            self.assertEqual(joined(evs, "reasoning"), "see [TOOL_CALLS]foo[ARGS]{} and [TOOL_CALLS]internal_x here")
            self.assertEqual(joined(evs, "content"), "answer")

    def test_off_it_is_read_as_before(self):
        for _, evs in self.each("[THINK]a " + frame(calc("1")) + "[/THINK]b", mini=False):
            self.assertEqual(joined(evs, "reasoning"), "a " + frame(calc("1")))
            self.assertFalse([e for e in evs if e.kind == "mini_batch"])

    def test_one_too_long_or_cut_off_is_answered_not_shown(self):
        _, evs = parse("[THINK]Hm. " + frame(calc("1+" * (mini_batch.MAX_BODY // 2) + "1")), 50)
        self.assertEqual([e.text for e in evs if e.kind == "mini_batch"], [None])
        for _, evs in self.each("[THINK]Hm. " + frame(calc("1"))[:-9]):
            self.assertEqual(joined(evs, "reasoning") + joined(evs, "content"), "Hm. ")
            self.assertIsInstance(json.loads(next(e.text for e in evs if e.kind == "mini_batch"))["calls"], str)

    def test_a_think_the_server_wrote_is_not_text_when_written_again(self):
        for text in ("[THINK]more[/THINK]ok", "more[/THINK]ok"):
            for width in WIDTHS:
                p = Mistral5Parser(marked=True)
                p.reopen_thinking()
                evs = [e for i in range(0, len(text), width) for e in p.feed(text[i:i + width])] + p.finish()
                self.assertEqual((joined(evs, "reasoning"), joined(evs, "content")), ("more", "ok"))


class Script(MockEngine):
    """One text a pass, then `</s>`; keeps every prompt it was given."""
    def __init__(self, tok, passes):
        super().__init__(tok, "x", max_context=16384)
        self.passes, self.prompts = list(passes), []

    def generate(self, ids, max_new, sampling, cancel, *a, **kw):
        self.prompts.append(self.tok.decode(ids.ids() if isinstance(ids, PromptText) else list(ids)))
        yield from self.tok.encode(self.passes.pop(0) + "</s>", parse_special=True)[:max_new]
        self.last = {"finish": "stop"}


def reply(passes, tools=None):
    tok, dialect = Tok(), Mistral5()
    engine = Script(tok, passes)
    svc = Service(engine, tok, dialect.template(""), dialect=dialect)
    svc.mini_tools_helper, svc.answer_room = True, 0
    messages = [{"role": "user", "content": "Compute 6*7."}]
    mini = svc.mini_tools_on(None, tools, HIGH)
    ids, thinking, cap = svc.prepare(messages, tools, dict(HIGH), 2048, mini=mini)
    with contextlib.redirect_stdout(io.StringIO()):
        out = list(svc.run(ids, thinking, tools, cap, {}, threading.Event()))
    return engine, [x for kind, x in out if kind == "event"], out[-1][1]


class Reply(unittest.TestCase):
    def test_the_results_follow_the_call_and_the_reply_goes_on(self):
        for lead, before in (("[THINK]Let me check. ", "[/THINK]</s>"), ("[THINK]Checked.[/THINK]", "</s>")):
            with self.subTest(lead):
                engine, evs, _ = reply([lead + frame(calc("6*7")), " It is 42.[/THINK]42"], [READ])
                self.assertIn(mini_batch.TOOL_NAME, engine.prompts[0])
                grown = engine.prompts[1]
                self.assertTrue(grown.startswith(engine.prompts[0] + lead + frame(calc("6*7")) + before + "[TOOL_RESULTS]"), grown[-300:])
                self.assertTrue(grown.endswith("[/TOOL_RESULTS][THINK]"))
                self.assertIn("42", grown[len(engine.prompts[0]) + len(lead + frame(calc("6*7"))):])
                self.assertEqual(joined(evs, "content"), "42")
                self.assertNotIn("internal_", joined(evs, "reasoning"))

    def test_past_the_limit_the_thinking_is_closed(self):
        engine, evs, _ = reply(["[THINK]" + frame(calc("1"))] + [frame(calc("1"))] * mini_batch.MAX_BATCHES + ["done"])
        self.assertTrue(engine.prompts[-1].endswith("[/TOOL_RESULTS][THINK][/THINK]"), engine.prompts[-1][-200:])
        self.assertEqual(joined(evs, "content"), "done")


if __name__ == "__main__":
    unittest.main()
