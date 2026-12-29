"""The server's private helper call on the Muse Glimmer dialect: its reading at every split, the turns the server writes
around the results against the model's own template, and a whole reply with a scripted engine. No engine, no CUDA."""
from __future__ import annotations

import contextlib
import io
import json
import threading
import unittest
from pathlib import Path

from serve import mini_batch
from serve.engine.mock import MockEngine
from serve.models.museglimmer import FRAMING, MARK, OWN_TOKENS, GlimmerParser, MuseGlimmer
from serve.prompt import PromptText
from serve.service import Service
from serve.util.text import ByteTokenizer

WIDTHS = (1, 2, 3, 7, 100_000)
HIGH = {"reasoning_effort": "high"}
READ = {"name": "read_file", "description": "Read a file", "parameters": {
    "type": "object", "properties": {"path": {"type": "string"}}, "required": ["path"]}}
SOURCE = (Path(__file__).parent / "fixtures/museglimmer_chat_template.jinja").read_text(encoding="utf-8")
THINK = " to=self<|message|>Plan.<|eom|><|start|>assistant"


class Tok(ByteTokenizer):
    SPECIALS = ByteTokenizer.SPECIALS + list(OWN_TOKENS)


def message(name, params, to=None):
    return (f' to={to or name}<|message|><atem:function_calls>\n<atem:invoke name="{name}">\n'
            + "".join(f'<atem:parameter name="{k}">{v if isinstance(v, str) else json.dumps(v)}</atem:parameter>\n' for k, v in params.items())
            + "</atem:invoke>\n</atem:function_calls>")


def calc(expr):
    return {"id": "a", "tool": "internal_calculate", "expr": expr}


def frame(*calls, name=mini_batch.TOOL_NAME, to=None):
    return message(name, {"calls": list(calls)}, to)


CLIENT = message("read_file", {"path": "a.txt"})


def written(text):
    for tag in FRAMING:
        text = text.replace(tag, MARK[tag])
    return text


def parse(text, width, *, mini=True, tools=(READ,), items=(), stream=True):
    p, text, evs = GlimmerParser(tools=list(tools), stream_tools=stream), written(text), []
    p.mini, p.mini_items = mini, items
    for i in range(0, len(text), width):
        evs += p.feed(text[i:i + width])
    return p, evs + p.finish()


def joined(evs, kind):
    return "".join(e.text or "" for e in evs if e.kind == kind)


class Parser(unittest.TestCase):
    def each(self, text, **kw):
        for stream in (True, False):
            for width in WIDTHS:
                with self.subTest(width=width, stream=stream):
                    yield parse(text, width, stream=stream, **kw)

    def test_the_call_runs_at_its_blocks_end_and_is_never_shown(self):
        for tools in ((READ,), ()):
            for to in (None, "tool"):
                if to and not tools:
                    continue                # with no client tool such a message is the answer's text, as before
                for _, evs in self.each(THINK + frame(calc("6*7 </atem:function_calls>"), to=to), tools=tools):
                    self.assertEqual([e.kind for e in evs if e.kind != "reasoning"], ["mini_batch"])
                    self.assertEqual(json.loads(evs[-1].text), {"calls": [calc("6*7 </atem:function_calls>")]})
                    self.assertEqual(joined(evs, "reasoning"), "Plan.")

    def test_after_a_client_call_it_is_dropped(self):
        for _, evs in self.each(THINK + CLIENT + "<|eom|><|start|>assistant" + frame(calc("1")) + "<|eom|><|start|>assistant" + CLIENT):
            self.assertEqual([e.call.name for e in evs if e.kind == "tool_call"], ["read_file"] * 2)
            self.assertFalse([e for e in evs if e.kind in ("mini_batch", "content")])

    def test_an_items_own_name_is_private_unless_a_client_tool_has_it(self):
        text = THINK + message("get_note", {"ids": ["a#1"]})
        for _, evs in self.each(text, items=("internal_get_note",)):
            (ev,) = [e for e in evs if e.kind == "mini_batch"]
            self.assertEqual(json.loads(ev.text), {"calls": [{"id": "n1", "tool": "internal_get_note", "ids": ["a#1"]}]})
        for _, evs in self.each(text, items=("internal_get_note",), tools=({"name": "get_note"},)):
            self.assertEqual([e.call.name for e in evs if e.kind == "tool_call"], ["get_note"])

    def test_off_it_is_a_call_like_any_other(self):
        for _, evs in self.each(THINK + frame(calc("1")), mini=False):
            self.assertFalse([e for e in evs if e.kind == "mini_batch"])

    def test_one_too_long_or_cut_off_is_answered_not_shown(self):
        _, evs = parse(THINK + frame(calc("1+" * (mini_batch.MAX_BODY // 2) + "1")), 50)
        self.assertEqual([e.text for e in evs if e.kind == "mini_batch"], [None])
        for end in ("", "<|eom|>", "<|eot|>"):
            for _, evs in self.each(THINK + frame(calc("1"))[:-60] + end):
                self.assertEqual(joined(evs, "content"), "")
                self.assertEqual(sum(e.kind == "mini_batch" for e in evs), 1)


class Script(MockEngine):
    """One text a pass, then `<|eot|>`; keeps every prompt it was given."""
    def __init__(self, tok, passes):
        super().__init__(tok, "x", max_context=65536)
        self.passes, self.prompts = list(passes), []

    def generate(self, ids, max_new, sampling, cancel, *a, **kw):
        self.prompts.append(self.tok.decode(ids.ids() if isinstance(ids, PromptText) else list(ids)))
        yield from self.tok.encode(self.passes.pop(0) + "<|eot|>", parse_special=True)[:max_new]
        self.last = {"finish": "stop"}


def reply(passes, tools=None):
    tok, dialect = Tok(), MuseGlimmer()
    engine = Script(tok, passes)
    svc = Service(engine, tok, dialect.template(SOURCE), dialect=dialect)
    svc.mini_tools_helper, svc.answer_room = True, 0
    mini = svc.mini_tools_on(None, tools, HIGH)
    ids, thinking, cap = svc.prepare([{"role": "user", "content": "Compute 6*7."}], tools, dict(HIGH), 16384, mini=mini)
    with contextlib.redirect_stdout(io.StringIO()):
        out = list(svc.run(ids, thinking, tools, cap, {}, threading.Event()))
    return engine, [x for kind, x in out if kind == "event"]


class Reply(unittest.TestCase):
    def test_the_results_follow_as_the_template_writes_them(self):
        call = THINK + frame(calc("6*7"))
        engine, evs = reply([call, " to=self<|message|>It is 42.<|eom|><|start|>assistant to=user<|message|>42"], [READ])
        first, grown = engine.prompts
        self.assertTrue(grown.startswith(first + call + "<|eot|><|start|>tool internal_mini_batch<|message|>"), grown[-400:])
        result = grown.split('<tool_output name="internal_mini_batch">\n')[1].split("\n</tool_output>")[0]
        self.assertIn("42", result)
        self.assertEqual(joined(evs, "content"), "42")
        self.assertNotIn("internal_", joined(evs, "reasoning"))
        written_by_template = MuseGlimmer().template(SOURCE).render(
            [{"role": "user", "content": "U"}, {"role": "assistant", "content": "", "tool_calls": [{"function": {
                "name": "internal_mini_batch", "arguments": {"calls": [calc("6*7")]}}}]}, {"role": "tool", "content": result}])
        self.assertTrue(written_by_template.endswith(grown[len(first + THINK):].split("<|message|>", 1)[1]), written_by_template[-500:])

    def test_past_the_limit_a_further_call_is_not_run(self):
        engine, evs = reply([THINK + frame(calc("1"))] * (mini_batch.MAX_BATCHES + 1) + [" to=user<|message|>done"])
        self.assertEqual(len(engine.prompts), mini_batch.MAX_BATCHES + 2)
        self.assertEqual(joined(evs, "content"), "done")


if __name__ == "__main__":
    unittest.main()
