"""The bridge's private features on the Mistral 5 dialect: the generation prompt's [THINK], the effort map and max thinking,
the private engine_mini_batch helper (Mistral5Parser's "mini" state, the result turns, the call limit), the context
milestone line and the loop guard's markers, the opener ban after a server close, and the reasoning channels of Chat and
Responses. Qwen4's and Flash-Next's prompts are pinned byte for byte against what they were before the dialect
attributes (fixtures/qwen_mini_prompts.json). No engine, no CUDA."""
from __future__ import annotations

import contextlib
import http.client
import io
import json
import re
import threading
import unittest
from pathlib import Path

from serve import mini_batch
from serve.api.logit_bias import REQUEST_KEY as BIAS_KEY
from serve.engine.mock import MockEngine
from serve.frontend import ChatTemplate, effort_kwargs, openai_to_messages
from serve.handler import serve
from serve.models import Dialect
from serve.models.mistral5 import ARGS, ARGS_MARK, CALL, CALL_MARK, Mistral5, Mistral5Parser
from serve.prompt import PromptText
from serve.service import Service
from serve.util.text import ByteTokenizer

ROOT = Path(__file__).resolve().parents[1]
FIXTURE = ROOT / "tests/fixtures/qwen_mini_prompts.json"
WIDTHS = (1, 2, 3, 7, 100_000)
HIGH = {"reasoning_effort": "high"}
CONTROLS = ["<s>", "</s>", "[INST]", "[/INST]", "[SYSTEM_PROMPT]", "[/SYSTEM_PROMPT]", "[AVAILABLE_TOOLS]",
            "[/AVAILABLE_TOOLS]", "[TOOL_RESULTS]", "[/TOOL_RESULTS]", "[MODEL_SETTINGS]", "[/MODEL_SETTINGS]", "[THINK]",
            "[/THINK]", "[TOOL_CALLS]", "[ARGS]", "[IMG]"]


class Tok(ByteTokenizer):
    SPECIALS = ByteTokenizer.SPECIALS + CONTROLS


def calc(name, expr):
    return {"id": name, "tool": "calculate", "expr": expr}


def frame(*calls):
    """A private call as the model writes it: the name, [ARGS], the JSON object (the turn ends after it)."""
    return "[TOOL_CALLS]engine_mini_batch[ARGS]" + json.dumps({"calls": list(calls)})


CLIENT = '[TOOL_CALLS]read_file[ARGS]{"path": "fixture.txt"}'
READ = {"name": "read_file", "description": "Read a file", "parameters": {
    "type": "object", "properties": {"path": {"type": "string"}}, "required": ["path"]}}


def marked(text):
    """The reply text as the Detokenizer hands it to the parser: the call's two control tokens as their marks."""
    return text.replace(CALL, CALL_MARK).replace(ARGS, ARGS_MARK)


def parse(text, width, *, mini=True, thinking=True, tools=(READ,), items=(), raw=False):
    """`raw`: the text is ordinary text that spells the tokens, not the tokens."""
    p = Mistral5Parser(thinking=thinking, tools=list(tools), stream_tools=True)
    p.mini, p.mini_items = mini, tuple(items)
    text = text if raw else marked(text)
    evs = []
    for i in range(0, len(text), width):
        evs += p.feed(text[i:i + width])
    return p, evs + p.finish()


def joined(evs, kind):
    return "".join(e.text or "" for e in evs if e.kind == kind)


class Script(MockEngine):
    """Scripted passes: each text is one pass, ended by `</s>`. Honours the pass cap and a -100 ban on [TOOL_CALLS]
    (a banned opener makes the model answer in text instead), and records every prompt and its sampling."""

    def __init__(self, tok, passes, **kw):
        super().__init__(tok, "x", max_context=kw.pop("max_context", 16384))
        self.passes, self.seen = list(passes), []
        (self.call,) = tok.encode("[TOOL_CALLS]", parse_special=True)
        self.info = kw.pop("info", {})

    def generate(self, ids, max_new, sampling, cancel, embeddings=None, session=None, **kw):
        sampling = dict(sampling or {})
        ids = ids.ids() if isinstance(ids, PromptText) else list(ids)
        self.requests.append((ids, sampling))
        one = self.passes.pop(0) if self.passes else "Fine."
        text, cause = one if isinstance(one, tuple) else (one, None)
        if (sampling.get(BIAS_KEY) or {}).get(self.call, 0) <= -100 and text.startswith("[TOOL_CALLS]"):
            text, cause = "The answer is 42.", None
        toks = self.tok.encode(text, parse_special=True)
        out = toks[:max_new]
        yield from out
        if len(out) == len(toks):
            yield self.tok.encode("</s>", parse_special=True)[0]
        self.last = {"finish": "length" if len(out) < len(toks) else "stop", "loop_guard": cause}


def service(passes=(), tools_note=False, **kw):
    tok, dialect = Tok(), Mistral5()
    engine = Script(tok, passes, **{k: kw.pop(k) for k in ("info", "max_context") if k in kw})
    svc = Service(engine, tok, dialect.template(""), dialect=dialect, **kw)
    svc.mini_tools_helper = True
    svc.answer_room = 0
    return svc, engine


def run(svc, messages, kwargs, tools=None, cap=2048, sampling=None):
    mini = svc.mini_tools_on(None, tools, kwargs)
    ids, thinking, cap = svc.prepare(messages, tools, kwargs, cap, mini=mini)
    log = io.StringIO()
    with contextlib.redirect_stdout(log):
        out = list(svc.run(ids, thinking, tools, cap, dict(sampling or {}), threading.Event()))
    return ids, [x for kind, x in out if kind == "event"], out[-1][1], log.getvalue()


def text_of(ids):
    return ids.text if isinstance(ids, PromptText) else Tok().decode(list(ids))


USER = [{"role": "user", "content": "Compute 6*7."}]


# ------------------------------------------------------------------------------------------------ Qwen unchanged
def qwen_prompts() -> dict:
    """What the private features write for Qwen4 and Flash-Next: the prompt of a conversation with a client tool, the
    helper's instructions and tool, and the ids appended after a private call (every Turns variant)."""
    from serve.models.qwen import Qwen
    from serve.models.qwen4 import Qwen4
    from serve.tests.test_thinking_batch import Tok as QTok

    out = {}
    messages = [{"role": "system", "content": "Be brief."}, {"role": "user", "content": "Read it."},
                {"role": "assistant", "content": "", "reasoning_content": "Plan.", "tool_calls": [
                    {"id": "c", "type": "function", "function": {"name": "read_file", "arguments": {"path": "a.txt"}}}]},
                {"role": "tool", "tool_call_id": "c", "content": "RES"}, {"role": "user", "content": "Now 6*7?"}]
    for name, dialect, template in (
            ("qwen4", Qwen4(), Qwen4().template("")),
            ("flash", Qwen(), ChatTemplate.from_file(ROOT / "chat_template.jinja"))):
        tok = QTok()
        svc = Service(MockEngine(tok, "x", max_context=16384), tok, template, dialect=dialect)
        svc.mini_tools_helper = True
        for effort in ("high", "max"):
            kw = {"reasoning_effort": effort}
            ids, thinking, _ = svc.prepare(messages, [READ], kw, 512, mini=svc.mini_tools_on(None, [READ], kw))
            out[f"{name}/prompt/{effort}"] = tok.decode(list(ids.ids() if hasattr(ids, "ids") else ids))
        results = [{"id": "a", "value": "42"}]
        for reasoning in (True, False):
            for final in (True, False):
                got = mini_batch.result_ids(tok, results, reasoning, final, 5, dialect.mini_turns, dialect.reasoning_close)
                out[f"{name}/result/{reasoning}/{final}"] = tok.decode(got)
        out[f"{name}/helper"] = mini_batch.helper(True, True, 20000)[0]
    return out


class QwenUnchanged(unittest.TestCase):
    def test_qwen4_and_flash_prompts_and_result_turns_are_byte_identical(self):
        want = json.loads(FIXTURE.read_text(encoding="utf-8"))
        got = qwen_prompts()
        self.assertEqual(sorted(got), sorted(want))
        for key in want:
            with self.subTest(key):
                self.assertEqual(got[key], want[key])

    def test_the_dialect_attributes_keep_qwens_values(self):
        from serve.models.qwen import Qwen
        from serve.models.qwen4 import Qwen4
        from serve.util.text import IM_END
        for dialect in (Qwen(), Qwen4()):
            self.assertEqual(dialect.call_open, "<tool_call>")
            self.assertEqual(dialect.mini_form, "the normal tool-call format")
            self.assertEqual(dialect.retry_turn, (IM_END + "\n<|im_start|>user\n",
                                                  IM_END + "\n<|im_start|>assistant\n<think>\n\n</think>\n\n"))
        self.assertTrue(Qwen4.loop_guard)
        self.assertFalse(Qwen.loop_guard)                    # the guard's gate was Qwen4's name, not Flash-Next's
        self.assertFalse(Dialect.loop_guard)


# ------------------------------------------------------------------------------------------------ the prompt
class Prompt(unittest.TestCase):
    def test_a_reply_opens_with_the_forced_think_unless_the_last_turn_is_the_models(self):
        t = Mistral5().template("")
        for messages in (USER, USER + [{"role": "assistant", "content": "a"}, {"role": "tool", "content": "r"}]):
            self.assertTrue(t.render(messages).endswith("[THINK]"))
        self.assertFalse(t.render(USER + [{"role": "assistant", "content": "a"}]).endswith("[THINK]"))
        self.assertFalse(t.render(USER, add_generation_prompt=False).endswith("[THINK]"))
        self.assertTrue(Mistral5.gen_prompt == "[THINK]" and Mistral5().reasoning_close == "[/THINK]")

    def test_the_efforts_map_to_low_high_max(self):
        svc, _ = service()
        want = {"none": "low", "minimal": "low", "low": "low", "medium": "high", "high": "high", "xhigh": "max", "max": "max"}
        for spelling, level in want.items():
            with self.subTest(spelling):
                kwargs = svc.thinking_kwargs(effort_kwargs(spelling))
                prompt = svc.render_text(USER, None, kwargs)[0]
                self.assertIn(f'"reasoning_effort": "{level}"', prompt)
                self.assertTrue(prompt.endswith("[THINK]"))      # thinking off still thinks: the model has no switch

    def test_only_max_and_xhigh_are_max_thinking(self):
        from serve.service_core import _MaxThinkingIds, _MaxThinkingText
        svc, _ = service()
        for effort, is_max in (("low", False), ("medium", False), ("high", False), ("xhigh", True), ("max", True)):
            with self.subTest(effort=effort):
                messages, tools, kwargs = openai_to_messages({"messages": USER, "reasoning_effort": effort})
                ids, _, _ = svc.prepare(messages, tools, kwargs, 64)
                self.assertEqual(isinstance(ids, (_MaxThinkingIds, _MaxThinkingText)), is_max)

    def test_the_helper_prompt_leads_with_its_instructions_and_names_the_call_format(self):
        svc, _ = service()
        ids, _, _ = svc.prepare(USER, [READ], dict(HIGH), 512, mini=svc.mini_tools_on(None, [READ], HIGH))
        text = text_of(ids)
        self.assertIn("[AVAILABLE_TOOLS]", text)
        self.assertIn("[TOOL_CALLS]engine_mini_batch[ARGS] then the JSON arguments", text)
        self.assertNotIn("normal tool-call format (", mini_batch.helper(False)[0])
        self.assertTrue(text.endswith("[THINK]"))
        names = [t["function"]["name"] for t in json.loads(text.split("[AVAILABLE_TOOLS]")[1].split("[/AVAILABLE_TOOLS]")[0])]
        self.assertEqual(names, ["read_file", mini_batch.TOOL_NAME])


class Milestones(unittest.TestCase):
    CTX = 20000
    LINE = re.compile(r"\[context: [\d,]+ / [\d,]+ tokens used[^\]]*\]")

    def make(self):
        from serve.tests.test_notes import store
        svc, engine = service(max_context=self.CTX)
        svc.notes = store()
        svc.request_context = lambda: self.CTX
        return svc, engine

    def prep(self, svc, messages):
        return svc.prepare(messages, None, dict(HIGH), 64, mini=svc.mini_tools_on(None, None, HIGH))[0]

    def test_the_line_goes_after_the_forced_think_and_nothing_follows_but_its_newline(self):
        base = len(Tok().encode(re.sub(self.LINE.pattern + "\n", "", text_of(self.prep(self.make()[0], [*USER, {
            "role": "assistant", "content": "a"}, {"role": "user", "content": ""}]))), parse_special=True))
        messages = [*USER, {"role": "assistant", "content": "a"},
                    {"role": "user", "content": "x" * (self.CTX * 65 // 100 - base)}]
        svc, _ = self.make()
        text = text_of(self.prep(svc, messages))
        lines = self.LINE.findall(text)
        self.assertEqual(len(lines), 1, text[-200:])
        self.assertTrue(re.search(r"\[THINK\]" + re.escape(lines[0]) + r"\n$", text), text[-200:])
        self.assertIn("65%", lines[0])
        again, _ = self.make()
        self.assertEqual(self.LINE.findall(text_of(self.prep(again, USER))), [])       # a short prompt: no line


# ------------------------------------------------------------------------------------------------ the parser
class Parser(unittest.TestCase):
    def test_a_call_in_the_thinking_is_private_at_every_split(self):
        text = "Checking.\n" + frame(calc("a", "6*7"))
        for width in WIDTHS:
            with self.subTest(width=width):
                p, evs = parse(text, width)
                self.assertEqual([e.kind for e in evs if e.kind != "reasoning"], ["mini_batch"])
                self.assertEqual(json.loads(next(e.text for e in evs if e.kind == "mini_batch")), {"calls": [calc("a", "6*7")]})
                self.assertEqual(joined(evs, "reasoning"), "Checking.\n")
                self.assertEqual((p.state, p.mini_from), ("reasoning", "reasoning"))

    def test_the_event_comes_when_the_json_closes_not_at_the_turns_end(self):
        p = Mistral5Parser(thinking=True)
        p.mini = True
        evs = p.feed(marked("Hm. " + frame(calc("a", '}{"[]'))))
        self.assertEqual(sum(e.kind == "mini_batch" for e in evs), 1)       # braces inside a string do not close it
        self.assertEqual(json.loads(evs[-1].text)["calls"][0]["expr"], '}{"[]')

    def test_two_way_split_sweep_in_the_thinking_after_it_and_after_a_preamble(self):
        for text, runs in (("Thinking.\n" + frame(calc("a", "6*7")), True),
                           ("Done.[/THINK]" + frame(calc("a", "6*7")), True),
                           ("Done.[/THINK]\n\nRedoing it properly:\n" + frame(calc("a", "6*7")), True),
                           ("Done.[/THINK]" + frame(calc("a", "6*7"))[:-6], False)):   # cut inside the JSON
            for split in range(len(text) + 1):
                p = Mistral5Parser(thinking=True, tools=[])
                p.mini = True
                text = marked(text)
                evs = p.feed(text[:split]) + p.feed(text[split:], final=True) + p.finish()
                batches = [e for e in evs if e.kind == "mini_batch"]
                self.assertEqual(len(batches), 1, (text, split))               # the turn's end runs what is whole or not
                self.assertEqual(json.loads(batches[0].text).get("calls") == [calc("a", "6*7")], runs, (text, split))
                self.assertFalse(any(e.kind.startswith("tool_") for e in evs), split)
                self.assertNotIn(mini_batch.TOOL_NAME, joined(evs, "reasoning") + joined(evs, "content"), (text, split))

    def test_a_private_call_after_a_client_call_is_dropped_unrun(self):
        text = "Plan.[/THINK]Visible answer\n" + CLIENT + frame(calc("x", "777")) + "OK"
        for width in WIDTHS:
            with self.subTest(width=width):
                p, evs = parse(text, width)
                self.assertFalse(any(e.kind == "mini_batch" for e in evs))
                self.assertEqual([e.call.name for e in evs if e.kind == "tool_call"], ["read_file"])
                self.assertEqual(joined(evs, "content").replace("\n", ""), "Visible answerOK")
                self.assertNotIn(mini_batch.TOOL_NAME, joined(evs, "content"))

    def test_an_item_name_is_the_private_call_unless_a_client_tool_has_it(self):
        text = '[/THINK][TOOL_CALLS]get_note[ARGS]{"ids": ["a#1"]}'
        for width in WIDTHS:
            with self.subTest(width=width):
                p, evs = parse(text, width, items=("get_note",))
                (ev,) = [e for e in evs if e.kind == "mini_batch"]
                self.assertEqual(ev.call.name, "get_note")
                self.assertEqual(json.loads(ev.text), {"calls": [{"id": "n1", "tool": "get_note", "ids": ["a#1"]}]})
                _, evs = parse(text, width, items=("get_note",), tools=({"name": "get_note"},))
                self.assertEqual([e.call.name for e in evs if e.kind == "tool_call"], ["get_note"])

    def test_a_long_call_is_answered_and_an_unfinished_one_never_leaks(self):
        _, evs = parse("Hm.\n" + frame(calc("a", "1+" * (mini_batch.MAX_BODY // 2 + 500) + "1")), 50)
        self.assertEqual([e.text for e in evs if e.kind == "mini_batch"], [None])
        p, evs = parse("Hm.\n" + frame(calc("a", "1"))[:-9], 5)
        self.assertEqual(joined(evs, "reasoning"), "Hm.\n")
        self.assertFalse(any(e.kind == "content" for e in evs))
        _, evs = parse("Hm.[/THINK]A mention of [TOOL_CALLS]x in the answer.", 1, raw=True)
        self.assertEqual(joined(evs, "reasoning"), "Hm.")

    def test_a_mention_in_the_thinking_and_calls_with_the_helper_off_are_as_before(self):
        for width in WIDTHS:
            with self.subTest(width=width):
                _, evs = parse("see [TOOL_CALLS]foo[ARGS]{} here[/THINK]answer", width, raw=True)
                self.assertEqual(joined(evs, "reasoning"), "see [TOOL_CALLS]foo[ARGS]{} here")
                self.assertEqual(joined(evs, "content"), "answer")
                _, evs = parse("[/THINK]" + frame(calc("a", "1")), width, mini=False)
                self.assertEqual([e.call.name for e in evs if e.kind == "tool_call"], [mini_batch.TOOL_NAME])

    def test_the_prompts_think_is_not_text_and_a_written_one_is_dropped(self):
        for width in WIDTHS:
            _, evs = parse("[THINK]abc[/THINK]def", width)
            self.assertEqual((joined(evs, "reasoning"), joined(evs, "content")), ("abc", "def"))
            _, evs = parse("abc[/THINK]def", width)
            self.assertEqual((joined(evs, "reasoning"), joined(evs, "content")), ("abc", "def"))
        self.assertEqual(Mistral5Parser(thinking=False).state, "content")

    def test_reopening_after_a_batch_thinks_again_or_answers_with_calls_dropped(self):
        p = Mistral5Parser(thinking=True)
        p.mini = True
        p.feed(marked("a" + frame(calc("a", "1"))))
        p.reopen_thinking()
        self.assertEqual((p.state, p.mini_ok), ("reasoning", True))
        p.reopen_answer()
        self.assertEqual((p.state, p.mini_ok), ("content", False))
        evs = p.feed(marked(frame(calc("b", "2")) + "Fin")) + p.finish()
        self.assertFalse(any(e.kind == "mini_batch" for e in evs))
        self.assertEqual(joined(evs, "content"), "Fin")


# ------------------------------------------------------------------------------------------------ the service
def suffix(svc, engine, first_pass, nth=1):
    """The ids the second pass's prompt adds after the first pass's own tokens."""
    (a, _), (b, _) = engine.requests[nth - 1], engine.requests[nth]
    return svc.tok.decode(b[len(a) + len(svc.tok.encode(first_pass, parse_special=True)):])


class Service_(unittest.TestCase):
    def test_a_call_in_the_thinking_runs_and_its_results_reopen_the_thinking(self):
        first = "Plan.\n" + frame(calc("a", "6*7"))
        svc, engine = service([first, "It is 42.[/THINK]The answer is 42."])
        _, evs, done, log = run(svc, USER, dict(HIGH))
        self.assertEqual(suffix(svc, engine, first),
                         '[/THINK]</s>[TOOL_RESULTS][{"id":"a","value":"42"}]\nbudget: 7 of 8 helper calls left in this reply'
                         "[/TOOL_RESULTS][THINK]")
        self.assertEqual(joined(evs, "content"), "The answer is 42.")
        self.assertIn("42", joined(evs, "reasoning"))
        self.assertNotIn(mini_batch.TOOL_NAME, joined(evs, "reasoning") + joined(evs, "content"))
        self.assertIn("mini batch 1: 1/1 items", log)
        self.assertEqual(done["finish"], "stop")

    def test_a_call_after_the_thinking_resumes_without_a_second_close(self):
        first = "Plan.[/THINK]" + frame(calc("a", "6*7"))
        svc, engine = service([first, "Now I know.[/THINK]42"])
        _, evs, _, _ = run(svc, USER, dict(HIGH))
        self.assertTrue(suffix(svc, engine, first).startswith("</s>[TOOL_RESULTS]"), suffix(svc, engine, first))
        self.assertEqual(joined(evs, "content").strip(), "42")
        self.assertNotIn("_think_wide", engine.requests[1][1])          # high is not max

    def test_the_ninth_call_is_answered_with_the_thinking_closed(self):
        call = "More.\n" + frame(calc("a", "1"))
        svc, engine = service([call] * (mini_batch.MAX_BATCHES + 1) + ["The answer is 1."])
        _, evs, done, _ = run(svc, USER, dict(HIGH), cap=8192)
        (a, _), (b, _) = engine.requests[-2], engine.requests[-1]
        self.assertTrue(svc.tok.decode(b[len(a):]).endswith("[/TOOL_RESULTS][THINK]\n\n[/THINK]"))
        self.assertEqual(joined(evs, "content"), "The answer is 1.")
        self.assertEqual(done["finish"], "stop")

    def test_max_effort_sends_the_wide_k_close_token_and_the_guard_its_markers(self):
        svc, engine = service(["Think.[/THINK]Done."], info={"continuous": 1})
        run(svc, USER, {"reasoning_effort": "max"})
        close, call = (svc.tok.encode(x, parse_special=True)[0] for x in ("[/THINK]", "[TOOL_CALLS]"))
        sampling = engine.requests[0][1]
        self.assertEqual(sampling["_think_wide"], close)
        self.assertEqual(tuple(sampling["_loop_guard_wire"][2:]), (close, call))
        self.assertEqual(sampling["_loop_guard_wire"][1], 1)            # the pass starts in the thinking
        svc, engine = service(["Think.[/THINK]Done."])                    # a solo engine: no guard wire
        run(svc, USER, dict(HIGH))
        self.assertNotIn("_loop_guard_wire", engine.requests[0][1])

    def test_a_call_too_long_is_dropped_and_the_reply_goes_on_without_calls(self):
        long = "[TOOL_CALLS]engine_mini_batch[ARGS]" + '{"calls": [{"id": "p", "code": "' + "w = 1; " * 500
        svc, engine = service(["Plan.[/THINK]" + long, "The answer is 42."])
        _, evs, done, log = run(svc, USER, dict(HIGH), tools=[READ], cap=8192)
        self.assertIn("the private call ran", log)
        self.assertEqual(joined(evs, "content"), "The answer is 42.")
        self.assertEqual((engine.requests[1][1].get(BIAS_KEY) or {}).get(engine.call), -100.0)
        self.assertEqual(done["finish"], "stop")

    def test_after_a_budget_close_calls_are_banned_without_client_tools_and_allowed_with_them(self):
        for tools in (None, [READ]):
            with self.subTest(client_tools=bool(tools)):
                svc, engine = service(["word " * 200, "The answer is 42."])
                _, evs, done, log = run(svc, USER, dict(HIGH), tools=tools, sampling={"reasoning_budget_tokens": 60})
                self.assertIn("thinking budget reached", log)
                self.assertTrue(any(e.kind == "reasoning" for e in evs))
                self.assertEqual(joined(evs, "content"), "The answer is 42.")
                bans = [(s.get(BIAS_KEY) or {}).get(engine.call) for _, s in engine.requests]
                self.assertEqual(bans, [None, None if tools else -100.0])
                think = svc.tok.encode("[THINK]", parse_special=True)[0]
                self.assertEqual((engine.requests[-1][1].get(BIAS_KEY) or {}).get(think), -100.0)   # thinking cannot reopen
                (a, _), (b, _) = engine.requests
                self.assertIn("I have thought about this long enough; time to give my answer.[/THINK]", svc.tok.decode(b))

    def test_a_helper_call_after_a_server_close_with_client_tools_opens_the_answer(self):
        svc, engine = service(["word " * 200, frame(calc("a", "6*7")), "The answer is 42."])
        _, evs, done, log = run(svc, USER, dict(HIGH), tools=[READ], sampling={"reasoning_budget_tokens": 60})
        self.assertIn("called in the answer", log)
        (a, _), (b, _), (c, _) = engine.requests
        self.assertTrue(svc.tok.decode(c).endswith("[/TOOL_RESULTS][THINK]\n\n[/THINK]"))
        self.assertEqual(joined(evs, "content"), "The answer is 42.")


# ------------------------------------------------------------------------------------------------ the HTTP channels
class Channels(unittest.TestCase):
    def post(self, svc, path, body):
        httpd = serve(svc, port=0)
        try:
            c = http.client.HTTPConnection("127.0.0.1", httpd.server_address[1], timeout=30)
            c.request("POST", path, json.dumps(body), {"Content-Type": "application/json"})
            r = c.getresponse()
            return r.status, r.read().decode()
        finally:
            httpd.shutdown()
            httpd.server_close()

    def passes(self):
        return ["Plan.\n" + frame(calc("a", "6*7")), "Checked.[/THINK]The answer is 42."]

    def test_chat_reasoning_content_carries_the_thinking_and_the_notice_not_the_call(self):
        svc, _ = service(self.passes())
        with contextlib.redirect_stdout(io.StringIO()):
            status, body = self.post(svc, "/v1/chat/completions", {"model": "x", "messages": USER, "reasoning_effort": "high"})
        message = json.loads(body)["choices"][0]["message"]
        self.assertEqual((status, message["content"]), (200, "The answer is 42."))
        self.assertIn("Plan.", message["reasoning_content"])
        self.assertIn("42", message["reasoning_content"])
        self.assertNotIn(mini_batch.TOOL_NAME, body)

    def test_chat_stream_sends_reasoning_deltas_before_the_content(self):
        svc, _ = service(self.passes())
        with contextlib.redirect_stdout(io.StringIO()):
            status, body = self.post(svc, "/v1/chat/completions", {"model": "x", "messages": USER, "stream": True,
                                                                    "reasoning_effort": "high"})
        deltas = [json.loads(x[6:])["choices"][0]["delta"] for x in body.splitlines()
                  if x.startswith("data: {") and json.loads(x[6:]).get("choices")]
        kinds = ["reasoning" if d.get("reasoning_content") else "content" for d in deltas if d.get("reasoning_content") or d.get("content")]
        self.assertEqual(kinds, sorted(kinds, key=lambda k: k != "reasoning"))
        self.assertIn("content", kinds)
        self.assertEqual("".join(d.get("content") or "" for d in deltas), "The answer is 42.")
        self.assertNotIn(mini_batch.TOOL_NAME, body)

    def test_responses_has_a_reasoning_item_with_a_summary_and_the_answer_message(self):
        svc, _ = service(self.passes())
        with contextlib.redirect_stdout(io.StringIO()):
            status, body = self.post(svc, "/v1/responses", {
                "model": "x", "store": False, "input": [{"role": "user", "content": [{"type": "input_text", "text": "6*7?"}]}],
                "reasoning": {"effort": "high", "summary": "auto"}})
        r = json.loads(body)
        kinds = [o["type"] for o in r["output"]]
        self.assertEqual((status, r["status"], kinds), (200, "completed", ["reasoning", "message"]))
        reasoning = next(o for o in r["output"] if o["type"] == "reasoning")
        self.assertTrue(reasoning.get("summary") or reasoning.get("content"), reasoning)
        text = json.dumps(reasoning)
        self.assertIn("Plan.", text)
        self.assertNotIn(mini_batch.TOOL_NAME, body)
        self.assertEqual(next(o for o in r["output"] if o["type"] == "message")["content"][0]["text"], "The answer is 42.")


if __name__ == "__main__":
    unittest.main()
