"""Whether a chat template can be used here, and what breaks when not (POST /v1/chat-templates/check).

A check is a method of `_Checks` that returns a Finding, or None. It asks the code that makes and reads the prompts of real replies (Service._rendered, private_calls.put_back,
the dialect's parser and the texts it writes itself), so what is wanted follows the model that runs. What the original does not do either is no fault: a check, or a case of
it, that the original does not pass says nothing. `stop`: an alias cannot have the template. `warn`: it works, at a price. The texts of a check are for its owner: one
plain sentence of what breaks. docs/chat-templates.md explains each by its id."""
from __future__ import annotations

import json
import re
import time
from dataclasses import dataclass

from serve import template_hints, template_samples, template_view
from serve.private_calls import HELD, PLAIN
from serve.template_box import Fault

SECONDS = 10.0                  # for all checks; what is not reached by then is told as too slow
SLOW = 1.0                      # seconds for the long conversation
LONGER = (1.25, 40)             # times the original's tokens, and so many more, before the length is worth a word
IMAGE = {"type": "image_url", "image_url": {"url": template_samples._PIXEL}}
TOOL = {"type": "function", "function": {"name": "save_note", "description": "Keeps a note for later.", "parameters": {"type": "object", "properties": {
    "text": {"type": "string"}, "count": {"type": "integer"}, "share": {"type": "number"}, "keep": {"type": "boolean"}, "tags": {"type": "array", "items": {"type": "string"}},
    "more": {"type": "object"}}, "required": ["text"]}}}
ARGUMENTS = {"text": "First line\n  second \"line\" & <b>more</b>\n\\n {{ x }}", "count": 3, "share": 0.5, "keep": True, "tags": ["a", "ế"], "more": {"a": {"b": [1, None, "c"]}}}


@dataclass
class Finding:
    level: str
    detail: str
    line: int | None = None
    sample: str | None = None
    expected: str | None = None
    got: str | None = None


class _Late(Exception):
    pass


def user(text) -> dict:
    return {"role": "user", "content": text}


def reply(content="", thinking=None, **calls) -> dict:
    """An answer; `calls`: name -> arguments."""
    return {"role": "assistant", "content": content, **({"reasoning_content": thinking} if thinking is not None else {}),
            **({"tool_calls": [{"id": f"c{i}", "type": "function", "function": {"name": n, "arguments": json.dumps(a, ensure_ascii=False)}} for i, (n, a) in enumerate(calls.items())]} if calls else {})}


def result(text, i=0) -> dict:
    return {"role": "tool", "tool_call_id": f"c{i}", "content": text}


def _near(text: str, at: int) -> str:
    return text[max(0, at - 60):at + 120]


def _differ(want: str, got: str) -> dict:
    at = template_view._same(want, got)[0]
    return {"expected": _near(want, at), "got": _near(got, at)}


def _said(e: Exception) -> str:
    return str(e).rstrip(". ")


class _Side:
    """The original, or the template that is checked: its prompts, each made once."""

    def __init__(self, checks: "_Checks", template):
        self.checks, self.template, self.kept, self.spans = checks, template, {}, {}

    def prompt(self, messages: list, tools: list | None = None, **settings) -> str:
        key = json.dumps([messages, tools, settings], sort_keys=True)
        if key not in self.kept:
            self.checks.in_time()
            svc = self.checks.svc
            made, bare, kwargs, _ = template_view.asked(svc, {"request": {"messages": [{k: v for k, v in m.items() if not k.startswith("_")} for m in messages], "tools": tools}, "settings": settings})
            for out, given in zip(made, messages):
                out.update({k: v for k, v in given.items() if k in (HELD, PLAIN, "own_part")})
            text, plain, _ = template_view.prompt_of(svc, self.template, made, bare, kwargs)
            self.kept[key], self.spans[key] = text, plain
        self.last = key
        return self.kept[key]

    def ids(self, messages, tools=None, **settings) -> list[int]:
        text = self.prompt(messages, tools, **settings)
        return template_view.tokens_of(self.checks.svc, text, self.spans[self.last], [])

    def line(self, at: int, messages: list, tools: list | None = None, **settings) -> int | None:
        """Which line of the template wrote the character `at` of this prompt."""
        try:
            made, bare, kwargs, _ = template_view.asked(self.checks.svc, {"request": {"messages": messages, "tools": tools}, "settings": settings})
            traced = self.checks.templates.made(self.template.source, trace=True)
            text = template_view.prompt_of(self.checks.svc, traced, made, bare, kwargs)[0]
            return next((s["line"] for s in template_view.segments(self.checks.svc, traced, text, made, bare) if s["from"] <= at < s["to"]), None)
        except ValueError:
            return None


class _Checks:
    """`TITLES`: the checks in the order of the page, id -> what the template does when it passes."""

    TITLES = {
        "samples": "Writes every sample", "odd-input": "Takes odd conversations", "settings": "Takes every thinking level", "repeatable": "Writes the same prompt each time",
        "content": "Keeps every word of the messages", "markers": "Uses the model's own markers", "turns": "Opens and closes every turn", "generation": "Opens the reply as the server expects",
        "thinking": "Puts old thinking between its marks", "next-turn": "The next message goes on where the last reply ended", "old-thinking": "Keeps the thinking of older replies",
        "private-calls": "Keeps the server's own tool calls whole", "tools": "Tells the model each tool", "taught-form": "Teaches the call form that the server reads",
        "calls": "Writes calls that can be read back", "results": "Writes tool results as the server does", "late-system": "Takes a system message in the middle",
        "steering": "Takes a message into a running reply", "pictures": "Has a place for each picture", "plain-text": "Leaves text that looks like a marker as text",
        "effort": "Thinking levels make a difference", "own-part": "Has a place for the server's own part", "length": "About as long as the original", "limits": "Quick enough",
    }

    def __init__(self, templates, source: str):
        self.templates, self.svc = templates, templates.svc
        self.dialect = self.svc.dialect
        self.mine, self.original = _Side(self, templates.made(source)), _Side(self, self.svc.template)
        self.until, self.told = time.monotonic() + SECONDS, set()

    def in_time(self) -> None:
        if time.monotonic() > self.until:
            raise _Late

    def run(self) -> list[dict]:
        out, slow, told = [], None, self.told               # `told`: exceptions; what else they keep from being checked is left out
        for ident, title in self.TITLES.items():
            check, found = getattr(self, ident.replace("-", "_")), None
            if slow is None:
                try:
                    found = check(self.mine)
                    if found is not None and self._too(check):
                        found = None
                except _Late:
                    slow = Finding("stop", f"The checks took more than {SECONDS:g} seconds. Every reply would wait for a prompt that is made so slowly.")
                except Fault as e:
                    if e.kind in ("slow", "gone"):
                        slow = Finding("stop", f"A prompt could not be made: {_said(e)}. The server would use the original in its place.", e.line)
                    elif (str(e), e.line) in told:
                        continue
                    elif not self._too(check):
                        found = Finding("stop", f"It fails with: {_said(e)}. The server would write such a chat with the original.", e.line)
                except ValueError as e:
                    if not self._too(check):
                        found = Finding("stop", f"It fails with: {_said(e)}. The server would write such a chat with the original.")
            if ident == "limits" and slow is not None:
                found = slow
            if slow is not None and ident != "limits":
                continue                                    # not asked: no word on it
            out.append({"id": ident, "level": found.level if found else "ok", "title": title, "detail": found.detail if found else self.passed(ident), "line": found and found.line,
                        "sample": found and found.sample, "expected": found and found.expected, "got": found and found.got})
        return out

    def _too(self, check) -> bool:
        """Whether the original does not pass it either."""
        try:
            return check(self.original) is not None
        except ValueError:
            return True

    def passed(self, ident: str) -> str:
        return self.counts if ident == "length" else ""

    # ---- it renders at all ----

    def samples(self, side) -> Finding | None:
        for s in template_samples.SAMPLES:
            try:
                side.prompt(s["request"]["messages"], s["request"].get("tools"), **s["settings"])
            except Fault as e:
                if e.kind in ("slow", "gone"):
                    raise
                self.told.add((str(e), e.line))
                return Finding("stop", f"It fails on the sample “{s['title']}”: {_said(e)}. The server would write such a chat with the original.", e.line, s["id"])
            except ValueError as e:
                return Finding("stop", f"It fails on the sample “{s['title']}”: {_said(e)}.", None, s["id"])
        return None

    ODD = (
        ("a message without a text", [user("a"), {"role": "assistant", "content": None}, user("b")], None),
        ("a call without a text or an argument", [user("a"), reply(None, None, save_note={}), result(""), user("b")], [TOOL]),
        ("a result in two parts", [user("a"), reply("", "t", save_note={"text": "x"}), result([{"type": "text", "text": "one"}, {"type": "text", "text": "two"}])], [TOOL]),
        ("a call whose tool is not offered any more", [user("a"), reply("", "t", save_note={"text": "x"}), result("ok"), user("b")], None),
        ("two messages of the user in a row", [user("a"), user("b")], None),
        ("two replies in a row", [user("a"), reply("b", "t"), reply("c"), user("d")], None),
        ("a chat that begins with a reply", [reply("a"), user("b")], None),
        ("two system messages in front", [{"role": "system", "content": "a"}, {"role": "system", "content": "b"}, user("c")], None),
        ("an empty system message", [{"role": "system", "content": ""}, user("c")], None),
        ("a system message and nothing else", [{"role": "system", "content": "a"}], None),
        ("a message in parts", [user([{"type": "text", "text": "one"}, {"type": "text", "text": "two"}])], None),
        ("a tool without a description or arguments", [user("a")], [{"type": "function", "function": {"name": "stop"}}]),
        ("only white space", [user(" \n ")], None),
    )

    def _each(self, cases, side, words: str) -> Finding | None:
        """The first of `cases` (name, messages, tools, settings) that `side` fails on and the original does not."""
        for name, messages, tools, settings in cases:
            try:
                side.prompt(messages, tools, **settings)
            except Fault as e:
                if e.kind in ("slow", "gone"):
                    raise
                why, line = _said(e), e.line
                self.told.add((str(e), e.line))
            except ValueError as e:
                why, line = _said(e), None
            else:
                continue
            try:
                self.original.prompt(messages, tools, **settings)
            except ValueError:
                continue
            return Finding("stop", words.format(name=name, why=why), line)
        return None

    def odd_input(self, side) -> Finding | None:
        return self._each([(n, m, t, {"thinking": on}) for n, m, t in self.ODD for on in (True, False)], side,
                          "It fails on {name}: {why}. The server would write such a chat with the original.")

    def _levels(self) -> list[tuple[str, dict]]:
        return [(level, {"effort": level}) for level in self.svc.effort_tiers()[0] if level != "none"]

    def settings(self, side) -> Finding | None:
        talk = [user("a"), reply("b", "t"), user("c")]
        cases = [("no thinking", {"thinking": False}), ("no level named", {}), *((f"thinking level {n}", s) for n, s in self._levels()),
                 ("old thinking kept", {"preserve_thinking": True}), ("old thinking left out", {"preserve_thinking": False})]
        return self._each([(n, talk, None, s) for n, s in cases], side, "It fails with this setting: {name}: {why}. The server would write such a chat with the original.")

    def repeatable(self, side) -> Finding | None:
        talk = [user("a"), reply("b", "t"), user("c")]
        for _ in range(4):
            first = side.prompt(talk, [TOOL])
            side.kept.clear()
            if (again := side.prompt(talk, [TOOL])) != first:
                at = template_view._same(first, again)[0]
                return Finding("stop", "It writes the same chat in another way each time, so the server reads the whole chat again at every message.", side.line(at, talk, [TOOL]), **_differ(first, again))
        return None

    # ---- what stands in it ----

    def content(self, side) -> Finding | None:
        for s in template_samples.SAMPLES:
            messages, tools = s["request"]["messages"], s["request"].get("tools")
            text, at = side.prompt(messages, tools, **s["settings"]), 0
            for i, m in enumerate(messages):
                for part in m["content"] if isinstance(m["content"], list) else [{"text": m["content"]}]:
                    said = (part.get("text") or "").strip()
                    if not said:
                        continue
                    if (found := text.find(said, at)) < 0:
                        who = {"user": "the user", "assistant": "an older reply", "tool": "a tool's result", "system": "a system message"}.get(m["role"], m["role"])
                        there = "stands in another place" if said in text else "is missing or changed"
                        return Finding("stop", f"A text of {who} {there}, so the model answers to something that was not said.", None, s["id"], said[:180], text[at:at + 180])
                    at = found + len(said)
        return None

    def markers(self, side) -> Finding | None:
        known = {*template_view._markers(self.svc), *self.svc.literals}
        for s in template_samples.SAMPLES:
            if s["id"] == "markers":
                continue
            messages, tools = s["request"]["messages"], s["request"].get("tools")
            text = side.prompt(messages, tools, **s["settings"])
            for m in re.finditer(r"<\|[^<>\n]{0,40}?\|?>|</?(?:think|tool)[a-z_]*>", text):
                if m[0] in known or m[0] in self.original.prompt(messages, tools, **s["settings"]):
                    continue
                return Finding("stop", f"{m[0]} is no marker of this model. It is read as plain letters, so the model does not see what it was to mark.",
                               side.line(m.start(), messages, tools, **s["settings"]), s["id"], None, _near(text, m.start()))
        return None

    def _turns(self) -> tuple[str, str]:
        """What opens a turn before its role, and what closes it; ("", "") for a dialect that does not say."""
        opens, _, closes = self.dialect.system_turn.partition("{}")
        return (opens.split("system")[0], closes) if "system" in opens else ("", "")

    def turns(self, side) -> Finding | None:
        opens, closes = self._turns()
        if not opens:
            return None
        for s in template_samples.SAMPLES:
            if s["id"] == "markers":
                continue
            messages, tools = s["request"]["messages"], s["request"].get("tools")
            text, at = side.prompt(messages, tools, **s["settings"]), 0
            while at < len(text):
                end = text.find(closes, at)
                again = text.find(opens, at + 1)
                if not text.startswith(opens, at):
                    why, where, want = f"something stands between two turns, where {opens} must open the next", at, opens
                elif end < 0 and again < 0:
                    break                                       # the opened reply
                elif end < 0 or 0 <= again < end:
                    why, where, want = f"a turn is not closed with {closes!r}", again if again >= 0 else len(text) - 1, closes
                elif not re.match(r"(system|user|assistant|tool)\n", text[at + len(opens):at + len(opens) + 12]):
                    why, where, want = "a turn begins without a role that the model knows and a new line", at, f"{opens}user\n"
                else:
                    at = end + len(closes)
                    continue
                return Finding("stop", f"In a prompt {why}. The model then cannot tell who speaks.", side.line(where, messages, tools, **s["settings"]), s["id"], want, _near(text, where))
        return None

    def _opening(self, side, **settings) -> str:
        """The reply's turn as the prompt begins it; for a dialect without turns all behind the last message."""
        text, opens = side.prompt([user("What now?")], **settings), self._turns()[0]
        return text[text.rfind(opens):] if opens else text[text.rfind("What now?") + 9:]

    def generation(self, side) -> Finding | None:
        for settings, name, breaks in (({}, "with thinking on", "The server takes all up to the closing mark for thinking, so the answer would stand in the wrong place."),
                                       ({"thinking": False}, "with thinking off", "The model would think although thinking is off, and the thinking would stand in the answer.")):
            want, got = self._opening(self.original, **settings), self._opening(side, **settings)
            if want != got:
                return Finding("stop", f"The reply is not opened as the server expects {name}. {breaks}", side.line(len(side.prompt([user('What now?')], **settings)) - 1, [user("What now?")], **settings),
                               "plain" if not settings else "no-thinking", want, got)
        return None

    # ---- one turn after the other ----

    THOUGHT = "I look at it.\n\nIt is a small thing."

    def thinking(self, side) -> Finding | None:
        talk = [user("a"), reply("The answer.", self.THOUGHT), user("b")]
        text = side.prompt(talk, preserve_thinking=True)
        at = text.find(self.THOUGHT)
        if at < 0:
            return None                                         # left out: old_thinking tells it
        want = self.original.prompt(talk, preserve_thinking=True)
        i = want.find(self.THOUGHT)
        begin = want.rfind(template_view._think(self.dialect)[0], 0, i)
        before, behind = want[begin:i], want[i + len(self.THOUGHT):want.find("The answer.")]
        if text[:at].endswith(before) and text.startswith(behind, at + len(self.THOUGHT)):
            return None
        end = at + len(self.THOUGHT)
        return Finding("stop", "The thinking of an older reply does not stand between its marks, so the model takes it for a part of the answer, and learns to answer so.",
                       side.line(at, talk, preserve_thinking=True), "thinking", before + "…" + behind, text[max(0, at - len(before)):at] + "…" + text[end:end + len(behind)])

    def _steps(self):
        """(name, the messages before a reply, the reply, what comes next, tools, settings)."""
        one, two = {"text": "x", "count": 2}, {"text": "y"}
        call = reply("I save it.", "A note is best.", save_note=one)
        both = {**call, "tool_calls": [*call["tool_calls"], {"id": "c1", "type": "function", "function": {"name": "save_note", "arguments": json.dumps(two)}}]}
        off, asks = {"thinking": False}, [user("a")]
        long = [user("a"), reply("b", "An older thought."), user("c")]
        yield "a reply with thinking", asks, reply("The answer.", self.THOUGHT), [user("And then?")], None, {}
        yield "the second reply of a chat", long, reply("The answer.", self.THOUGHT), [user("And then?")], None, {}
        yield "a reply without thinking", asks, reply("The answer."), [user("And then?")], None, off
        yield "a reply behind a system message", [{"role": "system", "content": "Be short."}, *asks], reply("The answer.", self.THOUGHT), [user("And then?")], [TOOL], {}
        yield "a call of a tool", asks, call, [result("saved")], [TOOL], {}
        yield "a call and nothing said", asks, reply("", "A note is best.", save_note=one), [result("saved")], [TOOL], {}
        yield "two calls at once", asks, both, [result("saved"), result("saved too", 1)], [TOOL], {}
        yield "a call without thinking", asks, reply("I save it.", None, save_note=one), [result("saved")], [TOOL], off
        yield "a call with older thinking left out", long, call, [result("saved")], [TOOL], {"preserve_thinking": False}
        yield "the answer to a tool's result", [*asks, call, result("saved")], reply("It is saved.", "Done."), [user("Thanks.")], [TOOL], {}
        yield "a system message as the next one", asks, reply("The answer.", self.THOUGHT), [{"role": "system", "content": "Now in French."}, user("And then?")], None, {}
        for level, settings in self._levels():
            yield f"thinking level {level}", asks, reply("The answer.", self.THOUGHT), [user("And then?")], [TOOL], settings

    def _written(self, before, said, tools, settings) -> str | None:
        """What the model wrote for this reply, to the end of its turn, as the original has it behind its prompt."""
        made, bare, kwargs, _ = template_view.asked(self.svc, {"request": {"messages": [*before, said], "tools": tools}, "settings": settings})
        kwargs = self.svc.template_args(self.svc.thinking_kwargs(kwargs))
        asked = self.svc.template.render(made[:len(before)], tools=bare, **kwargs)
        whole = self.svc.template.render(made, tools=bare, add_generation_prompt=False, **kwargs)
        return whole[len(asked):] if whole.startswith(asked) else None

    def _step(self, side, step) -> tuple[str, str] | None:
        """(what the next prompt must begin with, that prompt) where it does not."""
        _, before, said, then, tools, settings = step
        written = self._written(before, said, tools, settings)
        if written is None:
            return None
        want, got = side.prompt(before, tools, **settings) + written, side.prompt([*before, said, *then], tools, **settings)
        return None if got.startswith(want) else (want, got)

    def _left_out(self, step, want: str, got: str) -> bool:
        """Whether the two are the same but for old thinking, which is gone."""
        block = re.compile(f"{re.escape(template_view._think(self.dialect)[0])}.*?{re.escape(self.dialect.reasoning_close)}", re.S)
        older = got[:got.rfind(self._turns()[0])] if self._turns()[0] else got           # without the opened reply
        return step[3][0]["role"] != "tool" and block.sub("", got).startswith(block.sub("", want)) and len(block.findall(older)) < len(block.findall(want))

    def next_turn(self, side) -> Finding | None:
        for step in self._steps():
            if (found := self._step(side, step)) is None or self._step(self.original, step) is not None:
                continue
            want, got = found
            if self._left_out(step, want, got):
                continue                                    # only the old thinking is gone: old_thinking tells it
            messages, at = [*step[1], step[2], *step[3]], template_view._same(want, got)[0]
            return Finding("stop", f"After {step[0]} the next prompt does not begin with the last prompt and the reply, word for word. "
                                   "The server then reads the chat again at every message, and at every step of a tool, and the first word comes late.",
                           side.line(min(at, len(got) - 1), messages, step[4], **step[5]), None, _near(want, at), _near(got, at))
        return None

    def old_thinking(self, side) -> Finding | None:
        for step in self._steps():
            if (found := self._step(side, step)) is None or self._step(self.original, step) is not None:
                continue
            want, got = found
            if self._left_out(step, want, got):
                at = template_view._same(want, got)[0]
                return Finding("warn", "The thinking of older replies is left out. Chats get shorter, but the last reply is read again at every message, and the model does not know why it said what it said.",
                               side.line(at, [*step[1], step[2], *step[3]], step[4], **step[5]), None, _near(want, at), _near(got, at))
        return None

    def private_calls(self, side) -> Finding | None:
        turns = self.dialect.mini_turns
        if turns is None or not self.dialect.whole_calls or not self.templates.keeps_thinking(side.template):      # without old thinking they are messages of their own
            return None
        call = f"{self.dialect.call_open}\n<function=internal_mini_batch>\n<parameter=calls>\n[]\n</parameter>\n</function>\n{self.dialect.call_close}"
        held = f"I count.\n\n{call}{turns.open}[1]{turns.close}"
        talk = [user("a")]
        rest = reply("It is one.", "Now I know.")
        first = side.prompt(talk, [TOOL])
        got = side.prompt([*talk, {"role": "assistant", "content": "", "reasoning_content": "held-0123456789", HELD: held, PLAIN: []}, rest, user("b")], [TOOL])
        want = first + held + (self._written(talk, rest, [TOOL], {}) or "")
        if got.startswith(want):
            return None
        return Finding("stop", "A reply in which the server ran a tool of its own does not come back word for word. The model then sees a broken call in its own reply, and the chat is read again.",
                       None, None, **_differ(want, got))

    # ---- tools ----

    def tools(self, side) -> Finding | None:
        talk = [user("a")]
        text, bare = side.prompt(talk, [TOOL, template_samples.WEATHER]), side.prompt(talk)
        for tool in (TOOL, template_samples.WEATHER):
            f = tool["function"]
            for name, what in ((f["name"], "the name of a tool"), *((p, f"the argument {p} of a tool") for p in f["parameters"]["properties"])):
                if text.count(name) <= bare.count(name):        # the template's own words may have it too
                    return Finding("stop", f"The prompt does not have {what}, so the model cannot call it.", None, "tool", name)
        for tool in (TOOL, template_samples.WEATHER):
            if tool["function"]["description"] not in text:
                return Finding("warn", "The descriptions of the tools are left out. The model has to guess from the names what a tool does.", None, "tool", tool["function"]["description"])
        return None

    def _read(self, text: str, tools: list) -> tuple[list, str]:
        """(the calls that the server reads in a reply, the rest of it)."""
        parser = self.dialect.parser(False, tools)
        for tag in self.dialect.marked_controls:
            text = text.replace(tag, self.dialect.control_mark(tag))
        events = [*parser.feed(text), *parser.finish()]
        return [e.call for e in events if e.kind == "tool_call"], "".join(e.text or "" for e in events if e.kind == "content")

    def taught_form(self, side) -> Finding | None:
        talk = [user("What now?")]
        text = side.prompt(talk, [TOOL])
        told = text[:text.find("What now?")]
        opens, closes = self.dialect.call_open, self.dialect.call_close
        begin, breaks = told.find(opens), "The model writes its calls as it is told here, so no tool would ever run."
        forms = []
        while begin >= 0:                                       # an example, not the mark alone in a sentence
            end = told.find(closes, begin) if closes else len(told)
            form = told[begin:end + len(closes)] if end >= 0 else ""
            if form.count(opens) == 1 and (form.count("\n") or len(form) > len(opens) + len(closes) + 8):       # with a second mark in it, it is a sentence about the marks
                forms.append(form)
            begin = told.find(opens, begin + 1)
        if not forms:
            return Finding("stop", f"The text about the tools shows no example of a call from {opens} to {closes}. {breaks}", None, "tool", opens)
        for form in forms:
            calls, rest = self._read(form, [TOOL["function"]])
            if len(calls) != 1 or not calls[0].name or not calls[0].arguments or rest.strip():
                return Finding("stop", f"The example of a call is not one that the server can read. {breaks}", side.line(text.find(form), talk, [TOOL]), "tool", None, form[:300])
        return None

    def calls(self, side) -> Finding | None:
        said = reply("I save it.", "t", save_note=ARGUMENTS)
        said["tool_calls"].append({"id": "c1", "type": "function", "function": {"name": "save_note", "arguments": '{"text": "5"}'}})
        talk = [user("a"), said, result("saved"), result("saved", 1), user("b")]
        text = side.prompt(talk, [TOOL])
        start = text.rfind("I save it.")
        end = text.find("saved", start)
        begin = text.find(self.dialect.call_open, start)
        last = text.rfind(self.dialect.call_close, start, end) + len(self.dialect.call_close) if self.dialect.call_close else end
        breaks = "The model learns the form from its older calls, so its next one would not run."
        if start < 0 or not start <= begin < last:
            return Finding("stop", f"An older call is not written between {self.dialect.call_open} and {self.dialect.call_close}. {breaks}", None, "calls", None, text[max(start, 0):end][:300])
        got, _ = self._read(text[begin:last], [TOOL["function"]])
        for want, found in zip((ARGUMENTS, {"text": "5"}), [*got, None, None]):
            if found is None or found.name != "save_note" or found.arguments != want:
                return Finding("stop", f"An older call is read back with another name or other arguments. {breaks}", side.line(begin, talk, [TOOL]), "calls",
                               json.dumps(want, ensure_ascii=False), json.dumps(found.arguments, ensure_ascii=False) if found else text[begin:last][:300])
        return None

    def results(self, side) -> Finding | None:
        turns = self.dialect.mini_turns
        if turns is None:
            return None
        talk = [user("a"), reply("", "t", save_note={"text": "x"}), result("saved")]
        text = side.prompt(talk, [TOOL])
        want = turns.open + "saved" + turns.close
        if text.endswith(want):
            return None
        at = max(text.rfind("saved") - len(turns.open), 0)
        return Finding("stop", "A tool's result is not written as the server writes the results of its own tools, so the model sees two forms in one chat and may take a result for a message of the user.",
                       side.line(text.rfind("saved"), talk, [TOOL]), "result", want, text[at:][:300])

    # ---- what the server puts between ----

    def late_system(self, side) -> Finding | None:
        if not self.dialect.late_system or not self.dialect.system_turn:
            return None
        talk = [{"role": "system", "content": "First."}, user("a"), reply("The answer.", "t"), {"role": "system", "content": "From now on in French."}, user("Next.")]
        text, want = side.prompt(talk), self.dialect.system_turn.format("From now on in French.")
        if text.find("The answer.") < text.find(want) < text.find("Next."):
            return None
        return Finding("stop", "A system message in the middle of a chat does not stand there as a turn of its own. The server tells the model its notes and a change of the thinking so, and programs their rules.",
                       None, "late-system", want, text[text.find("The answer."):][:200])

    def steering(self, side) -> Finding | None:
        if not self.dialect.user_turn:
            return None
        talk = [user("a"), reply("So far", "t"), user("Wait, in French.")]
        text, want = side.prompt(talk), self.dialect.user_turn.format("Wait, in French.")
        if want in text:
            return None
        at = max(text.find("Wait, in French.") - 40, 0)
        return Finding("stop", "A message of the user is not written as the server writes one into a running reply, so the reply is read again after it, and the model sees two forms.",
                       side.line(text.find("Wait, in French."), talk), None, want, text[at:at + 120])

    def pictures(self, side) -> Finding | None:
        d = self.dialect
        if not d.image_pad:
            return None
        whole = d.image_start + d.image_pad + d.image_end
        seen = [user([IMAGE, {"type": "text", "text": "Compare."}, IMAGE])]
        shown = [user("a"), reply("", "t", save_note={"text": "x"}), result([{"type": "text", "text": "Here."}, IMAGE])]
        for name, messages, tools, many in (("in a message", seen, None, 2), ("in a tool's result", shown, [TOOL], 1)):
            try:
                want = self.original.prompt(messages, tools).count(whole)
            except ValueError:
                continue
            text = side.prompt(messages, tools)
            if want == many and (text.count(whole) != many or text.count(d.image_pad) != many):
                return Finding("stop", f"A picture {name} has no place of its own, {whole}. The model would not see it, so the server would use the original.", None, "picture", whole, _near(text, max(text.find(d.image_pad), 0)))
        return None

    def plain_text(self, side) -> Finding | None:
        marks = [m for m in self.svc.literals if len(m) > 3][:40]
        nasty = " ".join([*marks, *(m[:4] + "<i></i>" + m[4:] for m in marks)])
        special = {got[0] for m in template_view._markers(self.svc) if len(got := self.svc.tok.encode(m, parse_special=True)) == 1}
        talks = [[user(t), reply("b", t), user("c")] for t in (nasty, "x")]
        many, few = (sum(t in special for t in side.ids(talk)) for talk in talks)
        if many == few:
            return None
        return Finding("stop", "A text of the user that spells a marker becomes a real one. Whoever writes to the model could then speak as the system.", None, "markers", f"{few} markers", f"{many} markers")

    # ---- at a price ----

    def effort(self, side) -> Finding | None:
        talk = [user("a")]
        made = [side.prompt(talk, **s) for _, s in self._levels()]
        if len(made) < 2 or len({*made}) >= len({*(self.original.prompt(talk, **s) for _, s in self._levels())}):
            return None
        return Finding("warn", "Two thinking levels make the same prompt, so the choice between them does nothing.")

    def own_part(self, side) -> Finding | None:
        if not self.dialect.own_part_before or self.templates.own_before(side.template):
            return None
        return Finding("warn", "The tools do not begin the system turn, each on a line of its own, so the server has no fixed place for its own instructions. They go in front of yours, and the first reply of a new chat comes later.")

    counts = ""

    def length(self, side) -> Finding | None:
        mine, theirs = (sum(len(x.ids(s["request"]["messages"], s["request"].get("tools"), **s["settings"])) for s in template_samples.SAMPLES) for x in (side, self.original))
        n = len(template_samples.SAMPLES)
        if side is self.mine:
            self.counts = f"{round(mine / n)} tokens in a sample, the original has {round(theirs / n)}."
        if mine <= theirs * LONGER[0] + LONGER[1] * n:
            return None
        return Finding("warn", f"A prompt has about {round((mine - theirs) / n)} tokens more than with the original. They take room in every chat, and time at its start.", None, None, f"{round(theirs / n)} tokens", f"{round(mine / n)} tokens")

    def limits(self, side) -> Finding | None:
        text = "A line of a long chat, and one more. " * 40
        talk = [m for i in range(300) for m in (user(f"{i} {text}"), reply(text, text, save_note={"text": text}), result(text), reply(text, "t"))] + [user("c")]
        began = time.monotonic()
        side.prompt(talk, [TOOL])
        took = time.monotonic() - began
        if took <= SLOW:
            return None
        return Finding("warn", f"A long chat takes {took:.1f} seconds to write. Every reply in it waits so long.")


def check(templates, source: str) -> dict:
    """{ok, error, checks, hints} of a template's text."""
    hints = template_hints.hints(templates.svc, source)
    mine = templates.made(source)
    try:
        mine.template.box.run(mine.sha, source)
    except Fault as e:
        kinds = {"slow": "It takes too long to read the template.", "gone": "The template could not be read."}
        line = min(max(e.line or 1, 1), max(len(source.splitlines()), 1))
        row = source.splitlines()[line - 1] if source.splitlines() else ""
        error = {"message": str(e), "line": line, "column": len(row) - len(row.lstrip()) + 1}
        return {"ok": False, "error": error, "hints": hints, "checks": [_row("compiles", Finding("stop", kinds.get(e.kind, f"Jinja cannot read it: {_said(e)}. Nothing can be written with it."), line))]}
    checks = [_row("compiles", None), *_Checks(templates, source).run()]
    return {"ok": not any(c["level"] == "stop" for c in checks), "error": None, "checks": checks, "hints": hints}


def _row(ident: str, found: Finding | None) -> dict:
    return {"id": ident, "level": found.level if found else "ok", "title": "Jinja can read it", "detail": found.detail if found else "", "line": found and found.line, "sample": None, "expected": None, "got": None}


IDS = ("compiles", *_Checks.TITLES)
