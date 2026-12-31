"""A template's prompt for the Chat templates page: the text, what each part of it is, its tokens, and how it differs from the original's. Nothing is generated or
remembered. The prompt is made by the code that makes a reply's (Service._rendered, or `prepare` with `look` for what an alias adds)."""
from __future__ import annotations

import bisect
import contextlib
import difflib
import re
import time

from serve import template_samples
from serve.frontend import unmark_think_literals
from serve.template_box import Fault
from serve.util.text import Detokenizer

SETTINGS = {"thinking": bool, "effort": str, "preserve_thinking": bool, "add_generation_prompt": bool}
TOKENS = 20_000             # rows of the token list; `count` is of all
LINES = 4000                # a longer text is compared at both ends alone


@contextlib.contextmanager
def apart(svc, alias: str | None = None):
    """This thread's request context as that of a new request of `alias`, and afterwards as it was."""
    ctx = svc.request_ctx
    was = dict(ctx.__dict__)
    ctx.__dict__.clear()
    ctx.path, ctx.model, ctx.session, ctx.arrived = None, alias or svc.model, None, time.time()
    try:
        yield ctx
    finally:
        ctx.__dict__.clear()
        ctx.__dict__.update(was)


def asked(svc, req: dict) -> tuple[list, list | None, dict, dict]:
    """(messages, tools, the request's kwargs, the settings) of a sample or a request; ValueError."""
    if (name := req.get("sample")) is not None:
        if name not in template_samples.BY_ID:
            raise ValueError(f"sample: no sample {name!r}")
        body, first = template_samples.BY_ID[name]["request"], template_samples.BY_ID[name]["settings"]
    else:
        body, first = req.get("request"), {}
        if not isinstance(body, dict) or not isinstance(body.get("messages"), list) or not body["messages"]:
            raise ValueError("sample, the name of one, or request, an object with messages")
    settings = req.get("settings") if req.get("settings") is not None else {}
    if not isinstance(settings, dict):
        raise ValueError("settings: an object")
    settings = {"thinking": True, "add_generation_prompt": True, **first, **{k: v for k, v in settings.items() if v is not None}}
    for name, value in settings.items():
        if name not in SETTINGS:
            raise ValueError(f"settings.{name}: no such setting; there are {', '.join(SETTINGS)}")
        if not isinstance(value, SETTINGS[name]):
            raise ValueError(f"settings.{name}: {'true or false' if SETTINGS[name] is bool else 'a text'}")
    messages, tools, kwargs = svc.dialect.openai_to_messages({
        "messages": body["messages"], "tools": body.get("tools"),
        **({"reasoning_effort": settings["effort"]} if settings.get("effort") and settings["thinking"] else {}), **({} if settings["thinking"] else {"enable_thinking": False}),
        **({"chat_template_kwargs": {"preserve_reasoning": settings["preserve_thinking"]}} if "preserve_thinking" in settings else {})})
    return messages, tools, kwargs, settings


def prompt_of(svc, template, messages, tools, kwargs, alias: str | None = None) -> tuple[str, list, list]:
    """(prompt, plain, cuts) as `template` writes it: the conversation alone, or with what the server adds to it for `alias`. ValueError."""
    with apart(svc, alias) as ctx:
        ctx.template_asked = template
        if alias is None:
            return svc._rendered(messages, tools, svc.thinking_kwargs(kwargs), template)
        mini, prefs = svc.mini_tools_on(None, tools, kwargs), svc.takes_notes(None)
        prompt = svc.prepare(messages, tools, kwargs, 1, mini=mini, prefs=prefs, look=True)[0]
        return prompt.body, prompt.plain, prompt.cuts


def tokens_of(svc, prompt: str, plain: list, cuts: list) -> list[int]:
    return svc.tok.encode(prompt, parse_special=True, plain=plain, cuts=cuts) if plain or cuts else svc.tok.encode(prompt, parse_special=True)


def token_rows(svc, ids: list[int]) -> list[dict]:
    """Of the first TOKENS; a character that several tokens make up stands at the last of them."""
    special = {got[0] for s in _markers(svc) if len(got := svc.tok.encode(s, parse_special=True)) == 1}
    out, reader = [], Detokenizer(svc.tok)
    for t in ids[:TOKENS]:
        out.append({"text": reader.push(t), "id": int(t), "special": t in special})
    return out


def _markers(svc) -> list[str]:
    found = {*(getattr(svc.tok, "special_tokens", None) or getattr(svc.tok, "SPECIALS", ())), svc.dialect.call_open, svc.dialect.call_close, *_think(svc.dialect)}
    return sorted((m for m in found if m), key=lambda m: (-len(m), m))


def _think(dialect) -> tuple[str, str]:
    """What opens and closes the thinking, as the dialect writes them."""
    close = dialect.reasoning_close.strip()
    return close.replace("/", "", 1), close


def _pieces(svc, template, tools: bool) -> tuple[str, list[list]]:
    """(the last render's text without the server's marks, [[from, to, kind, message, line]] of all of it)."""
    remote, dialect = template.template, svc.dialect
    raw, given = remote.text, remote.given
    alone = {**given, "add_generation_prompt": False}
    generation, no_tools = len(raw), raw
    with contextlib.suppress(Fault):
        body = remote.box.run(remote.sha, remote.source, alone)[0] if given.get("add_generation_prompt") else raw
        generation = len(body) if raw.startswith(body) else len(raw)
        no_tools = remote.box.run(remote.sha, remote.source, {**given, "tools": None})[0] if tools else raw
    first, last = _same(raw, no_tools)
    of_tools = (first, len(raw) - last) if len(raw) > len(no_tools) else (0, 0)

    messages, opens = given.get("messages") or [], dialect.system_turn.split("{}")[0]
    think, close = _think(dialect)
    head = re.escape(opens.split("system")[0]) + r"(?:system|user|assistant|tool|developer)\n?" if "system" in opens else None
    foot = re.escape(dialect.system_turn.split("{}")[1].rstrip("\n")) + r"\n?" if head else None
    marks = re.compile("|".join(filter(None, (head, foot, *map(re.escape, _markers(svc))))))
    rows, at, inside, before, started = [], 0, None, None, False
    for size, line, message in remote.pieces:
        end = at + size
        if message != before:
            inside, before = None, message
        role = (messages[message] or {}).get("role") if message is not None and message < len(messages) else None
        started = started or role is not None
        kind = {"system": "system", "developer": "system", "user": "user", "assistant": "assistant", "tool": "tool_result"}.get(role) or ("other" if started else "system")
        while at < end:
            m = marks.search(raw, at, end) if at < generation else None
            stop = min([end, *([m.start()] if m else []), *(b for b in (generation, *of_tools) if b > at)])
            if stop > at:
                in_tools = role is None and of_tools[0] <= at < of_tools[1]
                rows.append([at, stop, "generation" if at >= generation else "tools" if in_tools else inside or kind, message, line])
                at = stop
                continue
            mark, to = m[0], min(m.end(), end)
            in_tools = role is None and of_tools[0] <= at < of_tools[1]
            rows.append([at, to, "tools" if in_tools else "marker", message, line])
            if role == "assistant":
                inside = "thinking" if mark == think else "tool_call" if mark == dialect.call_open else None if mark in (close, dialect.call_close) else inside
            at = to
    # a message in front that the template collects first
    for i, m in enumerate(messages):
        if m.get("role") not in ("system", "developer"):
            break
        text = m.get("content")
        if isinstance(text, str) and text.strip() and (found := raw.find(text.strip())) >= 0:
            rows = _named(rows, found, found + len(text.strip()), "system", i)
    # the marks for text that looks like a marker become that text
    out, moved = [], 0
    text = []
    for a, b, *rest in rows:
        part = unmark_think_literals(raw[a:b], svc.literals)[0]
        text.append(part)
        out.append([moved, moved + len(part), *rest])
        moved += len(part)
    return "".join(text), out


def _named(rows: list, start: int, stop: int, kind: str, message: int) -> list:
    out = []
    for a, b, was, whose, line in rows:
        x, y = max(a, start), min(b, stop)
        if x >= y or whose is not None:
            out.append([a, b, was, whose, line])
            continue
        out += [[p, q, k, w, line] for p, q, k, w in ((a, x, was, whose), (x, y, kind, message), (y, b, was, whose)) if p < q]
    return out


def _same(a: str, b: str) -> tuple[int, int]:
    """How many characters both begin with, and how many behind these both end with."""
    most, first, last = min(len(a), len(b)), 0, 0
    step = most
    while step:                                             # by halves: a slice is compared faster than its characters
        if a[first:first + step] == b[first:first + step]:
            first += step
            step = min(step, most - first)
        else:
            step //= 2
    while last < most - first and a[-1 - last] == b[-1 - last]:
        last += 1
    return first, last


def _blocks(raw: str, prompt: str) -> list[tuple[int, int, int]]:
    """Where the parts of `raw` stand in the prompt, to which the server has added: [(in raw, in the prompt, characters)]."""
    first, last = _same(raw, prompt)
    out = [(0, 0, first)]
    a, b = raw[first:len(raw) - last].splitlines(True), prompt[first:len(prompt) - last].splitlines(True)
    if a and b and max(len(a), len(b)) <= LINES:
        starts = [[first], [first]]
        for lines, at in zip((a, b), starts):
            for text in lines:
                at.append(at[-1] + len(text))
        out += [(starts[0][m.a], starts[1][m.b], starts[0][m.a + m.size] - starts[0][m.a]) for m in difflib.SequenceMatcher(None, a, b, autojunk=False).get_matching_blocks() if m.size]
    return [*out, (len(raw) - last, len(prompt) - last, last)]


def segments(svc, template, prompt: str, messages: list, tools) -> list[dict]:
    """The prompt's parts without a gap: {from, to, kind, message, line}."""
    raw, rows = _pieces(svc, template, bool(tools))
    given = template.template.given.get("messages") or []
    # the messages that the template got are the request's behind what the server put in front or between: matched from the end
    whose, i = {}, len(messages) - 1
    for k in range(len(given) - 1, -1, -1):
        if i >= 0 and given[k].get("role") == messages[i].get("role"):
            whose[k], i = i, i - 1
    placed, starts = [], [r[0] for r in rows]
    for a, b, size in _blocks(raw, prompt):
        for x, y, kind, message, line in rows[max(0, bisect.bisect_right(starts, a) - 1):bisect.bisect_left(starts, a + size)]:
            x, y = max(x, a), min(y, a + size)
            if x < y:
                placed.append([x - a + b, y - a + b, kind, message, line])
    out, at = [], 0
    talk = next((r[0] for r in placed if r[2] not in ("system", "tools", "marker") or r[3] is not None and given[r[3]].get("role") not in ("system", "developer")), len(prompt))

    def add(a, b, kind, message, line):
        message = whose.get(message)
        if out and out[-1]["kind"] == kind != "marker" and out[-1]["message"] == message and out[-1]["line"] == line and out[-1]["to"] == a:
            out[-1]["to"] = b
        else:
            out.append({"from": a, "to": b, "kind": kind, "message": message, "line": line})

    for a, b, kind, message, line in [*placed, [len(prompt), len(prompt), "", None, None]]:
        if at < a:                                          # what the server added
            tail = b == a and placed and placed[-1][2] == "marker"
            add(at, a, "generation" if tail else "system" if at < talk else out[-1]["kind"] if out and out[-1]["kind"] != "marker" else "other", None, None)
        if b > a:
            add(a, b, kind, message, line)
        at = max(at, b)
    return out


def render(svc, req: dict, source: str) -> dict:
    """POST /v1/chat-templates/render with the text of the template; ValueError, or the template's Fault."""
    messages, tools, kwargs, settings = asked(svc, req)
    alias = None
    if req.get("server_parts") is True:
        alias = req.get("alias") or svc.model
        if alias != svc.model and alias not in svc.variants():
            raise ValueError(f"alias: no alias {alias!r}")
    templates, original = svc.chat_templates, svc.template.source
    template = templates.made(source, trace=True)
    templates.own_before(template)                          # asked now: `template` keeps what it rendered last
    prompt, plain, cuts = prompt_of(svc, template, messages, tools, kwargs, alias)
    parts = segments(svc, template, prompt, messages, template.template.given.get("tools"))
    first = (prompt, plain, cuts) if source == original else prompt_of(svc, svc.template, messages, tools, kwargs, alias)
    if not settings["add_generation_prompt"]:
        prompt, plain, cuts, parts = _cut(prompt, plain, cuts, parts)
        old = templates.made(original, trace=True)
        first = prompt_of(svc, old, messages, tools, kwargs, alias)
        first = _cut(*first, segments(svc, old, first[0], messages, old.template.given.get("tools")))[:3]
    ids = tokens_of(svc, prompt, plain, cuts)
    same = prompt == first[0] and plain == first[1]
    return {"prompt": prompt, "segments": parts, "tokens": token_rows(svc, ids), "count": len(ids),
            "versus_original": {"same": same, "first": None if same else _same(prompt, first[0])[0], "count": len(ids) if same else len(tokens_of(svc, *first))}}


def _cut(prompt: str, plain: list, cuts: list, parts: list) -> tuple:
    """Without what opens the reply."""
    end = next((p["from"] for p in parts if p["kind"] == "generation"), len(prompt))
    return prompt[:end], [(a, b) for a, b in plain if b <= end], [c for c in cuts if c < end], [p for p in parts if p["from"] < end]


__all__ = ["apart", "asked", "prompt_of", "render", "segments", "tokens_of"]
