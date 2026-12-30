"""What a client's history is to Infinity: turns, what each of them says, and one digest behind each.

A client sends its whole history with every request and may write parts of it anew: another link of a picture, white space, the order of the keys in a call's arguments, and the
blocks its harness puts into a message (`<system-reminder>…</system-reminder>`). `source` is a message without all of that. The digests are of the source, and everything that a fold
keeps is made from the source: two conversations with one digest have the same text there, so a shared state never shows the text of one to the other.

System messages behind the first turn and messages with nothing but reminders are no turns of their own: they go along with the next one (`Turn.before`)."""
from __future__ import annotations

import hashlib
import json
import re
from typing import NamedTuple

RESULT = ("tool", "function")
_PICTURE = re.compile(r"!\[[^\]\n]*\]\([^)\n]*\)")                # clients keep a picture elsewhere and send back another address
_HARNESS = re.compile(r"<([A-Za-z]+(?:[-_][A-Za-z]+)+)(?![\w-])[^<>]*>")  # as ui/src/features/requests/trace.ts `spoken`
_REMINDER = re.compile(r"<(system-reminder)(?![\w-])[^<>]*>")
_ANY = re.compile(r"<([A-Za-z][\w-]*)(?![\w-])[^<>]*>")              # as serve/scratch.py `_TAGGED`
_PAGE = re.compile(r"(?:^|\n\n)\[Open on the user's page: ")          # what the console's chat puts behind a question (ui/src/features/chat/store.ts `worded`); its saved chat has it not
_EDGE = re.compile(r"</?[A-Za-z][\w-]*(?![\w-])[^<>]*>")


class Turn(NamedTuple):
    message: dict           # as it came
    source: dict            # {"role", "content": str, "calls": [{"name", "arguments"}]}
    before: tuple = ()      # the messages that go along with it


def _outside(text: str, tag: re.Pattern) -> str:
    """`text` without its blocks `<name …>…</name>` whose opening tag is a `tag`. One that is never closed stays."""
    out, at, start, never = [], 0, 0, set()
    while m := tag.search(text, at):
        end = -1 if m[1] in never else text.find(f"</{m[1]}>", m.end())
        if end < 0:
            never.add(m[1])
            at = m.end()
            continue
        out.append(text[start:m.start()])
        at = start = end + len(m[1]) + 3
    return "".join(out) + text[start:] if out else text


def _typed(text: str) -> str:
    return text[:m.start()] if (m := _PAGE.search(text)) else text


def texts(message: dict) -> list[str]:
    content = message.get("content")
    if isinstance(content, list):
        return [p["text"] for p in content if isinstance(p, dict) and isinstance(p.get("text"), str)]
    return [content] if isinstance(content, str) else []


def pictures(message: dict) -> int:
    """How many parts are no text."""
    content = message.get("content")
    return sum(not (isinstance(p, dict) and isinstance(p.get("text"), str)) for p in content) if isinstance(content, list) else 0


def _calls(message: dict) -> list[dict]:
    calls = message.get("tool_calls")
    out = []
    for call in calls if isinstance(calls, list) else []:
        fn = call.get("function") if isinstance(call, dict) and isinstance(call.get("function"), dict) else call
        if not isinstance(fn, dict):
            continue
        args = fn.get("arguments")
        if isinstance(args, str):
            try:
                args = json.loads(args) if args.strip() else {}
            except (ValueError, RecursionError):
                pass
        out.append({"name": str(fn.get("name") or ""), "arguments": {} if args is None else args})
    return out


def source(message: dict) -> dict:
    role = str(message.get("role") or "")
    parts = texts(message)
    if role == "user":
        parts = [_typed(t) for t in parts]
        said = [_outside(t, _HARNESS) for t in parts]
        parts = said if any(t.strip() for t in said) else [_outside(t, _REMINDER) for t in parts]      # nothing but blocks: they are what was sent
    elif role in RESULT:
        parts = [_outside(t, _REMINDER) for t in parts]
    lines = [_PICTURE.sub("[picture]", t).strip() for t in parts] + ["[picture]"] * pictures(message)
    return {"role": role, "content": "\n".join(x for x in lines if x), "calls": _calls(message)}


def spoken(message: dict) -> str:
    """What the user wrote, as far as that is certain: outside every tagged block, and nothing of a message whose tags do not come in pairs
    (a file inside a block can hold the end of that block)."""
    if message.get("role") != "user":
        return ""
    said = [_outside(_typed(t), _ANY) for t in texts(message)]
    return "" if any(_EDGE.search(t) for t in said) else "\n".join(t.strip() for t in said if t.strip())


def _silent(message: dict) -> bool:
    if message.get("role") in ("system", "developer"):
        return True
    parts = texts(message)
    return message.get("role") == "user" and not pictures(message) and any(t.strip() for t in parts) and not any(_outside(t, _REMINDER).strip() for t in parts)


def turns(messages: list) -> tuple[list[dict], list[Turn], list[dict]]:
    """(the system's messages at the start, the turns, what stands behind the last turn and belongs to none)."""
    at = 0
    while at < len(messages) and messages[at].get("role") in ("system", "developer"):
        at += 1
    out, wait = [], []
    for m in messages[at:]:
        if _silent(m):
            wait.append(m)
        else:
            out.append(Turn(m, source(m), tuple(wait)))
            wait = []
    return list(messages[:at]), out, wait


def packed(value) -> str:
    return json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":"), default=str)


def body(said: dict) -> str:
    """A source as one text: what was said, then a line per call. The index, the gates and the model's log all read this."""
    return "\n".join([*([said["content"]] if said["content"] else []), *(f"call {c['name'] or '?'}({packed(c['arguments'])})" for c in said["calls"])])


def digests(rows: list[Turn]) -> list[str]:
    """One digest behind each turn, of it and all before it."""
    out, now = [], b""
    for t in rows:
        text = "".join(t.source["content"].replace("[picture]", "").split())
        calls = "\2".join(f"{c['name']}\0{packed(c['arguments'])}" for c in t.source["calls"])
        now = hashlib.sha256(now + f"{t.source['role']}\0{text}\0{calls}".encode("utf-8", "replace")).digest()
        out.append(now.hex()[:40])
    return out


def _ids(message: dict) -> list:
    return [c.get("_call_id") or c.get("id") for c in message.get("tool_calls") or [] if isinstance(c, dict)]


def cuts(rows: list[Turn]) -> list[bool]:
    """For 0..len(rows): whether the history can be cut before that turn, with every call on the same side as its result."""
    closed, asked, last = [0] * (len(rows) + 2), {}, None
    for i, t in enumerate(rows):
        if t.source["role"] in RESULT:
            call = asked.get(t.message.get("_call_id") or t.message.get("tool_call_id"), last)
            closed[i if call is None else call + 1] += 1                 # from behind the call up to the result
            closed[i + 1] -= 1
        elif t.source["calls"]:
            last = i
            asked.update((ident, i) for ident in _ids(t.message) if ident)
    ok, deep = [], 0
    for n in closed[:-1]:
        deep += n
        ok.append(not deep)
    return ok
