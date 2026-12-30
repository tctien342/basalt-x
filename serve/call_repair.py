"""The `calls` of a private batch (serve/mini_batch.py) that are no valid JSON, read as what they plainly say, or not at all.

A model that writes a whole file as a JSON string now and then forgets one escape in it, and would have to write all of it again. `read` takes the text when exactly one
reading is possible and says what it mended, by item:
  a raw line break or tab, or an unescaped quote, inside the text of a file or a python script (TEXTS), never in a path or a command. The quote is part of the text when no
  field, item or end follows it, and when the text then holds nothing that looks like a field of a call: a quote may be missing there instead;
  a wrong or missing sign between two items, and wrong brackets behind the last, when its texts are whole.
Anything else is a ValueError that shows the place. A faulty escape is one of them: `\\'` may stand for ' or for \\', and in the calls that were kept it stood for neither."""
import json
import re

from serve import workspace

# the fields that may be mended, and all that such an item has beside id and tool
TEXTS = {workspace.WRITE: ({"text"}, {"path", "text"}), workspace.EDIT: ({"old", "new"}, {"path", "old", "new"}), "internal_python": ({"code"}, {"code"})}
_FIELD = r'"(?:id|tool|path|text|old|new|code|command|timeout_s|offset|args|name|expr|query|queries|question)"\s*:'
_LOOKS_LIKE_A_FIELD = re.compile(_FIELD)
_KEY = re.compile(r'\s*"(\w+)"\s*:\s*')
_TO_QUOTE = re.compile(r'(?:[^"\\]|\\.)*"', re.S)
_NEXT_FIELD = re.compile(r'\s*,(?=\s*")')
_NEXT_ITEM = re.compile(r"\s*\}\s*([,.;]?)\s*(?=\{)")
_END = re.compile(r"[\s\]}]*\Z")
_TEXT_ENDS = re.compile(rf"\s*,\s*{_FIELD}|\s*\}}\s*[,.;]?\s*\{{\s*{_FIELD}|{_END.pattern}")
_RAW = re.compile(r"[\x00-\x1f]")
_VALUE = json.JSONDecoder()
BEFORE, AFTER = 60, 40              # characters shown around a fault


class _Unclear(Exception):
    pass


def read(text: str) -> tuple[list, dict[int, str]]:
    """(the calls, what was mended by the item's number)."""
    try:
        return _items(text)
    except (_Unclear, ValueError, IndexError):
        pass
    try:
        return json.loads(text), {}
    except ValueError as exc:
        raise ValueError(_place(text, exc)) from None


def _place(text: str, fault: json.JSONDecodeError) -> str:
    at = fault.pos
    said = (f"calls must be a JSON array of objects; the text is not valid JSON: {fault.msg}. None of its calls ran. "
            f"At or before ⟨here⟩ in {text[max(0, at - BEFORE):at]}⟨here⟩{text[at:at + AFTER]}")
    if text.lstrip().startswith("[") and (workspace.WRITE in text or workspace.EDIT in text):
        said += f" . A file's text needs no JSON escapes when {workspace.WRITE} or {workspace.EDIT} is called by its own name, not as an item."
    return said


def _items(text: str) -> tuple[list, dict[int, str]]:
    if not (begin := re.match(r"\s*\[\s*(?=\{)", text)):
        raise _Unclear
    at, items, said = begin.end(), [], {}
    while True:
        item, at, faults = _item(text, at)
        items.append(item)
        if faults:
            may, has = TEXTS.get(item.get("tool"), ((), ()))
            if not faults.keys() <= set(may) or item.keys() != {"id", "tool", *has}:
                raise _Unclear
            said[len(items) - 1] = "; ".join(f"{what} read as part of {key}" for key, what in faults.items())
        if end := _END.match(text, at):
            if "".join(end[0].split()) != "}]":
                if faults or text[at - 1] not in '"]}':     # the text may have taken the brackets in; a number may go on where one is missing
                    raise _Unclear
                _add(said, len(items) - 1, "wrong brackets at the end")
            return items, said
        if not (sign := _NEXT_ITEM.match(text, at)):
            raise _Unclear
        if sign[1] != ",":
            _add(said, len(items), "no comma before this item")
        at = sign.end()


def _add(said: dict, n: int, what: str) -> None:
    said[n] = "; ".join(filter(None, (said.get(n), what)))


def _item(text: str, at: int) -> tuple[dict, int, dict]:
    """(the item that opens at `at`, where its last value ends, the faults by field)."""
    item, faults, at = {}, {}, at + 1
    while True:
        key = _KEY.match(text, at)
        if not key or key[1] in item:
            raise _Unclear
        at = key.end()
        if text[at] == '"':
            item[key[1]], at, what = _text(text, at + 1)
            if what:
                faults[key[1]] = what
        else:
            item[key[1]], at = _VALUE.raw_decode(text, at)
        if not (goes_on := _NEXT_FIELD.match(text, at)):
            return item, at, faults
        at = goes_on.end()


def _text(text: str, at: int) -> tuple[str, int, str]:
    """(the string whose first character is at `at`, the place behind its closing quote, what in it lacked its escape)."""
    begin, parts = at, []
    while True:
        quote = _TO_QUOTE.match(text, at)
        if not quote:
            raise _Unclear
        parts.append(quote[0][:-1])
        at = quote.end()
        if _TEXT_ENDS.match(text, at):
            break
    if len(parts) > 1 and _LOOKS_LIKE_A_FIELD.search(text, begin, at - 1):
        raise _Unclear
    whole = '\\"'.join(parts)
    what = [f'{len(parts) - 1} unescaped "'] * (len(parts) > 1) + ["raw line breaks or tabs"] * bool(_RAW.search(whole))
    return json.loads(f'"{whole}"', strict=False), at, " and ".join(what)
