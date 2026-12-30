"""The model's way back from the notes to the log: `context_search` and `context_open`. Both read the history of the request that asks and nothing else.

Words are looked up without diacritics (`plain`), so Vietnamese is found with and without them; what has them as asked for comes first. `hide` takes the owner's keys out of what goes
to the model; the file and the index have the words as they were."""
from __future__ import annotations

import re
import unicodedata

from . import history, tree
from .render import OPEN, SEARCH
from .store import Store, plain

NOTE = (f"The start of a long conversation may be a ledger, not the words themselves. A value or a decision of the earlier part that is not written there: look it up before you answer, never "
        f"guess it; also before you try again what is marked as failed. {SEARCH} finds messages, notes and facts by words, {OPEN} shows one by its #id (ref m12 a message, m12-40 a note).")
TOOLS = [{"name": SEARCH, "description": "Search the earlier part of this conversation: its messages, notes and facts.",
          "parameters": {"type": "object", "additionalProperties": False, "required": ["query"], "properties": {"query": {"type": "string", "description": "Words, a path, an error text."}}}},
         {"name": OPEN, "description": "Read an earlier message (m12) or note (m12-40) of this conversation.",
          "parameters": {"type": "object", "additionalProperties": False, "required": ["ref"], "properties": {
              "ref": {"type": "string"}, "offset": {"type": "integer", "description": "Characters to skip, from next_offset."}, "max_tokens": {"type": "integer"}}}}]
RESULTS, SNIPPET = 10, 240
_ID = re.compile(r"#?m?(\d+)(?:-m?(\d+))?$")
_TERM = re.compile(r"\w")


def _snippet(text: str, terms: list[str]) -> str:
    text = unicodedata.normalize("NFC", text)
    low = plain(text).lower()
    at = min((i for t in terms if (i := low.find(plain(t).lower())) >= 0), default=0)
    start = max(0, at - SNIPPET // 3)
    return ("…" if start else "") + " ".join(text[start:start + SNIPPET].split()) + ("…" if start + SNIPPET < len(text) else "")


def context_search(store: Store, keys: list[str], query: str, hide=str, most: int = RESULTS) -> dict:
    terms = list(dict.fromkeys(t for t in unicodedata.normalize("NFC", str(query)).split() if _TERM.search(t)))[:16]
    if not terms or not keys:
        return {"results": [], "error": "a query needs a word"} if not terms else {"results": []}
    rows, seen = [], set()
    for kind, ident, score in store.find(keys, [plain(t) for t in terms], most * 4):
        if kind == "node":
            n = store.nodes([ident])[0]
            text = "\n".join([*n.titles, n.outcome, n.why, *(f"avoid: {a}" for a in n.avoid)])
            row = {"id": n.name, "kind": kind, "status": n.status}
        elif kind == "fact":
            seq, name, value, _ = store.row(kind, ident)
            text = f"{name}: {value}"
            new = None if name in ("file", "command", "error", "commit") else store.newer(keys, seq, name)
            row = {"id": f"m{seq}", "kind": kind, "status": "valid" if new is None else "replaced", **({"now": hide(new)} if new is not None else {})}
        else:
            seq, role, text = store.row(kind, ident)
            row = {"id": f"m{seq}", "kind": kind, "role": role}
        if (what := (row["id"], kind, text if kind == "fact" else "")) not in seen:
            seen.add(what)
            low = unicodedata.normalize("NFC", text).casefold()
            rows.append((score * (1 + sum(t.casefold() in low for t in terms) / len(terms)), {**row, "text": hide(_snippet(text, terms))}))
    rows.sort(key=lambda r: -r[0])
    return {"results": [r for _, r in rows[:most]]}


def context_open(store: Store, keys: list[str], rows: list, ident: str, count, limit: int, offset: int = 0, max_tokens: int | None = None, hide=str) -> dict:
    """One message as the client sent it, or what a note stands for: the notes inside it, or its details and the messages it is about."""
    m = _ID.match(str(ident).strip())
    lo, hi = (int(m[1]), int(m[2] or m[1]) + 1) if m else (0, 0)
    if not 0 <= lo < hi <= len(rows):
        return {"error": f"no such id here: messages are m0 to m{len(rows) - 1}, a note is m<first>-<last>"}
    if m[2] is None:
        said = [*(x for b in rows[lo].before for x in history.texts(b)), *history.texts(rows[lo].message), history.body({**rows[lo].source, "content": ""})]
        text = "\n".join(x for x in said if x)
        row = {"id": f"m{lo}", "kind": "message", "role": rows[lo].source["role"]}
    else:
        n = store.node_at(keys, lo, hi)
        row = {"id": f"m{lo}-{hi - 1}", "kind": "node", **({"status": n.status} if n else {})}
        if n and n.kids:
            text = "\n".join(k.label for k in store.nodes(list(n.kids)))
        else:
            said = [f"{name}: {x}" for name, x in (("title", n.titles[0]), ("outcome", n.outcome), ("why", n.why), *(("avoid", a) for a in n.avoid)) if x] if n else []
            text = "\n".join([*said, *(f"m{i} {t.source['role']}: {' '.join(history.body(t.source)[:300].split())[:120]}" for i, t in enumerate(rows[lo:hi], lo))])
    text = hide(text)
    offset = max(0, int(offset or 0))
    limit = max(1, min(limit, int(max_tokens or limit)))
    part = tree.cut(text[offset:], limit, count)
    end = offset + len(part.removesuffix("…")) if len(part) < len(text) - offset or part != text[offset:] else len(text)
    return {**row, "text": part, **({"offset": offset} if offset else {}), **({"next_offset": end} if end < len(text) else {})}
