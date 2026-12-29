"""Private calls that come back from a client.

A reply's calls of `internal_mini_batch` run inside it; the client sees a record of each in the thinking (mini_batch.notice). A client that sends the thinking back
(pi, Claude Code, Codex) sends that record as if the model had written it, and the model then takes its own results for an invention, says so to the user and does the
work again. So each record carries an id, the call and its result are kept under it (magic_call.Runs, `<config>.calls.sqlite`), and the next prompt has the call and
its result in the record's place, as the model saw them. A record without them is marked as run by the server."""
import json
import re
import uuid

from serve import mini_batch

KEPT = 20_000               # calls, the newest
_HEAD = re.compile(r"\*\*(?:🧮 Tools|🐍 Python|📚 Knowledge)\*\* ·[^\n]* · ([0-9a-f]{12}) *\n")
_RECORD = re.compile(r"\*\*(🧮 Tools|🐍 Python|📚 Knowledge)\*\* ·(?! magic_call)")      # magic_call finds its own by the exact text
_RAN = r"**\1, run by the server, real results** ·"


def keep(runs, shown: str, body: str | None, results: list) -> str:
    """The record `shown` with an id under which the call (its arguments as JSON text) and its results are kept; as it was when they cannot be."""
    try:
        args = json.loads(body or "")
        head, rest = shown.lstrip("\n").split("\n", 1)
        ident = uuid.uuid4().hex[:12]
        shown = shown[:len(shown) - len(shown.lstrip("\n"))] + f"{head.rstrip()} · {ident}{head[len(head.rstrip()):]}\n{rest}"
        runs.put({"id": ident, "shown": shown.strip(), "args": args, "result": mini_batch.packed(results)})
    except Exception as exc:                    # noqa: BLE001 - the reply goes on without it
        print(f"[server] a private call is not kept: {type(exc).__name__}: {str(exc)[:120]}", flush=True)
    return shown


def _parts(thought: str, runs) -> tuple[list, str]:
    """([(the thinking before a call, the kept call)], the thinking after the last)."""
    parts, at, begin = [], 0, 0
    while m := _HEAD.search(thought, at):
        call = runs.get(m[1])
        if call and thought.startswith(call["shown"], m.start()):
            parts.append((thought[begin:m.start()].strip(), call))
            at = begin = m.start() + len(call["shown"])
        else:
            at = m.end()
    return parts, thought[begin:].lstrip("\n") if parts else thought


def restored(messages: list[dict], runs, offered: bool) -> list[dict]:
    """The messages with the kept calls in the place of their records. `offered`: this prompt has the tool; else, and for a call that is gone, the record says that it ran."""
    out = []
    for m in messages:
        thought = m.get("reasoning_content") if isinstance(m, dict) and m.get("role") == "assistant" else None
        if not isinstance(thought, str) or "** ·" not in thought:
            out.append(m)
            continue
        parts, rest = _parts(thought, runs) if offered else ([], thought)
        for before, call in parts:
            out += [{"role": "assistant", "content": "", "reasoning_content": _RECORD.sub(_RAN, before), "tool_calls": [{"function": {"name": mini_batch.TOOL_NAME, "arguments": call["args"]}}]},
                    {"role": "tool", "content": call["result"]}]
        if not parts or rest.strip() or m.get("content") or m.get("tool_calls"):
            out.append({**m, "reasoning_content": _RECORD.sub(_RAN, rest)})
    return out
