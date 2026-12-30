"""Private calls that come back from a client.

A reply's calls of `internal_mini_batch` run inside it; the client sees a record of each in the thinking (mini_batch.notice). A client that sends the thinking back
(pi, Claude Code, Codex) sends that record as if the model had written it, and the model then takes its own results for an invention, says so to the user and does the
work again. So each record carries an id, the call and its result are kept under it (magic_call.Runs, `<config>.calls.sqlite`), and the next prompt has the call and
its result in the record's place, as the model saw them: word for word what the engine holds of this part of the reply (`held`), so that nothing of it is read again,
or else the call and its result as messages of their own. A record without them is marked as run by the server."""
import json
import re
import secrets
import time
import uuid

from serve import mini_batch
from serve.tool_calls import Event
from serve.uploads import AFTER

KEPT = 20_000               # calls, the newest
_HEAD = re.compile(r"\*\*(?:🧮 Tools|🐍 Python|📚 Knowledge)\*\* ·[^\n]* · ([0-9a-f]{12}) *\n")
_RECORD = re.compile(r"\*\*(🧮 Tools|🐍 Python|📚 Knowledge)\*\* ·(?! magic_call)")      # magic_call finds its own by the exact text
_RAN = r"**\1, run by the server, real results** ·"
_WAITED = re.compile(r"\n{0,2}⏳ (?:Writing|Running) [^\n]*\n?")        # what Waiting wrote
QUIET_S, DOT_S, SAY_S = 1.0, 2.0, 30.0       # seconds: a shorter wait is not shown, a dot, how long it takes so far
_SAID = ("command", "path", "expr", "code", "query", "question", "name", "url", "operation")        # what stands for a call, the first that it has


class Waiting:
    """One line in the thinking, for the reader alone, while the model writes a private call or its tools run: `⏳ Running bash: python3 bench.py ···· 30 s ··`.
    The next prompt is without it (`restored`)."""

    def __init__(self, clock=time.monotonic):
        self.clock, self.open, self.what = clock, False, None

    def tick(self, what: str) -> str:
        """What to add to the line now, often nothing."""
        now = self.clock()
        if what != self.what:
            self.what, self.since, self.next, self.said, self.told = what, now, now + QUIET_S, 0, False
        if now < self.next:
            return ""
        text = "·" if self.told else f" {what} ·" if self.open else f"\n\n⏳ {what} ·"
        self.next, self.open, self.told = now + DOT_S, True, True
        if (part := int((now - self.since) // SAY_S)) > self.said:
            self.said = part
            text += f" {_long(part * SAY_S)} "
        return text

    def over(self) -> str:
        """What ends the line."""
        was, self.open, self.what = self.open, False, None
        return "\n" if was else ""


def _long(seconds: float) -> str:
    minutes, rest = divmod(int(seconds), 60)
    return " ".join(x for x in (f"{minutes} min" if minutes else "", f"{rest} s" if rest else "") if x)


def calls_of(body: str | None) -> list[dict]:
    """The calls in the arguments of a private batch, as far as they can be read."""
    try:
        calls = json.loads(body or "").get("calls")
        calls = mini_batch.given(calls)[0] if isinstance(calls, str) else calls
    except (ValueError, AttributeError):
        return []
    return [c for c in calls if isinstance(c, dict)] if isinstance(calls, list) else []


def running(body: str | None) -> str:
    """What runs, in a few words."""
    calls = calls_of(body)
    names = [str(c.get("tool") or "tool").removeprefix("internal_") for c in calls]
    if len(calls) != 1:
        return f"Running {len(calls)} tools: {', '.join(dict.fromkeys(names))}"[:90] if calls else "Running a tool"
    given = calls[0].get("args") if isinstance(calls[0].get("args"), dict) else calls[0]
    about = next((v for k in _SAID if isinstance(v := given.get(k), str) and v.strip()), "")
    about = mini_batch._clean(" ".join(about.split())[:61]).replace("`", "'")
    return f"Running {names[0][:40]}" + (f": {about[:60]}{'…' if len(about) > 60 else ''}" if about else "")


def told(run, line: Waiting, what: str, shown: bool, quiet: float):
    """`run` (it yields ("ping", None) while it waits) with the waiting line in the place of its pings, or a ping every `quiet` seconds. Returns what it returns."""
    last = line.clock()
    while True:
        try:
            kind, x = next(run)
        except StopIteration as over:
            return over.value
        if kind != "ping":
            yield kind, x
        elif text := line.tick(what) if shown else "":
            last = line.clock()
            yield "event", Event("reasoning", text)
        elif line.clock() - last >= quiet:
            last = line.clock()
            yield "ping", None


def keep(runs, shown: str, body: str | None, results: list, held: str | None = None, told: str = "") -> str:
    """The record `shown` with an id under which the call (its arguments as JSON text) and its results are kept; as it was when they cannot be. `held`: the reply's text from the record
    before (or its start) to where the thinking goes on after the result, control tokens and all. `told`: what the system said behind the result."""
    try:
        args = json.loads(body or "")
        head, rest = shown.lstrip("\n").split("\n", 1)
        ident = uuid.uuid4().hex[:12]
        shown = shown[:len(shown) - len(shown.lstrip("\n"))] + f"{head.rstrip()} · {ident}{head[len(head.rstrip()):]}\n{rest}"
        runs.put({"id": ident, "shown": shown.strip(), "args": args, "result": mini_batch.packed(results), **({"whole": held} if held else {}), **({"told": told} if told else {})})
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


HELD = "_held"


def put_back(prompt: str, plain: list, cuts: list, messages: list[dict], between: str) -> tuple[str, list, list]:
    """The rendered prompt with each `held` text in the place of its mark. `between`: what the template writes from there to the thinking of the next message, which
    the text has already. The plain spans and cuts behind move with it."""
    for m in messages:
        if not isinstance(m, dict) or HELD not in m:
            continue
        mark, text = m["reasoning_content"], m[HELD]
        at = prompt.find(mark)
        if at < 0:                              # the template leaves old thinking out
            continue
        end = at + len(mark)
        end += len(between) if prompt.startswith(between, end) else 0
        prompt, by = prompt[:at] + text + prompt[end:], len(text) - (end - at)
        plain = [(a + by, b + by) if a >= end else (a, b) for a, b in plain]
        cuts = [c + by if c >= end else c for c in cuts]
    return prompt, plain, cuts


def restored(messages: list[dict], runs, offered: bool, whole: bool = False) -> list[dict]:
    """The messages with the kept calls in the place of their records. `offered`: this prompt has the tool; else, and for a call that is gone, the record says that it ran.
    `whole`: the template writes a thinking as the engine holds it, so a call may stand as `held`: a message with a mark for a thinking, which `put_back` replaces."""
    out = []
    for m in messages:
        thought = m.get("reasoning_content") if isinstance(m, dict) and m.get("role") == "assistant" else None
        if isinstance(thought, str) and "⏳ " in thought:
            thought = _WAITED.sub("", thought)
            m = {**m, "reasoning_content": thought}
        if not isinstance(thought, str) or "** ·" not in thought:
            out.append(m)
            continue
        parts, rest = _parts(thought, runs) if offered else ([], thought)
        goes_on = bool(rest.strip() or m.get("content") or m.get("tool_calls"))
        if whole and goes_on and parts and all(call.get("whole") for _, call in parts):
            out.append({"role": "assistant", "content": "", "reasoning_content": f"held-{secrets.token_hex(12)}", HELD: "".join(call["whole"] for _, call in parts)})
            out.append({**m, "reasoning_content": _RECORD.sub(_RAN, rest)})
            continue
        for before, call in parts:
            out += [{"role": "assistant", "content": "", "reasoning_content": _RECORD.sub(_RAN, before), "tool_calls": [{"function": {"name": mini_batch.TOOL_NAME, "arguments": call["args"]}}]},
                    {"role": "tool", "content": call["result"], **({AFTER: [call["told"]]} if call.get("told") else {})}]
        if not parts or goes_on:
            out.append({**m, "reasoning_content": _RECORD.sub(_RAN, rest)})
    return out
