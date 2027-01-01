"""Private calls that come back from a client.

A reply's calls of `internal_mini_batch` run inside it; the client sees a record of each in the thinking (mini_batch.notice). A client that sends the thinking back
(pi, Claude Code, Codex) sends that record as if the model had written it, and the model then takes its own results for an invention, says so to the user and does the
work again. So each record carries an id, the call and its result are kept under it (magic_call.Runs, `<config>.calls.sqlite`), and the next prompt has the call and
its result in the record's place, as the model saw them: word for word what the engine holds of this part of the reply (`Held`), so that nothing of it is read again,
up to the first call where that is not known or the client changed something; from there each call and its result as messages of their own. A record without them is
marked as run by the server.

A client has all thinking in one field and all answer text in another, so the order of the two is kept here: `said`, the answer text that went out before the call."""
import base64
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
AGAIN = "Your last tool call repeated itself, so it was stopped and not run: write it again, shorter or in parts."       # the system's words where it was dropped (Service.run)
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


def as_text(tok, ids: list[int], literals, pad: str) -> tuple[str, list]:
    """(the text that a prompt says `ids` with, a picture as one `pad`; the spans in it that only spell a control token, as the output of a tool may)."""
    control = {got[0]: t for t in literals if len(got := tok.encode(t, parse_special=True)) == 1}
    spelled = re.compile("|".join(map(re.escape, sorted(literals, key=len, reverse=True))) or r"(?!)")
    text, plain, begin = "", [], 0
    for i in range(len(ids) + 1):
        if i < len(ids) and ids[i] not in control:
            continue
        words = tok.decode(ids[begin:i]) if i > begin else ""
        plain += [(len(text) + m.start(), len(text) + m.end()) for m in spelled.finditer(words)]
        text += words
        if i < len(ids) and not (control[ids[i]] == pad and i > 0 and ids[i - 1] == ids[i]):
            text += control[ids[i]]
        begin = i + 1
    return text, plain


class Held:
    """What the engine holds of a running reply behind its last record, for the prompt of the next request."""

    def __init__(self, tok, literals, pad: str):
        self.tok, self.literals, self.pad = tok, literals, pad
        self.goes_on(None)

    def goes_on(self, at: int | None, lead: str = "") -> None:
        """The reply's next part begins at token `at`, with `lead` before it."""
        self.at, self.lead, self.said, self.pictures = at, lead, [], []

    def take(self, prompt: list[int], begin: int, answer: str = "") -> dict:
        """This part, to where the thinking goes on after the result; the reply began at token `begin`. `answer`: what closes that thinking at once, the start of the next part."""
        text, plain = as_text(self.tok, prompt[begin if self.at is None else self.at:], self.literals, self.pad)
        by, text = len(self.lead), self.lead + text.removesuffix(answer)
        # `whole` is what releases up to 30f read: they know nothing of the other three, and write such a call by the template
        part = {"held" if plain or self.pictures or "".join(self.said).strip() else "whole": text, "plain": [(a + by, b + by) for a, b in plain], "said": "".join(self.said), "pictures": [base64.b64encode(p).decode("ascii") for p in self.pictures]}
        self.goes_on(len(prompt), answer)
        return {k: v for k, v in part.items() if v}


def keep(runs, shown: str, body: str | None, results: list, held: dict | None = None, told: str = "", user: str = "") -> str:
    """The record `shown` with an id under which the call (its arguments as JSON text) and its results are kept; as it was when they cannot be. `held`: of `Held.take`.
    `told`: what the system said behind the result; `user`: what the user did (serve/steering.py)."""
    try:
        args = _arguments(body)
        head, rest = shown.lstrip("\n").split("\n", 1)
        ident = uuid.uuid4().hex[:12]
        shown = shown[:len(shown) - len(shown.lstrip("\n"))] + f"{head.rstrip()} · {ident}{head[len(head.rstrip()):]}\n{rest}"
        runs.put({"id": ident, "shown": shown.strip(), "args": args, "result": mini_batch.packed(results), **(held or {}), **({"told": told} if told else {}), **({"user": user} if user else {})})
    except Exception as exc:                    # noqa: BLE001 - the reply goes on without it
        print(f"[server] a private call is not kept: {type(exc).__name__}: {str(exc)[:120]}", flush=True)
    return shown


def dropped(runs, held: dict | None) -> str:
    """The record of a call that was dropped because it repeated itself, private or the client's: kept with what stands in its place, the words AGAIN. `held`: of
    `Held.take`. `args` and `result` are for a release before this one, which writes every record as a call."""
    ident = uuid.uuid4().hex[:12]
    shown = f"**🧮 Tools** · a call repeated itself, so it was dropped and is written again · {ident}"
    try:
        runs.put({"id": ident, "shown": shown, "dropped": True, "args": {}, "result": AGAIN, **(held or {})})
    except Exception as exc:                    # noqa: BLE001 - the reply goes on without it
        print(f"[server] a dropped call is not kept: {type(exc).__name__}: {str(exc)[:120]}", flush=True)
    return f"\n\n{shown}\n\n"


def thought_cut(runs, held: dict | None, gap: str) -> str:
    """The record of a loop that was dropped from the thinking; the thinking goes on behind it, after `gap` (which a client may strip). `held`: of `Held.take`."""
    ident = uuid.uuid4().hex[:12]
    shown = f"**🧮 Tools** · the thinking repeated itself, so the repeated part was dropped · {ident}"
    try:
        runs.put({"id": ident, "shown": shown, "dropped": True, "thinking": True, "args": {}, "result": "", "gap": gap, **(held or {})})
    except Exception as exc:                    # noqa: BLE001 - the reply goes on without it
        print(f"[server] a cut in the thinking is not kept: {type(exc).__name__}: {str(exc)[:120]}", flush=True)
    return f"\n\n{shown}\n\n"


def ident_of(record: str) -> str | None:
    """The id in a record of `keep`."""
    return m[1] if (m := _HEAD.search(record)) else None


def _arguments(body: str | None) -> dict:
    """The arguments of a call; of one that is no JSON its text, as the model wrote it."""
    try:
        args = json.loads(body or "")
    except ValueError:
        args = None
    return args if isinstance(args, dict) else {"calls": body or ""}


def _parts(thought: str, runs, offered: bool) -> tuple[list, str]:
    """([(the thinking before a call, the kept call)], the thinking after the last). Not `offered`: only of calls that were dropped."""
    parts, at, begin = [], 0, 0
    while m := _HEAD.search(thought, at):
        call = runs.get(m[1])
        if call and (offered or call.get("dropped")) and thought.startswith(call["shown"], m.start()):
            parts.append((thought[begin:m.start()].strip(), call))
            at = begin = m.start() + len(call["shown"])
        else:
            at = m.end()
    return parts, thought[begin:].lstrip("\n") if parts else thought


def _behind(content, at: int, said: str) -> int | None:
    """Where the answer `content` goes on behind the text `said`, looked for from `at` on; None when that is not what stands there. A client may trim its pieces."""
    if not (said := said.strip()):
        return at
    if not isinstance(content, str):
        return None
    at += len(content) - at - len(content[at:].lstrip())
    return at + len(said) if content.startswith(said, at) else None


def _whole(call: dict) -> str:
    return call.get("held") or call.get("whole") or ""


def _stands(thought: str, call: dict) -> bool:
    """Whether the thinking before a call is still what the model wrote there. Before a loop that was cut out the client has more than what stayed."""
    stayed, thought = "".join(_whole(call).split()), "".join(thought.split())
    return thought.startswith(stayed) if call.get("thinking") else stayed.startswith(thought)


HELD, PLAIN, CUTS = "_held", "_held_plain", "_held_cuts"
THEN = "_then"                          # at an answer: the message of the user that ended it (serve/steering.py)


def _noted(text: str, plain: list, parts: list, picture: str) -> tuple[str, list]:
    """A held text and its spans with what stands in `parts` for a picture that cannot be read any more."""
    places = [m.start() for m in re.finditer(re.escape(picture), text) if not any(a <= m.start() < b for a, b in plain)]
    for at, part in reversed(list(zip(places, parts))):
        if part["type"] != "image":
            by = len(part["text"]) - len(picture)
            text = text[:at] + part["text"] + text[at + len(picture):]
            plain = [(a + by, b + by) if a > at else (a, b) for a, b in plain]
    return text, plain


def put_back(prompt: str, plain: list, cuts: list, messages: list[dict], between: str, picture: str = "") -> tuple[str, list, list]:
    """The rendered prompt with each `held` text in the place of its mark. `between`: what the template writes from there to the thinking of the next message, which
    the text has already; `picture`: how it writes one. The plain spans and cuts behind move with it."""
    for m in messages:
        if not isinstance(m, dict) or HELD not in m:
            continue
        mark, text, spans, parts = m["reasoning_content"], m[HELD], m.get(PLAIN) or [], m.get("content") or []
        at = prompt.find(mark)
        if at < 0:                              # the template leaves old thinking out
            continue
        if parts:
            text, spans = _noted(text, spans, parts, picture)
        end, shown = at + len(mark), "".join(picture if p["type"] == "image" else p["text"] for p in parts).strip()
        rest = between.replace("<|im_end|>", shown + "<|im_end|>", 1)
        end += len(rest) if prompt.startswith(rest, end) else 0
        prompt, by = prompt[:at] + text + prompt[end:], len(text) - (end - at)
        plain = sorted([(a + by, b + by) if a >= end else (a, b) for a, b in plain] + [(at + a, at + b) for a, b in spans])
        cuts = [c + by if c >= end else c for c in cuts] + [at + c for c in m.get(CUTS) or () if not parts]
    return prompt, plain, cuts


def _pictures(call: dict) -> list[dict]:
    return [{"type": "image", "source": f"data:image/png;base64,{p}", "kept": True} for p in call.get("pictures", ())]


def _held(parts: list, message: dict, rest: str, pictures: bool) -> tuple[int, int]:
    """(how many of the calls, from the first, can stand word for word, where the message's answer goes on behind them)."""
    content, at = message.get("content"), [0]
    for before, call in parts:
        behind = _behind(content, at[-1], call.get("said", ""))
        if behind is None or not _whole(call) or not _stands(before, call) or (call.get("pictures") and not pictures):
            break
        at.append(behind)
    left = content[at[-1]:].strip() if isinstance(content, str) else content
    if len(at) > 1 and len(at) > len(parts) and not (rest.strip() or left or message.get("tool_calls")):
        at.pop()                                # the last one ends with an open thinking, and here nothing goes on
    return len(at) - 1, at[-1]


def restored(messages: list[dict], runs, offered: bool, whole: bool = False, pictures: bool = False) -> list[dict]:
    """The messages with the kept calls in the place of their records. `offered`: this prompt has the tool; else, and for a call that is gone, the record says that it ran.
    `whole`: the template writes a thinking as the engine holds it, so a call may stand as `held`: a message with a mark for a thinking, which `put_back` replaces.
    `pictures`: this prompt can have those that the model saw in a call. An answer that a message of the user ended (THEN) stands as `held` with that message."""
    out, taken = [], False

    def as_held(calls):
        text, plain, seen, cuts = "", [], [], []
        for call in calls:
            plain += [(a + len(text), b + len(text)) for a, b in call.get("plain", ())]
            cuts += [c + len(text) for c in call.get("cuts", ())]
            text += _whole(call)
            seen += _pictures(call)
        text += calls[-1].get("gap", "")
        return {"role": "assistant", "content": seen or "", "reasoning_content": f"held-{secrets.token_hex(12)}", HELD: text, PLAIN: plain, **({CUTS: cuts} if cuts else {})}
    for i, m in enumerate(messages):
        if taken:
            taken = False
            continue
        then = m.get(THEN) if isinstance(m, dict) else None
        if then:
            m = {k: v for k, v in m.items() if k != THEN}
        thought = m.get("reasoning_content") if isinstance(m, dict) and m.get("role") == "assistant" else None
        if isinstance(thought, str) and "⏳ " in thought:
            thought = _WAITED.sub("", thought)
            m = {**m, "reasoning_content": thought}
        if then and whole and not m.get("tool_calls") and isinstance(m.get("content"), str) and [x.get("role") for x in messages[i + 1:i + 3]] == ["user", "assistant"] \
                and not set(messages[i + 1]) - {"role", "content"}:
            parts, rest = _parts(thought or "", runs, offered)
            n, at = _held([*parts, (rest, then)], m, ".", pictures)
            if n > len(parts) and not m["content"][at:].strip():
                out.append(as_held([call for _, call in (*parts, (rest, then))]))
                taken = True
                continue
        if not isinstance(thought, str) or "** ·" not in thought:
            out.append(m)
            continue
        parts, rest = _parts(thought, runs, offered)
        goes_on = bool(rest.strip() or m.get("content") or m.get("tool_calls"))
        n, at = _held(parts, m, rest, pictures) if whole else (0, 0)
        if n:
            out.append(as_held([call for _, call in parts[:n]]))
        if at:
            m = {**m, "content": m["content"][at:].lstrip("\n")}
        lead = ""
        for before, call in parts[n:]:
            before, lead = lead + before, ""
            if call.get("thinking"):            # a loop was cut out of the thinking: here it is one again
                lead = before + "\n\n"
                continue
            if call.get("dropped"):             # nothing ran: the system's words alone
                out.append({"role": "assistant", "content": "", "reasoning_content": _RECORD.sub(_RAN, before), AFTER: [AGAIN]})
                continue
            out += [{"role": "assistant", "content": "", "reasoning_content": _RECORD.sub(_RAN, before), "tool_calls": [{"function": {"name": mini_batch.TOOL_NAME, "arguments": call["args"]}}]},
                    {"role": "tool", "content": [{"type": "text", "text": call["result"]}, *_pictures(call)] if pictures and call.get("pictures") else call["result"], **({AFTER: [call["told"]]} if call.get("told") else {})}, *([{"role": "user", "content": call["user"]}] if call.get("user") else [])]
        if not parts or goes_on or then:
            out.append({**m, "reasoning_content": _RECORD.sub(_RAN, lead + rest)})
    return out
