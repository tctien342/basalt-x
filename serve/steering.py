"""Messages that the user sends while the model works (POST /v1/responses/steer, the WebSocket of serve/responses_ws.py): what the model reads of them, and how the next
request finds them again. serve/live.py takes them in, Service.run puts them into the reply.

- While the model thinks a message goes into the thinking, at the end of a paragraph: the model's own next words follow it.
- While it answers the answer stops there, the message is the user's next turn and a new turn of the assistant follows, all in one run of the engine.
- While one of the server's own tools runs it is a turn of the user behind the result.

The client is told where (`event`). The next request brings the reply back in whatever form that client keeps it, some without the thinking, some with the answers before and
after a message in one piece. So what came in is kept under the digest of the conversation up to there (`heard`, in the store of serve/private_calls.py), and `restored` gives
the model the same words in the same places: word for word what the engine holds when nothing was changed, else as turns of their own. No word of the user is lost with it."""
from __future__ import annotations

import functools
import re
import secrets
import sqlite3

from serve import private_calls, scratch
from serve.api.grammar import REQUEST_KEY as GRAMMAR_KEY
from serve.api.logprobs import REQUEST_KEY as LOGPROBS_KEY

PAUSE, LAST = 150, 60       # tokens a message waits for the end of a paragraph of the thinking, then for the end of a line or a sentence
# measured on Qwen3.8 Flash-Next, 2026-12-30: without the blank line behind it the model ended its turn or wrote on in the user's name in 2 of 7, with it in none of 7
INSIDE = "The user just sent me this while I was thinking. I keep what I have so far and take it into account:\n\n"
CUT = ("[The user interrupted your reply above while you were writing it. It ends where it was cut. Do what this message asks now; do not repeat what you already wrote "
       "unless asked.]\n\n")
MARK, THEN = "_steered", "_then"        # at a message of the assistant: the record of what came in during it; what came behind it (serve/private_calls.py)
KEPT = 4                    # messages kept behind one and the same answer: a user may go back and send another
_SENTENCE = re.compile(r"[.!?…。！？]\s?$")


def refusal(svc, sampling) -> str:
    """Why this request's reply takes no message; "": it does."""
    spec = (sampling or {}).get(GRAMMAR_KEY)
    if isinstance(spec, dict) and spec.get("kind") != "tools":
        return "a structured reply cannot be steered"
    if (sampling or {}).get(LOGPROBS_KEY) is not None:
        return "a reply with logprobs cannot be steered"
    if not (svc.dialect.user_turn and svc.dialect.mini_turns and svc.dialect.whole_calls):
        return "this model's replies cannot be steered"
    return ""


def tagged(steers) -> tuple[str, str]:
    """(what goes into the thinking, the tag that it is found by)."""
    ident = secrets.token_hex(3)
    text = re.sub(r"<(?=/?user_message)", "‹", joined(steers), flags=re.I)
    mark = f'<user_message id="{ident}">'
    return f"{mark}\n{text}\n</user_message>\n\n{INSIDE}", mark


def joined(steers) -> str:
    return "\n\n".join(s.text for s in steers)


def turn_ids(tok, user_turn: str, text: str) -> list[int]:
    """A turn of the user: the text is text, whatever it spells."""
    before, after = user_turn.split("{}")
    return [*tok.encode(before, parse_special=True), *tok.encode(text, parse_special=False), *tok.encode(after, parse_special=True)]


def place(tail: str, fenced: bool, waited: int) -> str | None:
    """What to write before a message where the thinking ends with `tail`; None: not here. The text must fall into the same tokens when a later prompt has it whole."""
    if tail == "\n\n" and not fenced:
        return ""
    if waited < PAUSE:
        return None
    return " \n" if tail.endswith("\n") else "\n\n" if _SENTENCE.search(tail) or waited >= PAUSE + LAST else None


def lead(tail: str) -> str:
    """`place` where the thinking ends whatever stands there."""
    return "" if tail == "\n\n" else " \n" if tail.endswith("\n") else "\n\n"


def event(steers, at: str, **more) -> dict:
    return {"id": steers[0].id, "ids": [s.id for s in steers], "state": "applied", "at": at, "messages": [s.text for s in steers], **more}


def cuts(tok, held: str, behind: str, seg) -> list[int]:
    """Where the last tokens before `behind` begin in the text `held`: an answer that was cut inside a word falls into the same tokens again only with them."""
    at, out = len(held) - len(behind), []
    for t in reversed(seg[-4:]):
        piece = tok.decode([t])
        if "\ufffd" in piece:
            break
        at -= len(piece)
        out.append(at)
    return out[::-1] if out and out[-1] >= 0 else []


# ---- what is kept ----

class _Reply:
    """One reply as its client gets it, for the records."""

    def __init__(self, messages: list, runs):
        self.messages, self.runs, self.now, self.pieces = messages, runs, None, []
        self._next()

    def _next(self):
        self.text, self.thought, self.calls, self.inside = [], [], {}, []

    def event(self, ev) -> None:
        if ev.kind in ("content", "reasoning"):
            (self.text if ev.kind == "content" else self.thought).append(ev.text or "")
        elif ev.kind in ("tool_start", "tool_call"):
            self.calls[ev.call.id] = ev.call.name

    def applied(self, x: dict, mark: str | None, behind: dict | None) -> None:
        """`mark`: what stands in the thinking where the message does; `behind`: for one behind the answer, what `restored` needs of it."""
        said = "\n\n".join(x["messages"])
        if behind is None:
            self.inside.append({"mark": mark, "at": x["at"], "text": said})
            return
        if self.now is None:
            self.now = scratch._digests(self.messages)[0]
        text = "".join(self.text)
        ident = self._keep(scratch.after(self.now, text, self.calls.values()), {"next": [{**behind, "text": said}]})
        self.pieces.append({"id": ident, "text": text, "thought": "".join(self.thought), "next": said})
        self.now.update(scratch._turn("assistant", text, self.calls.values()))
        self.now.update(scratch._turn("user", scratch._TAGGED.sub("", said)))
        self._next()

    def end(self) -> None:
        if not (self.inside or self.pieces):
            return
        ident = self._keep(scratch.after(self.now or scratch._digests(self.messages)[0], "".join(self.text), self.calls.values()), {}) if self.inside else None
        if self.pieces:             # for a client that knows nothing of the user's message between them
            whole = "".join([*(p["text"] for p in self.pieces), *self.text])
            self._keep(scratch.after(scratch._digests(self.messages)[0], whole, self.calls.values()), {"pieces": self.pieces, "last": ident})
        self.pieces = []
        self._next()

    def _keep(self, digest: str, more: dict) -> str:
        ident = f"steer-{digest}"
        was = self.runs.get(ident) or {}
        if "next" in more:
            more = {"next": [*(n for n in was.get("next", ()) if n["text"] != more["next"][0]["text"]), *more["next"]][-KEPT:]}
        try:
            self.runs.put({**was, **({"inside": self.inside} if self.inside else {}), **more, "id": ident})
        except sqlite3.Error as exc:                    # the client has the message, and the next prompt too when it sends that back
            print(f"[server] warning: a message to a running reply is not kept: {str(exc)[:120]}", flush=True)
        return ident


def heard(run):
    """For `Service.run`: every message that was taken in ends in one ("user", event) of the reply, and what came in is kept for the next request."""
    @functools.wraps(run)
    def with_messages(self, *args, live=None, **kw):
        place = (self.request_ctx.__dict__.get("prepared") or {}).get("sent_as")
        reply = run(self, *args, live=live, **kw)
        if live is None or live.no_steer:
            yield from reply
            return
        kept = _Reply(place or [], self.system_tools.calls)
        try:
            for kind, x in reply:
                if live.dropped:
                    yield from (("user", e) for e in live.taken_back())
                if kind == "event":
                    kept.event(x)
                elif (kind, x) == ("guard", "call") and kept.calls:     # the last one is taken back
                    kept.calls.popitem()
                elif kind == "user" and x["state"] == "applied":
                    x = dict(x)
                    kept.applied(x, x.pop("_mark", None), x.pop("_behind", None))
                elif kind == "done":
                    kept.end()
                    yield from (("user", e) for e in live.over())
                yield kind, x
        except GeneratorExit:
            raise
        except BaseException:
            yield from (("user", e) for e in live.over())
            raise
        finally:
            reply.close()
            kept.end()
    return with_messages


# ---- the next request ----

def known(messages: list, runs) -> list:
    """The messages of a request, as the client sent them, with a mark at each answer during or behind which a message came in."""
    ends: list[int] = []
    digests = scratch._digests(messages, ends)[1][::-1]
    found = runs.some([f"steer-{d}" for d in digests]) if digests else {}
    if not found:
        return messages
    out = list(messages)
    for digest, end in zip(digests, ends):
        if f"steer-{digest}" in found:
            out[end] = {**out[end], MARK: f"steer-{digest}"}
    return out


def _squashed(text: str) -> str:
    return "".join(text.split())


def restored(messages: list[dict], runs, offered: bool, whole: bool) -> list[dict]:
    """The messages with every word that the user sent during an answer in its place. `offered` and `whole` as in private_calls.restored, which comes after this one."""
    if not any(isinstance(m, dict) and MARK in m for m in messages):
        return messages
    rows, kept = [], {}

    def record(ident):
        if ident not in kept:
            kept[ident] = runs.get(ident) or {}
        return kept[ident]
    for m in messages:
        pieces = record(m[MARK]).get("pieces") if isinstance(m, dict) and MARK in m else None
        if pieces:
            begin = len(rows)
            while begin and rows[begin - 1].get("role") == "assistant":
                begin -= 1
            run = [*rows[begin:], m]
            rows[begin:] = _apart(run, pieces, record(m[MARK]).get("last"))
        else:
            rows.append(m)
    out, cut = [], None                 # `cut`: what the next message, the user's, is told with
    for i, m in enumerate(rows):
        if cut is not None:
            m, cut = {**m, "content": cut}, None
        rec = record(m[MARK]) if isinstance(m, dict) and MARK in m else None
        if rec is None:
            out.append(m)
            continue
        m = {k: v for k, v in m.items() if k != MARK}
        thought = m.get("reasoning_content") or ""
        for x in rec.get("inside", ()):
            there = x["mark"] and x["mark"] in thought and (whole if x["at"] == "thinking" else offered and runs.get(x["mark"]) is not None)
            if not there:
                out.append({"role": "user", "content": x["text"]})
        after = rows[i + 1] if i + 1 < len(rows) else {}
        if after.get("role") == "user" and isinstance(after.get("content"), str):
            said = _squashed(after["content"])
            if (then := next((n for n in rec.get("next", ()) if _squashed(n["text"]) == said), None)) is not None:
                m[THEN] = then
                cut = CUT + after["content"].strip() if then.get("cut") else None
        out.append(m)
    return out


def _apart(run: list[dict], pieces: list[dict], last: str | None) -> list[dict]:
    """The answers of one reply, which a client keeps without the user's messages between them, with those."""
    out, rest = [], [{k: v for k, v in m.items() if k != MARK} for m in run]
    for p in pieces:
        m = rest[0]
        content, thought = m.get("content") or "", m.get("reasoning_content") or ""
        at = private_calls._behind(content, 0, p["text"])
        if at is not None and (len(rest) == 1 or content[at:].strip()):
            by = private_calls._behind(thought, 0, p["thought"]) or 0
            rest[0] = {**m, "content": content[at:].lstrip("\n"), **({"reasoning_content": thought[by:].lstrip("\n")} if thought else {})}
            out.append({"role": "assistant", "content": content[:at], **({"reasoning_content": thought[:by]} if by else {}), MARK: p["id"]})
        elif at is not None:
            out.append({**rest.pop(0), MARK: p["id"]})
        out.append({"role": "user", "content": p["next"]})
    if last:
        rest[-1] = {**rest[-1], MARK: last}
    return [*out, *rest]

