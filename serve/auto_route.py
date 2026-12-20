"""The `auto` alias: one decision per request picks the alias (its adapters) that answers it.

An alias with a `router` (serve.engine.lora.Route) asks the model entry's decisions arm one single-token choice question
in this process (the machinery of /v1/systemone: `systemone.run` -> `Service.decide`, the standard choice system prompt)
at the start of each request, shown a compact view of it. The chosen alias is `request_ctx.routed`: its adapters, pfbase
and context are the request's (`Service.effective_model`), everything else stays the `auto` alias's. Any failure runs the
first choice (the default); the request never fails because of the router.
"""
from __future__ import annotations

import threading
import time

from serve.api import systemone
from serve.api.systemone import LETTERS, SYSTEM

PATH = "/auto-route"                    # the path its decision prompts are booked under
HEAD_CHARS, TAIL_CHARS = 400, 200       # the latest user message, cut to its start and end
SHORT_CHARS = 40                        # a shorter message ("continue") also shows the answer before it
PREV_CHARS = 200
TOOL_NAMES = 3
TASK = ("Choose the adapter set that should write the assistant's reply to the latest user message. Use the facts: "
        "tools offered with a coding, terminal or file task => agent; creative or long-form writing => writer; a "
        "Vietnamese, Korean, Japanese, Chinese or Thai conversation => multilingual; otherwise base. If unsure choose "
        "the first option.")
FALLBACKS = ("timeout", "busy", "error", "low_confidence", "refused")


def text_of(content) -> tuple[str, int]:
    """(the text, the number of pictures) of a message's content (a string or a list of chat content parts)."""
    if isinstance(content, str):
        return content, 0
    texts, images = [], 0
    for part in content if isinstance(content, list) else ():
        if not isinstance(part, dict):
            continue
        if part.get("type") in systemone.IMAGE_TYPES:
            images += 1
        elif isinstance(part.get("text"), str):
            texts.append(part["text"])
    return "\n".join(texts), images


def cut(text: str) -> str:
    return text if len(text) <= HEAD_CHARS + TAIL_CHARS else text[:HEAD_CHARS] + "\n[...]\n" + text[-TAIL_CHARS:]


def view(messages: list[dict], tools: list[dict] | None) -> str:
    """The request as the router sees it, short: the tools, what is not plain text (pictures, a tool result to answer), then the
    latest user message (cut), and the assistant's last answer when that message is short ("thanks, now in English")."""
    users = [i for i, m in enumerate(messages) if m.get("role") == "user"]
    last = users[-1] if users else None
    text, _ = text_of(messages[last]["content"]) if last is not None else ("", 0)
    images = sum(text_of(m.get("content"))[1] for m in messages[last or 0:])
    names = [str(t.get("name")) for t in tools or () if isinstance(t, dict) and t.get("name")]
    lines = ["tools: " + (", ".join(names[:TOOL_NAMES]) + (f" (+{len(names) - TOOL_NAMES})" if len(names) > TOOL_NAMES else "")
                          if names else "none")]
    if images:
        lines.append(f"images: {images}")
    if messages and messages[-1].get("role") == "tool":
        lines.append("the latest message is a tool result to answer")
    if last is not None and len(text) < SHORT_CHARS:
        before = next((text_of(m.get("content"))[0] for m in reversed(messages[:last]) if m.get("role") == "assistant"), "")
        if before:
            lines.append("the assistant's previous answer began: " + before[:PREV_CHARS].replace("\n", " "))
    return "\n".join([*lines, "User:", "<<<", cut(text), ">>>"])


def system_text(route) -> str:
    """With `cache`, the system text of every decision: the standard choice one, then the task and the lettered options. The same
    for every request, so the engine keeps it read (the mark at the end of the system turn) and each turn reads only its view."""
    options = "\n".join(f"{LETTERS[i]}: {about}" for i, (_, about) in enumerate(route.choices))
    return f"{SYSTEM['choice']}\n\nTask: {TASK}\n\nOptions:\n{options}"


def question(route) -> list:
    """The one choice question: its options are the route's choices in order, the first being the default. With `cache` the
    task and options are in the system text (`system_text`) and the question is only its answer line."""
    q = systemone.parse_questions({"questions": {"adapter": {
        "type": "choice", "instructions": TASK, "criteria": {alias: about for alias, about in route.choices}}}})
    for x in q:
        x.compact = route.cache
    return q


def choose(svc, variant, messages: list[dict], tools: list[dict] | None) -> tuple[str, dict]:
    """(the alias that runs this request, what to say about it: {"choice", "p", "ms", "fallback"}). Never raises."""
    route, began = variant.route, time.monotonic()
    default, note = route.choices[0][0], {"choice": route.choices[0][0], "p": None, "fallback": None}
    try:
        decisions = svc.decisions
        arm = decisions.arm(route.arm) if decisions is not None else None
        served = svc.variants().get(arm.alias) if arm is not None else None
        if served is None or served.refused is not None:
            note["fallback"] = "refused"
        else:
            req = systemone.Request([{"type": "text", "text": view(messages, tools)}], question(route), None, False,
                                   system_text(route) if route.cache else "")
            adapter, cancel = svc.request_adapter(arm.alias), threading.Event()
            timer = threading.Timer(route.timeout_s, cancel.set)
            timer.daemon = True
            timer.start()
            try:
                result = systemone.run(req, arm, decisions.tokens(svc.tok), decisions,
                                       lambda prompt: svc.decide(prompt, req.parts, cancel, None, adapter, arm.alias, PATH),
                                       cancel)
            finally:
                timer.cancel()
            answer = result.answers["adapter"]
            note["p"] = round(float(answer["confidence"]), 3)
            if note["p"] < route.threshold:
                note["fallback"] = "low_confidence"
            else:
                note["choice"] = answer["choice"]
    except systemone.Cancelled:
        note["fallback"] = "timeout"
    except systemone.Busy:
        note["fallback"] = "busy"
    except Exception as e:      # the router is an extra: whatever broke it, the request runs as its default
        note["fallback"] = "error"
        print(f"[server] warning: auto route failed: {type(e).__name__}: {e}", flush=True)
    note["ms"] = round((time.monotonic() - began) * 1000.0)
    return note["choice"] if note["choice"] in dict(route.choices) else default, note


def log_line(model: str, note: dict) -> str:
    p = "" if note["p"] is None else f" p={note['p']:.2f}"
    return f"[server] route {model} -> {note['choice']}{p} {note['ms']}ms" + (f" fallback={note['fallback']}" if note["fallback"] else "")
