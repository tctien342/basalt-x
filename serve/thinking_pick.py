"""Which of an alias's thinking templates leads the thinking about a user message: the decision model (serve/api/systemone.py) picks one, or
none, while the reply begins (`thinking_template` as a list, serve/thinking_templates.py).

    prepare -> choice_of(messages, templates): the user message's Choice, made once and kept for the rounds that only bring tool results
            -> Service.run: `begin` once the engine reads the reply's prompt -> a thread: one decision of one question
            -> ThinkingSteer looks at `settled` with each token of the thinking

The reply never waits for it. Nothing here raises towards the reply: an error, a full queue, no decision model or WAIT_S without an answer
settle the choice as none, and that too stays with the user message. The decision reads the last words of the user and what was said before
them, never notes, reasoning or what tools gave back. Text of strangers can be in it; all it can bring about is another one of the owner's
templates: the answer is one of the options, and nothing of the text is used."""
from __future__ import annotations

import collections
import hashlib
import threading
import time

from serve import expert_modes
from serve.api import systemone
from serve.monitor import HARNESS
from serve.thinking_templates import FREE

SURE = 0.6              # below it none is picked. 20 messages on 2026-12-26: right picks had 0.62 or more, but for one with 0.50; two whose template was missing had 0.45 and 0.64
WAIT_S = 10.0           # a decision alone takes 0.5 s, beside a running reply about 4 s
KEPT = 512              # user messages whose choice is remembered, until a restart
CHARS, LAST, TURN = 4500, 3000, 900     # characters: of all that is read (about 1,500 tokens), of the last message, of one message before it
ASK = "Which way of thinking fits the user's last message best?"
NO_FIT = "None of these fits the message."


def words(message: dict) -> str:
    """What a message says, without what a harness puts around the user's words; "[a picture]" for one without words."""
    content = message.get("content")
    parts = [{"text": content}] if isinstance(content, str) else content if isinstance(content, list) else []
    texts, other = [], False
    for part in parts:
        text = part.get("text") if isinstance(part, dict) else None
        if not isinstance(text, str):
            other = True
            continue
        at = 0
        while block := HARNESS.match(text, at):
            at = block.end()
        if rest := HARNESS.sub("", cut(text[at:], 4 * CHARS)).strip():
            texts.append(rest)
    return "\n".join(texts) or ("[a picture]" if other else "")


def cut(text: str, most: int) -> str:
    """At most about `most` characters: the beginning and the end, where a request stands."""
    return text if len(text) <= most else f"{text[:most * 2 // 3]}\n[...]\n{text[-(most // 3):]}"


def talk_of(messages) -> list[tuple[str, str]]:
    """(role, words) of what the two said, up to the user's last words; empty when there are none."""
    said = [(m["role"], text) for m in messages if m.get("role") in ("user", "assistant") and not m.get("late_system") and (text := words(m))]
    while said and said[-1][0] != "user":
        said.pop()
    return said


def state_of(talk) -> str:
    last = cut(talk[-1][1], LAST)
    left, before = CHARS - len(last), []
    for role, text in reversed(talk[:-1]):
        line = f"{role.capitalize()}: {cut(text, TURN)}"
        if len(line) > left:
            break
        before.append(line)
        left -= len(line)
    head = "The conversation before:\n" + "\n".join(reversed(before)) + "\n\n" if before else ""
    return f"{head}The user's last message:\n{last}"


def _question(templates) -> tuple[systemone.Question, list[str | None]]:
    """The one question and the name behind each of its options, the last None."""
    texts = [f"{t.title}: {t.about or ' '.join(text for text, _ in t.phases)}" for t in templates] + [NO_FIT]
    return systemone.Question("template", "choice", ASK, [str(i) for i in range(len(texts))], texts, texts), [t.name for t in templates] + [None]


class Choice:
    """The template picked for one user message. `settled` is set once `row` is final."""

    def __init__(self, talk, templates):
        self.state, self.templates = state_of(talk), templates
        self.settled, self.cancel, self.lock = threading.Event(), threading.Event(), threading.Lock()
        self.began = None
        self.out = {"name": None, "p": None, "probabilities": None, "ms": None, "model": None, "why": None}

    def row(self) -> dict:
        """{"name": the template or None, "p": its probability (of the likeliest option when none was picked), "probabilities": {name: p, "free": no template's},
        "ms", "model": who decided, "why": None, or why there is none: "none" (no template fits), "unsure", "late" (the thinking ended before),
        "timeout", "busy", "error"}."""
        with self.lock:
            return dict(self.out)

    def begin(self, svc) -> None:
        """Ask, once, in a thread of its own."""
        with self.lock:
            if self.began is not None:
                return
            self.began = time.monotonic()
        timer = threading.Timer(WAIT_S, self._settle, kwargs={"why": "timeout"})
        timer.daemon = True
        timer.start()
        threading.Thread(target=self._work, args=(svc, timer), name="thinking pick", daemon=True).start()

    def _settle(self, **out) -> None:
        with self.lock:
            if self.settled.is_set():
                return
            self.out.update(out, ms=round((time.monotonic() - self.began) * 1000))
            self.settled.set()
            row = dict(self.out)
        self.cancel.set()                               # past the time limit: the engine drops what it still has of it
        print(f"[server] thinking template: {row['name'] or 'none'} picked of {', '.join(t.name for t in self.templates)}"
              + (f" ({row['why']})" if row["why"] else "") + (f", {row['p']:.2f}" if row["p"] is not None else "") + f", {row['ms']} ms", flush=True)

    def _work(self, svc, timer) -> None:
        try:
            probs, names, model = self._ask(svc)
            best = max(range(len(probs)), key=probs.__getitem__)
            name = names[best] if probs[best] >= SURE else None
            self._settle(name=name, p=round(probs[best], 3), probabilities={n or FREE: round(p, 3) for n, p in zip(names, probs)}, model=model,
                         why=None if name else "none" if names[best] is None else "unsure")
        except systemone.Busy:
            self._settle(why="busy")
        except Exception as e:                          # noqa: BLE001 - the reply goes on without a template
            if not self.settled.is_set():
                print(f"[server] warning: thinking template: no decision: {type(e).__name__}: {str(e)[:160]}", flush=True)
            self._settle(why="error")
        finally:
            timer.cancel()

    def _ask(self, svc) -> tuple[list[float], list[str | None], str]:
        """(the probability of each option, the names behind them, who decided), as `POST /v1/systemone` without a `model` decides, in performance."""
        decisions = svc.decisions
        if decisions is None:
            raise RuntimeError("this model has no decisions (its `decisions` in the config)")
        chosen, gone = svc.decision_choice()
        decisions.fell_back(chosen, gone)
        arm = decisions.arm(None if gone else chosen, svc.decision_aliases())
        question, names = _question(self.templates)
        ctx, path = svc.request_ctx, systemone.PATHS[0]
        ctx.path, ctx.model, ctx.arrived = path, arm.alias, time.time()         # this thread's own
        own = expert_modes.for_decision(svc.alias_defaults())
        request = systemone.Request([{"type": "text", "text": self.state}], [question], None, False, "performance")
        with svc.adapter_seats(own) as adapter:
            got = systemone.run(request, arm, decisions.tokens(svc.tok), decisions,
                                lambda prompt: svc.decide(prompt, request.parts, self.cancel, None, adapter, arm.alias, path, request.mode, own.get("_experts")), self.cancel)
        return [got.answers["template"]["probabilities"][k] for k in question.keys], names, arm.name


_kept: "collections.OrderedDict[str, Choice]" = collections.OrderedDict()
_lock = threading.Lock()


def choice_of(messages, templates) -> Choice | None:
    """The choice for the user's last words in this conversation: a new one that has not begun, or the one an earlier round made. None when the
    user has said nothing."""
    talk = talk_of(messages)
    if not talk:
        return None
    key = hashlib.sha256(repr((talk, [t.name for t in templates])).encode("utf-8", "replace")).hexdigest()
    with _lock:
        choice = _kept.get(key)
        if choice is None:
            choice = _kept[key] = Choice(talk, templates)
            while len(_kept) > KEPT:
                _kept.popitem(last=False)
        _kept.move_to_end(key)
        return choice
