"""Infinity inside the server (serve/infinity has the rules): the messages of a request to an alias of context size "infinity" are folded so that they fit its base.

`Folds.fit` is called at the end of `prepare` (serve/service_prompt.py). What is found by the digests or places of the messages (thinking mode and switch, notes, milestones) is
settled by then on what the client sent, and each word of the server hangs on its message, so a message that stays word for word brings its own along. A fold that is
due is done beside the reply by one thread, one fold at a time for the whole server, as the server's own background work (serve/background.py): it stands still while a request
of the owner runs. Only a request that does not fit waits for its fold, and its stream gets keep-alives.

`Asked` makes the prompts: the question about the old part and the reading ahead of the folded messages come from the code, tools and settings of the request that
found the fold due. The first finds the conversation's cache, the second is what the next request begins with, byte for byte."""
from __future__ import annotations

import contextlib
import threading
import time
from collections import OrderedDict
from dataclasses import dataclass
from types import SimpleNamespace

from serve import infinity, magic_call, private_calls, tool_jobs, uploads, workspace
from serve.api.grammar import REQUEST_KEY as GRAMMAR_KEY
from serve.background import Call
from serve.engine.errors import ClientGone
from serve.infinity import machine
from serve.infinity.budget import budget

WHAT = "Folding a long chat"            # its name in /slots
SEARCH, OPEN = (t["name"] for t in infinity.TOOLS)
CALL_S = 300.0                          # one answer of the model, without the time it stood still; for a request that waits: all of them
TOUCH_S = 20.0                          # so often a fold says that somebody is at it (infinity.core.LEASE)
AWAY_S = 600.0                          # so long an engine that sleeps or is gone is waited for; then the conversation's next request goes on
POLL_S = 2.0
TIDY_S = 86400.0
TEMPERATURE = 0.3
HELLO = {"role": "user", "content": "Hello"}
CONTEXT = "_context"                    # as serve/service_prompt.py


class Stopped(RuntimeError):
    """The engine was needed for something else, or is gone: the fold stays where it is."""


@dataclass
class Asked:
    """How the request that found a fold due makes its prompt: for other messages of the same conversation too."""
    svc: object
    alias: str
    tools: object
    kwargs: dict
    restored: object            # the messages with the server's own calls in the place of their records
    images: object
    max_thinking: bool
    line: str = ""              # the milestone behind the request's last message, which every later request has there

    def __post_init__(self):
        self.model = (self.svc.template, self.svc.dialect)
        self.template = self.svc.chat_template()       # the request's own, also when its alias gets another meanwhile

    def _made(self, messages, tools, kwargs, max_new):
        return self.svc._prepare(self.restored(messages), tools, kwargs, max_new, None, self.images, max_thinking=self.max_thinking and self.svc.thinking_on(kwargs))[:2]

    def next(self, messages: list) -> tuple:
        """(the prompt that the next request begins with, whether it thinks)."""
        if self.line and messages:
            messages = [*messages[:-1], {**messages[-1], CONTEXT: self.line}]
        return self._made(messages, self.tools, self.kwargs, 1)

    def question(self, messages: list, max_new: int) -> tuple:
        """The same without thinking: the levels stay at the top as they are and only the opening of the reply is another. A question that stands alone needs nothing of the conversation."""
        if len(messages) == 1:
            return self._made(messages, None, {"enable_thinking": False}, max_new)
        kwargs = self.kwargs
        if self.svc.thinking_on(kwargs):
            top = kwargs.get("top_effort", kwargs.get("reasoning_effort"))
            kwargs = {**{k: v for k, v in kwargs.items() if k != "reasoning_effort"}, "enable_thinking": False, "top_effort": top or ""}
        return self._made(messages, self.tools, kwargs, max_new)


@dataclass
class Job:
    work: infinity.Work
    asked: Asked


def _read(message: dict, calls) -> list:
    """What the model reads for this message: the server's own calls in it and what the server says behind it."""
    rows = private_calls.restored(tool_jobs.restored([message], calls), calls, True, pictures=True)
    said = [text for m in rows for text in (*m.get(uploads.AFTER, ()), *filter(None, (m.get(CONTEXT),)))]
    return [*rows, *({"role": "system", "content": text} for text in said)]


class Folds:
    """`busy()`: why the engine is not free although no request runs (serve.dream.busy_of), None when it is. `job`: who writes the notes (serve/helper.py), nobody: the alias of the conversation."""

    def __init__(self, svc, path: str, busy=lambda: None, job=None):
        tools, self.job = svc.system_tools, job
        self.busy, self.sizes = busy, OrderedDict()
        self.past = infinity.Infinity(infinity.Store(path), lambda text: len(svc.tok.encode(text, parse_special=False)), lambda text: tools.hide(text), lambda m: _read(m, tools.calls),
                                      lambda text: print(f"[server] infinity: {text}", flush=True))
        self.jobs: OrderedDict[int, Job] = OrderedDict()            # by the fold's row, the oldest first
        self.cond, self.halt = threading.Condition(), threading.Event()

    # ---- a request ----

    def fit(self, svc, messages: list, tools, kwargs: dict, restored, images, max_thinking: bool, max_new, offered: bool) -> tuple:
        """(the messages to send, the answer's limit, what the console is told or None, the fold that is due or None). `offered`: the request has the two private tools. ValueError: Infinity cannot work with this request."""
        base, fixed = svc.request_context(), self._fixed(svc, messages, tools, kwargs)
        asked = Asked(svc, svc.request_model, tools, kwargs, restored, images, max_thinking)
        turn = self.past.turn(messages, base, fixed, offered)
        if waited := turn.sync and turn.work is not None:
            turn = self._first(asked, messages, base, fixed, offered)
        if turn.problem:
            raise ValueError(f"context size Infinity: {turn.problem}")
        if turn.notice:
            print(f"[server] infinity: {turn.notice}", flush=True)
        if max_new and max_new > 0:                         # a long answer is cut to the room, the conversation is not refused for it
            max_new = min(max_new, max(1000, base - fixed - turn.tokens - base // 50))
        return turn.messages, max_new, {**turn.fold, "state": "sync"} if waited and turn.fold else turn.fold, Job(turn.work, asked) if turn.work else None

    def _fixed(self, svc, messages: list, tools, kwargs: dict) -> int:
        """The tokens of what comes with every request of this kind: the server's own part, the client's system text, the tools, the template's words."""
        lead = next((i for i, m in enumerate(messages) if m.get("role") != "system"), len(messages))
        text = svc.render_text([*messages[:lead], HELLO], tools, kwargs)[0]
        if (n := self.sizes.get(text)) is None:
            n = self.sizes[text] = len(svc.tok.encode(text, parse_special=True))
            while len(self.sizes) > 32:
                self.sizes.popitem(last=False)
        return n

    def _first(self, asked: Asked, messages: list, base: int, fixed: int, offered: bool):
        """The folds that a request cannot do without. When the model gives no notes in time they come from the log."""
        waiting = getattr(asked.svc.request_ctx, "waiting", None)
        beat, until, cancel = waiting() if waiting else lambda: None, time.monotonic() + CALL_S, threading.Event()

        def tick():
            beat()
            if time.monotonic() > until:
                raise TimeoutError(f"no notes in {CALL_S:.0f} s")
        call = Call(asked.svc.background, cancel, WHAT)             # in nobody's books: the request that waits for it is the owner's
        try:
            who = self._writer(asked)
            return self.past.settle(messages, base, fixed, lambda req: self._ask(asked, req, call, tick, who), offered, alone=who is not None)
        except ClientGone:
            raise
        except Exception as exc:                                    # noqa: BLE001 - the reply goes on without the model's notes
            print(f"[server] infinity: {type(exc).__name__}: {str(exc)[:160]}; the notes come from the log", flush=True)
            return self.past.settle(messages, base, fixed, tools=offered)

    def _writer(self, asked: Asked) -> str | None:
        """The alias that was chosen for the notes, while it is served and has room for what the conversation's has; None: that one, which has the conversation in its cache."""
        svc, who = asked.svc, self.job.choice() if self.job else None
        if not who or who == asked.alias:
            return None
        v, own = (svc.variants().get(name) for name in (who, asked.alias))
        return who if v is not None and v.refused is None and own is not None and svc.alias_context(v) >= svc.alias_context(own) else None

    def _ask(self, asked: Asked, req: dict, call: Call, tick, who: str | None = None) -> str:
        """The model's answer to a question of serve/infinity/summary.py."""
        if self.job:
            self.job.ran(who or asked.alias)
        form = {"type": "json_schema", "json_schema": {"name": "notes", "strict": True, "schema": req["schema"]}}
        sampling = {"temperature": TEMPERATURE, "presence_penalty": 0.0, "frequency_penalty": 0.0, **({GRAMMAR_KEY: spec} if (spec := asked.svc.grammar_for(None, None, None, form)) else {})}
        return self._run(asked, lambda: asked.question(req["messages"], req["max_tokens"]), req["max_tokens"], sampling, call, tick, keep=False, who=who)

    @staticmethod
    def _run(asked: Asked, make, max_new: int, sampling: dict, call: Call, tick, keep: bool, who: str | None = None) -> str:
        """One run of the engine with the settings of the conversation's alias, or of `who`, on this thread; `tick` is called all the while and may raise."""
        svc, ctx = asked.svc, asked.svc.request_ctx
        was, text, done = dict(ctx.__dict__), [], None
        try:
            ctx.__dict__.clear()
            ctx.path, ctx.model, ctx.session, ctx.arrived, ctx.background, ctx.keep, ctx.template_now = None, who or asked.alias, None, time.time(), call, keep, None if who else asked.template
            prompt, thinking = make()
            with contextlib.closing(svc.run(prompt, thinking, [], svc.limited(prompt, max_new), sampling, call.cancel)) as steps:
                for kind, x in steps:
                    tick()
                    if kind == "event" and x.kind == "content":
                        text.append(x.text or "")
                    elif kind == "done":
                        done = x
        finally:
            svc.drop_embeddings()
            ctx.__dict__.clear()
            ctx.__dict__.update(was)
        if call.cancel.is_set() or done is None or done["finish"] == "cancel":
            raise Stopped("the engine was needed for something else")
        if done["finish"] == "length" and max_new > 1:
            raise ValueError(f"it did not end in {max_new:,} tokens (finish length)")
        return "".join(text)

    # ---- beside the replies ----

    def begin(self, job: Job, line: str = "") -> None:
        """The request is prepared: its fold may be worked on. `line`: the milestone it was told."""
        job.asked.line = line
        with self.cond:
            self.jobs.pop(job.work.row["id"], None)                 # one that waits was taken over by this
            self.jobs[job.work.row["id"]] = job
            self.cond.notify()

    def start(self) -> threading.Thread:
        thread = threading.Thread(target=self._loop, name="infinity", daemon=True)
        thread.start()
        return thread

    def stop(self) -> None:
        self.halt.set()
        with self.cond:
            self.cond.notify()

    def _loop(self) -> None:
        tidied = None
        while not self.halt.is_set():
            if tidied is None or time.monotonic() - tidied > TIDY_S:
                tidied = time.monotonic()
                try:
                    self.past.store.tidy()
                except Exception as exc:                            # noqa: BLE001 - the thread outlives any fault
                    print(f"[server] infinity: tidying: {type(exc).__name__}: {str(exc)[:160]}", flush=True)
            with self.cond:
                if not self.jobs:
                    self.cond.wait(60.0)
                job = self.jobs.popitem(last=False)[1] if self.jobs else None
            if job is not None:
                self.fold(job)

    def fold(self, job: Job) -> None:
        """One fold to its end. Whatever stops it leaves it where it is, for the next request of the conversation."""
        work, began = job.work, time.monotonic()
        try:
            while work.state in machine.WORKING:
                who = self._writer(job.asked)
                try:
                    work.step(lambda req: self._beside(job, lambda call, tick: self._ask(job.asked, req, call, tick, who)), lambda messages: self._warm(job, messages), who is not None)
                except TimeoutError:                                # an answer that was no use, and the log has it
                    pass
            info = work.info
            print(f"[server] infinity: {work.state}, {info['before']:,} -> {info['after']:,} tokens, {info['nodes']} notes, {time.monotonic() - began:.0f} s", flush=True)
        except infinity.Lost:                                       # another request goes on with it, or the conversation was deleted
            pass
        except Exception as exc:                                    # noqa: BLE001 - never harms a reply
            print(f"[server] infinity: a fold stays at {work.state}: {type(exc).__name__}: {str(exc)[:160]}", flush=True)
            with contextlib.suppress(Exception):
                work.leave()

    def _warm(self, job: Job, messages: list) -> None:
        plain = {"temperature": 0.0, "quality_mode": "quality", "expert_prior": "off", "prompt_mode": "quality"}      # as serve/warm.py
        try:
            self._beside(job, lambda call, tick: self._run(job.asked, lambda: job.asked.next(messages), 1, plain, call, tick, keep=True))
        except TimeoutError as exc:                                 # the next request reads it itself
            print(f"[server] infinity: read ahead: {exc}", flush=True)

    def _beside(self, job: Job, run):
        """`run(call, tick)` when the engine is there and no request of the owner runs; one that comes meanwhile holds it."""
        svc, cancel, touched = job.asked.svc, threading.Event(), time.monotonic()

        def alive():
            nonlocal touched
            if self.halt.is_set():
                raise Stopped("the server ends")
            if time.monotonic() - touched >= TOUCH_S:
                touched = time.monotonic()
                job.work.touch()
        until = time.monotonic() + AWAY_S
        while why := self._away(job.asked):
            if time.monotonic() > until:
                raise Stopped(why)
            alive()
            self.halt.wait(POLL_S)
        with svc.background.call(cancel, WHAT) as call:
            while call.waits() and not cancel.wait(0.1):
                alive()
            if cancel.is_set():
                raise Stopped("the engine was needed for something else")
            clock = svc.background.clock
            call.svc, began = svc, clock() - call.stood

            def tick():
                alive()
                now, since = clock(), call.since                    # another thread may end the hold meanwhile
                if now - began - call.stood - (now - since if since else 0.0) > CALL_S:
                    raise TimeoutError(f"no answer in {CALL_S:.0f} s")
            return run(call, tick)

    def _away(self, asked: Asked) -> str | None:
        """Why the engine cannot work for this conversation now. Stopped: it will not, with what the request had."""
        svc, v = asked.svc, asked.svc.variants().get(asked.alias)
        if v is None or v.refused or (svc.template, svc.dialect) != asked.model:
            raise Stopped("the model or the alias is another one now")
        if not svc.loaded() or svc.external_sleep or getattr(svc.engine, "asleep", False) is True:
            return "the engine is not loaded"
        return self.busy()

    # ---- what the model, the page and the user ask for ----

    def look_up(self, svc, messages: list):
        """`ask(tool, args)`: the two private tools, over the history of the request that asks."""
        limit = budget(svc.request_context(), 0).spill

        def ask(tool: str, args: dict) -> dict:
            if gone := set(args) - ({"query"} if tool == SEARCH else {"ref", "offset", "max_tokens"}):
                raise ValueError(f"{tool} has no field {', '.join(sorted(gone))}")
            if tool == SEARCH:
                got = self.past.search(messages, str(args.get("query") or ""))
                return {**got, "summary": f"{len(got['results'])} places in this conversation"}
            got = self.past.open(messages, str(args.get("ref") or ""), limit, args.get("offset") or 0, args.get("max_tokens"))
            return got if "error" in got else {**{"ref" if k == "id" else k: v for k, v in got.items()}, "summary": f"{got['id']}: {len(got['text']):,} characters"}
        return ask

    def view(self, svc, chat: dict) -> dict | None:
        """What the model has of a saved chat of the console (serve/chats.py); None: nothing is folded."""
        v = svc.variants().get((chat.get("settings") or {}).get("model"))
        return self.past.look(self._as_asked(svc, chat), svc.alias_context(v) if v is not None else None)

    def forget(self, svc, chat: dict, others=()) -> None:
        """`others`: saved chats that stay and begin like it, its main chat or forks."""
        self.past.forget(self._as_asked(svc, chat), (self._as_asked(svc, c) for c in others))

    @staticmethod
    def _as_asked(svc, chat: dict) -> list:
        """The messages of a saved chat as a request of the page brings them to `fit`: files as their parts (ui/src/features/chat/attach.ts `partOf`), then the steps of
        `prepare` that change what a message says. What the page adds to a question is in no digest (infinity.history)."""
        rows = []
        for m in chat.get("messages") or []:
            text = m.get("content") if isinstance(m.get("content"), str) else ""
            files = [{"type": "text", "text": f"[The file {f.get('name')} is not kept any more.]\n"} if not f.get("url") else
                     {"type": "image_url", "image_url": {"url": f["url"]}, "filename": f.get("name")} if str(f.get("type")).startswith("image/") else
                     {"type": "file", "file": {"filename": f.get("name"), "file_data": f["url"]}} for f in m.get("files") or [] if isinstance(f, dict)]
            rows.append({**{k: m[k] for k in ("role", "reasoning_content", "tool_calls", "tool_call_id") if m.get(k)}, "content": [*files, *([{"type": "text", "text": text}] if text else [])] if files else text})
        tools, scripts = svc.system_tools, svc.system_tools.scripts
        messages = svc.dialect.openai_to_messages({"messages": rows})[0]
        messages = workspace.seen(messages, tools.scratch.given if tools.scratch is not None else {}, tools.files)[0]
        messages = uploads.named(messages, lambda: False)[0]
        return magic_call.folded(messages, SimpleNamespace(get=scripts.get, put=lambda run: None))[0] if scripts is not None else messages
