"""Service: the engine behind a lock, with request bookkeeping and the metrics the stats page reads."""
from __future__ import annotations

import collections
import contextlib
import inspect
import math
import sys
import threading
import time
from pathlib import Path
from typing import Iterator

from serve.engine.errors import EngineDied, EngineError, EngineSilent, KvRoomRefused
from serve.api.grammar import GPROMPT_KEY, REQUEST_KEY as GRAMMAR_KEY
from serve.api.logit_bias import REQUEST_KEY as BIAS_KEY
from serve import expert_modes, magic_call, mini_batch, private_calls, scratch, steering, thinking_templates, tool_jobs, tool_prompt, workspace
from serve.api import systemone
from serve.frontend import Event, OutputParser, ends_in_a_quote, forced_call, openai_to_messages
from serve.util import vram
from serve.prompt import CLIP_KEY, CTX_SLACK, REPLY_KEY, PromptText, overflow_error
from serve.markup import TOOL_RETRY_MIN_ROOM, ToolMarkupHold, dead_markup_tail, markup_names, tool_retry_note
from serve.util.text import IM_END, Detokenizer, StopMatcher, stop_strings
from serve.engine.image_source import ImageRefused
from serve.engine.vision import IMAGE_WAITING_BYTES, VIDEO_REQUEST_BYTES, AutoVision
from serve.api.logprobs import DONE_KEY, KEEP_KEY, REQUEST_KEY as LOGPROBS_KEY, Channels as LogprobChannels, entry as logprob_entry
from serve.service_core import (ANSWER_RESERVE_MIN, KEEPALIVE_S, KV_GROW_ERR, LOOP_MEM_ERR, QUEUE_BEAT_S, QUOTE_CONTINUE_MAX,
                                RATE_SAMPLES, RamShort, ServiceCore, WRAP_SOFT_MAX, done_line, pass_effective, prompt_tokens_seen, request_timings)
from serve.service_core import _MaxThinkingIds, _MaxThinkingText  # noqa: F401
from serve.service_core import (GEN_PROMPT, LOG_FIRST_LINES, LOG_MAX_LINES, Outcome, REASONING_CLOSE,  # noqa: F401
                                REASONING_WRAP_UP, REQUESTS_SHOWN, spill_of)
from serve.service_load import ServiceLoad
from serve.service_status import ServiceStatus
from serve.service_prompt import ServicePrompt, continued_reply, conversation_keys  # noqa: F401
from serve.service_raw import ServiceRaw
from serve.service_sleep import ServiceSleep
from serve.service_stream import ServiceStream
from serve.service_think import AROUND, ServiceThink, ThinkWatch, at_text_boundary, can_close_thinking, in_code, phase_sampling, whole_text, without_loop
from serve.service_turn import ServiceTurn
from serve.thinking_circles import Circles
from serve.service_finish import ServiceFinish


def guard_free(sampling) -> bool:
    """The loop guard may watch the reply: no grammar, or only the grammar of tool calls, which waits for the model's
    own call opener (the engine exempts the call it then holds). A grammar of the answer holds the reply itself."""
    spec = (sampling or {}).get(GRAMMAR_KEY)
    return not spec or (isinstance(spec, dict) and spec.get("kind") == "tools")

# the same call of the server's own tools with the same result, in a row, in a reply of the console's chat: then the model is told, then the reply ends
REPEAT_TOLD, REPEAT_END = 5, 8
REPEATED = ("You have made the same call with the same arguments five times in a row, and its result was the same each time. Calling it again changes nothing: "
            "do something else, or answer with what you have and say what is missing.")

# the parser's states while no block, or message, of the reply is open yet: thinking may still come first
UNOPENED = ("between", "header")

# diagnostics, off unless the server flag sets them
DEBUG = False            # --debug: one line per request plus the raw model text


class Service(ServiceLoad, ServiceStatus, ServicePrompt, ServiceRaw, ServiceStream, ServiceTurn, ServiceFinish,
              ServiceThink, ServiceSleep, ServiceCore):
    def share_model_state(self, primary: Service) -> None:
        """Share request bookkeeping across replicas of one model."""
        self.pool_gpu = self.gpu_index
        primary.pool_gpu = primary.gpu_index
        self.accounting = primary
        self.status_lock = primary.status_lock
        self.history = primary.history
        self.monitor = primary.monitor
        self.request_ctx = primary.request_ctx

    @steering.heard
    @scratch.heard
    def run(self, ids, thinking, tools, max_new, sampling, cancel, force=None, session=None,
            live=None, stream_tools: bool = True, pin_session: bool = False, on_taken=None, page: bool = False) -> Iterator[tuple[str, object]]:
        """Yield ("event", Event) as text arrives, ("ping", None) as heartbeat, then ("done", {...}).
        `force`: the opening of the call the reply must make (see prepare). `live` (serve.live.LiveRequest): the state
        this updates, and the answer-now signal that closes the thinking at its next clean point. A request with
        logprobs also gets ("logprobs", (channel, entry, index)) for each generated token ahead of the events of its
        text: channel "reasoning", "content" or "tool" (call `index`'s tokens), entry in OpenAI's shape
        (serve/api/logprobs.py). A reply that a thinking template leads also gets ("steer", mark) (ThinkingSteer.events), a mark with text
        ahead of the reasoning event that is that text. `page`: the console's chat asks; it also gets ("step", ...) (Monitor.told) when the server's own
        tools begin to run and when they are done, and once ("fold", ...) when the old part of the conversation is folded (serve/folds.py),
        and ("guard", "thinking" or "answer") where the loop guard closed the thinking or ended the reply, ("guard", "repeat") where one call of the server's own tools came REPEAT_END times
        in a row with the same result, which ends the reply, ("guard", "call") when the last call, of which
        parts went out, is taken back. A message of the user that `live` took in meanwhile
        gives ("user", event) where it is read, or at the end if it was not (serve/steering.py). `on_taken` (a call, or None): run on the engine's first token, the moment it has
        the prompt and answers it. A progress line or a heartbeat is no evidence of that — the engine's PT line
        comes before it asks the KV pool for room — so a request that ends before a token never runs it."""

        if live is not None:
            live.thinking = bool(thinking)
            live.no_steer = live.no_steer or steering.refusal(self, sampling) or ("" if "stop_soon" in inspect.signature(self.engine.generate).parameters else "this engine cannot be steered")
        spec = (sampling or {}).get(GRAMMAR_KEY)
        prepared = self.request_ctx.__dict__.pop("prepared", {})
        parallel = (sampling or {}).get("parallel_tool_calls") is not False
        if parallel and isinstance(spec, dict) and spec.get("parallel") is False:
            parallel = False
        if waiting := prepared.get("script_calls"):         # a script goes on and needs more of the client's tools: the model has nothing to read yet
            self.drop_embeddings()
            for call in waiting if parallel else waiting[:1]:
                yield "event", Event("tool_call", call=call)
            if live is not None:
                live.state = "finished"
            yield "done", {"finish": "stop", "completion_tokens": 0, "reused": 0, "timings": None, "reasoning_tokens": 0}
            return
        # of the server's own tools, in one reply. The console's chat has no limit unless the user set one there or at the alias: Stop, the loop guard, the context and `again` end it
        most_calls = (getattr(self.request_ctx, "most_calls", None) if page else None) or self.alias_defaults().get("max_tool_calls") or ("none" if page else mini_batch.MAX_BATCHES)
        most_calls = math.inf if most_calls == "none" else most_calls
        remind = getattr(self.request_ctx, "remind", None) if page else None
        last_call, again = None, 0                      # the last call with its result, and how often it came in a row
        ran, switcher = prepared.get("thinking_mode"), prepared.get("thinking_switcher")   # the alias's thinking mode, and what lets the model change it (serve/thinking_modes.py)
        if not thinking and self.grammar_engine and (self.dialect.thinks_in_blocks or (
                (self.dialect.grammar_bans_thinking or (force and self.dialect.closes_message_for_call))
                and isinstance(spec, dict))):
            # the grammar guard lets a reply think only when the request does: it holds the reply from its first token
            # and never opens a thinking block. A reply of blocks without a grammar gets the one that only forbids
            # thinking
            sampling = {**(sampling or {}), GRAMMAR_KEY: dict(
                spec if isinstance(spec, dict) else {"kind": "text", "calls": bool(tools)}, think=False)}
        steer = prepared.get("steer")                   # a thinking template leads this reply (serve/thinking_templates.py), or one that is picked meanwhile
        prompt0 = ids                                   # the prompt as prepared: its token count anchors the context milestone
        max_thinking = thinking and isinstance(ids, (_MaxThinkingIds, _MaxThinkingText))
        budget = self.reasoning_budget(sampling) if thinking else None
        budget_asked = budget           # the request's own budget, before the answer room
        budget_req = sampling
        budget_ready = False
        ranks = {"off": 0, "observe": 1, "full": 2}
        engine_guard = self.guard_mode()
        requested = (sampling or {}).get("loop_guard", self.alias_defaults().get("loop_guard", engine_guard))
        if not isinstance(requested, str) or requested not in ranks:
            raise ValueError("loop_guard: expected off, observe, or full")
        guard_mode = min(ranks[requested], ranks[engine_guard])
        if (sampling or {}).get("repeat_ok") is True:
            guard_mode = 0
        guard_markers = None
        loop_seen = False       # the reply repeated itself and was stopped, or its thinking was closed for it
        if guard_mode and self.dialect.loop_guard and (getattr(self.engine, "info", {}) or {}).get("continuous"):
            close = self.tok.encode(self.dialect.reasoning_close.strip(), parse_special=True)
            tool = self.tok.encode(self.dialect.call_open, parse_special=True)
            if len(close) == len(tool) == 1:
                guard_markers = (close[0], tool[0])
        def wide_until():   # max thinking: the close token the engine's wide expert routing runs until
            close_ids = self.tok.encode(self.dialect.reasoning_close.strip(), parse_special=True)   # the </think> token itself
            return close_ids[0] if len(close_ids) == 1 else None
        think_wide = wide_until() if self.dialect.max_thinking and isinstance(ids, (_MaxThinkingIds, _MaxThinkingText)) else None
        circles = Circles() if thinking and guard_mode and self.dialect.loop_guard and guard_free(sampling) and not force else None
        guard_terminated = False
        guard_dropped = False   # a call the loop guard stopped, or a private one too long, was dropped and no further one is allowed (once per reply)
        redone = False          # before that: a call that repeated itself was dropped, and the model told to write it again (once per reply)
        turned = False          # a loop was dropped from the thinking, and the thinking went on (once per reply)
        chosen = bool(force)    # the client asked for a call: the server wrote its opening
        call_n = 0              # tokens of the private call being written (across passes)
        call_open = self.tok.encode(self.dialect.call_open, parse_special=True)   # its opener, where a dropped call resumes
        closed_by_server = False   # the server closed the thinking (budget, loop, answer now, a turn that ended in it)
        sampling = self.with_defaults(sampling)   # the request's own fields win
        prepared["quality_mode"] = self.quality_mode(sampling)
        if sampling and any(k in sampling for k in ("_loop_guard_wire", "_think_wide", "_think_hold", "_quality_call")):
            sampling = {k: v for k, v in sampling.items() if k not in ("_loop_guard_wire", "_think_wide", "_think_hold", "_quality_call")}
        sampling = expert_modes.with_digest(sampling)
        # A request that runs its thinking at its own temperature needs the tag that ends it: the engine reads the
        # reply's picks, so the serve sends the token id, or the ordinary tokens that spell it. Apply the model and
        # launch defaults first so they get the same IDs as an explicit request.
        if (thinking or switcher is not None) and sampling is not None and sampling.get("thinking_temperature") is not None:
            sampling = dict(sampling)
            if sampling.get("think_close") is None:
                sampling["think_close"] = self.think_close_id()
            if sampling.get("think_close_seq") is None:
                seq = self.think_close_seq()
                if 1 < len(seq) <= 4:
                    sampling["think_close_seq"] = ",".join(str(i) for i in seq)
        prepared["expert_mode"] = (sampling or {}).get("expert_mode")
        prepared["expert_prior"] = prior if (prior := (sampling or {}).get("expert_prior")) != "off" else None
        prepared["adaptive_k"] = (sampling or {}).get("adaptive_k") or None
        inbox = live if live is not None and not live.no_steer else None       # messages of the user to this reply (serve/steering.py)
        hold_ids = None             # the engine ends a pass at a paragraph's end until one of these tokens comes
        if (steer is not None or inbox is not None) and (getattr(self.engine, "info", None) or {}).get("think_hold"):
            close = self.tok.encode(self.dialect.reasoning_close.strip(), parse_special=True)
            if len(close) == 1:
                hold_ids = (close[0], call_open[0] if len(call_open) == 1 else -1)
        call_close = self.tok.encode(self.dialect.call_close, parse_special=True)
        # a faster mode leaves nothing out inside a tool call: the engine is told the tokens around one
        quality_call = (call_open[0], call_close[0]) if (prepared["quality_mode"] not in (None, "quality") or prepared["expert_prior"]) and len(call_open) == len(call_close) == 1 else None
        parser = self.dialect.parser_for_prompt(ids, self.tok, thinking, tools, stream_tools=stream_tools, grammar=spec)
        mini_input = prepared.get("mini")                # the private helper is on: its regex default text
        mini_python = bool(prepared.get("mini_python"))
        note_store = self.note_store() if prepared.get("mini_notes") else None
        mini_notes = note_store.bound(self.request_model, session, bool(prepared.get("mini_search"))) if note_store else None
        mini_tools = self.system_tools.session(prepared["mini_tools"], self.request_model, self.mini_sandbox) if prepared.get("mini_tools") else None
        pictures = getattr(self.embeddings, "pictures", None) or []
        if mini_tools is not None:
            mini_tools.pictures, mini_tools.thinking = list(getattr(self.embeddings, "sent", None) or []), switcher
        mini_skills = self.alias_skill_session() if prepared.get("mini_skills") else None
        if mini_tools is not None:
            mini_tools.skills, mini_tools.place = mini_skills, prepared.get("scratch")
            mini_tools.fixed, mini_tools.terminal, mini_tools.agent = isinstance(spec, dict) and spec.get("kind") != "tools", workspace.in_terminal(tools), bool(tools)
            mini_tools.page, mini_tools.past = page, prepared.get("past")
        call_most = workspace.CALL_TOKENS if mini_tools is not None and mini_tools.works else mini_batch.MAX_CALL_TOKENS
        parser.mini = mini_input is not None
        if parser.mini:                                 # a call named like one of this request's items is the private call too
            parser.mini_items = (*(t for t in mini_batch.CORE_TOOLS if mini_tools is None or t not in mini_tools.off),
                                 *(mini_tools.names if mini_tools is not None else ()),
                                 *(("internal_python",) if mini_python else ()),
                                 *(mini_batch.NOTE_TOOLS if mini_notes is not None else ()),
                                 *((mini_batch.SEARCH_TOOL,) if prepared.get("mini_search") else ()),
                                 *(mini_batch.SKILL_TOOLS if mini_skills is not None else ()))
        if mini_skills is not None and self.dialect.mini_turns is not None:
            # a client skill tool call that addresses an attached alias skill runs as our own helper item instead
            parser.skill_route = mini_skills.client_items
        wait = private_calls.Waiting()
        batches, mini_cache = 0, []                     # private batches run; each engine run's (reused, prompt)
        told = private_calls.Held(self.tok, self.literals, self.dialect.image_pad) if self.dialect.whole_calls else None      # what no record tells yet of the reply
        if force and hasattr(parser, "set_forced_opening"):
            parser.set_forced_opening(force)
        self.dialect.configure_tool_calls(parser, force, parallel=parallel)
        declared = [t.get("name") for t in tools or [] if t.get("name")]
        # The answer's text from a call opener at the start of a line is held until the reply shows whether it was a
        # call, so a reply that ends in call markup the parser did not read can be written again (once) in its place.
        hold = ToolMarkupHold(armed=bool(declared) and isinstance(parser, OutputParser) and not force)
        buffered_calls = hasattr(parser, "call_retry_prompt")
        retry_call = buffered_calls and bool(declared) and not force and not hold.armed
        markup_retried = None                          # the retry's report for the done line
        parser_done = False                            # the retry finished the parser early
        block_mark = prepared.get("block_mark") if thinking else None   # where the global notes block starts (the engine's mark)
        block_text = isinstance(ids, PromptText)
        deferred_evs = []                              # final parser events held until logprobs flush
        detok, n, finish = Detokenizer(self.tok, self.marks), 0, "length"
        lp_channels = LogprobChannels(thinking) if (sampling or {}).get(LOGPROBS_KEY) is not None else None
        thinking_n = 0                                 # tokens written while thinking
        wrap_up = None                                 # why the server closed the thinking itself: "budget" or "loop"
        answered = False                               # any content or tool event emitted (for block-structured dialects)
        call_start = None                              # first buffered call in this reply, across passes
        rejected = []                                  # earlier rejected calls and their logprobs, in wire order
        fallback = []                                  # original text and logprobs until the retry answers
        stop_list = stop_strings(sampling)
        stops = StopMatcher(stop_list) if stop_list else None

        jobs = None                                     # serve/tool_jobs.py: calls that go on beside the reply
        if mini_tools is not None and tool_prompt.JOB in mini_tools.names and mini_tools.place is not None and not mini_tools.fixed and stops is None and lp_channels is None:
            jobs = mini_tools.jobs = tool_jobs.Jobs(self.system_tools.jobs, mini_tools.place).came_back()
        pausing, waited = False, 0                      # the thinking goes on to a paragraph's end, for a message of the user; its tokens since
        first_max, thought_first, bias = None, thinking, (sampling or {}).get(BIAS_KEY)     # what a new answer behind such a message starts with again
        to_client = False                               # a call of the client's tools went out: the reply ends with it
        open_call, whole_call = None, False             # the one of which only parts went out so far; whether one went out whole
        said, gap = "", False                           # the answer's last characters out; a batch ran after them

        def apart(evs):
            """Answer text that resumes after a private batch is set apart from the answer text before it (a paragraph,
            mini_batch.resume_gap) in the client's stream only: the model's ids stay as it wrote them."""
            nonlocal said, gap, to_client, open_call, whole_call
            out = []
            for ev in evs:
                if ev.kind == "tool_start":
                    to_client, open_call = True, ev.call.id
                elif ev.kind == "tool_call":
                    to_client = whole_call = True
                    open_call = None
                if ev.kind == "content" and ev.text:
                    if gap:
                        ev, gap = Event("content", mini_batch.resume_gap(said, ev.text) + ev.text), False
                    said = (said + ev.text)[-2:]
                    if told is not None:
                        told.said.append(ev.text)
                out.append(ev)
            return out

        def cut(evs):
            """The events with the answer text cut at a stop string (which never matches a batch's gap), the answer's own
            call markup held back, set apart."""
            if fallback and any(ev.kind in ("tool_start", "tool_call") or (ev.kind == "content" and ev.text)
                                for ev in evs):
                fallback.clear()
            if stops is None:
                return apart(hold.push(evs))
            out = []
            for ev in evs:
                if stops.hit is not None:
                    break                               # nothing after the stop string
                if ev.kind == "content":
                    text = stops.push(ev.text or "")
                    if text:
                        out.append(Event("content", text))
                    continue
                held = stops.flush()                    # a stop string does not span a tool call or thinking
                if held:
                    out.append(Event("content", held))
                out.append(ev)
            return apart(hold.push(out))
        has_grammar = isinstance((sampling or {}).get(GRAMMAR_KEY), dict)
        one_call = self.dialect.forced_call_ends_reply and bool(force) and force.rstrip().endswith(">")     # a named choice: the reply is that one call
        opening = []                                    # without thinking the prompt ends with the forced opening:
        forced_now = bool(force and not thinking)
        opening_text = (self.dialect.nothink_lead + force) if forced_now else ""
        if forced_now:                                  # the parser reads it as if the model had written it
            opening, force = parser.feed(self.as_written(opening_text)), None
        reopen_force = None                             # the opening that forces a call when thinking reopens (force_call_on_reopen)
        left_thinking = False                           # a thinking block closed with no answer or call after it
        was_thinking = False                            # the model has thought in this reply
        if self.force_call_on_reopen and thinking and tools and force is None and self.dialect.thinks_in_blocks:
            try:
                reopen_force = forced_call("required", tools, self.dialect.forced_opening)[1]
            except ValueError:
                reopen_force = None
        tail = ""                                       # the last characters written (the newlines before a call)
        reused0 = None                                  # reused prefix of the request's first engine run
        prompt_ms0 = None                               # the first engine run's prompt read time
        seen0 = None                                    # the prompt tokens that run got through
        timings, before = None, None                    # this request's timings; the engine's `last` before it
        raw_ids = []                                    # every generated id (--debug)
        emb = getattr(self.embeddings, "path", None)
        # identity token: only a DONE line replaces engine.last, so a request without one records no stale figures
        engine_last0 = getattr(self.engine, "last", None)
        path = getattr(self.request_ctx, "path", None)   # the API path serving this request
        # parallel requests keep their own status and rate window; otherwise self.status / self.rate
        par = bool(getattr(self.engine, "batch", 0))
        st = {} if par else self.status
        rate = collections.deque(maxlen=RATE_SAMPLES) if par else self.rate
        wait_key = object()                             # this request's entry in self.waiting
        arrived = getattr(self.request_ctx, "arrived", None) or time.time()
        # when the engine starts reading the prompt; an engine that does not say has no queue of its own, so the
        # request is admitted when the server hands it over
        background = getattr(self.request_ctx, "background", None)
        stamps, takes_stamps = {}, "stamps" in inspect.signature(self.engine.generate).parameters
        kv_refused = None                               # "admit" or "grow": the KV pool had no room for it
        with self.status_lock:
            self.status["queued"] += 1
            if not par:
                self.waiting[id(wait_key)] = {"api": "anthropic" if path == "/v1/messages" else "openai",
                                              "model": getattr(self.request_ctx, "model", None) or self.model,
                                              "prompt_tokens": len(ids), "started": time.time()}

        def anew():
            """A message of the user ended the answer: the next one starts as a reply does, with its own limits."""
            nonlocal thought, budget, budget_ready, closed_by_server, batches, sampling, thinking_closed, reopen_closes, closed_early, quoted_n, watch, guard_dropped, redone, turned, call_n, hold, stops
            nonlocal answered, call_start, steer, left_thinking, was_thinking, detok, tail, said, gap, parser_done, finish
            thought, budget, budget_ready = 0, budget_asked if thinking else None, False
            closed_by_server = thinking_closed = closed_early = guard_dropped = redone = turned = answered = left_thinking = was_thinking = gap = parser_done = False
            batches = reopen_closes = quoted_n = call_n = 0
            if circles is not None:
                circles.fresh()
            sampling = {k: v for k, v in {**(sampling or {}), BIAS_KEY: bias}.items() if k != GPROMPT_KEY and (k != BIAS_KEY or v is not None)}
            watch, hold, stops, call_start = ThinkWatch(), ToolMarkupHold(armed=bool(declared) and isinstance(parser, OutputParser)), StopMatcher(stop_list) if stop_list else None, None
            detok, tail, said, finish = Detokenizer(self.tok, self.marks), "", "", "length"
            parser.reopen_thinking() if thinking else parser.reopen_answer()
            parser.mini_ok, parser.think_open = True, False
            if steer is not None:
                steer.close()
                steer = thinking_templates.ThinkingSteer(steer.template) if thinking and steer.template is not None else None
                if steer is not None:
                    steer.start()
                st["steer"] = steer
            live.answer_now.clear()
            live.state = "thinking" if thinking else "answering"
        try:
            turn = contextlib.ExitStack()
            if not (yield from self._wait_turn(cancel, wait_key, turn)):    # cancelled while queued
                yield "done", {"finish": "cancel", "completion_tokens": 0, "reused": 0, "timings": None,
                               "reasoning_tokens": 0}
                return
            with turn:
                if hasattr(self.engine, "request_lines"):
                    turn.enter_context(self.engine.request_lines())
                if tools and hasattr(parser, "pending_tool_call"):
                    # A retry replaces the parser. Poll the one decoding the current attempt.
                    self.monitor.watch_tool(turn, lambda limit: None if cancel.is_set() else parser.pending_tool_call(limit))
                try:
                    self._start_request(st, rate, par, wait_key, path, ids, max_new, prepared)
                    st["ran"] = ran                     # and what it runs in
                    st["steer"] = steer                # the slot's row says what leads the thinking while it goes on
                    # restart a dead or unloaded engine; parallel requests serialize this start on the fifo
                    try:
                        with (self.fifo if par else contextlib.nullcontext()):
                            self.ensure_loaded()
                        sampling = self.for_engine(sampling, budget_req)
                        q2 = (sampling or {}).get("missed_q2")
                        st["missed_q2"] = None if q2 == "off" else q2
                        st["layer_runs"] = (sampling or {}).get("layer_runs")
                        st["prompt_mode"] = "performance" if (sampling or {}).get("prompt_mode") == "performance" else None
                        gprompt0 = None
                        if forced_now and has_grammar:
                            if isinstance(ids, PromptText) and ids.tail:
                                tail_n = len(self.tok.encode(ids.tail, parse_special=True))
                                ids, max_new = ids.resolve(max_new, self.request_context())
                                gprompt0 = len(ids) - tail_n
                            elif not isinstance(ids, PromptText):
                                tail_n = len(self.tok.encode(opening_text, parse_special=True))
                                gprompt0 = len(ids) - tail_n
                            if gprompt0 is not None and 0 < gprompt0 < len(ids):
                                sampling = {**(sampling or {}), GPROMPT_KEY: gprompt0}
                            else:
                                gprompt0 = None
                    except BaseException:
                        with self.status_lock:
                            st["busy"] = False
                        raise
                    with self.status_lock:
                        started = time.time()
                        st.update(prompt_tokens=len(ids), max_tokens=max_new, started=started, n_ctx=self.request_context())
                        if par and self.live_reqs and list(self.live_reqs.values())[-1][0] is st:
                            self.status.update(prompt_tokens=len(ids), max_tokens=max_new, started=started)
                        self.last_request_at = started
                    if not takes_stamps:
                        stamps["admitted"] = started
                    before = getattr(self.engine, "last", None)
                    last_print = time.time()
                    if live is not None:
                        live.state = "prompt"
                    prompt, thought = ids, 0            # reasoning tokens so far
                    # answer now stops an engine that takes `stop_soon` at its own pace (see the pass below)
                    soft_stops = "stop_soon" in inspect.signature(self.engine.generate).parameters
                    closed_early = False                # the thinking was already closed once
                    thinking_closed, reopen_closes = False, 0
                    quoted, quoted_n, marker = False, 0, ""   # the answer ended inside a quote: its marker is text
                    pt_settled = False                  # the engine's PT line was applied to the total cap
                    notified = False                    # `on_taken` has run: the engine has a token
                    watch = ThinkWatch()
                    reply_at = None                     # the prompt's token count where this reply's own tokens begin (once a pass continues it)
                    adapter = turn.enter_context(self.adapter_seats(sampling))    # seated until the request ends
                    adapter = self.loop_reply(adapter, thinking, prepared.get("reasoning_effort"), background)     # held for the whole reply
                    st["loop"] = adapter.get("loop")
                    if thinking and prepared.get("ctx_line"):   # sent as written, so a client that echoes reasoning sends it back
                        opening = [Event("reasoning", prepared["ctx_line"] + "\n"), *opening]
                    room_exhausted = False
                    pass_hit_cap = False
                    if page and prepared.get("context_fold"):
                        yield "fold", prepared["context_fold"]
                    for ev in opening:
                        yield "event", ev
                    if steer is not None:               # that it began; the first words are the model's
                        for mark in steer.take():
                            yield "steer", mark
                    while True:
                        # answer now stops the engine at its own pace: the tokens it still writes are kept, so the
                        # next pass extends exactly what it holds and reads only the close
                        soft = threading.Event() if soft_stops else None
                        more = {"stop_soon": soft} if soft is not None else {}
                        more.update(adapter)
                        # A thinking budget caps the pass itself, so the engine stops on the budget's token and holds
                        # exactly what was kept: the next pass extends its live state instead of reading the overshoot
                        # again through the prompt path (which rounds differently from decoding). A text prompt the
                        # engine may clip learns its cap, and so its budget, from the engine's count (below).
                        # If the explicit reserve already leaves only one token, clipping cannot lower that
                        # budget further. Cap the first window before the engine can draft past the boundary.
                        fixed = max_new > 1 and self.answer_room != "auto" and self.answer_room >= max_new - 1
                        if thinking and not budget_ready and (fixed or not (isinstance(ids, PromptText) and ids.clip)):
                            budget = self.answer_budget(budget_req, max_new, budget, max_thinking=max_thinking)
                            budget_ready = True
                        if thinking and budget_ready and budget and self.answer_reserve(max_new, max_thinking=max_thinking):
                            # what else was written (calls, a template's text) and what the context cut off the limit come
                            # out of the thinking's share, so the answer keeps its reserve
                            share = self.thinking_room(max_new, max_thinking=max_thinking) - (n - thought)
                            budget = min(budget, max(thought + 1, share))
                        cap = max_new - n
                        may_think = parser.state == "reasoning" or (
                            thinking and parser.state in UNOPENED and not thinking_n and not answered)
                        capped = bool(budget) and may_think and budget - thought < cap
                        if capped:
                            cap = max(1, budget - thought)
                        room = steer.room() if steer is not None and may_think else None
                        steer_capped = room is not None and room < cap      # a thinking that never ends: the template's limit
                        if steer_capped:
                            cap = room
                        pausing = inbox is not None and inbox.due and n > 0 and parser.state == "reasoning"
                        if pausing:                     # past PAUSE one by one: the words go in at the first line or sentence that ends
                            cap = min(cap, max(1, steering.PAUSE - waited))
                        # The request's own budget may cap a clipped text prompt's pass before the answer room lowers
                        # that budget (below): the pass still ends on it, and the reply goes on after it.
                        cut_pass = capped
                        if pin_session:
                            more = {**more, "pin_session": True}
                        if takes_stamps:
                            more = {**more, "stamps": stamps}
                        if background is not None and background.holdable():
                            more = {**more, "background": background}
                        pass_sampling, phase_thinking = phase_sampling(sampling, thinking, may_think)
                        phase_stopped = False
                        if isinstance(ids, PromptText) and ids.clip and not isinstance(prompt, PromptText):
                            pass_sampling = {**(pass_sampling or {}), CLIP_KEY: True}
                        if block_mark and isinstance(prompt, PromptText) == block_text:    # a byte offset for text, an index for ids
                            pass_sampling = {**(pass_sampling or {}), "_mark": block_mark}
                        if not getattr(self.request_ctx, "keep", True):     # a call of the server's own (serve/background.py)
                            pass_sampling = {**(pass_sampling or {}), KEEP_KEY: 0}
                        if guard_markers is not None and guard_free(sampling) and not force:
                            pass_sampling = {**(pass_sampling or {}), "_loop_guard_wire": (
                                guard_mode, int(parser.state == "reasoning"), *guard_markers)}
                        if hold_ids is not None and pausing:
                            pass_sampling = {**(pass_sampling or {}), "_think_hold": (1, *hold_ids, bool(parser.fence) | (2 if tail.endswith("\n") else 0))}
                        elif hold_ids is not None and steer is not None and parser.state == "reasoning" and (stop_at := steer.hold()) is not None:
                            pass_sampling = {**(pass_sampling or {}), "_think_hold": (stop_at[0], *hold_ids, stop_at[1])}
                        if think_wide is not None and thinking and may_think:
                            pass_sampling = {**(pass_sampling or {}), "_think_wide": think_wide}
                        if quality_call is not None:
                            pass_sampling = {**(pass_sampling or {}), "_quality_call": quality_call}
                        pass_last0 = getattr(self.engine, "last", None)
                        gen = self.lora_room.generate(
                            lambda: self.engine.generate(prompt, cap, pass_sampling, cancel, embeddings=emb,
                                                         session=session, **more) if emb
                            else self.engine.generate(prompt, cap, pass_sampling, cancel, session=session, **more),
                            cancel, stamps if takes_stamps else None, first=n == 0)
                        n_pass0 = n
                        seg, wrap, leaving = [], False, False   # this pass's tokens; budget reached; consumer left
                        call_long = False               # the private call ran past its limit: dropped below

                        def is_rest_of_ctx() -> bool:
                            ctx_now = self.request_context()
                            if not (isinstance(ids, PromptText) and ids.clip and ctx_now > 0):
                                return False
                            if isinstance(prompt, PromptText):
                                if prompt.n is None:
                                    return False
                                prompt_n = prompt.n
                            else:
                                prompt_n = len(prompt)
                            return max_new - n_pass0 == ctx_now - CTX_SLACK - prompt_n
                        over = False                    # the budget was reached in a pass it does not cap: stopping soon
                        looped = False                  # the wrap is for a loop event or code-block limit, not the budget
                        native_close = False
                        guarded = False                 # ... and it is the loop guard's
                        loop_cut = around = False       # ... and the loop was dropped; and the thinking goes on
                        piled = False                   # ... a loop in changing words (serve/thinking_circles.py)
                        loop_reason = ""                # human-readable reason for the loop/stagnation wrap log line
                        steered = False                 # a template's text goes in at the paragraph's end this pass stopped at
                        reopened = False                # the wrap is for a second thinking block: write a forced call
                        halted = False                  # the pass was asked to end for a message of the user
                        paused = False                  # it wrote the end of a paragraph, and that is what it was to do
                        cut_here = False                # the answer ends here, for such a message
                        words = []                      # those that go into the thinking here
                        asked = False                   # the wrap is the client's answer now
                        drained = False                 # the pass ran to the engine's DONE
                        resumed = False                 # stopped for answer now, but not at a point to close: go on
                        ended_thinking = False          # the turn ended inside the thinking
                        opens = False                   # the thinking is over: write the forced call's opening
                        mini_call = None                # the private call that ended this pass (its arguments' JSON)
                        forced_answer_lead = None       # overrides answer_lead_for(tools) when reopened thinking is closed
                        has_more = getattr(self.engine, "has_buffered_token", None)
                        mark_chars = tuple(dict.fromkeys((
                            "<",
                            "[",
                            *(s[0] for s in (getattr(self, "marks", None) or {}).values() if isinstance(s, str) and s),
                            *(s[0] for s in (
                                getattr(parser, "think_close", ""),
                                getattr(parser, "call_open", ""),
                                getattr(parser, "call_close", ""),
                                *(getattr(parser, "openers", ()) or ()),
                            ) if isinstance(s, str) and s),
                        )))
                        pending_pieces: list[str] = []
                        pending_ev: Event | None = None

                        def _coalesce(evs_in, flush_tail: bool):
                            nonlocal pending_ev
                            out_evs = []
                            for _ev in evs_in:
                                if lp_channels is None and _ev.kind in ("content", "reasoning"):
                                    if pending_ev is None:
                                        pending_ev = _ev
                                    elif pending_ev.kind == _ev.kind:
                                        pending_ev = Event(_ev.kind, pending_ev.text + _ev.text)
                                    else:
                                        out_evs.append(pending_ev)
                                        pending_ev = _ev
                                else:
                                    if pending_ev is not None:
                                        out_evs.append(pending_ev)
                                        pending_ev = None
                                    out_evs.append(_ev)
                            if flush_tail and pending_ev is not None:
                                out_evs.append(pending_ev)
                                pending_ev = None
                            return out_evs

                        def _drain_pending():
                            nonlocal answered, last_print, pending_ev
                            if pending_pieces:
                                merged = "".join(pending_pieces)
                                pending_pieces.clear()
                                evs_out = cut(parser.feed(merged))
                                if not answered and any(ev.kind in ("content", "tool_start", "tool_call") for ev in evs_out):
                                    answered = True
                                self._note(n, evs_out, st, rate)
                                last_print = self._progress(last_print, st=st)
                                return _coalesce(evs_out, True)
                            if pending_ev is not None:
                                ev_out = pending_ev
                                pending_ev = None
                                return [ev_out]
                            return []

                        try:
                            # a held-back tool argument can leave the stream silent for long: ping after a quiet spell
                            last_out = time.monotonic()
                            for t in gen:
                                if steer is not None and steer.pending and "admitted" in stamps:
                                    steer.choice.begin(self)    # not before: a prompt that comes to the engine behind a decision waits for it
                                if isinstance(ids, PromptText) and ids.n is not None and not pt_settled:
                                    pt_settled = True
                                    max_new, cap, budget, budget_ready = self._settle_text_cap(
                                        ids, thinking, max_new, cap, n_pass0, budget, budget_ready, budget_asked)
                                if thinking and not budget_ready and (not isinstance(ids, PromptText) or ids.n is not None):
                                    budget = self.answer_budget(budget_req, max_new, budget, max_thinking=max_thinking)
                                    budget_ready = True
                                    # the pass the engine settled ends on the budget only if the budget is past its cap;
                                    # a block dialect is still "between" before its thinking block opens (same rule as may_think)
                                    capped = bool(budget) and may_think and budget - thought >= cap
                                if t is None:               # a progress line or a heartbeat, neither an answer
                                    for _ev in _drain_pending():
                                        yield "event", _ev
                                    if isinstance(ids, PromptText) and ids.n is not None and st.get("prompt_tokens") != ids.n:
                                        with self.status_lock:  # the engine has counted the prompt
                                            st.update(prompt_tokens=ids.n, max_tokens=max_new)
                                    self._note_read_reused(st)
                                    last_print = self._progress(last_print, st=st)
                                    last_out = time.monotonic()
                                    yield "ping", None
                                    continue
                                if steer is not None and steer.asked is not None:
                                    break               # the engine wrote past the paragraph's end (it takes no `think_hold`): dropped
                                if paused:
                                    break               # as above
                                if on_taken is not None and not notified:
                                    notified = True
                                    on_taken()               # the engine has the prompt: it is answering it
                                n += 1
                                if t in self.stop_ids:
                                    for _ev in _drain_pending():
                                        yield "event", _ev
                                    if parser.state == "mini":
                                        # the turn ends on a private call: nothing follows it, so its close is final
                                        flushed = parser.feed("", final=True)
                                        mini_call = next((e for e in flushed if e.kind == "mini_batch"), None)
                                        for ev in flushed:
                                            if ev.kind != "mini_batch":
                                                yield "event", ev
                                        if mini_call is not None:
                                            n -= 1          # the end token is not part of the reply: the results follow
                                            break
                                    # When calls close the current message, the close marker flushes any held text.
                                    if (not closed_early
                                            and (can_close_thinking(parser, detok)
                                                 or (self.dialect.closes_message_for_call
                                                     and parser.state == "reasoning" and not detok.pending()))):
                                        n -= 1              # the end token is not part of the reply
                                        ended_thinking = True
                                        break
                                    if (force and not detok.pending()
                                            and ((self.dialect.thinks_in_blocks and not parser.buf
                                                  and parser.state in ("between", "content"))
                                                 or (self.dialect.closes_message_for_call
                                                     and (parser.state in ("content", "header")
                                                          or getattr(parser, "unmatched_empty_call", lambda: False)())))):
                                        n -= 1              # the end token is not part of the reply
                                        opens = True
                                        break
                                    if (parser.state == "content" and quoted_n < QUOTE_CONTINUE_MAX and not detok.pending()
                                            and not parser.buf.strip("\n") and ends_in_a_quote(parser)):
                                        # The marker is the text the model writes about, not the end of its turn: the
                                        # engine ends the turn on the marker wherever it stands, so the reply goes on
                                        # with it as text.
                                        n -= 1              # the end token is not part of the reply
                                        quoted, marker = True, self.tok.decode([t])
                                        quoted_n += 1
                                        break
                                    finish = "stop"
                                    raw_ids.append(t)
                                    break
                                raw_ids.append(t)
                                seg.append(t)
                                watch.token(t, parser.state == "reasoning")
                                thinking_n += parser.state == "reasoning"
                                piece = detok.push(t)
                                tail = (tail + piece)[-2:]
                                state0 = parser.state
                                circling = circles is not None and circles.token(piece, n, state0 == "reasoning", bool(parser.fence))
                                if circling and guard_mode == 1:
                                    print("[server] loop guard: the thinking goes round in circles; observe: it goes on", flush=True)
                                    circles, circling = None, False
                                if inbox is not None and inbox.due and not to_client and not soft.is_set() and (state0 == "content" or state0 == "reasoning" and not pausing):
                                    soft.set()          # what the engine still writes is kept
                                    halted = True
                                more_now = has_more is not None and has_more()
                                think_stagnated = None
                                if (more_now and len(pending_pieces) < 64
                                        and lp_channels is None
                                        and stops is None
                                        and not force
                                        and not reopen_force
                                        and not one_call
                                        and not (phase_thinking and not phase_stopped)
                                        and not budget
                                        and not pausing
                                        and not thinking_closed
                                        and not circling
                                        and not rejected
                                        and state0 in ("content", "reasoning")
                                        and at_text_boundary(parser, detok)
                                        and not any(ch in piece for ch in mark_chars)):
                                    if state0 == "content":
                                        pending_pieces.append(piece)
                                        continue
                                    if not (live is not None and live.answer_now.is_set()):
                                        think_stagnated = watch.stagnated(piece, True, self.thinking_max_codeblocks)
                                        if not ((self.thinking_loop_tokens and watch.run_n >= self.thinking_loop_tokens)
                                                or think_stagnated):
                                            pending_pieces.append(piece)
                                            continue
                                raw_piece = piece
                                if pending_pieces:
                                    pending_pieces.append(piece)
                                    piece = "".join(pending_pieces)
                                    pending_pieces.clear()
                                evs = cut(parser.feed(piece))
                                if evs and evs[-1].kind == "mini_batch":
                                    mini_call = evs.pop()   # private: run below, never sent
                                if steer is not None:
                                    steer.token(piece, state0, parser.state)
                                paused = pausing and tail == "\n\n" and not parser.fence and can_close_thinking(parser, detok)
                                if retry_call and call_start is None and parser.state == "call":
                                    call_start = len(raw_ids) - 1
                                # A buffered parser can reject a call at the next opener, before EOS. Hold
                                # that fallback, not the progress text before the first call. A valid call
                                # commits the whole turn: release earlier rejections before sending it.
                                if rejected and hold.calls:
                                    yield from rejected
                                    rejected.clear()
                                defer = (retry_call and bool(evs) and state0 == "call" and not hold.calls
                                         and stops is None and markup_retried is None and not thinking_closed)
                                if lp_channels is not None:
                                    lp = logprob_entry(self.tok, t) if getattr(t, "lp", None) is not None else None
                                    # When a tool call finishes leaving buffered text (e.g., the next call's opener),
                                    # keep those trailing chars in pending for the next channel instead of gluing them
                                    # onto the completed call.
                                    held = len(hold.text) + (
                                        len(parser.buf) if state0 == "call" and parser.state == "content"
                                        and any(ev.kind == "tool_call" for ev in evs) else 0)
                                    # A buffered call ends on the next call's control token. Its logprob
                                    # belongs to the next call even when a forced opening rules out a retry.
                                    if buffered_calls and evs and state0 == parser.state == "call" and lp is not None:
                                        held += len(lp["token"])
                                    for item in lp_channels.token(lp, state0, parser.state, evs, held_chars=held):
                                        if defer:
                                            rejected.append(("logprobs", item))
                                        else:
                                            yield "logprobs", item
                                if defer:
                                    rejected.extend(("event", ev) for ev in evs)
                                    evs = []
                                if not answered and any(ev.kind in ("content", "tool_start", "tool_call") for ev in evs):
                                    answered = True
                                self._note(n, evs, st, rate)
                                if st.get("reused") is None:    # the prefix reuse, once the engine reports it
                                    run_last = getattr(self.engine, "last", None)
                                    if isinstance(run_last, dict) and run_last is not engine_last0 \
                                            and run_last.get("reused") is not None:
                                        with self.status_lock:
                                            st["reused"] = min(int(run_last["reused"]), len(ids))
                                last_print = self._progress(last_print, st=st)
                                if evs and wait.open:
                                    yield "event", Event("reasoning", wait.over())
                                if thinking and parser.state == "mini" and mini_call is None and (text := wait.tick("Writing a tool call")):
                                    yield "event", Event("reasoning", text)
                                    last_out = time.monotonic()
                                for ev in _coalesce(evs, not more_now):
                                    yield "event", ev
                                if steer is not None and steer.events:
                                    for mark in steer.take():
                                        yield "steer", mark
                                if evs:
                                    last_out = time.monotonic()
                                elif time.monotonic() - last_out >= KEEPALIVE_S:
                                    last_out = time.monotonic()
                                    yield "ping", None
                                if mini_call is not None:
                                    break                   # gen.close() below STOPs the engine at the call's end
                                call_n = call_n + 1 if parser.state == "mini" else 0
                                if call_n > call_most or (
                                        call_n and max_new - n < self.answer_reserve(max_new, max_thinking=max_thinking)):
                                    call_long = True        # a private call must leave room for the answer
                                    break
                                if stops is not None and stops.hit is not None:
                                    finish = "stop"         # gen.close() below STOPs the engine
                                    break
                                if think_stagnated is None:
                                    think_stagnated = watch.stagnated(raw_piece, parser.state == "reasoning",
                                                                      self.thinking_max_codeblocks)
                                if (((guard_mode == 2 and guard_markers is None and not (sampling or {}).get(GRAMMAR_KEY)
                                      and self.thinking_loop_tokens and watch.run_n >= self.thinking_loop_tokens) or think_stagnated)
                                        and can_close_thinking(parser, detok)):
                                    wrap = looped = True
                                    guarded = not think_stagnated
                                    loop_reason = think_stagnated or f"repeated one token {watch.run_n} times"
                                    watch.reset_fences()
                                    break
                                if circling and parser.state == "reasoning" and can_close_thinking(parser, detok):
                                    wrap = looped = guarded = piled = True
                                    loop_reason = "went round in circles"
                                    break
                                if reopen_force:
                                    if any(ev.kind in ("tool_start", "tool_call")
                                           or (ev.kind == "content" and (ev.text or "").strip()) for ev in evs):
                                        reopen_force = None  # the model answered or called on its own: leave it
                                    elif parser.state != "reasoning":
                                        left_thinking = left_thinking or was_thinking   # a block that thought, then closed
                                    else:
                                        if left_thinking and at_text_boundary(parser, detok):
                                            force, reopen_force = reopen_force, None
                                            wrap = reopened = True   # a second thinking block with nothing said: close it, write the call
                                            break
                                        was_thinking = True
                                # Close a reopened reasoning message at most twice. Without tools, leave a grammar
                                # in control: the model may still write the header that starts its answer.
                                if (thinking_closed and reopen_closes < 2 and can_close_thinking(parser, detok)
                                        and self.dialect.closes_message_for_call and (tools or not has_grammar)):
                                    wrap = looped = True
                                    loop_reason = "reopened after closing"
                                    forced_answer_lead = self.dialect.answer_lead_for(None)
                                    reopen_closes += 1
                                    break
                                if one_call and any(ev.kind == "tool_call" for ev in evs):
                                    finish = "stop"         # no second call after a forced one
                                    break
                                if (phase_thinking and not phase_stopped and parser.state != "reasoning"
                                        and not (parser.state in UNOPENED and not thinking_n and not answered)
                                        and at_text_boundary(parser, detok)):
                                    if soft is not None:
                                        soft.set()      # the tag closed the thinking: the next pass answers
                                        phase_stopped = True
                                    elif n < max_new and not force:
                                        resumed = True  # no soft stop, end this pass at the phase boundary
                                        break
                                if budget and parser.state == "reasoning":
                                    thought += 1
                                    if thought >= budget and at_text_boundary(parser, detok):
                                        # Let a capped pass drain its DONE before wrapping. A soft stop can
                                        # keep the rest of the window, but must leave room for the answer.
                                        if over:
                                            wrap = thought >= budget + WRAP_SOFT_MAX
                                        elif not (capped and n - n_pass0 >= cap):
                                            # a clipped max-thinking text pass may learn its budget too late to cap native decoding:
                                            # it keeps only the clean prefix, not a soft-stop overshoot
                                            wrap = max_thinking or self._wrap_at_budget(soft, capped, pass_last0, cap, max_new, n,
                                                                                        len(seg), is_rest_of_ctx())
                                            over = not wrap
                                        if wrap:
                                            break
                                if live is not None:
                                    live.state = "thinking" if (
                                        parser.state == "reasoning"
                                        or (thinking and parser.state in UNOPENED and not answered)) else "answering"
                                    if live.answer_now.is_set() and parser.state == "reasoning":
                                        if soft is not None:
                                            soft.set()      # the close follows the engine's last token
                                        elif at_text_boundary(parser, detok):
                                            wrap = asked = True
                                            break
                                if force:
                                    if any(ev.kind in ("tool_start", "tool_call") for ev in evs):
                                        force = None    # the model is writing a call of its own
                                    elif ((parser.state == "content"
                                           or (self.dialect.thinks_in_blocks and state0 == "reasoning"
                                               and parser.state == "between"))
                                          and at_text_boundary(parser, detok)):
                                        opens = True    # at a clean point right after the thinking
                                        break
                            else:
                                drained = True
                            for _ev in _drain_pending():
                                yield "event", _ev
                        except EngineDied as e:
                            finish = "error"
                            self._say_died(e)
                            raise
                        except ValueError as e:             # the engine's ERR line
                            finish = "error"
                            if isinstance(e, KvRoomRefused):
                                kv_refused = "admit"
                            print(f"[server] error: engine reported {e}", flush=True)
                            raise
                        except GeneratorExit:               # the client went away
                            leaving = True                  # an unacknowledged STOP below must not replace this
                            raise
                        finally:
                            try:
                                gen.close()             # STOP and drain to this request's DONE under the fifo
                            except EngineError as e:
                                if not leaving and not cancel.is_set():
                                    finish = "error"
                                    print(f"[server] error: engine reported {e}", flush=True)
                                    raise
                            except EngineSilent as e:   # the STOP was never acknowledged
                                finish = "error"
                                self._say_died(e)
                                if not leaving and not cancel.is_set():
                                    raise
                            run_last = getattr(self.engine, "last", None)
                            self._count_pass(st, run_last, pass_last0, n - n_pass0)
                        first_max = first_max or max_new
                        waited = waited + n - n_pass0 if pausing else 0
                        rest_of_ctx = is_rest_of_ctx()
                        pass_cap, room_left, pass_hit_cap = pass_effective(
                            self.engine, pass_last0, cap, max_new, n, len(seg),
                            rest_of_ctx=rest_of_ctx, drained=drained, ctx=self.request_context(),
                        )
                        if isinstance(run_last, dict) and run_last is not engine_last0 and run_last.get("finish") in ("error", "room", "busy"):
                            finish = "error"          # the engine ended the request itself
                            if run_last.get("finish") == "room":
                                kv_refused = "grow"
                            err = (KV_GROW_ERR if run_last.get("finish") == "room" else
                                   LOOP_MEM_ERR if run_last.get("finish") == "busy" else
                                   "the grammar allowed no token to continue the reply; the engine log has the state")
                            print(f"[server] error: engine reported {err}", flush=True)
                            raise EngineError(err)
                        if reused0 is None and isinstance(run_last, dict) and run_last is not engine_last0 \
                                and run_last.get("reused") is not None:
                            reused0 = min(int(run_last["reused"]), len(ids))    # later passes extend this reply
                            prompt_ms0 = run_last.get("prompt_ms")    # the prompt is read in that run only
                            seen0 = prompt_tokens_seen(len(ids), run_last)
                            if prompt_ms0 is not None:
                                with self.status_lock:
                                    st["prompt_ms"] = prompt_ms0
                        if parser.mini and isinstance(run_last, dict) and run_last is not engine_last0 \
                                and run_last.get("reused") is not None and run_last is not (mini_cache or [(0, 0, None)])[-1][2]:
                            mini_cache.append((int(run_last["reused"]), len(prompt), run_last))
                        if mini_call is not None and not cancel.is_set():
                            # The private call ends the model's turn: the results follow as a tool turn and a new
                            # assistant turn that thinks, appended to exactly what the engine holds.
                            batches += 1
                            if switcher is not None:
                                switcher.over = closed_by_server or batches > most_calls
                            if mini_call.call is not None:
                                print(f"[server] mini batch: native {mini_call.call.name} call read as a helper item", flush=True)
                            if batches > most_calls + 1:
                                finish = "stop"
                                break
                            ctx_now = self.request_context()     # the tokens the engine holds: the prompt and this pass's
                            # pings while its items run: a client's stream must not fall silent, and one that left ends them
                            script = magic_call.code_of(mini_call.text) if mini_tools is not None and magic_call.NAME in mini_tools.names and batches <= most_calls else None
                            calls = [{"tool": magic_call.NAME, "code": script}] if script is not None else private_calls.calls_of(mini_call.text)
                            with self.at_tool(st, calls, live), self.monitor.step(calls) as step:
                                if page:
                                    yield "step", self.monitor.told(step)
                                if script is not None:
                                    run_, scripts = magic_call.new(script, self.mini_sandbox), self.system_tools.scripts
                                    waiting = yield from private_calls.told(magic_call.steps(scripts, run_, mini_tools.around(tools, mini_input, mini_skills, cancel)), wait, "Running a script", thinking, KEEPALIVE_S)
                                    if waiting and not cancel.is_set():         # the reply ends in the script's calls; it goes on with their results (_scripts)
                                        if thinking:
                                            yield "event", Event("reasoning", wait.over() + magic_call.notice(run_, waiting))
                                            scripts.put(run_)
                                        print(f"[server] {magic_call.NAME}: a script asks the client for {len(waiting)} calls", flush=True)
                                        for ev in cut([Event("tool_call", call=c) for c in (waiting if parallel else waiting[:1])]):
                                            yield "event", ev
                                        answered, finish = True, "stop"
                                        break
                                    results = [run_.get("row") or {"id": "n1", "error": "stopped"}]
                                    mini_tools.ran([(magic_call.NAME, {"code": script}, results[0], run_.get("ms", 0))])
                                else:
                                    results = yield from private_calls.told(mini_batch.running(mini_call.text, mini_input, batches,
                                                                            self.mini_sandbox if mini_python else None, mini_notes,
                                                                            (len(prompt) + len(seg), ctx_now) if ctx_now > 0 else None,
                                                                            mini_skills, mini_tools, cancel, most_calls),
                                                                              wait, private_calls.running(mini_call.text), thinking, KEEPALIVE_S)
                            if cancel.is_set():
                                break
                            reasoning, turns = parser.mini_from == "reasoning", self.dialect.mini_turns
                            was = switcher.take() if switcher is not None else None
                            if was is not None:         # the model changed how much it thinks: told as a running chat is told a new level
                                level = switcher.mode
                                ran.moved(level, n)
                                turns = turns.told(self.mode_told(level, was))
                                with self.status_lock:
                                    st["reasoning_effort"] = level
                                print(f"[server] thinking mode: the model went from {was} to {level} after {n} tokens", flush=True)
                                max_thinking = self.dialect.max_thinking and level == "max"
                                think_wide = wide_until() if max_thinking else None
                                if isinstance((sampling or {}).get(GRAMMAR_KEY), dict):     # its grammar with or without thinking
                                    sampling = {**sampling, GRAMMAR_KEY: {**spec, "think": False} if level == "off" else spec}
                                thinking = level != "off"
                                budget, budget_ready = self.reasoning_budget(budget_req) if thinking else None, False
                                budget_asked = budget
                                if live is not None:
                                    live.thinking = thinking
                            # past the limit, or after the server closed the thinking: the reply answers now (a new
                            # thinking turn would think again with no budget left)
                            final = batches == most_calls + 1 or closed_by_server or not thinking
                            left = max(most_calls - batches, 0) if most_calls < math.inf else None
                            shown, emb_new = [], None
                            news = jobs.news() if jobs is not None else None
                            this_call = (mini_call.text, mini_batch.packed(results)) if page else None
                            again = again + 1 if this_call and this_call == last_call else 1
                            last_call = this_call
                            say = [news[1]] if news else []
                            if again == REPEAT_TOLD and not final:
                                say.append(REPEATED)
                            if remind and not final and batches >= remind["after"] and (batches - remind["after"]) % remind["every"] == 0:
                                say.append(remind["text"])
                            plain, turns = turns, turns.system(self.dialect.system_turn.format("\n\n".join(say))) if say else turns
                            if new := [p for row in results for p in row.get("images", ())]:
                                try:
                                    emb_new, shown = self.more_pictures(pictures, new)
                                except (ValueError, RuntimeError, OSError) as exc:
                                    print(f"[server] warning: a closer look failed: {str(exc)[:160]}", flush=True)
                                    results = [{"id": row.get("id"), "error": "the picture could not be shown"} if "images" in row else row for row in results]
                            extra = mini_batch.result_ids(self.tok, results, reasoning, final, left, turns,
                                                          self.dialect.reasoning_close, shown, most_calls)
                            # the results take room of the context, not of the client's limit; they go in when the
                            # answer's reserve (at least its minimum) still fits behind them
                            held = prompt + seg
                            limit = self._limit_in_context(max_new, n, len(held) + len(extra))
                            fits = limit - n >= max(1, min(max_new - n, ANSWER_RESERVE_MIN,
                                                           self.answer_reserve(max_new, max_thinking=max_thinking)))
                            if emb_new is not None and fits:
                                if emb:
                                    Path(emb).unlink(missing_ok=True)
                                emb, emb_new, pictures = emb_new, None, [*pictures, *new]
                            if emb_new is not None:
                                Path(emb_new).unlink(missing_ok=True)
                            if not fits:
                                if news:
                                    jobs.back(news[0])
                                news, say, turns, shown = None, [], plain, []
                                results = [{"error": "the results do not fit in the room the context has left"}]
                                extra = mini_batch.result_ids(self.tok, results, reasoning, final, left, turns,
                                                          self.dialect.reasoning_close, most=most_calls)
                                limit = self._limit_in_context(max_new, n, len(held) + len(extra))
                            if limit - n < 1:
                                break                   # no room to go on: "length"
                            if inbox is not None and inbox.waiting:        # the user's words stand behind the result
                                words = inbox.take()
                                opens_next = self.tok.encode(turns.close[turns.close.rindex("<|im_start|>assistant"):] + (turns.answer if final else ""), parse_special=True)
                                longer = extra[:-len(opens_next)] + steering.turn_ids(self.tok, self.dialect.user_turn, steering.joined(words)) + opens_next
                                room = self._limit_in_context(max_new, n, len(held) + len(longer))
                                if room - n >= max(1, min(max_new - n, ANSWER_RESERVE_MIN)):
                                    extra, limit = longer, room
                                else:
                                    for s in words:
                                        yield "user", s.returned()
                                    words = []
                            max_new = limit
                            base_len = len(held) - len(seg)
                            prompt = held + extra
                            reply_at = base_len if reply_at is None else reply_at
                            sampling = {**(sampling or {}), REPLY_KEY: reply_at}
                            if sampling and GPROMPT_KEY in sampling:   # the grammar reads the new turn from its start
                                sampling = {k: v for k, v in sampling.items() if k != GPROMPT_KEY}
                            parser.reopen_answer() if final else parser.reopen_thinking()
                            if steer is not None:
                                steer.close() if final else steer.reopened()
                            if final and batches <= most_calls:
                                parser.mini_ok = True   # after a server close: a further call in the answer runs, not dropped
                            gap = bool(said)            # answer text came before: what resumes is set apart
                            closed_early = False
                            ok = mini_batch.ok_count(results)
                            print(f"[server] mini batch {batches}: {ok}/{len(results)} items, {len(extra)} result "
                                  f"tokens, called in the {'thinking' if reasoning else 'answer'}", flush=True)
                            if live is not None:
                                live.state = "answering" if final else "thinking"
                            rows, record = mini_batch.shown(results) + ([j.shown() for j in news[0]] if news else []), ""
                            if news:
                                mini_tools.ran([(j.tool, j.args, j.row(), j.seconds * 1000) for j in news[0]])
                            if thinking and rows:       # a client that asked for no thinking is shown none
                                record = mini_batch.notice(rows, left, most_calls)
                                if told is not None and shown:
                                    told.pictures += new
                                record = private_calls.keep(self.system_tools.calls, record, mini_call.text, results,
                                                            told.take(prompt, reply_at, turns.answer if final else "") if told is not None else None, "\n\n".join(say) if self.dialect.system_turn else "",
                                                            **({"user": steering.joined(words)} if words else {}))
                                yield "event", Event("reasoning", wait.over() + record)
                            self.monitor.stepped(step, rows[:len(rows) - len(news[0])] if news else rows, record)
                            if page:
                                yield "step", self.monitor.told(step)
                            if words:
                                print(f"[server] {len(words)} messages of the user behind a tool's result", flush=True)
                                yield "user", steering.event(words, "tool", inserted=False, _mark=private_calls.ident_of(record))
                            if again == REPEAT_END:
                                print(f"[server] a private call with the same result {again} times in a row: the reply ends", flush=True)
                                yield "guard", "repeat"
                                finish = "stop"
                                break
                            continue
                        long_call = call_long and not cancel.is_set()
                        if long_call or (drained and isinstance(run_last, dict) and run_last is not engine_last0
                                         and not cancel.is_set()):
                            cause = "call_long" if long_call else run_last.get("loop_guard")
                            private = parser.state == "mini"
                            in_call = private or cause == "loop_stop" and (parser.state in ("call", "skill") or getattr(parser, "holding", False))
                            if private:
                                in_thinking = parser.mini_from == "reasoning"
                            else:
                                in_thinking = parser.skill_think if parser.state == "skill" else parser.state == "reasoning" or getattr(parser, "think_open", False)
                            at = None                   # where the call opens, maybe in an earlier pass of this reply
                            if (cause in ("loop_stop", "call_long") and in_call and not guard_dropped and len(call_open) == 1
                                    and (private or not chosen and lp_channels is None and (open_call is None or page))):
                                held = prompt + seg
                                begin = len(held) - len(seg) if reply_at is None else reply_at
                                at = next((i for i in reversed(range(begin, len(held))) if held[i] == call_open[0]), None)
                            if at is not None:
                                # The call repeated itself, or a private one ran past its token limit or into the answer's
                                # reserve: it is dropped unrun. The first that repeated itself is written again: a turn of
                                # the system says so. After any other the reply goes on from before its opener with no call
                                # for the rest of it, in the thinking or the answer it was written in.
                                why = (f"the {'private ' if private else ''}call repeated itself" if cause == "loop_stop" else
                                       f"the private call ran {call_n} tokens, past its limit or the answer's room")
                                print(f"[server] loop guard: {why}, {len(held) - at} tokens dropped", flush=True)
                                if cause == "loop_stop":
                                    self.engine_settings.guard_did("calls")
                                if open_call is not None:       # the console's chat takes back what it has of it
                                    open_call, to_client, hold.calls = None, whole_call, whole_call
                                    yield "guard", "call"
                                if whole_call and not private:  # the client runs those that are whole, and the reply ends with them
                                    parser.reopen_answer()
                                    finish = "stop"
                                    break
                                call_n = 0
                                base_len = len(held) - len(seg)
                                reply_at = base_len if reply_at is None else reply_at
                                detok, tail = Detokenizer(self.tok, self.marks), ""
                                held, turns = held[:at], self.dialect.mini_turns
                                if cause == "loop_stop" and not redone and not to_client and turns is not None and self.dialect.system_turn:
                                    final = closed_by_server or not thinking
                                    extra = self.tok.encode((self.dialect.reasoning_close.lstrip("\n") if in_thinking else "") + IM_END + "\n"
                                                            + self.dialect.system_turn.format(private_calls.AGAIN)
                                                            + turns.close[turns.close.index("<|im_start|>"):] + (turns.answer if final else ""), parse_special=True)
                                    limit = self._limit_in_context(max_new, n, len(held) + len(extra))
                                    redone = limit - n >= max(1, min(max_new - n, ANSWER_RESERVE_MIN, self.answer_reserve(max_new, max_thinking=max_thinking)))
                                    if redone:
                                        max_new, prompt, ok = limit, held + extra, parser.mini_ok
                                        sampling = {k: v for k, v in {**(sampling or {}), REPLY_KEY: reply_at}.items() if k != GPROMPT_KEY}
                                        parser.reopen_answer() if final else parser.reopen_thinking()
                                        parser.mini_ok, gap, closed_early = ok, bool(said), False
                                        if steer is not None:
                                            steer.close() if final else steer.reopened()
                                        if live is not None:
                                            live.state = "answering" if final else "thinking"
                                        if thinking:        # a client that asked for no thinking is shown none
                                            record = private_calls.dropped(self.system_tools.calls, told.take(prompt, reply_at, turns.answer if final else "") if told is not None else None)
                                            yield "event", Event("reasoning", wait.over() + record)
                                        continue
                                guard_dropped = True            # no further call
                                parser.reopen_thinking() if in_thinking else parser.reopen_answer()
                                prompt = held
                                sampling = self._ban_ids({**(sampling or {}), REPLY_KEY: reply_at}, call_open)
                                sampling = {k: v for k, v in sampling.items() if k != GPROMPT_KEY}
                                continue
                            if cause == "loop_stop":
                                guard_terminated = loop_seen = True
                                self.engine_settings.guard_did("answers")
                                if page:
                                    yield "guard", "answer"
                                # a call that cannot be taken back is cut off, as at the token limit: every client knows that
                                finish = "length" if in_call and not private else "stop"
                                break
                            if cause == "loop_close":
                                if can_close_thinking(parser, detok):
                                    native_close = wrap = looped = guarded = True
                                else:
                                    resumed = True       # a partially decoded character or held tag must finish first
                        span = None
                        if guarded and wrap and self.dialect.loop_guard and not cancel.is_set():
                            span = (n - circles.at,) * 2 if piled else run_last.get("loop_span") if native_close else (1, watch.run_n)
                        if span:
                            # The loop is dropped but for its first round, one in changing words from where the word began to pile up. The first time the thinking then goes on, if it has the room; else it is closed.
                            stay, text = whole_text(self.tok, seg[:max(0, circles.at - n_pass0)]) if piled else without_loop(self.tok, seg, *span)
                            left = room_left - self.answer_reserve(max_new, max_thinking=max_thinking)
                            for most in (budget - thought if budget else None, steer.room() if steer is not None else None):
                                left = left if most is None else min(left, most)
                            around = not turned and left >= ANSWER_RESERVE_MIN and not (live is not None and live.answer_now.is_set())
                            print(f"[server] loop guard: the thinking {'went round in circles' if piled else f'repeated itself ({span[0]} tokens, {span[1]} in all)'}, {len(seg) - stay} tokens dropped, "
                                  + ("it goes on" if around else "it is closed"), flush=True)
                            seg, loop_cut, gap_text = seg[:stay], True, "\n\n"
                            if circles is not None:
                                circles.fresh()
                            if around:
                                turned, loop_seen, wrap, watch = True, True, False, ThinkWatch()
                                gap_text = "\n" if in_code(text) else gap_text
                                ok = parser.mini_ok
                                parser.reopen_thinking()
                                parser.mini_ok = ok
                                if steer is not None:
                                    steer.reopened()
                                self.engine_settings.guard_did("thinking")
                                if page:
                                    yield "guard", "thinking"
                            held = prompt + seg
                            record = private_calls.thought_cut(self.system_tools.calls, told.take(held, len(held) - len(seg) if reply_at is None else reply_at) if told is not None else None, gap_text)
                            yield "event", Event("reasoning", wait.over() + record)
                        if drained and (capped or cut_pass) and not wrap and n - n_pass0 >= pass_cap and room_left >= 1 and not cancel.is_set():
                            if can_close_thinking(parser, detok) and thought >= budget:
                                wrap = True             # the budget's last token: close the thinking
                            else:                       # a split tag or character, or the thinking ended on it
                                resumed = True
                        if drained and soft is not None and soft.is_set() and room_left >= 1 and not cancel.is_set():
                            if can_close_thinking(parser, detok) and not (halted and not over and not live.answer_now.is_set()):
                                wrap = True
                                asked = not over
                            else:                       # a split tag or character, or the thinking ended meanwhile
                                resumed = True
                        if steer is not None and not (wrap or around or opens or ended_thinking or cancel.is_set()):
                            # The steer asked for its text at the pass's last token. An engine that held there holds exactly
                            # that; one that wrote on goes back to a checkpoint and reads the reply's tokens again.
                            steered = steer.asked is not None and room_left >= 1
                            if steered:
                                resumed, wrap = False, steer.asked[1]       # wrap: `total_cap`, the handover closes the thinking
                            elif drained and room_left >= 1 and (steer_capped and n - n_pass0 >= pass_cap or (
                                    isinstance(run_last, dict) and run_last is not engine_last0 and run_last.get("loop_guard") == "think_hold")):
                                resumed = True          # no text here (the steer waits, or the thinking is over): the reply goes on
                        if inbox is not None and not cancel.is_set() and finish == "length" and room_left >= 1 and (inbox.due or pausing) and not (opens or around):
                            if inbox.due and can_close_thinking(parser, detok) and (
                                    wrap or ended_thinking or steering.place(tail, bool(parser.fence), waited) is not None):
                                words, steered, resumed = inbox.take(instant=True), steered and wrap, False
                            elif inbox.due and parser.state == "content" and at_text_boundary(parser, detok) and not (wrap or ended_thinking or quoted or force or to_client):
                                cut_here, resumed = True, False
                            elif not (wrap or ended_thinking or steered or quoted):
                                resumed = True
                        if cut_here or (inbox is not None and inbox.waiting and finish == "stop" and not (to_client or cancel.is_set() or quoted or resumed or opens or ended_thinking or wrap)
                                        and (stops is None or stops.hit is None) and parser.state == "content" and not hold.held):
                            # The answer is over, or ends here: the user's message follows, then a new answer, in the same run.
                            words, held, final, turns = inbox.take(), prompt + seg, not thinking, self.dialect.mini_turns
                            ended = [] if cut_here else [ev for ev in cut(parser.finish()) if ev.kind != "mini_batch"]
                            ended += apart([Event("content", rest)]) if stops is not None and (rest := stops.flush()) else []
                            for ev in [*ended, *apart(hold.release())]:
                                yield "event", ev
                            opens_next = turns.close[turns.close.rindex("<|im_start|>assistant"):] + (turns.answer if final else "")
                            broken = cut_here and bool(said)
                            extra = (self.tok.encode(IM_END + "\n", parse_special=True) + steering.turn_ids(self.tok, self.dialect.user_turn, (steering.CUT if broken else "") + steering.joined(words))
                                     + self.tok.encode(opens_next, parse_special=True))
                            limit = self._limit_in_context(n + first_max, n, len(held) + len(extra))
                            if words and not to_client and limit - n >= max(1, min(first_max, ANSWER_RESERVE_MIN)):
                                n -= not cut_here       # the end token is not part of the reply
                                reply_at = len(prompt) if reply_at is None else reply_at
                                if told.at is None and not thought_first:
                                    told.lead = turns.answer
                                behind = told.take(held + extra, reply_at, turns.answer if final else "")
                                if broken:
                                    after = private_calls.as_text(self.tok, extra, self.literals, self.dialect.image_pad)[0].removesuffix(turns.answer if final else "")
                                    behind["cuts"] = steering.cuts(self.tok, private_calls._whole(behind), after, seg)
                                print(f"[server] {len(words)} messages of the user {'cut the answer' if cut_here else 'behind the answer'}: {len(extra)} tokens, the reply goes on", flush=True)
                                yield "user", steering.event(words, "answer", _behind={**behind, "cut": broken})
                                max_new, prompt = limit, held + extra
                                anew()
                                sampling = {**sampling, REPLY_KEY: reply_at}
                                continue
                            for s in words:             # no room for it
                                yield "user", s.returned()
                            resumed, parser_done = cut_here, not cut_here
                            words = []
                        # Prose can precede a fresh call. A client may already be acting on a tool event.
                        buffered = (retry_call and not hold.calls and not thinking_closed and parser.state == "call"
                                    and finish == "stop" and stops is None and not pass_hit_cap and markup_retried is None)
                        unclosed = (hold.armed and not hold.calls and parser.state == "call"
                                    and finish == "stop" and stops is None and not pass_hit_cap and markup_retried is None)
                        if ((buffered or unclosed or (hold.armed and parser.state == "content")) and not cancel.is_set()
                                and not (wrap or opens or ended_thinking or resumed or steered or quoted or words or parser_done)
                                and (stops is None or stops.hit is None)):
                            deferred_evs = cut(parser.finish())
                            parser_done = True
                            rewrite = parser.call_retry_prompt if buffered and not hold.calls else None
                            dead = dead_markup_tail(hold.text) if hold.held and not hold.calls else None
                            if rewrite or dead is not None:
                                if rewrite:
                                    names, kind = [], "embedded_call"
                                    extra = self.tok.encode(rewrite, parse_special=True)
                                else:
                                    names = [x for x in markup_names(hold.text) if x not in declared]
                                    kind = "rejected" if names else dead[1]
                                    note = tool_retry_note(kind, names[:3], declared)
                                    extra = self.tok.encode(IM_END + "\n<|im_start|>user\n" + note + IM_END
                                                            + "\n<|im_start|>assistant\n<think>\n\n</think>\n\n",
                                                            parse_special=True)
                                # Keep the reasoning and progress, without giving the model the broken calls to copy.
                                # (With private batches the prompt holds their results too: the calls stay in it.)
                                grown = (ids + raw_ids[:call_start] if rewrite and call_start is not None and not batches else prompt + seg) + extra
                                limit = self._limit_in_context(max_new, n, len(grown))      # the note, like results, takes the context's room
                                if min(room_left - (len(extra) if rewrite else 0), limit - n) >= TOOL_RETRY_MIN_ROOM:
                                    # Send the progress now. Keep the rejected tail as text until the retry replaces it.
                                    if rewrite:
                                        fallback, rejected = rejected, []
                                        retry_evs, held_evs = [], deferred_evs
                                    else:
                                        retry_evs = [ev for ev in deferred_evs if ev.kind != "mini_batch"] + hold.split(dead[0])
                                        held_evs = [Event("content", hold.drop())]
                                    held_chars = sum(len(ev.text or "") for channel, ev in fallback if channel == "event")
                                    held_chars += sum(len(ev.text or "") for ev in held_evs)
                                    if lp_channels is not None:
                                        if retry_evs:
                                            held_lp = lp_channels.drop_tail(held_chars)
                                            for item in lp_channels.finish(retry_evs):
                                                yield "logprobs", item
                                        else:
                                            held_lp = lp_channels.pending
                                        fallback.extend(("logprobs", ("content", entry, None)) for entry in held_lp)
                                        lp_channels.pending.clear()
                                        lp_channels.frame.clear()
                                    fallback.extend(("event", ev) for ev in held_evs)
                                    for ev in retry_evs:
                                        yield "event", ev
                                    deferred_evs = []
                                    hold.armed = False          # one retry: its own reply goes out as it is written
                                    markup_retried = {"reason": kind, "chars": held_chars, "names": names[:3]}
                                    print(f"[server] the reply ended in tool-call markup that is no call ({kind}"
                                          + (f": {', '.join(names[:3])}" if names else "")
                                          + f"; {held_chars} characters held back): writing the reply's end again"
                                          " once", flush=True)
                                    max_new, prompt = limit, grown
                                    before, parser = parser, self.dialect.parser(thinking if rewrite else False, tools,
                                                                                 stream_tools=stream_tools)
                                    if rewrite:        # the reply goes on with the private calls it had
                                        for name in ("mini", "mini_items", "skill_route"):
                                            if hasattr(before, name):
                                                setattr(parser, name, getattr(before, name))
                                    detok, tail = Detokenizer(self.tok, self.marks), ""
                                    if not rewrite:    # the markup note already closed the thinking block
                                        closed_early, force, budget = True, None, None
                                    parser_done, finish = False, "length"
                                    continue
                            if jobs is None or not jobs.open():
                                break
                        if not (wrap or around or opens or ended_thinking or resumed or steered or quoted or words) or cancel.is_set():
                            if finish != "stop" or jobs is None or not jobs.open() or to_client or cancel.is_set():
                                break
                            # The reply is over but its jobs are not: the client sees that they run, then the model reads the results in a system turn and writes on.
                            for ev in [*(deferred_evs if parser_done else cut(parser.finish())), *apart(hold.release())]:
                                if ev.kind != "mini_batch":
                                    yield "event", ev
                            parser_done, deferred_evs = True, []
                            if to_client:
                                break
                            waited = jobs.open()
                            calls = [{"tool": j.tool, **j.args} for j in waited]
                            with self.at_tool(st, calls, live), self.monitor.step(calls) as step:
                                for c, j in zip(step["calls"], waited):
                                    c["job"] = j.id      # no call of its own: the console's list of calls has that one already
                                if page:
                                    yield "step", self.monitor.told(step)
                                yield from tool_jobs.waiting(jobs, cancel)
                            if cancel.is_set() or (news := jobs.news()) is None:
                                break
                            final = closed_by_server and not (inbox is not None and inbox.waiting) or not thinking
                            turns = self.dialect.mini_turns
                            opens_next = turns.close[turns.close.index("<|im_start|>"):] + (turns.answer if final else "")
                            held = prompt + seg
                            before_it = self.tok.encode(IM_END + "\n" + self.dialect.system_turn.format(news[1]), parse_special=True)
                            words, opens_next = inbox.take() if inbox is not None else [], self.tok.encode(opens_next, parse_special=True)
                            extra = before_it + (steering.turn_ids(self.tok, self.dialect.user_turn, steering.joined(words)) if words else []) + opens_next
                            limit = self._limit_in_context(max_new, n, len(held) + len(extra))
                            if words and limit - n < max(1, min(max_new - n, ANSWER_RESERVE_MIN)):
                                for s in words:
                                    yield "user", s.returned()
                                words, extra = [], before_it + opens_next
                                limit = self._limit_in_context(max_new, n, len(held) + len(extra))
                            if limit - n < max(1, min(max_new - n, ANSWER_RESERVE_MIN)):
                                jobs.back(news[0])      # the next request tells of them
                                break
                            n -= 1                      # the end token is not part of the reply
                            rows = [j.shown() for j in news[0]]
                            mini_tools.ran([(j.tool, j.args, j.row(), j.seconds * 1000) for j in news[0]])
                            record = mini_batch.notice(rows) if thinking else ""
                            tool_jobs.keep(self.system_tools.calls, news[0], news[1], record)
                            if record:
                                yield "event", Event("reasoning", record)
                            self.monitor.stepped(step, rows, record)
                            if page:
                                yield "step", self.monitor.told(step)
                            print(f"[server] {len(rows)} jobs over: {len(extra)} result tokens, the reply goes on", flush=True)
                            reply_at = len(prompt) if reply_at is None else reply_at
                            max_new, prompt = limit, held + extra
                            if told is not None:
                                told.goes_on(len(prompt), turns.answer if final else "")
                            sampling = {k: v for k, v in {**(sampling or {}), REPLY_KEY: reply_at}.items() if k != GPROMPT_KEY}
                            parser.reopen_answer() if final else parser.reopen_thinking()
                            parser.mini_ok = True
                            if steer is not None:
                                steer.close() if final else steer.reopened()
                            if live is not None:
                                live.state = "answering" if final else "thinking"
                            detok, tail, said, gap, closed_early = Detokenizer(self.tok, self.marks), "", "", False, False
                            parser_done, finish = False, "length"
                            if words:
                                yield "user", steering.event(words, "answer", _behind={"cut": False})
                                limit = max_new
                                anew()
                                max_new = max(limit, self._limit_in_context(n + first_max, n, len(prompt)))
                            continue
                        # budget reached or turn ended in thinking: close it and continue; the next prompt extends this
                        # one, so the engine keeps its prefix
                        forced_here = bool(force) and (ended_thinking or wrap)
                        if ended_thinking:
                            closed_early = True
                            thinking_closed = True
                        elif wrap:
                            budget, loop_seen = None, loop_seen or looped
                            thinking_closed = True
                            if guarded:
                                self.engine_settings.guard_did("thinking")
                                if page:
                                    yield "guard", "thinking"
                        marks = []
                        lead = forced_answer_lead if forced_answer_lead is not None else self.dialect.answer_lead_for(tools)
                        if words and not (wrap or ended_thinking):
                            extra, close_n, stop = [], 0, None
                        elif around and not wrap:
                            extra, close_n, stop, tail = self.tok.encode(gap_text + ("```\n\n" if gap_text == "\n" else "") + AROUND, parse_special=False), 0, None, "\n\n"
                        elif steered and not wrap:
                            extra, close_n, stop = self.tok.encode(steer.asked[0], parse_special=False), 0, None
                            if room_left - len(extra) < 1:      # no room for it: the thinking goes on unled
                                extra, steered = [], False
                                steer.close()
                        else:
                            extra, close_n, force, stop = self._continuation(
                                ended_thinking=ended_thinking, wrap=wrap, resumed=resumed, quoted=quoted, force=force,
                                room_left=room_left, parser=parser, tail=tail, n=n, thought=thought, thinking_n=thinking_n,
                                looped=looped, asked=asked, reopened=reopened, loop_reason=loop_reason, run_n=watch.run_n,
                                marker=marker, max_thinking=max_thinking, native_close=native_close,
                                handover=steer.asked[0] if steered else "", answer_lead=lead, loop_cut=loop_cut)
                        if stop is not None:
                            for s in words:
                                yield "user", s.returned()
                        if stop == "stop":
                            finish = "stop"
                            break
                        if stop == "room":
                            room_exhausted = True
                            break                       # no room to answer: "length"
                        if steer is not None:
                            steer.wrote() if steered else steer.unasked()
                            marks = steer.take()
                        heard = []                      # the user's words, in front of what the server writes itself
                        if words:
                            text, mark = steering.tagged(words)
                            text = steering.lead(tail) + text
                            heard = self.tok.encode(text, parse_special=False)
                            limit = self._limit_in_context(max_new, n, (len(prompt.ids()) if isinstance(prompt, PromptText) else len(prompt)) + len(seg) + len(heard) + len(extra))
                            if limit - n - len(extra) >= max(1, min(max_new - n - len(extra), ANSWER_RESERVE_MIN)):
                                max_new, waited = limit, 0
                                print(f"[server] {len(words)} messages of the user in the thinking: {len(heard)} tokens", flush=True)
                                yield "user", steering.event(words, "thinking", _mark=mark)
                                ev, ok = Event("reasoning", text), parser.mini_ok
                                self._note(n, [ev], st, rate)
                                yield "event", ev
                                parser.reopen_thinking()
                                parser.mini_ok = ok
                                detok, tail = Detokenizer(self.tok, self.marks), "\n\n"
                                if steer is not None:
                                    steer.heard(text)
                            else:
                                for s in words:
                                    yield "user", s.returned()
                                heard = []
                        led = []                        # a template's text goes out whole, with its mark
                        if wrap and not (ended_thinking or asked or reopened):
                            wrap_up = wrap_up or ("loop" if looped else "budget")
                        for t in extra:
                            n += 1
                            raw_ids.append(t)
                            thinking_n += parser.state == "reasoning"
                            state0 = parser.state
                            evs = cut(parser.feed(detok.push(t)))
                            if not answered and any(ev.kind in ("content", "tool_start", "tool_call") for ev in evs):
                                answered = True
                            if lp_channels is not None:       # written by the server: no entry of its own
                                for item in lp_channels.token(None, state0, parser.state, evs, held_chars=len(hold.text)):
                                    yield "logprobs", item
                            self._note(n, evs, st, rate)
                            if steer is not None and parser.state not in thinking_templates.INSIDE:
                                steer.close()
                            if steered:
                                led += evs
                                continue
                            for ev in evs:
                                yield "event", ev
                        for mark in marks:
                            yield "steer", mark
                        if led and (text := "".join(ev.text for ev in led if ev.kind == "reasoning")):
                            yield "event", Event("reasoning", text)
                        for ev in led:
                            if ev.kind != "reasoning":
                                yield "event", ev
                        for mark in steer.take() if steer is not None else ():
                            yield "steer", mark
                        if ended_thinking or wrap:
                            closed_by_server = True
                            sampling = self._ban_reasoning(sampling)
                        if (ended_thinking or wrap) and parser.mini and not declared:
                            # the server closed the thinking (budget, loop guard, answer now, a turn that ended in it):
                            # the reply answers, with no private call to think on in (its results would open a turn
                            # whose next call is dropped unrun, which can end the reply with no answer)
                            call = self.tok.encode(self.dialect.call_open, parse_special=True)
                            if len(call) == 1:
                                sampling = self._ban_ids(sampling, call)
                        if live is not None:
                            live.state = "thinking" if (
                                parser.state == "reasoning"
                                or (thinking and parser.state in UNOPENED and not answered)) else "answering"
                        if stops is not None and stops.hit is not None:
                            finish = "stop"
                            break
                        base_len = len(prompt.ids()) if isinstance(prompt, PromptText) else len(prompt)
                        prompt = prompt + seg + heard + extra
                        # the engine takes no turn checkpoint inside the reply this prompt now carries
                        reply_at = base_len if reply_at is None else reply_at
                        sampling = {**(sampling or {}), REPLY_KEY: reply_at}
                        if has_grammar:
                            if resumed or quoted or ((steered or words or around) and not (wrap or ended_thinking)):
                                gprompt0 = gprompt0 if gprompt0 is not None else base_len
                            elif opens or forced_here:
                                gprompt0 = base_len + len(seg) + len(heard) + close_n
                                if self.dialect.closes_message_for_call and isinstance((sampling or {}).get(GRAMMAR_KEY), dict):
                                    sampling = {**(sampling or {}), GRAMMAR_KEY: dict(sampling[GRAMMAR_KEY], think=False)}
                            else:
                                gprompt0 = None
                            if gprompt0 is not None and 0 < gprompt0 < len(prompt):
                                sampling = {**(sampling or {}), GPROMPT_KEY: gprompt0}
                            elif sampling and GPROMPT_KEY in sampling:
                                sampling = {k: v for k, v in sampling.items() if k != GPROMPT_KEY}
                        quoted = False                  # one continuation per marker, not one per pass
                    if cancel.is_set():
                        finish = "cancel"
                    elif finish == "length" and not (pass_hit_cap or room_exhausted) and self.stopping.is_set():
                        finish = "error"                # the engine's QUIT ended the reply short of its cap
                        raise EngineDied("the server is stopping")
                except GeneratorExit:                  # client disconnected
                    finish = "disconnect"
                    raise
                finally:
                    if steer is not None:
                        steer.close()
                        st["thinking_template"] = steer.report()
                    if live is not None:            # generation is over: answer now hears "finished" from here on
                        live.state = "finished"
                    timings = self._settle_request(
                        st, par, path, ids=ids, n=n, finish=finish, cancel=cancel,
                        before=before, reused0=reused0, prompt_ms0=prompt_ms0, seen0=seen0, arrived=arrived,
                        admitted=stamps.get("admitted"), kv_refused=kv_refused,
                        cut_thinking=finish == "length" and parser.state == "reasoning",
                        raw_ids=raw_ids if DEBUG else None)
                    if batches and mini_cache:
                        print("[server] mini batch cache (reused/prompt per pass): " + "; ".join(
                            f"{reused}/{total}" for reused, total, _ in mini_cache), flush=True)
                    self.monitor.note_timings(timings)
        finally:
            if jobs is not None:                    # stopped, or the client left: its jobs too. Else the next request is told of them
                jobs.left(cancel.is_set() or sys.exc_info()[0] is not None)
            if emb:
                Path(emb).unlink(missing_ok=True)
        yield from rejected
        in_call = not parser_done and parser.state == "call"
        if parser_done:
            last_evs = deferred_evs
        elif (finish == "length" and (isinstance(parser, OutputParser) or self.dialect.capped_finish)) or (
                finish == "cancel" and self.dialect.cancel_capped_finish):
            last_evs = cut(parser.finish(capped=True))  # a call the cap cut (or cancel, where opted in) is dropped
        else:
            last_evs = cut(parser.finish())
        last_evs = [ev for ev in last_evs if ev.kind != "mini_batch"]   # a private call cut short
        last_evs += apart(hold.release())                  # the reply's own end: nothing held back any more
        if stops is not None and stops.hit is not None and finish == "length":
            finish = "stop"
        if lp_channels is not None:
            if stops is not None and stops.hit is not None:
                lp_channels.pending.clear()             # the stop string's tokens: not in the answer
            for item in lp_channels.finish(last_evs, dropped_call=in_call):
                yield "logprobs", item
        for ev in last_evs:
            yield "event", ev
        if fallback and finish in ("stop", "length"):
            yield from fallback
        if stops is not None and stops.hit is None and stops.held:
            for ev in apart([Event("content", stops.flush())]):   # the held tail was not a stop string
                yield "event", ev
        # prompt_tokens: the engine's count, now known; a text prompt's length before the engine reads it is an estimate
        if (library := getattr(self, "lora_library", None)) is not None:
            library.replied(self.request_model, loop_seen)
        done = {"finish": finish, "completion_tokens": n, "reused": (timings or {}).get("cache_n", 0),
                "timings": timings, "reasoning_tokens": thinking_n, "prompt_tokens": len(ids)}
        if steer is not None:
            for mark in steer.take():
                yield "steer", mark
            done["thinking_template"] = report = steer.report()
            if steer.template is not None and finish not in ("cancel", "error") and thinking_templates.LIBRARY is not None:
                thinking_templates.LIBRARY.replied(steer.template, report)
            print(f"[server] thinking template {report['name'] or 'none'}: {report['thinking_tokens']} tokens, phases " + "/".join(str(p["tokens"]) for p in report["phases"])
                  + f", {report['inserts']} inserted, {report['defers']} put off" + (", stopped at its limit" if report["capped"] else ""), flush=True)
        if ran is not None and (row := ran.row()) is not None:
            done["thinking_mode"] = row
        if guard_terminated:
            done["loop_guard"] = "terminated"
        if wrap_up is not None:
            done["reasoning_wrap_up"] = wrap_up
        if stops is not None and stops.hit is not None:
            done["stop_sequence"] = stops.hit
        if markup_retried is not None:
            done["tool_markup_retry"] = markup_retried
        if hold.armed and declared:                        # the reply the client got ends in markup that is no call
            tail_markup = dead_markup_tail(hold.reply_text())
            if tail_markup is not None:
                done["unread_tool_markup"] = {"reason": tail_markup[1],
                                              "chars": len(hold.reply_text()) - tail_markup[0],
                                              "names": markup_names(hold.reply_text()[tail_markup[0]:])[:3]}
        self._context_anchor(prompt0, prepared)
        yield "done", done

    def decide(self, prompt, parts, cancel, image_access, adapter, model: str, path: str, mode: str | None = None,
               experts: str | None = None, runs: int | None = None) -> systemone.Reply:
        """One decision prompt (serve/api/systemone.py): a system turn, the shared state `parts` (chat content parts), the
        question, with thinking off. The engine reads it, sends back the log probability of each of `prompt.ids` at the
        next position (`_lpids`) and decodes nothing; greedy, no grammar, no tools. The prompt is cut where the shared
        state ends (`_mark`), so the engine keeps the state read for the questions that follow. `adapter`:
        request_adapter() of the request's thread (this runs in a worker thread), `model` its alias for the books. Raises
        systemone.Cancelled."""
        req = {"messages": [{"role": "system", "content": prompt.system},
                            {"role": "user", "content": [*parts, {"type": "text", "text": systemone.LEAD},
                                                         {"type": "text", "text": prompt.rest}]}],
               "chat_template_kwargs": {"reasoning_effort": "off"}}
        began = time.monotonic()
        messages, _, kwargs = openai_to_messages(req)
        par = bool(getattr(self.engine, "batch", 0))
        self.embeddings.path = None
        try:
            gate_began = time.monotonic()
            gate = self._vram_gate(cancel)                         # a queued VRAM resize holds new requests back
            try:
                while True:
                    next(gate)
            except StopIteration as e:
                if not e.value:
                    raise systemone.Cancelled from None
            gated = time.monotonic() - gate_began
            adapter = {k: v for k, v in adapter.items() if k != "rope"}       # a decision runs on the model's own RoPE (the engine's rule)
            self.request_ctx.decides = model                  # whose context size counts; nothing else of the alias is in the prompt
            try:
                n_ctx = self.request_context()
                ids, _, _ = self.prepare(messages, None, kwargs, 1, image_access=image_access)
            finally:
                del self.request_ctx.decides
            emb = getattr(self.embeddings, "path", None)
            # whole prompt through the prompt path, no turn checkpoint, nothing of it for the conversation cache (a decision's
            # last turn is a question nobody continues); while the slot is free it holds the mark: the end of the shared state
            # when the call has more prompts, else the end of the system turn, for the next decision of the same arm and system
            # text, which `_affinity` sends to the same slot
            mark = self._decision_mark(ids, prompt.rest, messages, kwargs) if prompt.mark \
                else self._decision_system_mark(ids, prompt.system, messages, kwargs)
            affinity = (adapter.get("lora", 0), prompt.system)
            if adapter.get("lweights"):
                affinity += (adapter["lweights"],)
            if adapter.get("packs"):
                affinity += (adapter["packs"],)
            if experts:
                affinity += (experts,)
            fewer = self.layer_runs({"layer_runs": runs}, None) if runs else {}       # {} too when the engine runs no more than that
            if fewer:
                affinity += (f"runs={runs}",)
            sampling = {"temperature": 0.0, "_lpids": list(prompt.ids), "_wread": 0, "_turn": 0, "_keep": 0, **fewer,
                        "_affinity": affinity, **({"_mark": mark} if mark else {}), **({"quality_mode": mode} if mode else {}), **({"_experts": experts} if experts else {})}
            st = {}
            prepared = time.monotonic()
            with contextlib.ExitStack() as turn:
                if not par:
                    while not self.fifo.acquire(timeout=QUEUE_BEAT_S):
                        if cancel.is_set():
                            raise systemone.Cancelled
                    turn.callback(self.fifo.release)
                with (self.fifo if par else contextlib.nullcontext()):
                    self.ensure_loaded()
                if cancel.is_set():
                    raise systemone.Cancelled
                with self.status_lock:
                    st.update(busy=True, phase="reading the prompt", prompt_tokens=len(ids), generated=0, started=time.time(),
                              first_token=None, tool=None, tail="", max_tokens=1, slot=None, reused=None,
                              thread=threading.get_ident(), api="systemone", model=model, n_ctx=n_ctx,
                              reasoning_effort=None, vision_route=None, vision_encode_ms=None)
                    if par:
                        self.live_reqs[id(st)] = (st, collections.deque(maxlen=RATE_SAMPLES))
                        self.status.update(st)
                    self.last_request_at = time.time()
                before, pick, finish = getattr(self.engine, "last", None), None, "stop"
                asked = time.monotonic()
                try:
                    gen = self.lora_room.generate(
                        lambda: self.engine.generate(ids, 1, sampling, cancel, embeddings=emb, **adapter) if emb
                        else self.engine.generate(ids, 1, sampling, cancel, **adapter), cancel)
                    try:
                        for t in gen:
                            if t is not None and pick is None:
                                pick = t
                    except EngineDied as e:
                        finish = "error"
                        self._say_died(e)
                        raise
                    finally:
                        gen.close()
                    if cancel.is_set():
                        finish = "cancel"
                        raise systemone.Cancelled
                    lp = getattr(pick, "lp", None)
                    if lp is None:
                        finish = "error"
                        raise EngineError("the engine sent no log probabilities for the decision (it does not take lpids)")
                finally:
                    self._decision_done(st, before, len(ids), finish, path, par, sampling.get(DONE_KEY))
            answered = time.monotonic()
            last = sampling.get(DONE_KEY) or getattr(self.engine, "last", None)   # its own block's, when the engine read it in a pipeline
            fresh = isinstance(last, dict) and last is not before
            reused = min(int(last.get("reused") or 0), len(ids)) if fresh else 0
            # the engine's own figures (its DONE line: the prompt read, the one-token window); the rest of the round trip
            # is the wire; the gate, the FIFO and the load are the queue, the render and tokenize the parse
            prefill, pick_ms = (float(last.get("prompt_ms") or 0.0), float(last.get("decode_ms") or 0.0)) if fresh else (0.0, 0.0)
            ms = lambda a, b: max(0.0, (b - a) * 1000.0)   # noqa: E731
            timing = systemone.Timing(parse=ms(began, prepared) - gated * 1000.0, queue=gated * 1000.0 + ms(prepared, asked),
                                      prefill=prefill, pick=pick_ms,
                                      wire=max(0.0, ms(asked, answered) - prefill - pick_ms))
            return systemone.Reply(dict(lp[1]), len(ids), reused, timing)
        finally:
            if self.embeddings.path:
                Path(self.embeddings.path).unlink(missing_ok=True)
                self.embeddings.path = None

    def _decision_mark(self, prompt, rest: str, messages, kwargs) -> int | None:
        """Where the shared state ends in a prompt: the start of the question `rest`, as a byte offset of the text
        prompt (made a cut of it, so a token boundary; the engine layer turns it into a token index for an engine that takes
        ids), or the token index of an id prompt (media); None when it cannot be told (the prompt is then read whole,
        which is only slower)."""
        if isinstance(prompt, PromptText):
            i = prompt.body.rfind(rest)
            if i <= 0:
                return None
            if i not in prompt.cuts:
                prompt.cuts.append(i)
            return len(prompt.body[:i].encode("utf-8"))
        return self._decision_token_mark(prompt, rest, messages, kwargs)

    def _decision_system_mark(self, prompt, system: str, messages, kwargs) -> int | None:
        """Where the system turn ends in a prompt: the start of the user turn, as `_decision_mark` gives it (a byte offset
        made a cut for a text prompt, the token index of an id prompt); the same for every decision of one system text.
        None when it cannot be told."""
        end = IM_END + "\n"
        if isinstance(prompt, PromptText):
            i = prompt.body.find(system)
            if i < 0 or not prompt.body.startswith(end, i + len(system)):
                return None
            i += len(system) + len(end)
            if i not in prompt.cuts:
                prompt.cuts.append(i)
            return len(prompt.body[:i].encode("utf-8"))
        text, plain, cuts = self.render_text(messages, None, self.thinking_kwargs(kwargs))
        i = text.find(system)
        if i < 0 or not text.startswith(end, i + len(system)):
            return None
        i += len(system) + len(end)
        if i not in cuts:
            return None
        head = [(a, b) for a, b in plain if b <= i]
        head_ids = self.tok.encode(text[:i], parse_special=True, plain=head, cuts=[c for c in cuts if c < i]) if head or any(c < i for c in cuts) \
            else self.tok.encode(text[:i], parse_special=True)
        n = len(head_ids)
        return n if 0 < n < len(prompt) and list(prompt[:n]) == list(head_ids) else None

    def _decision_token_mark(self, ids, rest: str, messages, kwargs) -> int | None:
        """The index in `ids` of the first token of the question `rest`, checked against its tokens read alone."""
        text, plain, cuts = self.render_text(messages, None, self.thinking_kwargs(kwargs))
        i = text.rfind(rest)
        if i <= 0 or i not in cuts:
            return None                        # not a place where tokenizing starts afresh: no sure boundary
        tail = text[i:]
        spans, cut = [(a - i, b - i) for a, b in plain if a >= i], [c - i for c in cuts if c > i]
        rest_ids = self.tok.encode(tail, parse_special=True, plain=spans, cuts=cut) if spans or cut \
            else self.tok.encode(tail, parse_special=True)
        n = len(ids) - len(rest_ids)
        return n if n > 0 and list(ids[n:]) == list(rest_ids) else None

    def _decision_done(self, st, before, n_prompt, finish, path, par, own=None) -> None:
        """The books of one finished decision prompt, as run_raw closes a request. `own`: the DONE figures of its own block."""
        with self.status_lock:
            figures = own or getattr(self.engine, "last", None)
            last = dict(figures or {}) if figures is not before else {}
            started = st.get("started", time.time())
            seen = prompt_tokens_seen(n_prompt, last)
            account = self.accounting
            account.requests_done += 1
            for key, add in (("prompt", seen), ("reused", last.get("reused") or 0), ("prompt_ms", last.get("prompt_ms") or 0.0)):
                account.totals[key] += add
            account._save_totals()
            self.history.append({
                "id": f"r_{account.requests_done:04d}", "path": path, "slot": self._slot_of(st), "time": started,
                "duration_s": round(time.time() - started, 1), "finish": finish, "model": st.get("model"),
                "n_ctx": st.get("n_ctx"), "prompt_tokens": seen, "reused": last.get("reused"), "output_tokens": 0,
                "prompt_ms": last.get("prompt_ms"), "decode_tok_s": None, "hit_rate": None, "pcie_share": None,
                "ssd_share": None, "drafts_offered": None, "drafts_accepted": None, "ttft_s": None, "draft_len": None})
            self._note_best(self.history[-1])
            timings = request_timings(seen, 0, last) if last else None
            self.last_request_at = time.time()
            print(done_line(self._slot_of(st), seen, 0, finish, finish == "cancel", timings, None, 0.0), flush=True)
            st["busy"] = False
            st.pop("tail", None)
            if par:
                self.live_reqs.pop(id(st), None)
                if self.live_reqs:
                    self.status.update(list(self.live_reqs.values())[-1][0])
                else:
                    self.status.update(busy=False)
                    self.status.pop("tail", None)


def _debug_req(api, req, messages, tools, max_new, thinking, prompt_tokens):
    """--debug: one compact line per request."""
    if not DEBUG:
        return
    last = messages[-1] if messages else {}
    body = last.get("content")
    if isinstance(body, list):
        body = " ".join(p.get("text", "") for p in body if isinstance(p, dict))
    preview = (str(body or "")[:80]).replace("\n", " ")
    print(f"[server] req {api}: msgs={len(messages)} tools={len(tools or [])} "
          f"max_tokens_raw={req.get('max_tokens')!r}/{req.get('max_completion_tokens')!r} "
          f"max_new={max_new} thinking={thinking} stream={bool(req.get('stream'))} "
          f"prompt_tokens={prompt_tokens} last={last.get('role')!r}:{preview!r}", flush=True)
