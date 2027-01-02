"""The service's constants and small helpers, and its state: construction, the model's properties, totals and budgets."""
from __future__ import annotations

import collections
import contextlib
import threading
import time

from serve import context_size, expert_modes
from serve.engine.errors import EngineStarting
from serve.engine.flags import QUALITY_MODES
from serve.engine.lora import Mask
from serve.caches import Caches
from serve.engine.lora import LOOPED, MOST_PASSES
from serve.api.systemone import DECIDERS
from serve.engine_settings import DECISION_KEY, LOOP_FROM, EngineSettings, loop_level, loop_seats
from serve.helper import Helper
from serve.system_tools import Tools
from serve.web_tools import WebTools
from serve.engine.mock import Engine
from serve.background import Background
from serve.frontend import ChatTemplate
from serve.prompt import CTX_SLACK, PromptText
from serve.room_wait import RoomWait
from serve.util.logbuf import LogBuffer
from serve.security import LOOPBACK_NAMES
from serve.util.lazy import Lazy
from serve.models import Dialect, dialect_for
from serve.util.text import Detokenizer, control_literals
from serve.engine.image_source import ImageSources
from serve.engine.vision import VIDEO_MAX_TOKENS, Vision
from serve.config import GRAMMAR_DEFAULT
from serve.chat_templates import Templates
from serve.monitor import Monitor
from serve.image_ids import ImageIds


# trailing effort turn (effort_end): sentences for the non-default efforts
EFFORT_TEXT = {"low": "Reasoning effort is set to low. Keep your thinking brief and focused, moving directly to the "
                      "conclusion without unnecessary elaboration.",
               "medium": "Reasoning effort is set to medium. Think as much as the task needs, without unnecessary "
                         "elaboration."}
# the Qwen dialect's closer of thinking; other dialects carry their own
REASONING_CLOSE = "\n</think>\n\n"
# the generation prompt of the Qwen chat template (serve/chat_template.jinja) with thinking on: the context milestone goes after it
GEN_PROMPT = "<|im_start|>assistant\n<think>\n"
REASONING_WRAP_UP = "\n\nI have thought about this long enough; time to give my answer.\n</think>\n\n"
# Automatic answer room: thinking leaves the answer max(512, cap // 4) tokens, at most half the cap; a cap below
# ANSWER_ROOM_MIN_CAP is too small to split and is left as it is.
GREEDY_DROPS = ("presence_penalty", "frequency_penalty", "repetition_penalty", "penalty_last_n")  # defaults a greedy request skips
ANSWER_ROOM_MIN_CAP = 32
ANSWER_RESERVE_MIN = 512
WRAP_SOFT_MAX = 32          # tokens a budget wrap that stops the engine softly may keep past the budget
QUOTE_CONTINUE_MAX = 8      # markers the answer may end on inside a quote that the reply goes on past
QUEUE_BEAT_S = 10.0         # a request waiting for the single turn sends a keep-alive this often
KEEPALIVE_S = 10.0          # a stream quiet this long (a held-back tool argument) gets a keep-alive
# the engine ended a running request with finish `room`: the KV pool could not back its next tokens
KV_GROW_ERR = ("the KV pool had no room for this conversation to grow while every running request waited for room; "
               "the conversation is kept, so asking again continues it")
# the engine ended a running looped request with finish `busy`: its loop's device memory (the looped window's graphs, its wake)
# was refused (the LoRA arena had no room); the engine serves on, the slot's conversation is not kept
LOOP_MEM_ERR = ("the loop's device memory had no room for this request (the LoRA arena is full); the engine serves on, "
                "so asking again reads the prompt afresh")
# live tok/s is a windowed rate: a mean since the first token spikes at the start of an answer
RATE_WINDOW_S = 2.0
RATE_SAMPLES = 1024         # (time, generated) samples kept per request: the window at up to ~500 tok/s, one per token
LOG_FIRST_LINES = 300        # lines /api/logs returns to a client with none
LOG_MAX_LINES = 500          # ... and its maximum per answer
REQUESTS_SHOWN = 12        # finished requests /metrics lists
# the fastest whole request counts only when big enough that fixed costs do not decide it
BEST_MIN_OUT = 256          # output tokens, for the best decode rate
BEST_MIN_READ = 4096        # newly read prompt tokens, for the best prefill rate
BEST_MAX_READ_TOK_S = 200000  # a prompt read faster than this pairs the wrong token count with the wrong time
RATE_MIN_SPAN_S = 0.25      # below this span there is no rate yet: use the mean with the span floored


# Carry the opt-in from the prepared prompt to run(), before the template maps max to xhigh.
class _MaxThinkingIds(list):
    pass


class _MaxThinkingText(PromptText):
    pass


class Outcome(str):
    """A refusal's status (still a plain str to compare: "busy", "no ram", ...) with its reason and numbers, which the
    HTTP body carries: `reason` text and `fields` (e.g. ram_free_mib, state_mib, keep_mib)."""

    def __new__(cls, status: str, reason: str | None = None, **fields):
        out = super().__new__(cls, status)
        out.reason, out.fields = reason, fields
        return out


class RamShort(ValueError):
    """The RAM check's refusal to hold a sleeping engine's GPU state: the message and the numbers in `fields`."""

    def __init__(self, free_mib: int, state_mib: int, keep_mib: int, floor: bool = False):
        self.fields = {"ram_free_mib": free_mib, "state_mib": state_mib, "keep_mib": keep_mib}
        super().__init__(f"RAM: {free_mib} MiB free, {state_mib} MiB of GPU state to hold and "
                         f"{'the ' if floor else ''}{keep_mib} MiB {'floor ' if floor else ''}to keep")


def prompt_tokens_seen(prompt_tokens: int, last: dict) -> int:
    """Prompt tokens a request got through: all, unless the DONE line shows a cancel mid-read (reused + read)."""
    read = last.get("prompt_read")
    if read is None or last.get("finish") != "cancel":
        return prompt_tokens
    return min(prompt_tokens, int(last.get("reused") or 0) + int(read))


def pass_effective(engine, pass_last0, cap: int, max_new: int, n: int, seg_len: int,
                   *, rest_of_ctx: bool = False, drained: bool = False, live: bool = False, ctx: int = 0) -> tuple[int, int, bool]:
    """Effective pass cap, remaining room (in the request's context `ctx`, else the engine's), and whether the pass reached its cap."""
    run_last = getattr(engine, "last", None)
    fresh_last = run_last if isinstance(run_last, dict) and run_last is not pass_last0 else None
    pp = engine.prompt_progress() if hasattr(engine, "prompt_progress") else {}
    last_cap = fresh_last.get("effective_cap") if fresh_last is not None else None
    last_prompt = fresh_last.get("effective_prompt") if fresh_last is not None else None
    eff_cap = (pp.get("cap") or last_cap) if live else (last_cap or pp.get("cap"))
    eff_prompt = (pp.get("prompt") or last_prompt) if live else (last_prompt or pp.get("prompt"))
    pass_cap = min(cap, int(eff_cap)) if eff_cap and int(eff_cap) > 0 else cap
    ctx_now = ctx or getattr(engine, "max_context", 0) or getattr(engine, "known_ctx", 0)
    room_left = max_new - n
    if pass_cap < cap:
        room_left = min(room_left, pass_cap - seg_len)
    if rest_of_ctx and eff_prompt and ctx_now > 0:
        room_left = min(room_left, ctx_now - CTX_SLACK - int(eff_prompt) - seg_len)
    room_left = max(0, room_left)
    hit_cap = (
        room_left == 0
        or (drained and fresh_last is not None and fresh_last.get("finish") == "length")
    )
    return pass_cap, room_left, hit_cap


READ_PRINT_EVERY = 5.0      # seconds between the prompt-reading lines
LIVE_EVERY_S = 2.0          # seconds between the live lines
LIVE_MIN_S = 0.5            # seconds of generation before the live line shows a slot's rate
MIN_RATE_TOKENS = 16        # a reply of fewer tokens shows no wall-clock rate
MIN_PP_RATE_TOKENS = 512    # a prompt read of fewer newly read tokens shows its time, not a rate


def slot_tag(slot: int | None) -> str:
    """A slot as the console names it: s1, s2, ..."""
    return "s?" if slot is None else f"s{slot + 1}"


def spill_of(info: dict) -> dict | None:
    """The experts only the file holds, from the engine's INFO words: {experts, total, bytes}, None when none are."""
    words = {k: info.pop(f"spill_{k}", None) for k in ("experts", "total", "bytes")}
    return words if isinstance(words["experts"], int) and words["experts"] > 0 else None


def done_line(slot: int | None, prompt_total: int, generated: int, finish: str, cancelled: bool,
              timings: dict | None, ttft: float | None, wall_rate: float, dl: float | None = None,
              hit: float | None = None, pcie: float | None = None, ssd: float | None = None) -> str:
    """The request's closing log line: slot, prompt (total, cached, read time, read rate), reply (count, rate,
    drafts accepted, tokens per window), time to the first token, end, expert cache hit and PCIe share.
    `timings` is request_timings(); None when the engine gave no clock."""
    t = timings or {}
    # Without a final engine report an error can leave the prompt only partly read.
    if finish == "error" and timings is None:
        pp = f"input={prompt_total}  pp=?/?c"
    else:
        pp = f"pp={prompt_total}/{t.get('cache_n') or 0}c"
    if t.get("prompt_ms") is not None:
        pp += f" {t['prompt_ms'] / 1000:.1f}s"
        if (t.get("prompt_n") or 0) >= MIN_PP_RATE_TOKENS and t.get("prompt_per_second"):
            pp += f" {t['prompt_per_second']:.0f}t/s"
    rate = t.get("predicted_per_second") or (wall_rate if generated >= MIN_RATE_TOKENS else 0.0)
    tg = f"tg={generated}" + (f" {rate:.1f}t/s" if generated and rate else "")
    if t.get("draft_n"):
        tg += f" acc={t['draft_n_accepted'] / t['draft_n'] * 100:.0f}%"
        if dl is not None:
            tg += f" dl={dl:.1f}"
    groups = [pp, tg]
    if ttft is not None:
        groups.append(f"ttft={ttft:.1f}s")
    groups.append("end=" + ("cancelled" if cancelled or finish == "cancel" else finish))
    if hit is not None:
        groups.append(f"hit={hit * 100:.1f}%")
    if pcie is not None:
        groups.append(f"pcie={pcie * 100:.1f}%")
    if ssd is not None:
        groups.append(f"ssd={ssd * 100:.1f}%")
    return f"[server] {slot_tag(slot)} done  " + "  ".join(groups)


def request_timings(prompt_tokens: int, generated: int, last: dict, *, windows: int = 0, window_tokens: int = 0) -> dict | None:
    """A request's `timings` in llama.cpp's names from the engine's DONE figures; None without an engine clock."""
    if last.get("prompt_ms") is None:
        return None
    cache_n = int(last.get("reused") or 0)
    prompt_n, prompt_ms, decode_ms = max(0, prompt_tokens - cache_n), float(last["prompt_ms"]), float(last.get("decode_ms") or 0)
    decoded = int(last.get("generated") or generated)          # the engine's count gives the rate
    read_ms = float(last["read_ms"]) if last.get("read_ms") is not None else None   # the engine's net read, or none
    # the rate's numerator: the tokens read by exactly the runs whose times sum into read_ms — the merged request
    # figure (`read_n`), or, in a line no merge touched, the last run's own `prompt_read`, which pairs with its
    # own `read_ms`.  Zero tokens or zero ms report their figures but never a rate; nothing reported, no figures.
    read_n = int(last["read_n"]) if last.get("read_n") is not None else int(last.get("prompt_read") or 0)
    return {"cache_n": cache_n, "prompt_n": prompt_n, "prompt_ms": round(prompt_ms, 1),
            "prompt_per_token_ms": round(prompt_ms / prompt_n, 3) if prompt_n else None,
            "prompt_per_second": round(prompt_n / (prompt_ms / 1000), 1) if prompt_n and prompt_ms > 0 else None,
            "predicted_n": generated, "predicted_ms": round(decode_ms, 1),
            "predicted_per_token_ms": round(decode_ms / decoded, 3) if decoded else None,
            "predicted_per_second": round(decoded / (decode_ms / 1000), 1) if decoded and decode_ms > 0 else None,
            # the net read only when the engine reported it, over the tokens those same runs read (never the reused ones)
            **({"read_ms": round(read_ms, 1),
                "read_per_second": round(read_n / (read_ms / 1000), 1) if read_n and read_ms > 0 else None}
               if read_ms is not None else {}),
            **({"decode_windows": windows, "decode_window_tokens": window_tokens} if windows else {}),
            # draft counts only when reported
            **({"draft_n": int(last["drafts_offered"]), "draft_n_accepted": int(last["drafts_accepted"])}
               if last.get("drafts_offered") is not None else {})}


def _refuse_images(why: str):
    """A request refused for its images: the client gets the 400, the log says why."""
    print(f"[server] error: {why}", flush=True)
    raise ValueError(why)


class ServiceCore:
    """Service's state: what it is built with, the loaded model's properties, the saved totals, the budgets."""
    loading = booting = False                      # a load or wake runs; the start-up load runs
    load_kind = "weights"                               # what the running load is: "weights" or "wake"
    on_loaded = None                                    # called after each weights load or wake this service ran
    external_sleep = False                              # only an explicit wake may take the GPU back
    kv_formats = None                                   # the engine's --kv list for this model: supported, default, experimental
    card = None                                         # the console's model-menu facts: cards, KV type, slots
    vision_card = None                                  # the card of a numbered vision sidecar, beside the engine's
    _effort_probe = None                                # (template, dialect, effort) -> (effort_tiers()'s answer, native rejects)
    boot_error = None                                   # the start-up load's failure, for the requests queued behind it
    start_tries = None                                  # tries of a load other than the start-up's (None: the engine's)
    decisions = None                                    # the model entry's "decisions" (serve.api.systemone.Decisions), None without

    def model_entry(self) -> dict:
        """This model's row in /v1/models: the OpenAI model object, plus what clients read from it — the context as
        `context_length` beside `meta.n_ctx`, the effort tiers the dialect takes as `reasoning`, and the engine's `kv` formats."""
        value = "loading" if self.loading else "loaded" if self.loaded() else "unloaded"
        v = self.variants().get(self.model)
        row = {"id": self.model, "object": "model", "created": int(self.started_at), "owned_by": "basalt",
               "source": "preset",
               "status": {"value": value, **({"error": v.refused} if v is not None and v.refused else {})},
               "asleep": getattr(self.engine, "asleep", False) is True,
               **self.context_entry(v),
               "architecture": {"input_modalities": ["text", "image"] + (["video"] if self.video_on() else [])
                                if self.vision is not None else ["text"],
                                "output_modalities": ["text"]},
               "reasoning": self.reasoning_entry(), "working_folder": self.has_folder(self.model), "working_folder_on_request": self.has_folder(self.model, asked=True)}
        if v is not None and (most := dict(v.defaults).get("max_tool_calls")):
            row["max_tool_calls"] = most
        if self.kv_formats:
            row["kv"] = dict(self.kv_formats)
        if self.card:
            row["basalt"] = dict(self.card)
        return row

    def context_entry(self, v) -> dict:
        """The context of an alias (a Variant) in its /v1/models row: `meta.n_ctx`, what one request may hold, and the top-level
        `context_length` OpenAI-shaped clients read, the length of a whole conversation. An unknown context is left out."""
        n_ctx = self.alias_context(v)
        return {"meta": {"n_ctx": n_ctx}, **({"context_length": context_size.length(self._context_of(v), n_ctx)} if n_ctx else {})}

    def _think_close_tag(self) -> str:
        return (self.dialect.reasoning_close or "").strip() or "</think>"

    def think_close_id(self) -> int:
        """The token id that closes a thinking block (`dialect.reasoning_close`, default `</think>`)."""
        tag = self._think_close_tag()
        ids = self.tok.encode(tag, parse_special=True)
        if not ids:
            raise ValueError(f"thinking_temperature: {tag} does not encode to any token")
        return int(ids[-1])

    def think_close_seq(self) -> list[int]:
        """The closing tag spelled as ordinary tokens (`parse_special` off), for a
        model that writes the tag with its own pieces rather than one added special token."""
        return list(self.tok.encode(self._think_close_tag(), parse_special=False))

    @property
    def tok(self):
        tok = self._tok                                  # one read: start_load builds it beside a request
        if isinstance(tok, Lazy):
            tok = self._tok = tok.get()
        return tok

    @tok.setter
    def tok(self, value) -> None:
        self._tok, self._literals, self._stop_ids, self._marks = value, None, None, None

    @property
    def marks(self) -> dict:
        """Control token id -> the mark the Detokenizer writes for it: the dialect's tags its reply parser reads by id."""
        if self._marks is None:
            marks = {}
            for tag in self.dialect.marked_controls:
                ids = self.tok.encode(tag, parse_special=True)
                if len(ids) != 1 or ids == self.tok.encode(tag, parse_special=False):
                    raise ValueError(f"the tokenizer has no control token {tag}, which this model's replies are read by")
                marks[ids[0]] = self.dialect.control_mark(tag)
            self._marks = marks
        return self._marks

    def as_written(self, text: str) -> str:
        """`text` as the reply parser reads the model's tokens of it (control tokens as their marks)."""
        if not self.marks:
            return text
        detok = Detokenizer(self.tok, self.marks)
        return "".join(detok.push(t) for t in self.tok.encode(text, parse_special=True))

    @property
    def stop_ids(self) -> set:
        """The token ids that end a reply."""
        if self._stop_ids is None:
            self._stop_ids = {t for s in self.dialect.stop_texts for t in self.tok.encode(s, parse_special=True)}
        return self._stop_ids

    @stop_ids.setter
    def stop_ids(self, value) -> None:
        self._stop_ids = value

    @property
    def template(self):
        if isinstance(self._template, Lazy):
            self._template = self._template.get()
        return self._template

    @template.setter
    def template(self, value) -> None:
        self._template = value

    @property
    def literals(self) -> dict:
        """Control texts that stay text inside a message."""
        if self._literals is None:
            self._literals = self.dialect.literal_tags(control_literals(self.tok))
        return self._literals

    @literals.setter
    def literals(self, value) -> None:
        self._literals = value

    @property
    def ucen_name(self) -> str | None:
        """The exact adapter alias, only for a worker launched with an artifact (and no configured aliases)."""
        if getattr(self, "lora_plan", None) is not None:
            return None
        return self.model + "-ucen" if getattr(self.engine, "ucen_artifact", None) else None

    def variants(self) -> dict:
        """Every alias of this model and what it sends (serve.engine.lora.Variant): the configured ones, else the model
        and, with a ucen artifact, its `-ucen` alias."""
        from serve.engine.lora import Plan, Alias, parse_plan, variants
        plan = getattr(self, "lora_plan", None)
        if plan is None:
            plan = Plan()
            plan.aliases[self.model] = Alias(self.model, ())
            if self.ucen_name is not None:
                plan = parse_plan({"ucen": {"kind": "ucen"}}, {self.model: [], self.ucen_name: ["ucen"]})
        if (lib := getattr(self, "lora_library", None)) is not None and any(a.shared for a in plan.aliases.values()):
            plan = Plan(plan.adapters, {n: lib.for_engine(a) if a.shared else a for n, a in plan.aliases.items()})
        info = getattr(self.engine, "info", None) or {}
        return variants(plan, info, getattr(self, "lora_kv", {}), bool(getattr(self.engine, "ucen_artifact", None)),
                        self.engine_settings.loop_passes(getattr(self, "loop_depth", 0)), getattr(self.engine, "rope_given", 0) == 1, self.lora_seats is not None,
                        context_size.cells(self.engine))

    @property
    def lora_seats(self):
        """The seats of a registry model's adapters (serve.engine.lora_seats); None: the engine has every adapter."""
        lib = getattr(self, "lora_library", None)
        return lib.seats if lib is not None and hasattr(lib.engine, "lora_command") else None

    @contextlib.contextmanager
    def adapter_seats(self, sampling: dict | None = None):
        """A block with this request's engine keywords (request_adapter), its adapters seated in the engine until the block
        ends, and its knowledge packs and the list of experts that `sampling` names (`_experts`) ready there. The engine must be loaded."""
        seats = self.lora_seats
        crowded = {} if getattr(getattr(self, "request_ctx", None), "background", True) else {"crowded": self.background.make_room}
        with contextlib.nullcontext(self.request_adapter()) if seats is None else seats.hold(self.request_loras, self.request_adapter, **crowded) as keywords:
            if digest := (sampling or {}).get("_experts"):
                expert_modes.LIBRARY.ready(digest)
            if keywords.get("packs"):
                self.lora_library.packs.ready(keywords["packs"])     # (at once, but for the first request after an engine start)
            yield keywords

    def request_loras(self) -> list[str]:
        """The engine names of the lora adapters this request's alias needs."""
        v, plan = self.variants().get(self.request_model), getattr(self, "lora_plan", None)
        if v is None or plan is None:
            return []
        return [n for n in v.adapters if plan.adapters[n].kind == "lora"]

    def asked_passes(self) -> int:
        """The most passes that a live alias names (the start line of the engine must offer them); 0 when none names a number."""
        plan = getattr(self, "lora_plan", None)
        return max((a.looped for a in plan.aliases.values() if not a.hidden and type(a.looped) is int), default=0) if plan else 0

    def loop_choices(self) -> dict | None:
        """The passes an alias can name (`min`..`most`), those the engine runs with (`runs`, 0 without the loop) and those of the
        setting `loop-depth` (`default`, 0: off), for GET /v1/lora/aliases; None: the model has no loop file."""
        if getattr(self.engine, "loop_of", None) is None:
            return None
        return {"min": 2, "most": getattr(self.engine, "loop_most", MOST_PASSES), "runs": getattr(self.engine, "loop_depth", 0),
                "default": self.engine_settings.loop_passes(getattr(self, "loop_depth", 0))}

    def request_adapter(self) -> dict:
        """The engine keywords of this request's alias: ucen=True, lora=<mask>, packs=<set>, loop=<passes> and rope=<profile> as it names them.
        With seats, only read inside adapter_seats (an adapter without one has no bit)."""
        v = self.variants().get(self.request_model)
        if v is None:
            return {}
        return {**({"ucen": True} if v.ucen else {}),
                **({"lora": Mask(v.lora, getattr(self.engine, "info", None) or {})} if v.lora else {}),
                **({"lweights": v.lweights} if v.lweights else {}), **({"packs": v.packs} if v.packs else {}),
                **({"loop": v.loop} if v.loop else {}), **({"rope": v.rope} if v.rope else {})}

    def loop_reply(self, adapter: dict, thinking: bool, effort, background=None) -> dict:
        """`adapter` (request_adapter) with or without the loop, as the Engine page's settings say for a reply that thinks this much. A name with
        `:looped` loops from `loop-from` on. With `loop-auto` any other name does too, from that level on, but for background work (a comparison's answer is none: it is what the owner would get), an alias
        whose looped form is turned off, and while the loop's seats have no room for it: it then runs plain instead of waiting. The engine
        has seats * (D - 1) loop sessions, and a reply of N passes takes N - 1 of them."""
        own = self.engine_settings.stored
        level = loop_level(effort) if thinking else 0
        if adapter.get("loop"):
            return adapter if level >= own.get("loop-from", LOOP_FROM) else {k: v for k, v in adapter.items() if k != "loop"}
        auto, name = own.get("loop-auto", 0), self.request_model or ""
        if not auto or level < auto or background and getattr(background, "share", None) is None or getattr(self.engine, "loop_depth", 0) < 2:
            return adapter
        looped = self.variants().get(name + LOOPED)
        if looped is None or looped.refused:
            return adapter
        with self.status_lock:
            taken = sum(st["loop"] - 1 for st, _ in self.live_reqs.values() if st.get("loop"))
        room = loop_seats(self.engine) * (self.engine.loop_depth - 1)
        return {**adapter, "loop": looped.loop} if taken + looped.loop - 1 <= room else adapter

    def decision_aliases(self) -> dict:
        """The aliases a decision may name, with what each sends: not their `:looped` and `-512k` forms, which say how a long
        reply is computed."""
        return {name: v for name, v in self.variants().items() if not v.loop and v.rope == context_size.profile(self._context_of(v))}

    def decision_choice(self, job: str | None = None) -> tuple[str | None, str | None]:
        """(the arm or alias chosen on the Engine page for decisions that name none, why it cannot decide now); (None, None): the
        config's default arm. `job`: of serve/helper.py, whose own choice goes first; for one of DECIDERS there is no other."""
        name = self.helper.choice(job) if job else None
        if name is None and job not in DECIDERS:
            name = self.engine_settings.stored.get(DECISION_KEY)
        if name is None or self.decisions is None:
            return None, None
        aliases = self.decision_aliases()
        try:
            v = aliases.get(self.decisions.arm(name, aliases).alias)
            if v is None:
                return name, "this server does not serve it"
            if v.refused is None:
                expert_modes.for_decision(dict(v.defaults))      # its list of experts is there
            return name, v.refused
        except ValueError:
            return name, "its alias or its list of experts is gone"

    def alias_defaults(self) -> dict:
        """The sampling and reasoning_effort defaults of this request's alias (its config's `defaults`); empty for most."""
        v = self.variants().get(self.request_model)
        return dict(v.defaults) if v is not None else {}

    def guard_mode(self) -> str:
        """The engine's loop guard now: the Engine page's choice, else the config's `--loop-guard-mode`. An alias or a request can only lower it."""
        return self.engine_settings.guard_mode(self.loop_guard_mode)

    def quality_mode(self, sampling) -> str | None:
        """The mode a request with this sampling (its alias's defaults in it) runs in; None for an engine without modes."""
        if not (getattr(self.engine, "info", None) or {}).get("modes"):
            return None
        own = int(self.engine_settings.stored.get("quality-mode", 0))
        return (sampling or {}).get("quality_mode") or next((m for m, n in QUALITY_MODES.items() if n == own), "quality")

    def for_engine(self, sampling, asked):
        """`sampling` (its alias's defaults in it) without what the engine that runs now does not have; a request's own (in `asked`) is refused."""
        return self.layer_runs(self.missed_q2(sampling, asked), asked)

    def layer_runs(self, sampling, asked):
        """`layer_runs` for the running engine: gone when it is all the runs its model has, or when an alias asks a model without repeated runs."""
        runs = (sampling or {}).get("layer_runs")
        if runs is None:
            return sampling
        made = int((getattr(self.engine, "info", None) or {}).get("runs", 0))
        if runs > made and (asked or {}).get("layer_runs") is not None:
            raise ValueError(f"layer_runs: this model's repeated layers run {made} times at the most" if made else "layer_runs: this model has no repeated layers")
        return sampling if runs < made else {k: v for k, v in sampling.items() if k != "layer_runs"}

    def missed_q2(self, sampling, asked):
        """`sampling` (its alias's defaults in it) for the engine that runs now. One without the 2-bit copies computes every expert as
        the pack stores it: an alias's `missed_q2` and `prompt_mode` are then off, a request's own (in `asked`, as it came) is refused."""
        if (getattr(self.engine, "info", None) or {}).get("missed_q2"):
            return sampling
        for key, off in (("missed_q2", "off"), ("prompt_mode", "quality")):
            if (sampling or {}).get(key) in (None, off):
                continue
            if (asked or {}).get(key) is not None:
                raise ValueError(f"{key}: the engine runs without 2-bit copies of the experts (q2-experts)")
            sampling = {**sampling, key: off}
        return sampling

    @staticmethod
    def _context_of(v) -> dict | None:
        return dict(v.defaults).get("context") if v is not None else None

    def _room(self, v) -> tuple[int, int]:
        """(the tokens a request of this alias may hold, prompt and answer; what the engine has for its RoPE profile). An alias without a
        context size has the default one; a `-512k` alias and a model without aliases, which cannot be given any, have the engine's."""
        cells, own = context_size.cells(self.engine), self._context_of(v)
        most = cells[v.rope if v is not None and v.rope < len(cells) else 0]
        if own is None and (getattr(self, "lora_plan", None) is None or v is not None and v.rope):
            return most, most
        return min(most, context_size.window(own)), most

    def alias_context(self, v) -> int:
        return self._room(v)[0]

    def _asking(self):
        """The Variant whose context size counts for this request: its alias's, for a decision the one it is made with."""
        return self.variants().get(getattr(self.request_ctx, "decides", None) or self.request_model)

    def request_context(self) -> int:
        """The tokens this request may hold, prompt and answer: its alias's context size, never more than the engine's. After a failed
        restart the last known context counts; 0 until an engine reported one."""
        known = self.engine.max_context or getattr(self.engine, "known_ctx", 0)
        return self.alias_context(self._asking()) if known else 0

    def prompt_context(self) -> int:
        """request_context() for a prompt being made; EngineStarting while there is none to check it against."""
        ctx = self.request_context()
        if ctx <= 0 or self.engine.max_context <= 0 and getattr(self.engine, "starting", False):
            raise EngineStarting("the engine is starting (a minute or two); try again shortly")
        return ctx

    def limited(self, prompt, max_new: int) -> int:
        """The answer cap of a text prompt whose alias has a smaller context than the engine, which knows only its own."""
        if not isinstance(prompt, PromptText):
            return max_new
        ctx, most = self._room(self._asking())
        return prompt.limit(max_new, ctx) if 0 < ctx < most else max_new

    @property
    def request_model(self) -> str:
        """Name bound by the HTTP handler on this request's thread, never a Service-wide switch."""
        return getattr(self.request_ctx, "model", self.model)

    def served_names(self) -> list[str]:
        """The model names a request may use: the one /v1/models lists, and the model file's own name."""
        names = [self.model]
        path = getattr(self.engine, "model_path", None)
        if isinstance(path, str) and path:
            names.append(path.replace("\\", "/").rsplit("/", 1)[-1])
        names += [n for n in self.variants() if n not in names]
        return names

    @property
    def mini_sandbox(self):
        """The python runner, None without one and for one whose trial run failed (it runs beside the engine's start)."""
        box = self._mini_sandbox
        return None if getattr(box, "unusable", False) is True else box

    @mini_sandbox.setter
    def mini_sandbox(self, box):
        self._mini_sandbox = box

    def __init__(self, engine: Engine, tokenizer, template: ChatTemplate, model_name: str = "basalt",
                 vision: Vision | None = None, sampling_defaults: dict | None = None,
                 fit_max_tokens: bool = False, grammar: bool = GRAMMAR_DEFAULT, grammar_engine: bool = True,
                 dialect: Dialect | None = None, video_max_tokens: int = VIDEO_MAX_TOKENS,
                 more_samplers: bool = False, gbnf_grammar: bool = False):
        self.engine, self.model, self.vision = engine, model_name, vision
        # A single engine starting in the background can prepare these early.
        # Lazy and multi-model starts leave them for the first request.
        self._tok, self._template, self._literals, self._marks = tokenizer, template, None, None
        self.dialect = dialect or dialect_for(None)      # how this model's prompts and replies are written
        self.fit_max_tokens = fit_max_tokens          # clamp the output cap instead of a 400
        self.video_max_tokens = video_max_tokens      # one video's merged tokens over all its groups
        self.grammar = grammar                        # the `grammar` option: every tool or JSON request gets one
        self.grammar_engine = grammar_engine          # the engine understands the request key
        self.more_samplers = more_samplers            # --more-samplers on: requests may set the MORE_SAMPLERS keys
        # a request's own grammar needs --gbnf-grammar on and an engine started with --grammar
        self.gbnf_grammar = bool(gbnf_grammar and grammar_engine)
        self.sampling_defaults = dict(sampling_defaults or {})   # the model file's sampling defaults
        self.fifo = threading.Lock()
        self.vram_cv = threading.Condition()            # guards the queued resize; new requests wait while one is queued
        self.vram_queued: dict | None = None            # POST /v1/vram not yet applied: {"reserve_mib": N | None}
        self.vram_applied: dict | None = None           # the last one applied: {"reserve_mib": ..., "at": ...}
        self.vram_error: str | None = None              # why the last queued one was refused by the engine
        self.vram_worker: threading.Thread | None = None
        self.stopping = threading.Event()               # set at shutdown: nothing starts the engine again
        self.embeddings = threading.local()           # this request's image embeddings file
        self.api_key = ""                              # when set, /v1/* requires it
        self.image_sources = ImageSources()             # --image-url-host and --image-dir; remote, as is any default
        self.image_ids = ImageIds()
        self.images_lock = threading.Lock()
        self.images_waiting = 0                         # bytes of read images waiting for their turn to encode
        # put a non-default reasoning effort in a system turn before the answer so the cached prefix survives
        self.effort_end = False
        self.logs = LogBuffer()                         # server and engine output
        # origins allowed to call /v1/* (CORS; "*" = any); empty: no CORS headers
        self.cors_origins: list[str] = []
        self.max_payload = 256 << 20                     # the most a JSON request body may hold, in bytes
        # origins treated as the server's own page for the load/unload/VRAM controls (no wildcard)
        self.trusted_origins: list[str] = []
        # DNS-rebinding guard: extra Host names ("*" = any) and all names answered, set by serve()
        self.allowed_hosts: list[str] = []
        self.host_names: set[str] = set(LOOPBACK_NAMES)
        self.status = {"busy": False, "queued": 0}      # what the model is doing now
        self.gpu_tenant = None                          # the training runner (serve/train) that shares the cards
        self.request_log = None                         # the finished requests of the last days (serve/request_log.py), beside the conversations
        self.chats = None                               # the console's conversations (serve/chats.py), kept where the training pages keep theirs
        self.alias_check = None                         # the closeness test of an alias's speed settings (serve/alias_check.py)
        self.benchmarks = None                          # past runs of the console's benchmark (serve/benchmarks.py), beside them
        self.comparisons = None                         # the comparisons (serve/compare/center.py), beside them
        self.grounds = None                             # the owner's backgrounds for their shared picture (serve/grounds), beside them
        self.knowledge = None                           # the same page's knowledge sources (serve/knowledge/center.py)
        self.train = None                               # --train: the training pages' operations (serve/train/manager.py)
        self.rate = collections.deque(maxlen=RATE_SAMPLES)   # (time, generated) samples
        # parallel mode: each running request's own status and rate window; self.status shows the newest
        self.live_reqs: dict[int, tuple[dict, collections.deque]] = {}
        self.request_ctx = threading.local()            # .path, .model: the API path and model name of this request
        self.chat_templates = Templates(self)           # the owner's own templates in the place of `template` (serve/chat_templates.py)
        self.slot_last: dict[int, dict] = {}            # per slot: context held and draft counts of its last request
        self.waiting: dict[int, dict] = {}              # single stream: requests waiting for the turn
        self.background = Background()                  # the server's own calls, held while a request of the owner runs
        self.lora_room = RoomWait()                     # every engine run goes through it (a LoRA room refusal waits)
        self.best: dict[str, dict] = {}                 # fastest whole request of this engine: "decode", "prefill"
        self._best_gen = getattr(self.engine, "gen", 0)  # the engine process the figures came from
        self.pool_gpu = None
        self.history = collections.deque(maxlen=500)    # finished requests, newest last
        self.requests_done = 0                           # finished requests since start
        self.totals = {"prompt": 0, "reused": 0, "written": 0, "prompt_ms": 0.0, "decode_ms": 0.0}   # their sums
        from serve.prometheus import PromStats
        self.prom = PromStats()                          # latency histograms & finish/draft totals for /metrics
        self.totals_path = None                          # persistent counters file (None: this start only)
        self.cost_input_per_million = 0.0                # what a million input tokens costs (US dollars)
        self.cost_output_per_million = 0.0               # what a million output tokens costs
        self.cost_cache_write_per_million = None          # cache write rate (None: use input rate)
        self.cost_cache_hit_per_million = None             # cache hit rate (None: use input rate)
        self.last_timings = None                         # last request's timings
        self.last_request_at = None                      # last request start or finish
        self.started_at = time.time()
        self.totals_since = self.started_at
        self.status_lock = threading.Lock()
        self.monitor = Monitor(self)
        self.accounting = self
        self.live_lock = threading.Lock()               # one combined live line per LIVE_EVERY_S, whichever request is first
        self.live_at = 0.0
        # GPU sharing, all off by default: idle unload seconds, min free VRAM to load, a command run before loading
        self.idle_unload_s = 0
        self.idle_sleep_s = 0
        self.min_free_vram_mib = 0
        self.before_load = None
        self.vram_reserve = None                         # last POST /v1/vram reserve (None: the start's)
        self.reasoning_budget_tokens = 0                 # default thinking budget (0: none)
        self.reasoning_wrap_up_mode = "model"
        self.answer_room: str | int = "auto"             # answer reserve when thinking: "auto" or a fixed token count (0: none)
        self.reasoning_effort: str | None = None         # effort for a request that names none (None: the template's)
        self.loop_guard_mode = "full"
        self.terse = False                               # Qwen4: append the Sharp terse block when a request sets no terse switch
        self.thinking_loop_tokens = 256                  # one token repeated this often in the thinking ends it (0: off)
        self.thinking_max_codeblocks = 0                 # complete ``` code blocks in thinking before ending it (0: off)
        self.force_call_on_reopen = False                # tools offered, no call or answer yet, and the model opens a second thinking block: close it and force a call
        self.mini_tools_helper = False                   # --mini-tools-helper: thinking replies get internal_mini_batch
        self.mini_sandbox = None                         # --mini-tools-python: the python runner (serve/sandbox.py), None = no python item
        self.system_tools = Tools()                      # which internal_ tools an alias has, and those made here (serve/system_tools.py); the server gives it its file
        self.warm = None                                 # reads the server's own part of the prompt ahead (serve/warm.py)
        self.folds = None                                # folds the conversations of aliases of context size Infinity (serve/folds.py)
        self.dream = None                                # the nightly note tidy-up (serve/dream.py), set with the store
        self.engine_settings = EngineSettings()          # the live settings; the server gives it its overrides file
        self.caches = Caches(self)                       # the Cache view of the console's Engine page (serve/caches.py)
        self.helper = Helper()                           # who does the small jobs (serve/helper.py); the server gives it its file
        self.system_tools.sees = lambda: self.vision is not None
        self.web_tools = WebTools(lambda: self.train.secrets if getattr(self, "train", None) else None)      # of the console's agent
        self.curator = None                              # the note inbox curator (serve/curator.py), started with the store
        self.notes = None                                # --mini-tools-notes: the shared note store (serve/notes.py), None = no internal_take_notes / internal_get_note
        self.notes_current = False                       # their vectors were looked at since the start: another pack may have made them
        self.note_spaces = None                          # ... and those of the aliases with a namespace (serve/note_spaces.py)
        self.notes_embed_layer, self.notes_embed_pool = 0, "last"     # its vectors: the engine's embed layer (0 = final) and pooling
        self.anthropic_think_unasked = True               # "anthropic_thinking": "on_request" -> False
        self._stop_ids = None

    def loaded(self) -> bool:
        return not hasattr(self.engine, "alive") or self.engine.alive()

    def forget_totals(self) -> None:
        """Count from nothing: another pack's file is read next."""
        with self.status_lock:
            self._save_totals()
            self.totals = {"prompt": 0, "reused": 0, "written": 0, "prompt_ms": 0.0, "decode_ms": 0.0}
            self.requests_done, self.totals_since, self.totals_path = 0, time.time(), None

    _totals_broken = False
    _totals_warned = False

    def load_totals(self, pricing_cli: set[str] | None = None) -> None:
        """Read saved lifetime counters and pricing on startup.  Called once from server.py after
        totals_path and cost_* fields are set.  CLI flags win over the file: a pricing field is
        restored from the file only when the CLI did not explicitly set it."""
        if not self.totals_path:
            return
        from serve.totals import totals_load_file, totals_add_saved
        saved = totals_load_file(self.totals_path)
        if saved:
            with self.status_lock:
                snap = {"since": int(self.totals_since), "requests": self.requests_done, **self.totals}
                merged = totals_add_saved(snap, saved)
                for k in ("prompt", "reused", "written", "prompt_ms", "decode_ms"):
                    if k in merged:
                        self.totals[k] = merged[k]
                if "requests" in merged:
                    self.requests_done = merged["requests"]
                self.totals_since = merged["since"]
            cli_set = pricing_cli or set()
            field_to_cli = {"cost_input_per_million": "cost_in",
                            "cost_output_per_million": "cost_out",
                            "cost_cache_write_per_million": "cost_cache_write",
                            "cost_cache_hit_per_million": "cost_cache_hit"}
            for field, cli_name in field_to_cli.items():
                if cli_name in cli_set:
                    continue
                file_val = saved.get(field)
                if file_val is not None and isinstance(file_val, (int, float)):
                    setattr(self, field, float(file_val))

    def _save_totals(self) -> None:
        """Write the lifetime counters to disk after a request finishes.  Call with status_lock held."""
        if not self.totals_path or self._totals_broken:
            return
        from serve.totals import totals_write_file, totals_with_cost
        try:
            snap = {"since": int(self.totals_since), "requests": self.requests_done, **self.totals}
            totals_with_cost(snap, self.cost_input_per_million, self.cost_output_per_million,
                             self.cost_cache_write_per_million, self.cost_cache_hit_per_million)
            # Save the raw cache rates, not the resolved ones: a None rate stays null in the
            # file so it does not override "same as input" on reload.
            snap["cost_cache_write_per_million"] = self.cost_cache_write_per_million
            snap["cost_cache_hit_per_million"] = self.cost_cache_hit_per_million
            totals_write_file(self.totals_path, snap)
            self._totals_warned = False
        except OSError as e:
            # An open totals file can block replacement. Try again on the next request, never wait under status_lock.
            self._totals_broken = not isinstance(e, PermissionError)
            if self._totals_broken or not self._totals_warned:
                self._totals_warned = True
                print(f"[server] warning: could not write totals to {self.totals_path}: {e}", flush=True)

    def reasoning_budget(self, req, *, use_default: bool = True) -> int | None:
        """The request's thinking budget in tokens, or None (0 or less: none); ValueError for a non-integer.
        Several fields: reasoning_budget_tokens, thinking_budget_tokens, llama.cpp's reasoning_budget (-1: no cap;
        0 also turns thinking off, see frontend.llama_budget), then Anthropic's thinking.budget_tokens."""
        req = req if isinstance(req, dict) else {}
        value = req.get("reasoning_budget_tokens")
        if value is None:                               # llama.cpp's name for the same budget
            value = req.get("thinking_budget_tokens")
        if value is None:
            value = req.get("reasoning_budget")
        if value is None:                               # Anthropic's, which also names a level by its size
            thinking = req.get("thinking")
            value = thinking.get("budget_tokens") if isinstance(thinking, dict) else None
        if value is None:
            value = self.reasoning_budget_tokens if use_default else None
        if value is None:
            return None
        if isinstance(value, float) and value.is_integer():
            value = int(value)
        if isinstance(value, bool) or not isinstance(value, int):
            raise ValueError(f"reasoning_budget_tokens: expected a whole number (0 = none), not {value!r}")
        return value if value > 0 else None

    def with_defaults(self, sampling):
        """The request's sampling with the server's defaults in the fields it leaves out. A greedy request
        (temperature 0) takes no default penalty: its own penalties stay, a preset's would still move its argmax."""
        alias = {k: v for k, v in self.alias_defaults().items() if k not in ("reasoning_effort", "thinking_switch", "chat_template", "thinking_modes", "auto_thinking", "max_tool_calls", "context", "loop_guard")}
        defaults = {**self.sampling_defaults, **alias}
        if not defaults:
            return sampling
        req_values = {k: v for k, v in (sampling or {}).items() if v is not None}
        temp = req_values.get("temperature")
        if isinstance(temp, (int, float)) and not isinstance(temp, bool) and temp == 0:
            defaults = {k: v for k, v in defaults.items() if k not in GREEDY_DROPS}
        return {**defaults, **req_values}

    def answer_reserve(self, max_new: int, *, max_thinking: bool = False) -> int:
        """The tokens of a thinking reply's cap `max_new` kept for its answer (0: none). Max thinking keeps room down
        to a cap of 3: one compact close and at least one answer token."""
        if self.answer_room == "auto":
            if max_new < (3 if max_thinking else ANSWER_ROOM_MIN_CAP):
                return 0
            reserve = min(max(ANSWER_RESERVE_MIN, max_new // 4), max_new // 2)
            return max(2, reserve) if max_thinking else reserve
        if self.answer_room > 0:
            return min(self.answer_room, max_new - 1)          # thinking keeps at least one token
        return 0

    def wrap_up_text(self) -> str:
        return "" if self.reasoning_wrap_up_mode == "bare" else self.dialect.reasoning_wrap_up

    def wrap_up_cost(self) -> int:
        """The tokens of the wrap-up the server writes when thinking reaches its budget."""
        wrap_up = self.wrap_up_text()
        return len(self.tok.encode(wrap_up + self.dialect.answer_lead_for(None), parse_special=True)) if wrap_up else 0

    def wrap_up_fits(self, max_new: int) -> bool:
        """Whether a cap `max_new` holds the wrap-up past its answer's reserve; a smaller cap closes the thinking with
        the bare close."""
        return max_new - self.answer_reserve(max_new) - self.wrap_up_cost() >= 1

    def thinking_room(self, max_new: int, *, max_thinking: bool = False) -> int:
        """The tokens of a cap `max_new` the thinking may use: all but the answer's reserve and the wrap-up."""
        room = max_new - self.answer_reserve(max_new, max_thinking=max_thinking)
        if not max_thinking and self.wrap_up_fits(max_new):   # max thinking closes compactly: no wrap-up
            room -= self.wrap_up_cost()
        return room

    def answer_budget(self, req, max_new: int, budget: int | None, *, max_thinking: bool = False) -> int | None:
        """Limit thinking to leave answer space; an explicit non-positive request budget opts out. The wrap-up written
        at the limit is the thinking's: it comes out of the thinking's share, so the answer keeps its whole reserve."""
        reserve = self.answer_reserve(max_new, max_thinking=max_thinking)
        if not reserve:
            return budget
        request_budget = self.reasoning_budget(req, use_default=False)
        # None also means an absent field: distinguish it from an explicit opt-out.
        req = req if isinstance(req, dict) else {}
        thinking = req.get("thinking")
        explicit = any(req.get(k) is not None for k in ("reasoning_budget_tokens", "thinking_budget_tokens", "reasoning_budget")) \
            or isinstance(thinking, dict) and thinking.get("budget_tokens") is not None
        if explicit and request_budget is None:
            return budget
        room = self.thinking_room(max_new, max_thinking=max_thinking)
        if budget is None or budget > room:
            print(f"[server] thinking budget {room} tokens, output cap {max_new} (answer-room {self.answer_room})",
                  flush=True)
            return room
        return budget


def replan_lora(svc, plan, kv: dict) -> None:
    """Install a new alias table on a running service (serve.engine.lora_library: an update or an added adapter). The K/V flags
    go first, so every adapter the new plan names has its flag the moment a request reads the plan."""
    svc.lora_kv = dict(kv)
    svc.lora_plan = plan
