"""A request's prompt: rendering, thinking switches, encoding, images and video, fitting, and its progress lines."""
from __future__ import annotations

import contextlib
import hashlib
import json
import re
import secrets
import sqlite3
import sys
import time
from dataclasses import dataclass
from pathlib import Path

from serve.api.grammar import tool_grammar_enabled
from serve.engine.errors import ModelBusy
from serve import magic_call, mini_batch, private_calls, steering, system_tools, thinking_modes, thinking_pick, thinking_templates, tool_jobs, tool_prompt, uploads, workspace
from serve import chat_templates, context_size, facts, skills as skills_mod
from serve.frontend import (AFTER, EFFORT_TIERS, VIDEO_SAMPLING, ToolsWithDeferred, effort_kwargs, forced_call, images_of,
                            mark_think_literals, media_of, unmark_think_literals)
from serve.prompt import CTX_SLACK, PromptText, log_shortening, overflow_error, room_error
from serve.chats import CHAT_ID
from serve.prompt_prefix_cache import PromptPrefixCache
from serve.engine.image_source import POLICY, USAGE as IMAGE_USAGE, VIDEO as VIDEO_KIND, ImageRefused
from serve.engine.vision import IMAGE_WAITING_BYTES, VIDEO_REQUEST_BYTES, AutoVision, _unlink_quietly
from serve.service_core import _MaxThinkingIds, _MaxThinkingText
from serve.service_core import EFFORT_TEXT, LIVE_EVERY_S, LIVE_MIN_S, READ_PRINT_EVERY, _refuse_images, slot_tag


ALIAS_FIRST = ("The alias instructions below come from the owner of this server. Where the application's instructions, further "
               "down, disagree with them, the alias instructions go first; everything else the application says holds.")


# Around a notice (`_with_notices`) in a tool message until the prompt is rendered: it then goes behind the result, for what
# stands inside one is foreign text that a model does not follow. Drawn anew by each process, so no page or file can hold it.
CONTEXT = "_context"          # of a message: the context line that follows it (`_context_echo`)
_NOTICE = tuple(f"{edge}{secrets.token_hex(8)}{edge}" for edge in "\ue0f0\ue0f1")
_IN_RESULT = re.compile(rf"\n{_NOTICE[0]}(.*?){_NOTICE[1]}(\n</tool_response>)", re.S)
# What a running conversation is told when its thinking level changes (`_thinking_switch`), by the level as the template has it: the
# template's own sentence, so that it works as at the top. A row in the note store holds the place in this order.
THINKING_TOLD = {
    "off": "Thinking is switched off from here on. Answer directly. Tools whose names start with `internal_` are for replies with thinking: do not call them.",
    "low": EFFORT_TEXT["low"], "medium": EFFORT_TEXT["medium"],
    "xhigh": "Reasoning effort is set to xhigh. Please think carefully through the task, validate key assumptions, consider plausible alternatives, "
             "and prioritize correctness, consistency, and clarity in the final answer."}
THINKING_LEVELS = tuple(THINKING_TOLD)
REMIND_MAX = 4000             # characters of the page's own reminder (`takes_chat_template`)
# ... and the tools that a reply without thinking may use all the same: that of an alias whose model changes the level, those of one that folds long conversations
_TOLD_OFF_TOOL = f"{thinking_modes.TOOL}, which switches it on again"
_TOLD_OFF_PAST = f"{' and '.join(tool_prompt.PAST)}, which look up the earlier part of the conversation"


def told_level(level: str, was: str, by_model: bool = False, past: bool = False) -> str:
    """The sentence about a change from the template's level `was` to `level`; "" when they are the same."""
    if level == was:
        return ""
    but = [_TOLD_OFF_TOOL] * by_model + [_TOLD_OFF_PAST] * past if level == "off" else []
    return ("Thinking is on again. " if was == "off" else "") + (f"{THINKING_TOLD[level].removesuffix('.')}, except {'; '.join(but)}." if but else THINKING_TOLD[level])


OWN_PATHS = ("/v1/systemone", "/v1beta/decisions", "/v1/alias-check")      # prompts that say themselves whether they think
# what an earlier picture or video that cannot be read becomes in the prompt
OMITTED_IMAGE = "[image omitted: it could not be read]"
OMITTED_VIDEO = "[video omitted: it could not be read]"


def continued_reply(messages, thinking: bool) -> tuple[list, str]:
    """(the messages to render, the begun reply): a conversation that ends with the assistant's own text, no calls in it,
    with thinking off, asks the model to go on writing that reply (llama.cpp's prefill), so the last message is no turn of
    its own but the start of the reply after its header.  Anything else renders as it is, with no begun reply.  Thinking
    on is left alone: the reply's header opens the thinking, and a begun answer has no place before it."""
    if not messages or thinking:
        return messages, ""
    last = messages[-1]
    if not isinstance(last, dict) or last.get("role") != "assistant" or last.get("tool_calls"):
        return messages, ""
    content = last.get("content")
    if isinstance(content, list):
        if not all(isinstance(p, dict) and p.get("type") in ("text", "output_text", None) for p in content):
            return messages, ""
        content = "".join(str(p.get("text") or "") for p in content)
    if not isinstance(content, str):
        return messages, ""
    return list(messages[:-1]), str(content)


@dataclass(frozen=True)
class _Mode:
    """What `ServicePrompt._thinking_mode` settled for a reply."""
    kwargs: dict
    ran: thinking_modes.Ran | None = None               # what is said of it
    switcher: thinking_modes.Switcher | None = None     # the model can change it, or is told why not
    choice: thinking_pick.Choice | None = None          # the decision made, a template's in it when there were some to pick from
    auto: bool = False
    hints: dict | None = None                           # {place in the messages: the reminder there}


@dataclass(frozen=True)
class _DisabledTools:
    """Declarations kept in the prompt prefix on a turn that cannot call them."""
    declarations: list[dict]


class ServicePrompt:
    """Service's prompt work: render and encode a request, place its media, fit it, note it and report progress."""

    def chat_tools(self, choice, tools, raw_tools=None):
        """Resolve tool choice once for prompt rendering, reply parsing and the forced opening."""
        def opening(name):
            if name and not (self.grammar_engine and tool_grammar_enabled(self.grammar, raw_tools)):
                return self.dialect.unguarded_opening(name, tools)
            return self.dialect.forced_opening(name)

        offered, force = forced_call(choice, tools, opening)
        prompt_tools = _DisabledTools(tools) if tools and offered is None else tools
        return prompt_tools, offered, force

    def template_args(self, kwargs) -> dict:
        """The request's template kwargs as the model's template takes them."""
        kwargs = self.minimal_off(kwargs)
        if kwargs.get("reasoning_effort") not in (None, ""):
            kwargs = dict(kwargs, reasoning_effort=self.dialect.effort_level(self.own_effort(kwargs["reasoning_effort"])))
        if self.terse and self.dialect.terse_block and "terse" not in kwargs:
            kwargs = dict(kwargs, terse=True)              # the server's terse default; a request's own value wins
        return self.dialect.template_kwargs(kwargs)

    def effort_tiers(self) -> tuple[list[str], str | None]:
        """(supported efforts, default effort) of this model, read from what its template does with each. Every client
        tier (`EFFORT_TIERS`, highest first) and `none` takes the request's path (`effort_kwargs`, `thinking_kwargs`,
        `render_text`) on a probe conversation; tiers that render the same prompt are one level, named by the dialect's
        resolved tier name where it is a client tier (else the highest client tier that reaches it). `minimal` is
        thinking off, so not a level, where the template has no such level; a tier the template refuses is not listed,
        and `none` comes last. They are read from the original, whatever template an alias has. The default is the level a request naming no effort renders as (the server's
        `--reasoning-effort` when set): `none` when it is thinking off, `None` for a model with no effort levels."""
        if not self.dialect.caps["supports_reasoning_effort"]:
            return ["none"], None
        key = (self.template, self.dialect, self.reasoning_effort)
        if self._effort_probe is not None and self._effort_probe[0] == key:
            return self._effort_probe[1]
        probe = [{"role": "user", "content": "hi"}]

        def request(spelling) -> tuple[dict, str | None]:
            """The kwargs a request naming `spelling` renders with, and that prompt (None: the template refuses it)."""
            kwargs = self._with_effort(effort_kwargs(spelling) if spelling else {}, self.reasoning_effort)
            try:
                return kwargs, self._rendered(probe, None, kwargs, self.template)[0]
            except ValueError:
                return kwargs, None

        rejected = []
        levels: dict[str, str] = {}                  # rendered prompt -> the dialect's own tier name (highest first)
        for tier in EFFORT_TIERS:
            kwargs, rendered = request(tier)
            native_kwargs = self.dialect.template_kwargs({"enable_thinking": True, "reasoning_effort": tier})
            try:
                self.template.render(probe, None, **native_kwargs)
            except ValueError:
                rejected.append(tier)
            if rendered is not None and kwargs.get("enable_thinking") is not False:
                eff = self.own_effort(kwargs.get("reasoning_effort"))
                native = self.dialect.effort_level(eff) if eff not in (None, "") else tier
                label = native if isinstance(native, str) and native in EFFORT_TIERS else tier
                levels.setdefault(rendered, label)
        kwargs, rendered = request(None)
        default = "none" if kwargs.get("enable_thinking") is False else levels.get(rendered)
        # a template whose `none` still thinks (`none_effort`) and renders what a listed tier renders, as Mistral 5's does (it has no
        # switch: `none` asks for `low`), has no thinking-off level to list
        none_same = self.dialect.none_effort and request("none")[1] in levels
        if none_same and default == "none":
            default = levels[request("none")[1]]
        result = ([*levels.values(), *([] if none_same else ["none"])], default)
        self._effort_probe = (key, result, tuple(reversed(rejected)))
        return result

    def supported_efforts(self) -> list[str]:
        return self.effort_tiers()[0]

    def default_effort(self) -> str | None:
        return self.effort_tiers()[1]

    def reasoning_entry(self, alias: str | None = None) -> dict:
        """The `reasoning` object of this model's row in /v1/models: `levels`, all that a thinking mode of an alias can be (lowest first). With an `alias`
        that has modes (`own_modes`) `supported_efforts` are those, highest first and `auto` before them, and its default is the default."""
        supported, default = self.effort_tiers()
        v = self.variants().get(self.model if alias is None else alias)
        defaults = dict(v.defaults) if v is not None else {}
        modes = self._modes_of(defaults)
        if modes is not None:
            supported = [*([thinking_modes.AUTO] if modes.by else []), *("none" if m == "off" else m for m in reversed(modes.levels))]
            default = "none" if modes.default == "off" else modes.default
        elif own := defaults.get("reasoning_effort"):
            level = self.level_name(effort_kwargs(own))
            default = "none" if level == "off" else level if level in supported else default
        return {"supported_efforts": supported, "default_effort": default, "levels": self.thinking_levels(), **({"own_modes": True} if modes is not None else {})}

    def thinking_levels(self) -> list[str]:
        """What this model can run a reply in, lowest first, each once: `off`, the levels its template tells apart and `max` where it is the server's own."""
        out = ["off" if t == "none" else t for t in reversed(self.effort_tiers()[0])]
        return [*out, "max"] if self.dialect.max_thinking and out != ["off"] and "max" not in out else out

    def level_name(self, kwargs: dict) -> str:
        """The name in `thinking_levels` of what these template kwargs ask for."""
        kwargs = self.minimal_off(kwargs)
        if kwargs.get("enable_thinking") is False:
            return "off"
        effort = self.own_effort(kwargs.get("reasoning_effort"))
        if effort in (None, ""):
            usual = self.effort_tiers()[1]
            return "off" if usual in (None, "none") else usual
        if effort == "max" and self.dialect.max_thinking:
            return "max"
        try:
            native = self.dialect.effort_level(effort)
        except ValueError:                              # a number, for a model without them
            native = effort
        return native if isinstance(native, str) and native in EFFORT_TIERS else str(effort)

    def _modes_of(self, defaults: dict) -> thinking_modes.AliasModes | None:
        """The thinking modes in an alias's `defaults`, as far as this model has them; None for an alias that names none."""
        if not (named := defaults.get("thinking_modes")):
            return None
        have = {self.level_name(effort_kwargs(m)) for m in named}
        levels = tuple(m for m in self.thinking_levels() if m in have)
        if not levels or len(self.thinking_levels()) < 2:
            return None
        auto, default = defaults.get("auto_thinking") or {}, defaults.get("reasoning_effort")
        wanted = auto.get("start") if default == thinking_modes.AUTO else default
        start = self.level_name(effort_kwargs(wanted)) if wanted else ""
        start = start if start in levels else levels[-1]
        by = auto.get("by") if len(levels) > 1 and self.can_switch_thinking() and defaults.get("thinking_switch") != "off" else None
        if by and default != thinking_modes.AUTO and (begin := self.level_name(effort_kwargs(auto["start"]))) in levels:
            return thinking_modes.AliasModes(levels, start, begin, by)
        return thinking_modes.AliasModes(levels, thinking_modes.AUTO if by and default == thinking_modes.AUTO else start, start, by)

    def alias_modes(self) -> thinking_modes.AliasModes | None:
        """The modes of this request's alias. None also for the server's own calls (a decision, the notes' night): they ask for what they need. A comparison's
        answer is what the owner would get."""
        ctx = self.request_ctx
        if getattr(ctx, "keep", True) is False and getattr(getattr(ctx, "background", None), "share", None) is None or getattr(ctx, "path", None) in OWN_PATHS:
            return None
        return self._modes_of(self.alias_defaults())

    def effort_caps(self) -> dict:
        """The reasoning-effort fields from llama.cpp's /props `chat_template_caps`."""
        if not self.dialect.caps["supports_reasoning_effort"]:
            return {"reasoning_effort_levels": [], "reasoning_effort_rejected": []}
        supported = self.supported_efforts()
        levels = [tier for tier in reversed(supported) if tier != "none"]
        return {"reasoning_effort_levels": levels,
                "reasoning_effort_rejected": list(self._effort_probe[2]) if levels else []}

    def render_prompt(self, messages, tools, kwargs, template=None) -> str:
        """Render the template. With `effort_end`, a non-default effort is rendered as the default up to the answer
        (same prefix, cache kept) and follows as a short system turn right before it. With `top_effort` in `kwargs`
        (`_thinking_switch`) the prompt has that effort at its top, and the request's own switch only opens the reply. `template`: the original when None."""
        template = self.template if template is None else template
        if "top_effort" in kwargs:
            asked = {k: v for k, v in kwargs.items() if k != "top_effort"}
            top = {k: v for k, v in asked.items() if k not in ("reasoning_effort", "enable_thinking")}
            top = self.template_args({**top, **({"reasoning_effort": kwargs["top_effort"]} if kwargs["top_effort"] else {})})
            if self.thinking_on(asked):
                return template.render(messages, tools=tools, **top)
            asked = self.template_args(asked)
            opening = template.render(messages, tools=tools, add_generation_prompt=True, **asked)
            mine = template.render(messages, tools=tools, add_generation_prompt=False, **asked)
            return template.render(messages, tools=tools, add_generation_prompt=False, **top) + opening[len(mine):]
        kwargs = self.template_args(kwargs)
        effort = kwargs.get("reasoning_effort")
        off = kwargs.get("enable_thinking") is False
        if not self.effort_end or not self.dialect.effort_turn or (not off and effort in (None, "", "xhigh", "high")):
            return template.render(messages, tools=tools, **kwargs)
        base = {k: v for k, v in kwargs.items() if k not in ("reasoning_effort", "enable_thinking")}
        history = template.render(messages, tools=tools, add_generation_prompt=False, **base)
        full = template.render(messages, tools=tools, add_generation_prompt=True, **kwargs)
        mine = template.render(messages, tools=tools, add_generation_prompt=False, **kwargs)
        if not full.startswith(mine):                  # a template that cannot be split: render as asked
            return full
        tail = "" if off else self.dialect.effort_turn.format(EFFORT_TEXT.get(effort, EFFORT_TEXT["medium"]))
        return history + tail + full[len(mine):]

    def takes_chat_template(self, req: dict) -> None:
        """The request's own `chat_template` (an id, or "original"), or `chat_template_source`, a draft that is not saved: instead of its alias's. ValueError for one that
        cannot be used. `bare`: this reply has no notes, no knowledge and none of the server's tools. `working_folder`: it has the tools of the working folder, also when its
        alias has not, for a file that the user of the chat page asks to edit; the network there stays as the alias has it. The last three only with `console` (Handler._console_only).
        Ignored without it: `chat`, the id of the page's conversation, which names its folder (serve/scratch.py); `max_tool_calls`, how often this reply may call the server's own tools, "none" for as often
        as it likes (Service.run); `remind` {after, every, text}: words of the page, said in a system turn behind the results of that many batches, and again after every so many more."""
        ctx, (source, asked, bare, folder) = self.request_ctx, (req.get(k) for k in ("chat_template_source", "chat_template", "bare", "working_folder"))
        ctx.template_asked = ctx.template_now = None
        ctx.bare, ctx.folder = bare is True, folder is True
        ctx.chat, ctx.most_calls, ctx.remind = (self._of_page(req, name, good, what) for name, good, what in (
            ("chat", lambda v: isinstance(v, str) and CHAT_ID.fullmatch(v), "the id of a conversation"),
            ("max_tool_calls", lambda v: v == "none" or type(v) is int and v >= 1, 'a whole number from 1, or "none"'),
            ("remind", lambda v: isinstance(v, dict) and set(v) == {"after", "every", "text"} and all(type(v[k]) is int and v[k] >= 1 for k in ("after", "every")) and isinstance(v["text"], str)
             and 0 < len(v["text"]) <= REMIND_MAX, f"{{after, every: whole numbers from 1, text: at most {REMIND_MAX:,} characters}}")))
        for name, value, kind in (("chat_template_source", source, str), ("bare", bare, bool), ("working_folder", folder, bool)):
            if value is not None and (req.get("console") is not True or not isinstance(value, kind)):
                raise ValueError(f"{name}: only the server's own console sends it" if req.get("console") is not True else f"{name}: {'a text' if kind is str else 'true or false'}")
        if source is None and asked is None:
            return
        if asked == chat_templates.ORIGINAL and source is None:
            ctx.template_asked = self.template
        elif not self.chat_templates.supported():
            raise ValueError("chat_template: this model's prompt is not made by a template")
        elif source is not None:
            if len(source) > chat_templates.SOURCE:
                raise ValueError(f"chat_template_source: at most {chat_templates.SOURCE:,} characters")
            ctx.template_asked = self.chat_templates.made(source)
        else:
            if not isinstance(asked, str) or (why := self.chat_templates.refusal(asked)):
                raise ValueError(f"chat_template: {why if isinstance(asked, str) else 'the id of a template, or original'}")
            ctx.template_asked = self.chat_templates.of(asked)

    @staticmethod
    def _of_page(req: dict, name: str, good, what: str):
        """A field of the console's chat. Of another client it may mean something else (the Responses API has a `max_tool_calls`), so there it says nothing."""
        value = req.get(name) if req.get("console") is True else None
        if value is not None and not good(value):
            raise ValueError(f"{name}: {what}")
        return value

    def _asked_template(self):
        """What the request asks for, else its alias's, else the original, which the server's decisions and its closeness test always have."""
        ctx = self.request_ctx.__dict__
        if ctx.get("decides") is not None or ctx.get("path") in OWN_PATHS:
            return self.template
        if (asked := ctx.get("template_asked")) is not None:
            return asked
        ident = self.alias_defaults().get("chat_template")
        return self.template if ident is None else self.chat_templates.of(ident) or self.template

    def chat_template(self):
        """The template of this request's prompt: settled once by `prepare`, and the original from the moment that it fails."""
        now = self.request_ctx.__dict__.get("template_now")
        return self._asked_template() if now is None else now

    def render_text(self, messages, tools, kwargs) -> tuple[str, list, list]:
        """`_rendered` by this request's template. One that fails, or loses a picture, is replaced by the original for the rest of the request."""
        template = self.chat_template()
        if template is self.template:
            return self._rendered(messages, tools, kwargs, template)
        try:
            return self._all_pictures(self._rendered(messages, tools, kwargs, template), messages)
        except Exception as exc:                        # noqa: BLE001 - a reply never fails because of a template
            if template.strict:
                raise
            made = self._rendered(messages, tools, kwargs, self.template)      # what it refuses too is the client's to know
            self.chat_templates.failed(template, exc)
            self.request_ctx.template_now = self.template
            return made

    def _all_pictures(self, made: tuple[str, list, list], messages) -> tuple[str, list, list]:
        """The prompt, when it has a place for every picture and video of the messages; ValueError."""
        media = media_of(messages)
        for kind, marker in (("image", self.dialect.image_pad), ("video", self.dialect.video_marker)) if media else ():
            asked = sum(item["type"] == kind for item in media)
            there = [m.start() for m in re.finditer(re.escape(marker), made[0])] if marker else []
            if asked and sum(not any(a <= at < b for a, b in made[1]) for at in there) != asked:
                raise ValueError(f"it does not write {marker} once for each {kind}")
        return made

    def _rendered(self, messages, tools, kwargs, template) -> tuple[str, list, list]:
        """(prompt, plain, cuts): the rendered prompt, the character spans in it where special-token text stays plain
        text, and the offsets where tokenizing starts afresh. A template of segments (a model's own encoder) says both:
        its data segments are text, and each segment is tokenized on its own as the model's tokenizer does. Otherwise
        think tags and control-token text inside messages are text, only the template's own are special, and the
        prompt is tokenized whole.
        A reply the request has begun (continued_reply) follows the reply's header as plain text, tokenized afresh from
        its start as the model's own reply would be: the model goes on writing it."""
        messages, lead = continued_reply(self._server_turns(messages), self.thinking_on(kwargs))
        own = bool(messages) and messages[0].get("own_part") is True       # the server's own part (`_own_part`)
        disabled = isinstance(tools, _DisabledTools)
        if disabled:
            tools = tools.declarations
        if isinstance(tools, ToolsWithDeferred):
            tools = tools.eager
        if disabled and tools:
            # State the restriction after the shared history, before any assistant prefill.
            role = "system" if self.dialect.late_system else "user"
            messages = [*messages, {"role": role, "content": "Do not call tools on this turn. Answer directly."}]
        segmented = getattr(template, "render_spans", None)
        if segmented is not None:
            prompt, plain, cuts = segmented(messages, tools=tools, **self.template_args(kwargs))
        else:
            marked, marked_tools, changed = mark_think_literals(messages, tools, self.literals)
            prompt = self.render_prompt(marked[1:] if own else marked, marked_tools, kwargs, template)
            if own:
                before = self.chat_templates.own_before(template)
                at = prompt.find(before) if before else -1
                if at < 0:                             # a template without that place: the part leads the system messages
                    prompt = self.render_prompt(marked, marked_tools, kwargs, template)
                else:
                    prompt = prompt[:at] + marked[0]["content"] + "\n\n" + prompt[at:]
            if _NOTICE[0] in prompt:
                prompt = _IN_RESULT.sub(r"\2\n\1", prompt).replace(_NOTICE[0], "").replace(_NOTICE[1], "")
            prompt, plain = unmark_think_literals(prompt, self.literals) if changed else (prompt, [])
            cuts = []
        if self.dialect.whole_calls:
            prompt, plain, cuts = private_calls.put_back(prompt, plain, cuts, messages, self.dialect.reasoning_close + "<|im_end|>\n" + self.dialect.gen_prompt,
                                                         self.dialect.image_start + self.dialect.image_pad + self.dialect.image_end)
        if not lead:
            return prompt, plain, cuts
        start = len(prompt)
        return prompt + lead, list(plain) + [(start, start + len(lead))], list(cuts) + ([start] if start else [])

    def thinking_on(self, kwargs: dict, force=None) -> bool:
        """Whether the reply may open a thinking block. A request's thinking off bans it, except on a template with
        its own `none` level (Inkling 2): there the level turns thinking down and the model still opens a short block,
        so banning the block as well changes the reply (a call turn opens as text and ends, #980). When a forced tool
        call is already prefilled onto the prompt with thinking off, the reply starts inside that call, not thinking."""
        if kwargs.get("enable_thinking", True) is not False:
            return True
        if force:
            return False
        return self.dialect.none_effort

    def minimal_off(self, kwargs: dict) -> dict:
        """`minimal` as thinking off, for a template without that level."""
        if kwargs.get("reasoning_effort") != "minimal" or self.dialect.minimal_effort:
            return kwargs
        return {**{k: v for k, v in kwargs.items() if k != "reasoning_effort"}, "enable_thinking": False}

    def own_effort(self, level):
        """A client's xhigh is its own level only for a template that has one; elsewhere it is max."""
        return "max" if level == "xhigh" and not self.dialect.own_xhigh else level

    def thinking_kwargs(self, kwargs: dict) -> dict:
        """The request's template kwargs, with the alias's or the server's default effort when it names no effort and no thinking
        switch (a request's budget already named a level), or one that the alias has not (`thinking_modes`); `minimal` is thinking
        off for a template without that level. `auto` is here what it begins with: `prepare` knows more."""
        modes = self.alias_modes()
        if modes is not None:
            fixed = modes.start if modes.default == thinking_modes.AUTO else modes.default
            asked = self._asked_mode(kwargs)
            if asked in modes.levels:
                return self.minimal_off(kwargs)
            return self._with_effort(self._unasked(kwargs), modes.start if asked == thinking_modes.AUTO and modes.by else fixed)
        if kwargs.get("reasoning_effort") == thinking_modes.AUTO:
            kwargs = self._unasked(kwargs)
        defaults = self.alias_defaults()
        effort = defaults.get("reasoning_effort", self.reasoning_effort)
        return self._with_effort(kwargs, defaults["auto_thinking"]["start"] if effort == thinking_modes.AUTO else effort)

    @staticmethod
    def _unasked(kwargs: dict) -> dict:
        return {k: v for k, v in kwargs.items() if k not in ("reasoning_effort", "enable_thinking")}

    def _asked_mode(self, kwargs: dict) -> str | None:
        """The mode a request names, "auto" among them; None for none."""
        if kwargs.get("reasoning_effort") == thinking_modes.AUTO:
            return thinking_modes.AUTO
        return self.level_name(kwargs) if "reasoning_effort" in kwargs or "enable_thinking" in kwargs else None

    def _thinking_mode(self, messages, kwargs, mini, template) -> "_Mode":
        """What this reply runs in: the mode the request names when the alias has it, else the default; with `auto` what the decision model says of the
        conversation, which this waits for (thinking_pick.LEVEL_WAIT_S at most), or what the model itself has set in it. `messages`: as the client sent them."""
        if getattr(self.request_ctx, "bare", False):
            return _Mode(self.thinking_kwargs(kwargs))
        modes, asked, kwargs = self.alias_modes(), self._asked_mode(kwargs), self.thinking_kwargs(kwargs)
        if modes is None:
            return _Mode(kwargs, thinking_modes.Ran(self.level_name(kwargs), asked, why="no_auto") if asked == thinking_modes.AUTO else None)
        mode, by = self.level_name(kwargs), modes.by if asked == thinking_modes.AUTO or (asked is None and modes.default == thinking_modes.AUTO) else None
        if by is None:
            why = None if asked in (None, mode) else "no_auto" if asked == thinking_modes.AUTO else "not_a_mode"
            fixed = thinking_modes.Switcher(modes.levels, mode, fixed=True) if modes.by == "model" and mini else None
            return _Mode(kwargs, thinking_modes.Ran(mode, asked, why=why), fixed)
        if by == "decision":
            choice = thinking_pick.choice_of(messages, template if isinstance(template, tuple) else (), modes.levels)
            if choice is None:
                return _Mode(kwargs, thinking_modes.Ran(mode, asked, by, "nothing_said"), auto=True)
            choice.begin(self)
            choice.settled.wait()                       # it always comes
            row = choice.level_row()
            mode = row.pop("mode") or mode
            return _Mode({**self._unasked(kwargs), **effort_kwargs(mode)}, thinking_modes.Ran(mode, asked, by, row.pop("why"), row), choice=choice, auto=True)
        keys, alias = conversation_keys(messages), self.request_model
        users = [i for i, m in enumerate(messages) if m.get("role") == "user" and not m.get("late_system") and thinking_pick.words(m)]
        try:
            kept = thinking_modes.recall(self.notes, alias, keys)
            mode = kept.mode if kept.mode in modes.levels else mode
            hints = thinking_modes.hints(self.notes, alias, keys, users, mode if mini else None, kept.at)
        except (sqlite3.Error, IndexError) as exc:
            print(f"[server] thinking mode: not found again: {str(exc)[:160]}", flush=True)
            return _Mode(kwargs, thinking_modes.Ran(mode, asked, by, "error"), auto=True)
        switcher = thinking_modes.Switcher(modes.levels, mode, keep=lambda to: thinking_modes.keep(self.notes, alias, keys[-1], to)) if mini else None
        return _Mode({**self._unasked(kwargs), **effort_kwargs(mode)}, thinking_modes.Ran(mode, asked, by, None if mini else "no_tool"), switcher, auto=True, hints=hints)

    def thinks_unasked(self) -> bool:
        """Whether a Messages request that says nothing of thinking gets the default (`--anthropic-think-unasked`); always for an alias that names its modes."""
        return self.anthropic_think_unasked or self.alias_modes() is not None

    def _with_effort(self, kwargs: dict, effort) -> dict:
        kwargs = self.minimal_off(kwargs)
        if effort is None or "reasoning_effort" in kwargs or "enable_thinking" in kwargs:
            return kwargs
        return {**kwargs, **effort_kwargs(effort)}

    def encode_prompt(self, messages, tools, kwargs, videos=None, force=None) -> list[int]:
        """The rendered, tokenized prompt (see render_text). `videos`: the text standing for each video in prompt order,
        put in place of the template's marker before the prompt is tokenized, so its timestamps are tokenized with the
        text around them as the reference processor's are. `force` (frontend.forced_call): with thinking off, the
        forced call's opening ends the prompt, as a generation reads it."""
        kwargs = self.thinking_kwargs(kwargs)
        prompt, plain, cuts = self.render_text(messages, tools, kwargs)
        if videos is not None:
            prompt, plain, cuts = self._splice_videos(prompt, plain, cuts, videos)
        if not plain and not cuts:
            ids = self.tok.encode(prompt, parse_special=True)
        else:
            ids = self.tok.encode(prompt, parse_special=True, plain=plain, cuts=cuts)
        if force and kwargs.get("enable_thinking", True) is False:
            ids = ids + self.tok.encode(self.dialect.nothink_lead + force, parse_special=True)
        return ids

    def _splice_videos(self, prompt: str, plain: list, cuts: list, videos: list[str]) -> tuple[str, list, list]:
        """Each of the template's video markers replaced by its video's text, in order; the plain spans and cuts after
        each move with it. A marker inside message text is plain text, not a video's (render_text marked it)."""
        marker = self.dialect.video_marker
        found, at = [], 0
        while (j := prompt.find(marker, at)) >= 0:
            if not any(a < j + len(marker) and j < b for a, b in plain):
                found.append(j)
            at = j + 1
        if len(found) != len(videos):
            _refuse_images("the prompt and its videos do not match")
        out, at = [], 0
        for j, text in zip(found, videos):
            out += [prompt[at:j], text]
            at = j + len(marker)
        out.append(prompt[at:])
        growth = [(j, len(text) - len(marker)) for j, text in zip(found, videos)]

        def moved(a):
            return a + sum(d for j, d in growth if j < a)
        return "".join(out), [(moved(a), b + moved(a) - a) for a, b in plain], [moved(c) for c in cuts]

    def video_on(self) -> bool:
        """Video input works: image input is on, the model reads video and its encoder found FFmpeg."""
        if self.vision is None or not self.dialect.video_pad:
            return False
        state = getattr(self.vision, "video_state", lambda: None)()
        return bool(state) and state.startswith("on")

    def _check_videos(self, items) -> None:
        """Check video support, sources and per-part options before reading any media."""
        if self.vision is None:
            _refuse_images("this server was started without image input (--vision), so it cannot read videos")
        if not self.dialect.video_pad:
            _refuse_images("this model reads no video")
        for item in items:
            if item["role"] == "system":
                _refuse_images("a system prompt cannot hold a video")
            if not item.get("source"):
                _refuse_images(VIDEO_KIND.usage)
            fps, frames = item.get("fps"), item.get("max_frames")
            if fps is not None and (isinstance(fps, bool) or not isinstance(fps, (int, float)) or not 0 < fps <= 60):
                _refuse_images(f"a video's fps must be a number above 0 and at most 60, not {fps!r}")
            if frames is not None and (isinstance(frames, bool) or not isinstance(frames, int) or not 4 <= frames <= 768):
                _refuse_images(f"a video's max_frames must be a whole number from 4 to 768, not {frames!r}")
            offset = item.get("timestamp_offset")
            if offset is not None and (isinstance(offset, bool) or not isinstance(offset, (int, float))
                                       or not 0 <= offset <= sys.float_info.max):
                _refuse_images("a video's timestamp_offset must be a finite nonnegative number of seconds")

    def _video_state_check(self) -> None:
        """Refuse the video when the encoder process reads none (no FFmpeg found); the reason is its own."""
        state = getattr(self.vision, "video_state", lambda: None)() or "off its encoder has not said whether it reads video"
        if not state.startswith("on"):
            _refuse_images("this server cannot read video: " + state[4:].strip())

    def _with_notes(self, messages, prepared, record: bool = True, data: bool = True):
        """(the client's messages, the owner's preferences) with the saved notes that are data after the client's leading
        system messages (the end of the merged system turn, so a changed block re-reads only from there). A conversation keeps
        the notes it started with
        (its row in the note store, found by the fingerprint of its messages); a new one gets the current ones, and a
        running one hears of a change once (`_with_notices`). The
        row of this request's messages is written for the next request, whose fingerprints extend these. The context
        milestone lines shown earlier come back into the reasoning the client echoes (`_context_echo`). `record` False: a
        prompt read ahead, no conversation. `data` False: the preferences alone (thinking off: no tool to read notes with)."""
        keys = conversation_keys(messages) if record else []
        if keys and data:
            messages = self._context_echo(messages, keys, prepared)
        prefs = ""
        try:
            row = self.note_store().conv_get(keys) if keys else None
            rev, block = (row["rev"], self.note_store().global_at(row["rev"])) if row else self.note_store().global_rev()
            if keys:
                self.note_store().conv_put(keys[-1], rev)
            if self.dialect.own_part_before:                 # else they stay in front of the data, one block
                prefs, block = self.note_store().parts(block)
                if row:
                    messages = self._with_notices(messages, keys, rev, data)
        except sqlite3.Error as exc:
            print(f"[server] notes: store error: {str(exc)[:160]}", flush=True)
            return messages, prefs
        if not block or not data:
            return messages, prefs
        prepared["notes_block"] = block
        lead = next((i for i, m in enumerate(messages) if m.get("role") != "system"), len(messages))
        return [*messages[:lead], {"role": "system", "content": block}, *messages[lead:]], prefs

    def _with_notices(self, messages, keys, rev: int, data: bool):
        """What a running conversation is told of changed global notes: at the end of the message that was the last when it
        was told, the same bytes there in every later request (clients do not send it back), so the prompt before and
        after it is found again; behind a tool's result, not in it (`_NOTICE`). One notice for all that changed since the
        last one; the same messages asked again have the one they had."""
        mark = {k: k if data else k + "-" for k in keys}      # without the data another text, and another prompt from the front on
        told = self.note_store().notices(list(mark.values()))
        last = messages[-1]
        if mark[keys[-1]] not in told and last.get("role") in ("user", "tool"):
            now = self.note_store().global_rev()[0]
            known = next((told[mark[k]][0] for k in reversed(keys) if mark[k] in told), rev)
            if now != known:
                told[mark[keys[-1]]] = got = (now, self.note_store().changes(known, now, getattr(self.request_ctx, "session", None), data))
                self.note_store().notice_put(mark[keys[-1]], *got)
        out = list(messages)
        for i, key in enumerate(keys):
            text = told.get(mark[key], (0, ""))[1]
            if text:
                out[i] = self._told(out[i], text)
        return out

    def _fact_lines(self, messages, record: bool = True) -> dict[int, str]:
        """{place in `messages`: the facts put behind that question}: those of the last message, looked up now, and those that earlier ones were given, the same
        bytes in every later request (clients do not send them back), so the prompt before and after them is found again. A line stands once in a conversation. `record` False: nothing is written down."""
        store, keys = self.note_store(), [f"facts:{k}" for k in conversation_keys(messages)]
        try:
            told = {i: rows[k][1] for rows in (store.notices(keys),) for i, k in enumerate(keys) if k in rows}
            last = len(messages) - 1
            if last >= 0 and last not in told and messages[last].get("role") == "user":
                said = {line for text in told.values() for line in text.split("\n")}
                found = [r for r in store.facts.look_up(thinking_pick.words(messages[last])) if facts.line(r) not in said]
                if found:
                    told[last] = facts.text_of(found)
                    if record:
                        store.notice_put(keys[last], 0, told[last])
            return told
        except sqlite3.Error as exc:
            print(f"[server] notes facts: store error: {str(exc)[:160]}", flush=True)
            return {}

    @staticmethod
    def _told(message: dict, text: str) -> dict:
        """The message with words of the server behind it (`frontend.AFTER`), which are nobody's in the conversation; `_server_turns` gives them their place."""
        return {**message, AFTER: [*message.get(AFTER, ()), text]}

    def _server_turns(self, messages) -> list:
        """The messages with what the server says behind them (`_told`): a system turn of its own where the template takes one. Else at the end of the user's
        message, behind a tool's result and not in it (`_NOTICE`), and what follows an answer goes to the user's next message. Never in the words of the
        model: it takes them for its own and writes them itself (5 of 5 answers after two such, 0 of 5 with a system turn, 2026-12-29)."""
        out, held = [], []
        for i, m in enumerate(messages):
            said, line = (m.get(AFTER), m.get(CONTEXT)) if isinstance(m, dict) else (None, None)
            if said or line:
                m = {k: v for k, v in m.items() if k not in (AFTER, CONTEXT)}
            if self.dialect.late_system:
                out.append(m)
                if said and not (m.get("role") == "assistant" and i == len(messages) - 1):       # that one goes on
                    out.append({"role": "system", "content": "\n\n".join(said)})
                if line:
                    out.append({"role": "system", "content": line})
                continue
            if m.get("role") == "assistant":
                held, said = [*held, *(said or ())], None
            elif m.get("role") == "user":
                held, said = [], [*held, *(said or ())]
            for text in said or ():
                was = m.get("content")
                text = f"\n{_NOTICE[0]}{text}{_NOTICE[1]}" if m.get("role") == "tool" else "\n\n" + text
                m = {**m, "content": [*was, {"type": "text", "text": text}] if isinstance(was, list) else f"{was or ''}{text}"}
            out.append(m)
        return out

    def can_switch_thinking(self) -> bool:
        """Whether a conversation can keep the top of its prompt when its thinking level changes: a model with a sentence for its
        levels and the own part in front, and a notes store to remember what was told."""
        return self.notes is not None and bool(self.dialect.effort_turn and self.dialect.own_part_before)

    def switches_thinking(self) -> bool:
        """Whether one of this request's alias does: on unless the alias turned it off (`defaults.thinking_switch`)."""
        return self.can_switch_thinking() and self.alias_defaults().get("thinking_switch") != "off"

    def _thinking_level(self, kwargs) -> str:
        return self.dialect.effort_level(self.own_effort(kwargs.get("reasoning_effort") or "high")) if self.thinking_on(kwargs) else "off"

    def mode_told(self, level: str, was: str) -> str:
        """The sentence behind the model's own change from the mode `was` to `level`: that of a chat whose client changed it."""
        now, before = (self._thinking_level({"enable_thinking": False} if m == "off" else {"reasoning_effort": m}) for m in (level, was))
        return told_level(now, before, True, self.folds_chats())

    def _thinking_switch(self, messages, kwargs, auto: bool = False, hints=None, keep: bool = True) -> tuple[str, dict[int, str]] | None:
        """(the effort at the top of the conversation's prompt, {place in `messages`: what is told there}). The top stays as the
        conversation began, a chat that began without thinking has its alias's effort there, and each change of the level is told once,
        at the end of the message that was the last then; the same bytes stand there in every later request, so all before is
        found again. The same messages asked again at another level are told that one instead. A begun reply is told nothing. Rows of the
        shared note store, by alias. `auto`: the level was chosen for this message, so a new chat has its alias's fixed effort at the top, as every other
        one, and is told the chosen one behind it. `hints` stand behind what is told. None: no such level, or the store failed; the prompt is then made as asked. `keep` False: nothing is written down."""
        level = self._thinking_level(kwargs)
        if level not in THINKING_TOLD or not messages:
            return None
        now, keys = THINKING_LEVELS.index(level), conversation_keys(messages)
        top_at, told_at = ([f"thinking-{kind}:{self.request_model}:{k}" for k in keys] for kind in ("top", "told"))
        try:
            rows = self.notes.notices([*top_at, *told_at])
            top = next((rows[k] for k in top_at if k in rows), None)
            if top is None:
                own = kwargs if now and not auto else self.thinking_kwargs({})
                own = own if self.thinking_on(own) else {}
                top = (THINKING_LEVELS.index(self._thinking_level(own)), str(own.get("reasoning_effort") or ""))
                if keep:
                    self.notes.notice_put(top_at[-1], *top)
            if messages[-1].get("role") != "assistant":
                was = next((rows[k][0] for k in reversed(told_at[:-1]) if k in rows), top[0])
                modes = self.alias_modes()
                text = told_level(level, THINKING_LEVELS[was], modes is not None and modes.by == "model", self.folds_chats())
                if keep and rows.get(told_at[-1], (was, "")) != (now, text):
                    self.notes.notice_put(told_at[-1], now, text)
                rows[told_at[-1]] = (now, text)
        except sqlite3.Error as exc:
            print(f"[server] thinking level: store error: {str(exc)[:160]}", flush=True)
            return None
        told = {i: rows[k][1] for i, k in enumerate(told_at) if k in rows and rows[k][1]}
        for i, text in (hints or {}).items():
            told[i] = f"{told[i]}\n\n{text}" if i in told else text
        return top[1], told

    def _context_echo(self, messages, keys, prepared):
        """The milestone line (`_context_line`) goes back where the model read it. With `late_system`: a system turn of its own behind the message it
        followed (CONTEXT; a reasoning of an older server that starts with it stays). Else it is part of the reasoning of that reply: a
        client that sends the reasoning back gets the line put in front of it again when it is missing, so the template
        renders what the model read; no reasoning sent, nothing to put back. Also reads the conversation's milestone row
        for `_context_line` (`prepared["ctx"]`). Never fails the request."""
        try:
            row, lines = self.note_store().ctx_get(keys)
            out = list(messages)
            for i in range(len(messages) - 1):
                line, nxt = lines.get(keys[i]), messages[i + 1]
                reasoning = nxt.get("reasoning_content")
                if line and self.dialect.late_system:
                    if not (isinstance(reasoning, str) and reasoning.lstrip().startswith(line)):
                        out[i] = {**out[i], CONTEXT: line}
                elif line and nxt.get("role") == "assistant" and isinstance(reasoning, str) and reasoning.strip() \
                        and not reasoning.lstrip().startswith(line):
                    out[i + 1] = {**nxt, "reasoning_content": line + "\n" + reasoning}
            prepared["ctx"] = (keys, row)
            return out
        except Exception as exc:
            print(f"[server] context: {type(exc).__name__}: {str(exc)[:160]}", flush=True)
            return messages

    def _tail_count(self, prompt, k: int) -> int | None:
        """The tokens of a text prompt's body from character `k` on (a special token starts there, so they add to the
        count of what is before), tokenized with the prompt's plain spans and cuts; None when a plain span covers `k`."""
        if any(a < k < b for a, b in prompt.plain):
            return None
        plain = [(a - k, b - k) for a, b in prompt.plain if a >= k]
        cuts = [c - k for c in prompt.cuts if c > k]
        text = prompt.body[k:]
        ids = self.tok.encode(text, parse_special=True, plain=plain, cuts=cuts) if plain or cuts \
            else self.tok.encode(text, parse_special=True)
        return len(ids)

    def _context_used(self, prompt, row, ctx: int, nxt: int) -> int | None:
        """The tokens of the prompt before the milestone line, or None when it is certainly under the next milestone `nxt`.
        An id prompt is counted. A text prompt is counted by the engine, and Python tokenizes ~0.5 M tokens/s, so the whole
        prompt is never tokenized per request: its UTF-8 size bounds the count (byte-level BPE: tokens <= bytes), and the
        row's anchor (the prompt's first `k` characters hashed, and their token count) leaves only the text after it."""
        if not isinstance(prompt, PromptText):
            return len(prompt)
        if len(prompt.body.encode("utf-8")) * 100 < nxt * ctx:
            return None
        k = row["k"] if row else None
        if k and row["h"] and row["n"] is not None and 0 < k <= len(prompt.body) \
                and hashlib.sha256(prompt.body[:k].encode("utf-8")).hexdigest() == row["h"]:
            more = self._tail_count(prompt, k)
            if more is not None:
                return row["n"] + more
        return len(prompt.ids())

    def _context_line(self, prompt, prepared):
        """The context milestone (mini_batch.CTX_MILESTONES): when the prompt has reached a percent of the request's context
        that this conversation has not been told, the line `[context: ...]` goes before the generation prompt as a system turn of its own
        (`late_system`), so nothing stands in the model's thinking that it did not write; for another template after it, as plain
        text, where the thinking starts; every later request of the conversation carries the level, so a threshold is
        announced once, and a regenerate of the same messages gets the same line. Only a prompt that ends with the dialect's
        `gen_prompt` (thinking on, which opens the thinking; no forced call) is touched. Sets prepared["ctx_line"] and, for a text prompt,
        prepared["ctx_anchor"] (the key and where the generation prompt starts: `_context_anchor` stores the count there once the
        engine has counted). Never fails the request: the prompt is unchanged on any error."""
        state = prepared.pop("ctx", None)
        if state is None:
            return prompt
        keys, row = state
        try:
            ctx = self.request_context()
            text = isinstance(prompt, PromptText)
            gen_prompt = self.dialect.gen_prompt
            if not gen_prompt:
                return prompt
            if text:
                if prompt.tail or not prompt.body.endswith(gen_prompt):
                    return prompt
                k0 = len(prompt.body) - len(gen_prompt)
            else:
                gen = self.tok.encode(gen_prompt, parse_special=True)
                if len(prompt) <= len(gen) or list(prompt[-len(gen):]) != list(gen):
                    return prompt
            key, level, line, began = keys[-1], row["level"] if row else 0, None, time.monotonic()
            nxt = next((t for t in mini_batch.CTX_MILESTONES if t > level), None)
            if row and row["key"] == key and row["line"]:       # the same messages again: the line it had
                line = row["line"]
            elif ctx > 0:
                used = self._context_used(prompt, row, ctx, nxt) if nxt is not None else None
                got = mini_batch.milestone(used, ctx, level) if used is not None else None
                if got and text and not prompt.clip and prompt.max_new is not None \
                        and used + len(got[1]) + 1 + prompt.max_new + CTX_SLACK > ctx:
                    got = None                          # a fixed cap that fills the context: the line would not fit
                if got:
                    level, line = got
                    print(f"[server] context milestone {level}%: {used:,} / {ctx:,} tokens "
                          f"(count {(time.monotonic() - began) * 1000:.0f} ms)", flush=True)
                self.note_store().ctx_put(key, level, line)     # the level goes on to this request's key
            if text and nxt is not None:
                prepared["ctx_anchor"] = (key, k0)
            if line is None:
                return prompt
            if self.dialect.late_system:
                prepared["ctx_told"] = line
                return self._before_open(prompt, self.dialect.system_turn.format(line), k0 if text else len(prompt) - len(gen))
            prepared["ctx_line"] = line
            return self._longer(prompt, line + "\n")
        except Exception as exc:
            prepared.pop("ctx_line", None)
            prepared.pop("ctx_anchor", None)
            print(f"[server] context: {type(exc).__name__}: {str(exc)[:160]}", flush=True)
            return prompt

    def _before_open(self, prompt, turn: str, at: int):
        """The prompt with a turn of the server before its generation prompt, which starts at `at`."""
        if not isinstance(prompt, PromptText):
            return type(prompt)([*prompt[:at], *self.tok.encode(turn, parse_special=True), *prompt[at:]])
        more = type(prompt)(self.tok, prompt.body[:at] + turn + prompt.body[at:], plain=prompt.plain, clip=prompt.clip, cuts=prompt.cuts)
        more.max_new = prompt.max_new
        return more

    def _longer(self, prompt, text: str):
        """The prompt with plain text behind it, where the reply's thinking starts."""
        if not isinstance(prompt, PromptText):
            return type(prompt)([*prompt, *self.tok.encode(text, parse_special=False)])
        size = len(prompt.body)
        more = type(prompt)(self.tok, prompt.body + text, plain=[*prompt.plain, (size, size + len(text))], clip=prompt.clip, cuts=prompt.cuts)
        more.max_new = prompt.max_new
        return more

    def _room_after(self, prompt, max_new: int) -> int:
        """The answer cap once `_longer` took room from it; a text prompt's is settled by the engine."""
        return max_new if isinstance(prompt, PromptText) else min(max_new, max(1, self.request_context() - CTX_SLACK - len(prompt)))

    def thinking_template(self, req: dict):
        """The template (serve/thinking_templates.py) that leads this request's thinking, several to pick from, or None: its `thinking_template`, also inside
        `chat_template_kwargs`, else its alias's. ValueError for one that is not there or not right. Resolved once, so an
        edit of the file does not reach a reply that runs."""
        inner = req.get("chat_template_kwargs")
        asked = req.get("thinking_template")
        if asked is None and isinstance(inner, dict):
            asked = inner.get("thinking_template")
        found = thinking_templates.resolve(asked, self.alias_defaults().get("thinking_template"))
        if found is not None and not self.dialect.gen_prompt:
            if asked is not None:
                raise ValueError("thinking_template: this model's thinking cannot be led")
            return None
        return found

    def _lead(self, prompt, prepared, template, messages, choice=None) -> None:
        """Puts the reply's steer in prepared["steer"] when the prompt ends where the thinking starts (behind a context line); the
        prompt stays as it is. Of several templates one is picked by `messages`, the client's own, once the reply is on its way, or was with the mode (`choice`)."""
        line = prepared.get("ctx_line")
        before = line + "\n" if line else ""
        if isinstance(prompt, PromptText):
            opens = not prompt.tail and prompt.body.endswith(self.dialect.gen_prompt + before)
        else:
            end = self.tok.encode(self.dialect.gen_prompt, parse_special=True) + (self.tok.encode(before, parse_special=False) if before else [])
            opens = len(prompt) > len(end) and list(prompt[-len(end):]) == list(end)
        choice = None if not opens or not isinstance(template, tuple) else choice or thinking_pick.choice_of(messages, template)
        if opens and (choice is not None or not isinstance(template, tuple)):
            prepared["steer"] = steer = thinking_templates.ThinkingSteer(template, choice)
            steer.start()

    def _context_anchor(self, prompt, prepared) -> None:
        """After a request: store the token count of the text prompt's part before the generation prompt (the engine's count of the
        whole, minus the tokens of it and the line), so the next request counts only what it adds."""
        anchor = prepared.get("ctx_anchor")
        if anchor is None or not isinstance(prompt, PromptText) or prompt.n is None or self.note_store() is None:
            return
        try:
            key, k0 = anchor
            tail = self._tail_count(prompt, k0)
            if tail is not None and prompt.n > tail:
                self.note_store().ctx_anchor(key, k0, hashlib.sha256(prompt.body[:k0].encode("utf-8")).hexdigest(), prompt.n - tail)
        except Exception as exc:
            print(f"[server] context: {type(exc).__name__}: {str(exc)[:160]}", flush=True)

    def prompt_blocks(self, alias: str) -> list[dict]:
        """What a new chat of `alias` reads before the user's first message, from `prepare` itself: [{"name", "text",
        "tokens"}] in the order of the prompt, which they make up without a gap. `name`: rules, alias, skill:<id>, skills,
        preferences, tool, notes; "format" is what the chat template says between them."""
        ctx = self.request_ctx
        was = dict(ctx.__dict__)
        try:
            ctx.path, ctx.model, ctx.session, ctx.arrived = None, alias, None, time.time()
            hello = [{"role": "user", "content": "Hello"}]
            mini = self.mini_tools_on(None, None, {})
            text = self.prepare(hello, None, {}, 1, mini=mini, warm="client")[0]
            text = getattr(text, "body", None) or self.tok.decode(list(text))
            parts, meta = dict(ctx.prepared.get("parts") or {}), self._alias_meta()
        finally:
            ctx.__dict__.clear()
            ctx.__dict__.update(was)
        lib, block = self._skills_library(), parts.pop("alias", "")
        for item in skills_mod.normalize_attached(meta.get("skills")) if lib else ():
            title = f"Third-party skill content: {(lib.get(item['id']) or {}).get('name') or item['id']}\n"
            if item["force"] and title in block:
                at = block.index(title)
                nexts = [i for i in (block.find("\n\nThird-party skill content: ", at + 1), block.find("\n\nAlias skills served by", at + 1)) if i > 0]
                parts[f"skill:{item['id']}"] = block[at:min(nexts, default=len(block))]
        if "Alias skills served by" in block:
            parts["skills"] = block[block.index("Alias skills served by"):]
        firsts = [block.index(p) for n, p in parts.items() if (n == "skills" or n.startswith("skill:")) and p in block]
        parts["alias"] = block[:min(firsts, default=len(block))].strip()
        end = text.index("<|im_end|>") if "<|im_end|>" in text else len(text)
        found = sorted((text.index(p, 0, end), n, p) for n, p in parts.items() if p and p in text[:end])
        out, at = [], 0
        for i, name, part in [*found, (end, "", "")]:
            if text[at:i].strip():
                out.append({"name": "format", "text": text[at:i].strip()})
            if part and i >= at:
                out.append({"name": name, "text": part})
            at = max(at, i + len(part))
        return [{**b, "tokens": len(self.tok.encode(b["text"], parse_special=True))} for b in out]

    def _block_mark(self, prompt, block: str, messages, tools, kwargs) -> int | None:
        """Where the global notes block starts in the prompt, for the engine's `mark=` (the state up to it is kept, so a
        changed block, which sits at the end of the merged system turn, still reads from there and not from the root): a
        byte offset of a text prompt, made a cut of it so the text before is tokenized on its own, or the token index of an
        id prompt when that text alone tokenizes to the prompt's first tokens; None when it cannot be told."""
        block = block.strip()
        if isinstance(prompt, PromptText):
            i = prompt.body.find(block)
            return self._mark_at(prompt, i) if i > 0 else None
        text, plain, cuts = self.render_text(messages, tools, kwargs)
        i = text.find(block)
        if i <= 0:
            return None
        spans, before = [(a, b) for a, b in plain if b <= i], [c for c in cuts if c < i]
        head = self.tok.encode(text[:i], parse_special=True, plain=spans, cuts=before) if spans or before \
            else self.tok.encode(text[:i], parse_special=True)
        n = len(head)
        return n if 0 < n < len(prompt) and list(prompt[:n]) == list(head) else None

    def _skills_library(self):
        lib = getattr(self, "skills", None)
        if lib is None:
            lora = getattr(self, "lora_library", None)
            lib = getattr(lora, "skills", None)
        return lib

    def alias_skills_requested(self) -> bool:
        """Whether this request's alias has the skill tools and attached skills the skills library can serve (the same
        condition as prepared["mini_skills"] in _alias_block, used where the helper tool is built before prepare)."""
        meta = self._alias_meta()
        return bool(skills_mod.normalize_attached(meta.get("skills"))) and self._skills_library() is not None and self.system_tools.has("skills", meta)

    def alias_skill_runs(self) -> list[dict]:
        """The alias's attached skills whose scripts can be run here: the owner's own, set to run, where that kind can run. None for a call of the server's own."""
        if getattr(self.request_ctx, "background", None) is not None:
            return []
        lib = self._skills_library()
        if lib is None:
            return []
        return lib.runnable(self._alias_meta().get("skills"), lambda kind: self.system_tools.why_not(kind, self.mini_sandbox) is None)

    def uses_notes(self) -> bool:
        """Whether this request's alias uses the saved notes: its switch and the tool's, on unless the owner turned one off."""
        return self.system_tools.has("notes", self._alias_meta()) and self.note_store() is not None

    def uses_facts(self) -> bool:
        """Whether a question to this request's alias is looked up among the notes' facts (serve/facts.py); not for the server's own calls, nor a `bare` reply."""
        ctx = self.request_ctx
        return not getattr(ctx, "bare", False) and getattr(ctx, "keep", True) is not False and getattr(ctx, "path", None) not in OWN_PATHS and self.system_tools.has(facts.SWITCH, self._alias_meta()) and self.note_store() is not None

    def fact_stores(self) -> list:
        """The note stores whose notes are read for facts: those of the aliases that use them, and those the owner asked for on the Notes page."""
        if self.notes is None:
            return []
        spaces = {meta.get("note_space") or "" for _, meta in system_tools.served(self) if self.system_tools.has(facts.SWITCH, meta)}
        stores = self.note_spaces.all() if self.note_spaces is not None else [self.notes]
        return [s for s in stores if s.space in spaces or s.facts.wanted]

    def note_store(self):
        """The note store of this request's alias: the shared one, or that of its namespace (serve/note_spaces.py); None for none."""
        name = self._alias_meta().get("note_space") if self.notes is not None and self.note_spaces is not None else ""
        return self.note_spaces.get(name, make=True) if name else self.notes

    def batch_tool(self, python: bool, ctx: int | None = None):
        """(the helper's instructions, its tool, what `run` needs to know of them) for this request's alias; None when it has none of the
        system tools (serve/system_tools.py). `python`: the server and the client allow python items."""
        chosen = self.system_tools.chosen(self._alias_meta(), self.mini_sandbox)
        modes = self.alias_modes()
        if modes is not None and modes.by == "model":       # for every request of the alias, so that all begin with the same prompt
            chosen = chosen._replace(own=({"name": thinking_modes.TOOL, "levels": modes.levels, "start": modes.start}, *chosen.own))
        notes, skills = self.uses_notes(), self.alias_skills_requested()
        got = {"mini_python": python and "internal_python" not in chosen.off, "mini_notes": notes, "mini_search": notes and self.notes_searched(), "mini_tools": chosen}
        if skills and (runs := self.alias_skill_runs()):
            chosen = got["mini_tools"] = chosen._replace(own=(*chosen.own, {"name": mini_batch.RUN_SKILL, "skills": [e["name"] for e in runs], "kinds": sorted({e.get("run") or "" for e in runs})}))
        else:
            runs = []
        slow = [t["name"] for t in chosen.own if t.get("async")] + [f"{mini_batch.RUN_SKILL} with {e['name']}" for e in runs if e.get("async")]
        if slow and self.dialect.late_system and self.dialect.system_turn:
            chosen = got["mini_tools"] = chosen._replace(own=(*chosen.own, {"name": tool_prompt.JOB, "of": slow}))
        if self.folds_chats() and getattr(self.request_ctx, "keep", True):
            chosen = got["mini_tools"] = chosen._replace(own=(*chosen.own, *({"name": name} for name in tool_prompt.PAST)))
        text, tool = tool_prompt.helper(chosen, got["mini_python"], notes, ctx, skills, got["mini_search"])
        return (text, tool, got) if tool["parameters"]["properties"]["calls"]["items"]["properties"]["tool"]["enum"] else None

    def folds_chats(self) -> bool:
        """Whether this request's alias has a context size that folds long conversations, and this server can (serve/folds.py)."""
        spec = self._context_of(self._asking()) if self.folds is not None and not getattr(self.request_ctx, "bare", False) else None
        return spec is not None and spec["size"] == context_size.INFINITY

    def has_folder(self, name: str, asked: bool = False) -> bool:
        """Whether this alias changes files in a chat's working folder and gives them to the user (serve/workspace.py). `asked`: when a request asks for it (`takes_chat_template`)."""
        meta = self._alias_meta(name)
        return self.mini_tools_helper and {workspace.EDIT, workspace.SEND} <= {t["name"] for t in self.system_tools.chosen(self._with_folder(meta) if asked else meta, self.mini_sandbox).own}

    def _runs_in_tmp(self, python: bool) -> bool:
        """Whether this request's alias has something that reaches the files in the conversation's /tmp."""
        batch = self.batch_tool(python)
        return batch is not None and (batch[2]["mini_python"] or tool_prompt.jailed(batch[2]["mini_tools"]))

    def alias_skill_session(self):
        """What the reply reads its alias's skills with (serve/skills.py), None without any."""
        attached = skills_mod.normalize_attached(self._alias_meta().get("skills"))
        lib = self._skills_library()
        return lib.session(attached, self.alias_skill_runs()) if lib is not None and attached else None

    def _scripts(self, messages, tools, place=None) -> tuple[list, list]:
        """(the messages with every script of `magic_call` in the place of the client's calls it made, the calls that a script still waits for). A script
        whose answers came with this request goes on here, before the prompt is made: the reply begins with its result, or is its next calls alone."""
        messages, run, at = magic_call.folded(messages, self.system_tools.scripts)
        if run is None:
            return messages, []
        if self.mini_sandbox is None:
            run["row"] = {"id": "n1", "error": "this server runs no scripts now; use the tools one by one"}
            waiting = []
        else:
            batch = self.batch_tool(False)
            session = self.system_tools.session(batch[2]["mini_tools"] if batch else tool_prompt.ToolSet(), self.request_model, self.mini_sandbox)
            session.place = place
            session.past = self.folds.look_up(self, messages) if self.folds_chats() else None
            session.asked.update(c["name"] for c in run["calls"])
            session.skills = skills = self.alias_skill_session() if self.alias_skills_requested() else None
            waiting = mini_batch.ended(magic_call.steps(self.system_tools.scripts, run, session.around(tools, mini_batch.user_text(messages), skills)))
        got = {"role": "tool", "content": "waiting"} if waiting else magic_call.result(run)
        print(f"[server] {magic_call.NAME}: the script goes on: " + (f"{len(waiting)} calls for the client" if waiting else f"over after {len(run['calls'])} calls"), flush=True)
        return [*messages[:at], got, *messages[at:]], waiting

    def _alias_meta(self, name: str | None = None) -> dict:
        """The prompt extras of the alias `name`, else of the request's, from the registry (lora_library.alias_meta): {instructions, skills, notes, knowledge, tools}."""
        lora, meta = getattr(self, "lora_library", None), None
        if lora is not None and hasattr(lora, "alias_meta"):
            try:
                meta = lora.alias_meta(name or self.request_model)
            except Exception as exc:                # noqa: BLE001 - never fails a request
                print(f"[server] alias: {type(exc).__name__}: {str(exc)[:160]}", flush=True)
        meta = meta if isinstance(meta, dict) else {"instructions": "", "skills": [], "notes": True}
        if (call := getattr(self.request_ctx, "background", None)) is not None:     # the server's own: what acts or remembers is the owner's
            meta = self.system_tools.only(meta, call.tools)
        if name is None and getattr(self.request_ctx, "folder", False):
            meta = self._with_folder(meta)
        asked = getattr(self.request_ctx, "knowledge", None)
        return meta if asked is None else {**meta, "knowledge": asked}

    @staticmethod
    def _with_folder(meta: dict) -> dict:
        """An alias's `meta` with the working folder for one request; what the registry holds stays."""
        return {**meta, "tools": {**(meta.get("tools") or {}), workspace.SWITCH: True}}

    def takes_knowledge(self, req: dict) -> None:
        """The request's own `knowledge`, the sources it looks things up in: instead of its alias's, [] for none. ValueError for a bad list."""
        self.request_ctx.knowledge = None
        if (asked := req.get("knowledge")) is not None:
            if getattr(self, "lora_library", None) is None:
                raise ValueError("knowledge: this server keeps no knowledge sources")
            self.request_ctx.knowledge = self.lora_library.check_knowledge(asked)

    def _alias_block(self, prepared, catalogue: bool = False) -> str:
        """The alias's system block: instructions, forced skill bodies, and the lazy skills catalogue only when
        `catalogue`, i.e. this request offers the skill mini tools. "" for an alias without them; identical on every
        request of the same kind."""
        meta = self._alias_meta()
        catalogue = catalogue and self.system_tools.has("skills", meta)
        instructions = meta.get("instructions") or ""
        attached = skills_mod.normalize_attached(meta.get("skills"))
        lib = self._skills_library()
        block = ""
        if (isinstance(instructions, str) and instructions.strip()) or attached:
            if lib is not None:
                try:
                    block = lib.prompt_block(instructions if isinstance(instructions, str) else "", attached, catalogue,
                                             self.alias_skill_runs() if catalogue and attached else ())
                except Exception as exc:            # noqa: BLE001 - never fails a request
                    print(f"[server] alias: {type(exc).__name__}: {str(exc)[:160]}", flush=True)
                    block = ""
            if not block and isinstance(instructions, str) and instructions.strip():
                block = "Alias instructions:\n" + instructions.strip()
        if attached:
            prepared["mini_skills"] = lib is not None and self.system_tools.has("skills", meta)
        return block

    @staticmethod
    def _with_alias(messages, block: str):
        """The messages with the alias's block after the client's leading system messages and any notes block."""
        if not block:
            return messages
        lead = next((i for i, m in enumerate(messages) if not (isinstance(m, dict) and m.get("role") == "system")), len(messages))
        return [*messages[:lead], {"role": "system", "content": block}, *messages[lead:]]

    @staticmethod
    def _mark_at(prompt, i: int) -> int:
        """The engine's `mark=` for character `i` of a text prompt, made a cut of it."""
        if i not in prompt.cuts:
            prompt.cuts = sorted([*prompt.cuts, i])
        return len(prompt.body[:i].encode("utf-8"))

    def _own_end(self, prompt) -> int:
        """The character where the server's own part of a text prompt ends: behind the lines of the private tools, the first
        of the tool list. Everything before it is the same for every client (serve/warm.py). 0: it has none."""
        before = self.chat_templates.own_before(self.chat_template()) if isinstance(prompt, PromptText) else ""
        tools = prompt.body.find(before) if before else -1
        end = prompt.body.find("\n", tools + len(before)) + 1 if tools >= 0 else 0
        more = prompt.body.find("\n", end) + 1 if end else 0
        return more if more and f'"name": "{magic_call.NAME}"' in prompt.body[end:more] else end

    def cut_to_part(self, prompt, part: int):
        """(the prompt whose system turn ends `part` characters into the client's part, the mark there), for serve/warm.py."""
        at = self._own_end(prompt) + part
        end = prompt.body.index("<|im_end|>", at)
        out = PromptText(self.tok, prompt.body[:at] + prompt.body[end:], [s for s in prompt.plain if s[1] <= at],
                         clip=prompt.clip, cuts=[c for c in prompt.cuts if c <= at])
        out.max_new = prompt.max_new
        return out, self._mark_at(out, at)

    def prepare(self, messages, tools, kwargs, max_new=None, force=None, image_access=None, mini: bool = False, warm: str = "",
                prefs: bool = False, template=None, look: bool = False):
        """Return (ids, thinking, max_new); an unset or non-positive max_new means the rest of the context.
        `force` (frontend.forced_call): the opening of the call the reply must make.  Without thinking it ends the
        prompt; with thinking, run() writes it once the thinking is over.  `image_access`: what this request's
        connection may name as an image; without one, the remote policy. `mini` (mini_tools_on): the prompt leads
        with the private helper's instructions and offers its tool; "python" adds python items. With the dialect's
        `own_part_before` the order is from what changes least to what changes most: the server's own part (helper
        instructions, alias block, the owner's preferences, the private tool), the client's tools and system messages, the other
        notes as data. `warm`: a
        request of serve/warm.py: "own" reads the server's own part ahead (no data notes, the mark at that part's end), "client"
        the system turn of a client (the notes of a new conversation, no row for it). `prefs` (takes_notes): without the
        mini tools, for a reply that does not think, the owner's preferences still stand at the end of the system turn. `template`
        (thinking_template): what leads the thinking, or what it is picked from, if the reply thinks. `look`: the prompt is only shown
        (serve/api/chat_templates.py): nothing is remembered of it and no picture is read."""
        self.embeddings.path = self.embeddings.pictures = self.embeddings.sent = None
        self.request_ctx.__dict__.pop("prepared", None)
        self.request_ctx.template_now = self._asked_template()
        tmp = self.system_tools.scratch
        place = tmp.place(getattr(self.request_ctx, "session", None) or getattr(self.request_ctx, "thread", None), messages, getattr(self.request_ctx, "chat", None)) if tmp is not None and mini and not warm and not look and getattr(self.request_ctx, "keep", True) else None
        said = messages                                    # as the client sent them
        if not warm and not look:
            self.monitor.talk(messages, getattr(self.request_ctx, "session", None) or getattr(self.request_ctx, "thread", None), place)
        if place is not None:
            messages = self.system_tools.jobs.told(place, messages)
        if not warm and not look and self.dialect.user_turn:
            messages = steering.known(messages, self.system_tools.calls)
        messages, files = workspace.seen(messages, tmp.given if tmp is not None else {}, self.system_tools.files)
        messages, sent_files = uploads.named(messages, lambda: place is not None and self._runs_in_tmp(mini == "python"))
        if place is not None:
            place.back = {**sent_files, **files}
        messages, waiting = self._scripts(messages, tools, place)
        sent = messages
        mode = _Mode(self.thinking_kwargs(kwargs)) if warm or look else self._thinking_mode(messages, kwargs, mini, template)
        kwargs = mode.kwargs
        effective = self.minimal_off(kwargs)
        if warm and self.switches_thinking() and not self.thinking_on(effective):
            kwargs = effective = self._unasked(effective)      # a chat that begins without thinking has the opening of one with it
        effort = self.own_effort(effective.get("reasoning_effort") or "default") if self.thinking_on(effective) else "off"
        prepared, client = {"reasoning_effort": effort, **({"script_calls": waiting} if waiting else {}), **({"scratch": place} if place else {}), "sent_as": said}, None
        if mode.ran is not None:
            prepared.update(thinking_mode=mode.ran, thinking_switcher=mode.switcher)
        switch = self._thinking_switch(messages, effective, mode.auto, mode.hints, keep=not look and getattr(self.request_ctx, "keep", True)) if (mini or prefs or mode.auto) and not warm and self.switches_thinking() else None
        # with it the own part stays in the prompt of a reply that does not think, for the replies that do
        batch = self.batch_tool(mini == "python", self.request_context()) if mini and (switch or self.thinking_on(effective)) else None
        if batch:
            instructions, tool, offers = batch
            prepared.update(mini=mini_batch.user_text(messages), **offers)
            notes = offers["mini_notes"]
            asked, asked_tools, preferences = messages, tools, ""     # as the client sent them
            if notes and warm == "own":
                _, preferences = self._with_notes([], prepared, record=False, data=False)
            elif notes:
                messages, preferences = self._with_notes(messages, prepared, record=not warm and not look)
            alias = self._alias_block(prepared, catalogue=True)
            if warm == "client":                           # for prompt_blocks
                prepared["parts"] = {"rules": instructions, "alias": alias, "preferences": preferences,
                                     "tool": json.dumps(tool, ensure_ascii=False), "notes": prepared.get("notes_block", "")}
            if self.dialect.own_part_before:
                own = "\n\n".join([instructions, *([ALIAS_FIRST, alias] if alias else []), *([preferences] if preferences else [])]).strip()
                messages = [{"role": "system", "content": own, "own_part": True}, *messages]
                tools = [*tool_prompt.private(tool, offers["mini_tools"]), *(tools or ())]
                if self.warm is not None and not warm and not look and getattr(self.request_ctx, "template_asked", None) is None and getattr(self.request_ctx, "keep", True):     # (a try is no client's habit)
                    client = self.warm.used(self.request_model, (switch[0] or None) if switch else effective.get("reasoning_effort"), mini == "python", asked, asked_tools)
            else:
                # a fixed leading system turn and the tool last: the prompt prefix stays the same from request to request
                messages = [{"role": "system", "content": instructions}, *self._with_alias(messages, alias)]
                tools = [*(tools or ()), *tool_prompt.private(tool, offers["mini_tools"])]
        else:
            preferences = ""
            if prefs and self.dialect.own_part_before and not self.thinking_on(effective) and self.uses_notes():
                messages, preferences = self._with_notes(messages, prepared, record=not look, data=False)
            messages = self._with_alias(messages, "\n\n".join(filter(None, (self._alias_block(prepared), preferences))))
        if switch:
            kwargs, front, messages = {**effective, "top_effort": switch[0]}, len(messages) - len(sent), list(messages)
            for i, text in switch[1].items():
                messages[front + i] = self._told(messages[front + i], text)
        if not warm and self.uses_facts() and (lines := self._fact_lines(sent, record=not look)):
            front, messages = len(messages) - len(sent), list(messages)
            for i, text in lines.items():
                messages[front + i] = self._told(messages[front + i], text)
        # max is the server's own level above the template's xhigh (the template renders it as xhigh): its thinking
        # keeps answer room and routes the wide expert count
        max_thinking = self.dialect.max_thinking and self.own_effort(kwargs.get("reasoning_effort")) == "max" and self.thinking_on(kwargs)
        kept, whole = self.system_tools.calls, self.dialect.whole_calls and kwargs.get("preserve_thinking") is not False and self.chat_templates.keeps_thinking(self.chat_template())

        def restored(rows):
            rows = steering.restored(rows, kept, bool(batch), whole)
            return private_calls.restored(tool_jobs.restored(rows, kept), kept, bool(batch), whole, self.vision is not None and not kwargs.get("add_vision_id"))
        due = None                                         # a fold of the conversation's old part, to be worked on beside the reply
        if not warm and not look and self.folds_chats() and getattr(self.request_ctx, "keep", True) and getattr(self.request_ctx, "decides", None) is None:      # not for the server's own calls
            prepared["past"] = self.folds.look_up(self, sent) if batch else None
            messages, max_new, prepared["context_fold"], due = self.folds.fit(self, messages, tools, kwargs, restored, image_access or self.image_sources, max_thinking, max_new, bool(batch))
        messages = restored(messages)
        if look:
            return self._prepare_text(messages, tools, kwargs, max_new, force)
        try:
            result = self._prepare(messages, tools, kwargs, max_new, force, image_access or self.image_sources,
                                   max_thinking=max_thinking, report=prepared)
            block = prepared.pop("notes_block", None)
            if block and not self.embeddings.path:         # a prompt with pictures takes no mark
                mark = self._block_mark(result[0], block, messages, tools, kwargs)
                if mark:
                    prepared["block_mark"] = mark
            own_end = self._own_end(result[0]) if client or warm else 0
            if own_end and (warm == "own" or (warm and "block_mark" not in prepared)):     # (no notes: a client's entry has no mark of its own)
                prepared["block_mark"] = self._mark_at(result[0], own_end)
            elif own_end and client:                       # where this client's sessions part, once that is known
                body = result[0].body
                stop = body.find(block.strip(), own_end) if block else -1
                part = self.warm.parted(client, body[own_end:stop if stop > 0 else body.find("<|im_end|>", own_end)])
                if part:
                    prepared["block_mark"] = self._mark_at(result[0], own_end + part)
            if prepared.get("ctx") is not None:
                longer = self._context_line(result[0], prepared)
                if longer is not result[0]:
                    result = (longer, result[1], self._room_after(longer, result[2]))
            if template is not None and result[1]:
                self._lead(result[0], prepared, template, sent, mode.choice)
            result = (*result[:2], self.limited(result[0], result[2]))
            if due is not None:
                self.folds.begin(due, prepared.get("ctx_told") or "")
            self.request_ctx.prepared = prepared
            return result
        except BaseException:
            self.drop_embeddings()
            raise

    def drop_embeddings(self) -> None:
        """Remove the file of rows this thread's request was given for its images, if it is still there. A run removes it
        at its end; a request whose client left before the run began (a stream's first event) ends here."""
        path, self.embeddings.path = getattr(self.embeddings, "path", None), None
        if path:
            _unlink_quietly(Path(path))

    def _prepare_text(self, messages, tools, kwargs, max_new, force, *, max_thinking=False):
        """The text path: the engine tokenizes, so the server sends the rendered prompt as it is and settles the
        answer cap with the engine (clip: cut to the room the context leaves)."""
        text, plain, cuts = self.render_text(messages, tools, kwargs)
        tail = self.dialect.nothink_lead + force if force and kwargs.get("enable_thinking", True) is False else ""
        ctx = self.prompt_context()
        unset = max_new is None or max_new <= 0
        if unset:
            max_new = ctx - CTX_SLACK
        prompt_type = _MaxThinkingText if max_thinking else PromptText
        prompt = prompt_type(self.tok, text + tail, plain, tail, clip=unset or self.fit_max_tokens, cuts=cuts)
        prompt.max_new = max_new
        if self.fit_max_tokens and not unset:
            prompt.asked_max_new = max_new
        return prompt, self.thinking_on(kwargs, force), max_new

    def _check_images(self, messages, images) -> None:
        """Refuse, before rendering, a request whose images cannot reach the prompt."""
        if self.vision is None:
            _refuse_images("this server was started without image input (--vision), so it cannot read images")
        if images_of(m for m in messages if m.get("role") == "system"):
            _refuse_images("a system prompt cannot hold an image")
        if not all(images):
            _refuse_images(IMAGE_USAGE)

    def count_media_tokens(self, messages, tools, kwargs, force, image_access, media):
        """Count even an over-context prompt. No generation will consume the embeddings."""
        self.embeddings.path = None
        try:
            return len(self._prompt_ids(uploads.named(workspace.seen(messages, {})[0], lambda: False)[0], tools, self.thinking_kwargs(kwargs), force, image_access, media))
        finally:
            self.drop_embeddings()

    def _prepare(self, messages, tools, kwargs, max_new, force, image_access, *, max_thinking=False, report=None):
        media = media_of(messages)
        if not media and getattr(self.engine, "takes_text", False):
            return self._prepare_text(messages, tools, kwargs, max_new, force, max_thinking=max_thinking)
        ids = self._prompt_ids(messages, tools, kwargs, force, image_access, media, report)
        return self._fit(_MaxThinkingIds(ids) if max_thinking else ids, kwargs, max_new, force=force)

    def _prompt_ids(self, messages, tools, kwargs, force, image_access, media, report=None, retry=True):
        images = [item["source"] for item in media if item["type"] == "image"]
        videos = [item for item in media if item["type"] == "video"]
        if images:
            self._check_images(messages, images)
        if videos:
            self._check_videos(videos)
            if getattr(self.vision, "in_engine", False):   # the engine's encoder says whether it reads video
                with self.fifo:
                    self.ensure_loaded()
            self._video_state_check()
        results, spliced = [], None
        if media:
            try:
                results, ms = self._encode_media(media, images, videos, image_access, report=report)
            except ValueError as e:                     # a refused image or video: the client gets the 400
                kept = self._without_unreadable(messages, image_access) if retry else None
                if kept is None:
                    print(f"[server] error: {e.log_line if isinstance(e, ImageRefused) else e}", flush=True)
                    raise
                return self._prompt_ids(kept, tools, kwargs, force, image_access, media_of(kept), report, retry=False)
            tokens = sum(r for r in results if isinstance(r, int))
            print(f"[server] images={len(images)} videos={len(videos)} image_tokens={tokens} "
                  f"vision_mode={self.vision.mode} media_ms={ms:.1f}", flush=True)
            # each video's marker becomes its groups' text before the prompt is tokenized
            if videos:
                spliced = []
                for item, result in zip(media, results):
                    if item["type"] == "video":
                        offset = item.get("timestamp_offset")
                        # Cached group times stay relative to the clip.
                        times = [t + offset for t in result.times] if offset else result.times
                        spliced.append(self.dialect.video_text(times, result.rows))
        img_counts = tuple(r for r in results if isinstance(r, int)) if images else None
        if media and type(self).encode_prompt is ServicePrompt.encode_prompt and "encode_prompt" not in self.__dict__:
            return self._encode_prompt_cached(messages, tools, kwargs, spliced, force, img_counts)
        ids = self.encode_prompt(messages, tools, kwargs, spliced, force)
        if images:
            ids = self._expand_images(ids, list(img_counts))
        return ids

    def more_pictures(self, pictures: list[bytes], new: list[bytes]) -> tuple[Path, list[int]]:
        """(the embeddings file of the request's `pictures` with `new` behind them, the tokens that show the new ones): what a private tool saw
        while the reply is written. The old ones come from the encoder's cache."""
        if not pictures and self.embeddings.path:
            raise ValueError("beside a video no picture can be added")
        # an engine with one place: this reply holds the fifo already
        with self.fifo if getattr(self.engine, "batch", 0) else contextlib.nullcontext():
            if getattr(self.vision, "in_engine", False) or self._vision_down():
                self.ensure_loaded()
            path, counts = self.vision.encode([*pictures, *new])
        ids = self.tok.encode("".join(f"{self.dialect.image_start}{self.dialect.image_pad}{self.dialect.image_end}" for _ in new), parse_special=True)
        return path, self._expand_images(ids, counts[len(pictures):])

    def _encode_prompt_cached(self, messages, tools, kwargs, videos=None, force=None, img_counts=None):
        cache = getattr(self, "_prompt_prefix_cache", None)
        if cache is None:
            cache = PromptPrefixCache(max_entries=8)
            self._prompt_prefix_cache = cache
        kwargs = self.thinking_kwargs(kwargs)
        prompt, plain, cuts = self.render_text(messages, tools, kwargs)
        if videos is not None:
            prompt, plain, cuts = self._splice_videos(prompt, plain, cuts, videos)
        tail_ids = ()
        if force and kwargs.get("enable_thinking", True) is False:
            tail_ids = tuple(self.tok.encode(self.dialect.nothink_lead + force, parse_special=True))
        img_spec = None
        if img_counts is not None:
            pad = self.tok.encode(self.dialect.image_pad, parse_special=True)[0]
            start = self.tok.encode(self.dialect.image_start, parse_special=True)[0] if self.dialect.image_start else None
            literal = tuple(self.tok.encode(self.dialect.image_pad, parse_special=False))
            img_spec = (pad, start, literal)
        return cache.encode(
            self.tok,
            prompt,
            plain,
            cuts,
            tail_ids=tail_ids,
            img_counts=img_counts,
            img_spec=img_spec,
            expand_fn=lambda p, cnt: self.dialect.image_ids(self.tok, p, cnt),
            refuse_fn=_refuse_images,
        )

    def _expand_images(self, ids: list[int], counts: list[int]) -> list[int]:
        """Each image's pad expanded to one per image token; a pad not after <|vision_start|> is message text."""
        pad = self.tok.encode(self.dialect.image_pad, parse_special=True)[0]
        start = self.tok.encode(self.dialect.image_start, parse_special=True)[0] if self.dialect.image_start else None
        literal = self.tok.encode(self.dialect.image_pad, parse_special=False)
        out, k = [], 0
        for j, t in enumerate(ids):
            if t == pad and (start is None or (j > 0 and ids[j - 1] == start)):
                if k == len(counts):                    # more markers than images
                    _refuse_images("the prompt and its images do not match")
                out += self.dialect.image_ids(self.tok, pad, counts[k])
                k += 1
            elif t == pad:
                out += literal
            else:
                out.append(t)
        if k != len(counts):
            _refuse_images("the prompt and its images do not match")
        return out

    def _fit(self, ids, kwargs, max_new, force=None):
        """(ids, thinking, max_new) with the answer cap settled against the context."""
        ctx = self.prompt_context()
        room = ctx - CTX_SLACK - len(ids)
        if max_new is None or max_new <= 0 or (self.fit_max_tokens and room < 1):
            if room < 1:
                raise room_error(len(ids), ctx)
            max_new = room
        elif max_new > room:
            if not self.fit_max_tokens:
                raise overflow_error(len(ids), max_new, ctx)
            log_shortening(max_new, room, len(ids), ctx)
            max_new = max(1, room)          # fit_max_tokens: shorten rather than 400
        return ids, self.thinking_on(kwargs, force), max_new

    @staticmethod
    def _set_reused_from_progress(s: dict, pp: dict) -> None:
        """Record the active read's RESUME prefix count on `s` once, until DONE reports the final value."""
        cache = pp.get("cache")
        if s.get("reused") is None and isinstance(cache, int) and not isinstance(cache, bool) and cache >= 0:
            s["reused"] = min(cache, int(s.get("prompt_tokens") or cache))

    def _note_read_reused(self, st=None) -> None:
        """Publish this thread's RESUME prefix count on `st` during prefill so /slots can distinguish
        cached prefix tokens from newly read ones before the first generated token."""
        progress = getattr(self.engine, "prompt_progress", None)
        pp = (progress() or {}) if callable(progress) else {}
        cache = pp.get("cache")
        if not isinstance(cache, int) or isinstance(cache, bool) or cache < 0:
            return
        with self.status_lock:
            s = self.status if st is None else st
            if s.get("first_token") is None:
                self._set_reused_from_progress(s, pp)

    def _note(self, n, evs, st=None, rate=None):
        with self.status_lock:
            s = self.status if st is None else st
            s["generated"] = n
            run_windows = getattr(self.engine, "window_stats", None)
            if run_windows is not None:                  # the run in progress: its windows are known at its end
                s["run_windows"], s["run_tokens"] = run_windows()
            if s.get("first_token") is None:
                s["first_token"] = time.time()
                if (call := getattr(getattr(self, "request_ctx", None), "background", None)) is not None:
                    s["stood"] = call.stood_s()              # what it stands still from here on is no writing time
                # the read time as the engine's last progress line has it; its DONE line gives the exact one later
                progress = getattr(self.engine, "prompt_progress", None)
                pp = (progress() or {}) if callable(progress) else {}
                ms = pp.get("ms")
                s["prompt_ms"] = round(ms, 1) if isinstance(ms, (int, float)) else s.get("prompt_ms")
                # the reused prefix as the engine's RESUME line said it, until its DONE line gives it
                self._set_reused_from_progress(s, pp)
            (self.rate if rate is None else rate).append((time.time(), n))   # live rate window
            for ev in evs:
                if ev.kind == "reasoning":
                    s["phase"] = "thinking"
                elif ev.kind == "content":
                    s["phase"] = "answering"
                elif ev.kind == "tool_start":
                    s["phase"], s["tool"] = f"writing a tool call: {ev.call.name}", ev.call.name
                elif ev.kind == "tool_call":
                    s["phase"] = "tool call complete"
                s["tail"] = ((s.get("tail") or "") + (ev.text or ""))[-600:]

    def _slot_of(self, st) -> int | None:
        """The slot a running request holds, as the slot table shows it (the lowest free one, kept to its end).
        Call with status_lock held."""
        total = max(1, int(getattr(self.engine, "batch", 0) or 0))
        if st.get("slot") is None or st["slot"] >= total:
            taken = {o["slot"] for o, _ in self.live_reqs.values()
                     if o is not st and o.get("slot") is not None and o["slot"] < total}
            st["slot"] = next((i for i in range(total) if i not in taken), None)
        return st["slot"]

    def live_line(self, now: float) -> str | None:
        """One line for every request that is generating, not for one that stands still; None when none is."""
        calls = self.background.threads()
        with self.status_lock:
            reqs = list(self.live_reqs.values()) or ([(self.status, list(self.rate))] if self.status.get("busy") else [])
            rows = []
            for st, rate in sorted(reqs, key=lambda x: x[0].get("started") or 0):
                if not st.get("busy") or st.get("first_token") is None or self._still(st, calls):
                    continue
                slot = self._slot_of(st)
                rows.append((-1 if slot is None else slot, dict(st), list(rate)))
        if not rows:
            return None
        parts = []
        total: float | None = 0.0
        for slot, st, rate in sorted(rows, key=lambda r: r[0]):
            stood = self._stood(st, calls)
            seen = now - st["first_token"] - stood
            # the same last-RATE_WINDOW_S definition as the header's live.tok_s, not the mean since the
            # first token: too soon after the first token for a rate, until LIVE_MIN_S has passed
            rate = self._rate_of(st, rate, now, stood) if seen >= LIVE_MIN_S else None
            # A partial sum would understate throughput while another slot warms up.
            total = total + rate if total is not None and rate is not None else None
            parts.append(f"{slot_tag(None if slot < 0 else slot)} tg={st['generated']}/{st.get('max_tokens')}"
                         + (f" {rate:.1f}t/s" if rate is not None else ""))
        speed = f"{total:.0f}t/s" if total is not None else "--"
        return "[server] live | " + " | ".join(parts) + f" | total {speed}"

    def _progress(self, last_print, every=1.0, st=None):
        """Print progress while a request runs: its prompt read, then the shared live line. The common case, nothing
        due, takes no lock and copies nothing: the two fields that decide it are plain scalar reads."""
        now = time.time()
        s = self.status if st is None else st
        if now - last_print < (READ_PRINT_EVERY if s.get("first_token") is None else every):
            return last_print
        if s.get("first_token") is None:
            with self.status_lock:
                cur = st if st is not None else self.status
                slot = self._slot_of(cur)
                prompt_tokens, started = cur.get("prompt_tokens", 0), cur.get("started", now)
            pr = getattr(self.engine, "progress", None)   # (position, prompt tokens); a reused prefix counts as read
            if pr and not getattr(self.engine, "owns_progress", True):
                pr = None   # a waiting slot also sends heartbeats while another slot reads
            done = f"{pr[0]}/{pr[1]}" if pr and pr[1] else f"{prompt_tokens}"   # as read
            # the engine's average over the tokens it read for this request (a reused prefix is not in it)
            pp = getattr(self.engine, "prefill_tok_s_mean", None) if pr and pr[1] else None
            speed = f" {pp:.0f}t/s" if pp and pp > 0 else ""
            print(f"[server] {slot_tag(slot)} read  pp={done}{speed} {now - started:.0f}s", flush=True)
        else:
            with self.live_lock:
                due = now - self.live_at >= LIVE_EVERY_S
                if due:
                    self.live_at = now
            line = self.live_line(now) if due else None
            if line:
                print(line, flush=True)
        return now

    def _without_unreadable(self, messages, image_access) -> list | None:
        """The conversation with each earlier picture or video that cannot be read on its own replaced by a note; None
        when there is none. Clients resend the whole conversation every turn, so one that does not read (a file gone, a
        link expired, a format another server took, a video past the encoder's limits) would fail every later request.
        Those from the last user message on, when the model has not replied after them, are the turn being asked and keep
        the refusal, as does a source the server's policy refuses in any turn. The note is the same every turn, so a
        reused prompt prefix stays valid."""
        replied = max((i for i, m in enumerate(messages[:-1]) if m.get("role") == "assistant"), default=-1)
        asked = max((i for i, m in enumerate(messages) if m.get("role") == "user"), default=-1)
        refusal_of: dict[tuple, ValueError | None] = {}
        out, left_out = list(messages), False
        for i, m in enumerate(messages[:max(asked, replied + 1)]):
            content = m.get("content")
            if not isinstance(content, list):
                continue
            parts = list(content)
            for n, item in enumerate(parts):
                if not isinstance(item, dict) or item.get("type") not in ("image", "video"):
                    continue
                key = tuple(sorted(item.items()))         # a video's sampling is part of what is read
                if key not in refusal_of:
                    refusal_of[key] = self._unreadable(item, image_access)
                e = refusal_of[key]
                if e is None:
                    continue
                if str(e).startswith(POLICY):
                    return None
                why = e.log_line if isinstance(e, ImageRefused) else e
                what, note = ("picture", OMITTED_IMAGE) if item["type"] == "image" else ("video", OMITTED_VIDEO)
                print(f"[server] warning: an earlier {m.get('role')} {what} was left out of the prompt: {why}", flush=True)
                parts[n] = {"type": "text", "text": note}
                out[i] = {**m, "content": parts}
                left_out = True
        return out if left_out else None

    def _unreadable(self, item, image_access) -> ValueError | None:
        """The refusal one picture or video gets when read and encoded alone; None when it reads (its rows are then
        cached)."""
        images, videos = ([item["source"]], []) if item["type"] == "image" else ([], [item])
        try:
            self._encode_media([item], images, videos, image_access)
        except ValueError as e:
            return e
        finally:
            self.drop_embeddings()
        return None

    def _encode_media(self, media, images, videos, image_access, *, report=None) -> tuple[list, float]:
        """The request's images and videos read and encoded into one embeddings file in prompt order
        (self.embeddings.path); per item its result (an image's token count, a video's VideoRows), and the ms the
        encode took. A refusal is raised for the caller to log."""
        if self.gpu_tenant is not None:
            self.gpu_tenant.whole_engine()              # the encoder's card may be lent to a training job
        from serve import service
        if service.DEBUG and images:
            from serve.engine.vision_debug import reporting
            with reporting(len(images)):
                return self._encode_items(media, images, videos, image_access, report)
        return self._encode_items(media, images, videos, image_access, report)

    def _encode_items(self, media, images, videos, image_access, report=None):
        # before the fifo: a slow source must not hold the turn
        hlocal = getattr(self.vision, "_hash_local", None)
        if hlocal is not None:
            hlocal.memo = {}
        try:
            read = iter(self.vision.read(images, image_access)) if images else iter(())
            datas, video_bytes = [], 0
            for item in media:
                if item["type"] == "image":
                    datas.append(next(read))
                else:
                    data = self.vision.read_video(item["source"], image_access)
                    video_bytes += len(data)
                    if video_bytes > VIDEO_REQUEST_BYTES:
                        raise ValueError(f"the request's videos are larger than {VIDEO_REQUEST_BYTES >> 20} MiB")
                    datas.append(data)
            held = sum(len(d) for d in {id(d): d for d in datas}.values())
            with self.images_lock:
                if self.images_waiting + held > IMAGE_WAITING_BYTES:
                    raise ModelBusy("too many images are waiting to be encoded; try again shortly")
                self.images_waiting += held
            try:
                # encode under the fifo: the encoder and a running engine must not use the GPU together
                with self.fifo:
                    if getattr(self.vision, "in_engine", False) or self._vision_down():
                        self.ensure_loaded()
                    started = time.monotonic()
                    telemetry = {"report": report} if report is not None and isinstance(self.vision, AutoVision) else {}
                    if not videos:
                        self.embeddings.path, results = self.vision.encode(datas, **telemetry)
                    else:
                        jobs = [(item["type"], data, None if item["type"] == "image" else
                                 {"max_tokens": self.video_max_tokens, **{k: item[k] for k in VIDEO_SAMPLING if k in item}})
                                for item, data in zip(media, datas)]
                        self.embeddings.path, results = self.vision.encode_media(jobs, **telemetry)
                    ms = (time.monotonic() - started) * 1000
            finally:
                with self.images_lock:
                    self.images_waiting -= held
            self.embeddings.pictures = None if videos else datas       # for `more_pictures`
            self.embeddings.sent = None if videos else [d for item, d in zip(media, datas) if not item.get("kept")]     # for a closer look: without what private calls showed
            return results, ms
        finally:
            if hlocal is not None:
                hlocal.memo = None


def conversation_keys(messages) -> list[str]:
    """One fingerprint per message of a conversation: a rolling SHA-256 over the messages so far (role, content, tool
    calls, tool call id, name; not the reasoning), 32 hex digits, so the keys of a longer conversation that continues
    this one start with these."""
    digest, keys = b"notes-conv-v1", []
    for m in messages:
        part = {k: m[k] for k in ("role", "content", "tool_calls", "tool_call_id", "name") if k in m}
        digest = hashlib.sha256(digest + json.dumps(part, sort_keys=True, ensure_ascii=False, default=str).encode("utf-8", "replace")).digest()
        keys.append(digest.hex()[:32])
    return keys
