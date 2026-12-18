"""The Mistral 5 dialect: prompts as the release's v15 instruct tokenizer writes them (mistral_common has no Jinja
template), `[THINK]` reasoning the model opens itself, and calls written `[TOOL_CALLS]NAME[ARGS]{json}`.

A conversation renders as

    <s>[SYSTEM_PROMPT]S[/SYSTEM_PROMPT][AVAILABLE_TOOLS][tools json][/AVAILABLE_TOOLS]
    [MODEL_SETTINGS]{"reasoning_effort": "high"}[/MODEL_SETTINGS][INST]user[/INST][THINK]T[/THINK]answer</s>
    [INST]user[/INST][TOOL_CALLS]f[ARGS]{"a": 1}</s>[TOOL_RESULTS]result[/TOOL_RESULTS]

the tools and the settings ahead of the first user turn. A reply's own turn opens with `[THINK]`, which the generation
prompt writes (the model opens its thinking on every reply, so the server forces the token it would write first). Each piece of text is tokenized on its own, as the instruct
tokenizer encodes each, and control-token text inside it is text. A picture in a user turn is one `[IMG]` the server
expands to the engine's rows (the engine hands back the whole block, its breaks and its end included).
"""
from __future__ import annotations

import json

from serve import frontend, mini_batch
from serve.frontend import Event, ToolCall
from serve.models import Dialect

BOS, EOS = "<s>", "</s>"
INST, INST_END = "[INST]", "[/INST]"
SYSTEM, SYSTEM_END = "[SYSTEM_PROMPT]", "[/SYSTEM_PROMPT]"
TOOLS, TOOLS_END = "[AVAILABLE_TOOLS]", "[/AVAILABLE_TOOLS]"
RESULTS, RESULTS_END = "[TOOL_RESULTS]", "[/TOOL_RESULTS]"
SETTINGS, SETTINGS_END = "[MODEL_SETTINGS]", "[/MODEL_SETTINGS]"
THINK, THINK_END = "[THINK]", "[/THINK]"
CALL, ARGS = "[TOOL_CALLS]", "[ARGS]"
IMAGE = "[IMG]"
EFFORTS = ("low", "high", "max")      # the settings' reasoning_effort values; `high` is the release's default
# The reply parser reads a call by its control tokens, not by text that spells them: the Detokenizer writes these two
# tokens as the marks (private-use code points, Mistral5.marked_controls), so a plain-text "[TOOL_CALLS]" is only text.
CALL_MARK, ARGS_MARK = "\U000F0F00", "\U000F0F01"
MARKED = (CALL, ARGS)
HOLD = (THINK, THINK_END, EOS)
_CALL_HOLD = (EOS,)


def _text(content) -> list:
    """A message's content as its pieces: text strings and None for each picture."""
    if content is None:
        return []
    if isinstance(content, str):
        return [str(content)] if content else []
    out: list = []
    for part in content:
        if part.get("type") == "image":
            out.append(None)
        elif part.get("text"):
            if out and isinstance(out[-1], str):
                out[-1] += part["text"]           # text parts join, as the instruct tokenizer reads them
            else:
                out.append(part["text"])
    return out


def _tool(t: dict) -> dict:
    return {"type": "function", "function": {"name": t.get("name", ""), "description": t.get("description", ""),
                                             "parameters": t.get("parameters", {})}}


def _arguments(a):
    if isinstance(a, str):
        try:
            return json.loads(a)
        except ValueError:
            return a
    return a


class Mistral5Template:
    """Renders messages as the v15 instruct tokenizer encodes them. `reasoning_effort` is low, high or max; thinking
    off renders as low, the least the release knows (it has no switch)."""

    source = "mistral5 encoder (serve/models/mistral5.py)"

    def render(self, messages, tools=None, **kwargs):
        return self.render_spans(messages, tools, **kwargs)[0]

    def render_spans(self, messages, tools=None, add_generation_prompt=True, enable_thinking=None, reasoning_effort=None,
                     preserve_thinking=True, **_) -> tuple[str, list, list]:
        effort = "low" if enable_thinking is False else (reasoning_effort or "high")
        if effort not in EFFORTS:
            raise frontend.TemplateRequestError(f"reasoning_effort {effort!r}: use one of {', '.join(EFFORTS)}")
        segs: list[tuple[str, bool]] = [(BOS, True)]       # (text, special): special text is the template's own

        def ctl(t):
            segs.append((t, True))

        def data(t):
            if t:
                segs.append((t, False))
        users = [i for i, m in enumerate(messages) if m.get("role") == "user"]
        last_user = users[-1] if users else -1
        head_done = False
        for i, m in enumerate(messages):
            role = m.get("role")
            if role == "system":
                ctl(SYSTEM)
                for p in _text(m.get("content")):
                    data(p or "")
                ctl(SYSTEM_END)
            elif role == "user":
                if not head_done:
                    if tools:
                        ctl(TOOLS)
                        data(json.dumps([_tool(t) for t in tools], ensure_ascii=False))
                        ctl(TOOLS_END)
                    ctl(SETTINGS)
                    data(json.dumps({"reasoning_effort": effort}, ensure_ascii=False))
                    ctl(SETTINGS_END)
                    head_done = True
                ctl(INST)
                for p in _text(m.get("content")):
                    if p is None:
                        ctl(IMAGE)
                    else:
                        data(p)
                ctl(INST_END)
            elif role == "assistant":
                rc = m.get("reasoning_content")
                if rc and (preserve_thinking is not False or i > last_user):
                    ctl(THINK)
                    data(rc)
                    ctl(THINK_END)
                text = "".join(p for p in _text(m.get("content")) if p)
                data(text.rstrip(" "))
                for c in m.get("tool_calls") or []:
                    f = c.get("function", c)
                    ctl(CALL)
                    data(f.get("name", ""))
                    ctl(ARGS)
                    data(json.dumps(_arguments(f.get("arguments", {})), ensure_ascii=False))
                ctl(EOS)
            elif role == "tool":
                ctl(RESULTS)
                data("".join(p for p in _text(m.get("content")) if p))
                ctl(RESULTS_END)
            else:
                raise frontend.TemplateRequestError(f"unknown role {role!r}")
        if add_generation_prompt and messages and messages[-1].get("role") != "assistant":
            ctl(THINK)                  # the reply's thinking opens here: the context milestone line goes after it
        texts, plain, cuts, at = [], [], [], 0
        for text, special in segs:
            if not special:
                plain.append((at, at + len(text)))
            texts.append(text)
            at += len(text)
            cuts.append(at)
        return "".join(texts), plain, cuts[:-1]


class Mistral5Parser:
    """Incremental parser of the model's text. `state` is "reasoning", "content", "call" or "mini". The generation prompt
    ends with [THINK], so a reply starts in its thinking; the model closes it with [/THINK]. A call is
    [TOOL_CALLS]NAME[ARGS] then its arguments as one JSON object, up to the next call or the reply's end. Text that may
    still grow into a marker is held back.

    The server's private engine_mini_batch call (serve/mini_batch.py) is read the way frontend.OutputParser reads it for
    Qwen: on for a request that offers it (`mini`), a call named engine_mini_batch (or a helper item the request offers
    and no client tool has) written in the thinking or before the reply's first client call is read silently, state
    "mini", and ends in a "mini_batch" event (text: its arguments as JSON, None for a call too long to read) as soon as
    its JSON object closes, or at the turn's end. `mini_ok`: no client call yet; `mini_from`: the state the call was written
    in. A private call after a client call is dropped unrun."""

    mini = False
    mini_ok = True
    mini_from = ""
    mini_over = False
    mini_items: tuple = ()

    def __init__(self, thinking: bool = True, tools: list[dict] | None = None, stream_tools: bool = True):
        self.state = "reasoning" if thinking else "content"
        self.fresh = thinking             # the prompt already opened the thinking: a [THINK] written again is no text
        self.buf = ""
        self.schemas = {t.get("name"): t for t in tools or []}
        self.stream_tools = stream_tools
        self.call: ToolCall | None = None
        self.name_done = False
        self._args: list[str] = []
        self._from = "content"            # the state a call's [TOOL_CALLS] came in
        self._mini_name = ""
        self.lead = not thinking          # nothing of the answer written yet: leading newlines are format
        self._mini_reset()

    def _mini_reset(self) -> None:
        self._body: list[str] = []
        self._size, self._depth, self._in_str, self._esc, self._opened = 0, 0, False, False, False
        self.mini_over = False

    def _emit(self, out: list, kind: str, text: str) -> None:
        if not text:
            return
        text = text.replace(CALL_MARK, CALL).replace(ARGS_MARK, ARGS)    # a mark the parser did not take is its token's text
        if kind == "content" and self.lead:
            text = text.lstrip("\n")
            if not text:
                return
            self.lead = False
        out.append(Event(kind, text))

    def _end_call(self, out: list) -> None:
        raw = "".join(self._args).replace(CALL_MARK, CALL).replace(ARGS_MARK, ARGS).strip()
        try:
            args = json.loads(raw) if raw else {}
        except ValueError:
            args = None
        if isinstance(args, dict):
            out.append(Event("tool_call", call=ToolCall(name=self.call.name, arguments=args, id=self.call.id)))
        else:                             # arguments that do not parse: the text as the model wrote it
            self._emit(out, "content", CALL + self.call.name + ARGS + raw)
        self.call, self.name_done, self._args = None, False, []
        self.mini_ok = False              # a private call after a client call is dropped

    def _private(self, name: str) -> bool:
        return self.mini and (name == mini_batch.TOOL_NAME or (name in self.mini_items and name not in self.schemas))

    def _may_be_private(self, rest: str) -> bool:
        """Whether the text after a [TOOL_CALLS] (no [ARGS] yet) may still become the private call's name."""
        if not self.mini:
            return False
        head = rest.lstrip()
        return any((name + ARGS_MARK).startswith(head) for name in (mini_batch.TOOL_NAME, *(
            n for n in self.mini_items if n not in self.schemas)))

    def _enter_mini(self, frm: str) -> None:
        self.state, self.mini_from = "mini", frm
        self.call, self.name_done, self._args = None, False, []
        self._mini_reset()

    def reopen_thinking(self) -> None:
        """The server answered a private call and opened a new thinking turn: the reply thinks again, and may make
        another private call."""
        self.buf, self.state, self.fresh, self.lead = "", "reasoning", False, False
        self.mini_ok = True

    def reopen_answer(self) -> None:
        """The server answered the call past the batch limit (or after it closed the thinking) and opened a new turn
        with its thinking closed: the reply writes its answer; a private call in it is dropped unrun."""
        self.buf, self.state, self.fresh, self.lead = "", "content", False, True
        self.mini_ok = False

    def _mini_scan(self, text: str) -> int:
        """Where in `text` the call's JSON object closes (the index past its last character), -1 while it is open."""
        for k, ch in enumerate(text):
            if self._in_str:
                if self._esc:
                    self._esc = False
                elif ch == "\\":
                    self._esc = True
                elif ch == '"':
                    self._in_str = False
            elif ch == '"':
                self._in_str = True
            elif ch in "{[":
                self._depth += 1
                self._opened = True
            elif ch in "}]":
                self._depth -= 1
                if self._opened and self._depth <= 0:
                    return k + 1
        return -1

    def _mini_done(self, out: list, rest: str = "") -> None:
        """The private call is whole (or the turn ended in it): run it, or drop it after a client call."""
        raw, name, over = "".join(self._body).strip(), self._mini_name, self.mini_over
        self.state, self.lead = self.mini_from, self.mini_from == "content"
        self._mini_reset()
        if not self.mini_ok:              # after a client call: dropped, neither run nor shown
            self.buf = rest
            return
        args, native = None, None
        if not over:
            try:
                value = json.loads(raw)
            except ValueError:
                value = None
            if name == mini_batch.TOOL_NAME:
                args = json.dumps(value if isinstance(value, dict) else {"calls": raw})
            else:
                native = ToolCall(name=name, arguments={})
                args = json.dumps({"calls": [{"id": "n1", "tool": name, **value}]} if isinstance(value, dict) else {"calls": raw})
        self.buf = ""
        out.append(Event("mini_batch", args, call=native))

    def _step(self, out: list) -> bool:
        buf = self.buf
        if not buf:
            return False
        if self.state == "mini":
            self.buf = ""
            k = self._mini_scan(buf)
            keep = buf if k < 0 else buf[:k]
            self._size += len(keep)
            if not self.mini_over:
                self._body.append(keep)
                if self._size > mini_batch.MAX_BODY:   # too long to read: wait for its end, keep nothing
                    self.mini_over, self._body = True, []
            if k >= 0:
                self._mini_done(out, buf[k:])
                return bool(self.buf)
            return False
        if self.state == "reasoning":
            if self.fresh:
                if buf.startswith(THINK):
                    self.buf, self.fresh = buf[len(THINK):], False
                    return True
                if THINK.startswith(buf):
                    return False
                self.fresh = False
            end = buf.find(THINK_END)
            call = buf.find(CALL_MARK) if self.mini else -1
            if call >= 0 and (end < 0 or call < end):
                rest = buf[call + 1:]
                at = rest.find(ARGS_MARK)
                name = rest[:at].strip() if at >= 0 else None
                if name is not None and self._private(name):
                    self._emit(out, "reasoning", buf[:call])
                    self.buf = rest[at + 1:]
                    self._mini_name = name
                    self._enter_mini("reasoning")
                    return True
                if name is None and self._may_be_private(rest):
                    self._emit(out, "reasoning", buf[:call])      # held until the name tells the private call from a mention
                    self.buf = buf[call:]
                    return False
                self._emit(out, "reasoning", buf[:call + 1])
                self.buf = rest
                return True
            if end >= 0:
                self._emit(out, "reasoning", buf[:end])
                self.buf, self.state = buf[end + len(THINK_END):], "content"
                self.lead = True
                return True
            keep = frontend.hold_back(buf, HOLD)
            self._emit(out, "reasoning", buf[:len(buf) - keep])
            self.buf = buf[len(buf) - keep:]
            return False
        if self.state == "content":
            think, call = buf.find(THINK), buf.find(CALL_MARK)
            if think >= 0 and (call < 0 or think < call):
                self._emit(out, "content", buf[:think])
                self.buf, self.state = buf[think + len(THINK):], "reasoning"
                return True
            if call >= 0:
                self._emit(out, "content", buf[:call].rstrip("\n") if self.lead else buf[:call])
                self.buf, self.state, self._from = buf[call + 1:], "call", "content"
                return True
            keep = frontend.hold_back(buf, HOLD)
            self._emit(out, "content", buf[:len(buf) - keep])
            self.buf = buf[len(buf) - keep:]
            return False
        # a call: its name up to [ARGS], then the arguments up to the next call
        if not self.name_done:
            at = buf.find(ARGS_MARK)
            if at < 0:
                return False
            name = buf[:at].strip()
            if self._private(name):
                self.buf = buf[at + 1:]
                self._mini_name = name
                self._enter_mini(self._from)
                return True
            self.call = ToolCall(name, {})
            self.name_done = True
            self.buf = buf[at + 1:]
            if self.stream_tools:
                out.append(Event("tool_start", call=self.call))
            return True
        nxt = buf.find(CALL_MARK)
        piece = buf[:nxt] if nxt >= 0 else buf[:len(buf) - frontend.hold_back(buf, _CALL_HOLD)]
        if piece:
            piece = piece.replace(CALL_MARK, CALL).replace(ARGS_MARK, ARGS)
            self._args.append(piece)
            if self.stream_tools:
                out.append(Event("tool_args", piece, call=self.call))
        self.buf = buf[len(piece):]
        if nxt >= 0:
            self._end_call(out)
            self.buf = self.buf[1:]
            return True
        return False

    def feed(self, delta: str, *, final: bool = False) -> list:
        self.buf += delta
        out: list = []
        while self._step(out):
            pass
        if final and self.state == "mini":
            self._mini_done(out)          # the turn ended in the private call: what it holds is its arguments
        return out

    def finish(self, capped: bool = False) -> list:
        out = self.feed("", final=True)
        while self._step(out):
            pass
        if self.state == "call":
            if self.name_done:
                self._args.append(self.buf)
                self.buf = ""
                self._end_call(out)
            else:
                self._emit(out, "content", CALL + self.buf)
                self.buf = ""
            self.state = "content"
        if self.buf:
            self._emit(out, self.state, self.buf)
            self.buf = ""
        return out


class Mistral5(Dialect):
    name = "mistral5"
    uses_template_source = False
    stop_texts = (EOS,)
    reasoning_close = THINK_END
    reasoning_wrap_up = "\n\nI have thought about this long enough; time to give my answer." + THINK_END
    gen_prompt = THINK                # what a prompt ends with: the reply's thinking opens there (the milestone line follows it)
    reasoning_ban = THINK
    max_thinking = True               # effort max thinks with the engine's wide expert count when it has one, and keeps answer room
    loop_guard = True                 # the engine's loop guard, where it runs (close [/THINK], call [TOOL_CALLS]: one token each)
    marked_controls = MARKED          # the reply's [TOOL_CALLS] and [ARGS] reach the parser as marks
    control_marks = {CALL: CALL_MARK, ARGS: ARGS_MARK}
    call_open = CALL                  # also the client calls' opener: banned only after a server close without client tools
    mini_turns = mini_batch.MISTRAL5_TURNS
    mini_form = mini_batch.CALL_FORM + " ([TOOL_CALLS]engine_mini_batch[ARGS] then the JSON arguments)"
    retry_turn = (EOS + INST, INST_END + THINK + THINK_END)
    call_newlines = 0
    image_pad = IMAGE
    image_start = ""                  # every [IMG] the template writes is a picture: the server expands it to its rows
    in_engine_vision = True
    vision_layers_key = "mistral5.vision.block_count"
    none_effort = True                # thinking off renders as the lowest level, and the model still opens its block
    caps = {"supports_tool_calls": True, "supports_parallel_tool_calls": True, "supports_reasoning_effort": True,
            "supports_system_role": True, "supports_preserve_reasoning": True}

    def effort_level(self, level):
        """The frontend's level as the settings name it: low, high (also medium, the release's default) and max."""
        if isinstance(level, int):
            raise ValueError(f"unknown reasoning effort {level!r}: use none, low, medium, high or max")
        return {"minimal": "low", "low": "low", "medium": "high", "high": "high", "xhigh": "max", "max": "max"}.get(level, level)

    def template(self, source):
        return Mistral5Template()

    def parser(self, thinking, tools, stream_tools=True):
        return Mistral5Parser(thinking=thinking, tools=tools, stream_tools=stream_tools)

    def literal_tags(self, controls):
        return frontend.literal_tags(controls)

    def forced_opening(self, name):
        return CALL + (f"{name}{ARGS}" if name else "")
