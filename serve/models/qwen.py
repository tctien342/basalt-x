"""The Qwen dialect, every Qwen model's (the MoE Flash-Next and the dense hybrids): the model's Jinja chat template and
`<tool_call><function=...>` calls."""
from __future__ import annotations

from pathlib import Path

from serve import frontend, mini_batch
from serve.models import Dialect
from serve.util.text import IM_END

BUNDLED = Path(__file__).resolve().parents[1] / "chat_template.jinja"


class _Renderer(frontend.ChatTemplate):
    def render(self, messages, tools=None, add_generation_prompt=True, **kwargs):
        # The Qwen Jinja template serializes OpenAI tool objects; the frontend supplies bare functions.
        if tools:
            tools = [
                tool if tool.get("type") == "function" and isinstance(tool.get("function"), dict)
                else {"type": "function", "function": tool}
                for tool in tools
            ]
        return super().render(messages, tools=tools, add_generation_prompt=add_generation_prompt, **kwargs)


def _late_system(template, **kwargs) -> bool:
    """Whether a template takes two system messages in front and writes one inside the conversation as a turn of its own."""
    talk = [{"role": "system", "content": "a"}, {"role": "system", "content": "b"}, {"role": "user", "content": "c"}, {"role": "assistant", "content": "d"},
            {"role": "system", "content": "LATE"}, {"role": "user", "content": "e"}]
    try:
        return "<|im_start|>system\nLATE<|im_end|>\n" in template.render(talk, **kwargs)
    except Exception:                                   # noqa: BLE001 - whatever it stumbles over
        return False


class Qwen(Dialect):
    name = "qwen"
    stop_texts = (IM_END, "<|endoftext|>")
    reasoning_close = "\n</think>\n\n"
    reasoning_wrap_up = "\n\nI have thought about this long enough; time to give my answer.\n</think>\n\n"
    gen_prompt = "<|im_start|>assistant\n<think>\n"      # the generation prompt of chat_template.jinja (thinking on)
    effort_turn = "<|im_start|>system\n{}<|im_end|>\n"
    video_pad = "<|video_pad|>"
    video_marker = "<|vision_start|><|video_pad|><|vision_end|>"
    grammar_bans_thinking = True        # a prompt with thinking off already holds its <think></think>
    own_part_before = "# Tools\n\nYou have access to the following functions:\n\n<tools>\n"
    # with nothing left to think about, the model invented another question here in 10 of 54 short replies, with these words in 1 of 42 (2026-12-29)
    whole_calls = True
    system_turn = "<|im_start|>system\n{}<|im_end|>\n"
    user_turn = "<|im_start|>user\n{}<|im_end|>\n"
    mini_turns = mini_batch.QWEN_TURNS  # --mini-tools-helper: the private internal_mini_batch tool
    own_xhigh = True                    # a client's xhigh stays xhigh (the template's level); only max is max thinking
    loop_guard = True
    max_thinking = True                 # reasoning_effort max (the engine's `--target-k-thinking-num` decides whether it widens)
    # chat_template.jinja: tools and several calls per turn, the efforts xhigh/medium/low, a leading system turn,
    # and `preserve_thinking`
    caps = {"supports_tool_calls": True, "supports_parallel_tool_calls": True, "supports_reasoning_effort": True,
            "supports_system_role": True, "supports_preserve_reasoning": True}

    _late = None

    @property
    def late_system(self) -> bool:
        """Whether the template writes a system turn inside the conversation; learnt when it is read."""
        if self._late is None and self.load_template is not None:
            self.load_template()
        return bool(self._late)

    @late_system.setter
    def late_system(self, takes: bool) -> None:
        self._late = takes

    def template(self, source):
        """The pack's own template. Packs of Qwen3.8 differ in it: Qwen's original refuses a second system message, which this server sends (the notes, a
        client's own), and has no effort `high`. For such a one the template shipped here stands in, so that every pack of the model reads the same prompts."""
        made = _Renderer(source)
        late = _late_system(made, reasoning_effort="high") if "resolved_reasoning_effort" in source else _late_system(made)
        if not late and "resolved_reasoning_effort" in source:
            print("[server] the pack's chat template takes one system message only: the server's own is used", flush=True)
            made, late = _Renderer(BUNDLED.read_text(encoding="utf-8")), True
        self.late_system = late
        return made

    def parser(self, thinking, tools, stream_tools=True):
        return frontend.OutputParser(thinking=thinking, tools=tools, stream_tools=stream_tools)

    def literal_tags(self, controls):
        return frontend.literal_tags(controls)

    def video_text(self, times, rows):
        # Qwen3-VL's processor at the model's release replaces the whole marker: per group "<t seconds>", then the
        # group's pads between its own start and end
        return "".join(f"<{t:.1f} seconds><|vision_start|>{self.video_pad * rows}<|vision_end|>" for t in times)

    def forced_opening(self, name):
        return frontend.CALL_START + (f"\n<function={name}>\n" if name else "\n")
