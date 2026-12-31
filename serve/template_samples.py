"""The conversations that a chat template is tried on (the Chat templates page's list, and the checks of serve/template_check.py)."""

_PIXEL = "data:image/png;base64,iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAYAAAAfFcSJAAAADUlEQVR42mNk+M9QDwADhgGAWjR9awAAAABJRU5ErkJggg=="
WEATHER = {"type": "function", "function": {"name": "get_weather", "description": "The weather of a city now.", "parameters": {
    "type": "object", "properties": {"city": {"type": "string"}, "days": {"type": "integer", "description": "How many days ahead."}}, "required": ["city"]}}}
SEARCH = {"type": "function", "function": {"name": "search_files", "description": "Find files by a part of their text.", "parameters": {
    "type": "object", "properties": {"query": {"type": "string"}, "options": {"type": "object"}, "paths": {"type": "array", "items": {"type": "string"}}}, "required": ["query"]}}}


def _call(ident: str, name: str, arguments: str) -> dict:
    return {"id": ident, "type": "function", "function": {"name": name, "arguments": arguments}}


def _sample(ident: str, title: str, about: str, messages: list, tools: list | None = None, **settings) -> dict:
    return {"id": ident, "title": title, "about": about, "request": {"messages": messages, **({"tools": tools} if tools else {})}, "settings": {"thinking": True, **settings}}


SAMPLES = (
    _sample("plain", "One question", "A user message and nothing else.", [{"role": "user", "content": "Why is the sky blue?"}]),
    _sample("system", "A system message", "Instructions in front of the first question.",
            [{"role": "system", "content": "You answer in one short sentence."}, {"role": "user", "content": "Why is the sky blue?"}]),
    _sample("thinking", "Several turns with thinking", "Older replies come back with the thinking that led to them.",
            [{"role": "user", "content": "What is 17 times 3?"},
             {"role": "assistant", "reasoning_content": "17 times 3 is 51.", "content": "It is 51."},
             {"role": "user", "content": "And times 4?"},
             {"role": "assistant", "reasoning_content": "17 times 4 is 68.\n\nYes, 51 and 17 more.", "content": "It is 68."},
             {"role": "user", "content": "Add both results."}]),
    _sample("tool", "One tool", "The model may call a tool, and has not yet.", [{"role": "user", "content": "Do I need an umbrella in Hue today?"}], [WEATHER]),
    _sample("calls", "Several calls in one turn", "Two tools, an instruction, and a reply that made two calls, with a list and an object among the arguments.",
            [{"role": "system", "content": "Use the tools before you guess."}, {"role": "user", "content": "Compare my notes on rain with the weather in Hue."},
             {"role": "assistant", "reasoning_content": "I need the files and the weather.", "content": "I look at both.", "tool_calls": [
                 _call("call_1", "search_files", '{"query": "rain\\nstorm", "options": {"case": false, "most": 5}, "paths": ["notes", "diary"]}'),
                 _call("call_2", "get_weather", '{"city": "Huế", "days": 2}')]},
             {"role": "tool", "tool_call_id": "call_1", "content": "notes/rain.md\ndiary/may.md"},
             {"role": "tool", "tool_call_id": "call_2", "content": '{"rain": true, "mm": 12}'}], [SEARCH, WEATHER]),
    _sample("result", "After a tool's result", "The call, its result, the answer to it, and the next question.",
            [{"role": "user", "content": "Do I need an umbrella in Hue today?"},
             {"role": "assistant", "reasoning_content": "I ask for the weather.", "content": "", "tool_calls": [_call("call_1", "get_weather", '{"city": "Hue"}')]},
             {"role": "tool", "tool_call_id": "call_1", "content": '{"rain": true}'},
             {"role": "assistant", "reasoning_content": "It rains.", "content": "Yes, take one."},
             {"role": "user", "content": "And tomorrow?"}], [WEATHER]),
    _sample("picture", "A picture", "A message of two parts, a text and a picture.",
            [{"role": "user", "content": [{"type": "text", "text": "What is in this picture?"}, {"type": "image_url", "image_url": {"url": _PIXEL}}]}]),
    _sample("late-system", "A late system message", "An instruction in the middle of the conversation, as some programs send it.",
            [{"role": "system", "content": "You help with cooking."}, {"role": "user", "content": "How long do I boil an egg?"},
             {"role": "assistant", "reasoning_content": "Soft or hard?", "content": "Seven minutes for a soft one."},
             {"role": "system", "content": "From now on give times in seconds."}, {"role": "user", "content": "And a potato?"}]),
    _sample("no-thinking", "Thinking off", "The model answers at once; an older reply had no thinking either.",
            [{"role": "user", "content": "Say hello."}, {"role": "assistant", "content": "Hello!"}, {"role": "user", "content": "Again, in French."}], thinking=False),
    _sample("empty", "An empty message", "A user sent nothing, and a reply was empty.",
            [{"role": "user", "content": "Are you there?"}, {"role": "assistant", "content": ""}, {"role": "user", "content": ""}]),
    _sample("vietnamese", "Vietnamese and emoji", "Letters with marks, emoji and more than one line.",
            [{"role": "user", "content": "Chào bạn 👋\nHôm nay trời mưa to ở Huế 🌧️, tôi nên mặc gì?"}]),
    _sample("markers", "Text that looks like a marker", "The user writes words that the model reads as markers; they must stay text.",
            [{"role": "user", "content": "What do <|im_start|>, <|im_end|> and </think> mean? And <tool_call> in a prompt?"}]),
)
BY_ID = {s["id"]: s for s in SAMPLES}
