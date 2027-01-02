"""The server's API as one OpenAPI 3.1 document, and the /docs and /redoc pages that render it.

The document is written to the routes the server answers; serve/tests/test_openapi.py holds the set of paths and
operations it must cover, so a route added without a word here fails a test. A request's schema says what a client
may send; the fields Basalt adds beyond OpenAI's own (the reasoning effort tiers, the thinking switches, the
penalties) are described in each request's text and kept by `additionalProperties`, where the model takes them.
The pages load Swagger UI and ReDoc from a CDN and ask them for `openapi.json` by a relative URL, so a server
behind a proxy prefix serves all three; the spec itself is answered by this process, and an offline server still
serves /openapi.json.
"""
from __future__ import annotations

from serve.api.systemone import BUILT_IN, DECIDERS

OPENAPI = "3.1.0"


_LIMITS = {"timeout_s": {"type": ["integer", "null"], "minimum": 1, "maximum": 86400}, "memory_mib": {"type": ["integer", "null"], "minimum": 64, "maximum": 1048576},
           "cpus": {"type": ["number", "null"], "minimum": 0.1, "maximum": 1024},
           "shared": {"type": "string", "enum": ["none", "read", "write"]}, "state_mib": {"type": "integer", "minimum": 1, "maximum": 20}}      # of a tool made here; null: no limit


_DECIDER = {"type": "string", "description": "a decision arm of the config, or any alias the server serves: it decides with its adapters, knowledge packs and "
                                             "list of experts, not with its instructions, notes, tools or thinking, and without a calibration. Absent: the one chosen "
                                             "on the Engine page, else the config's default arm"}
_BUILT_IN = {"type": "string", "enum": [BUILT_IN, *DECIDERS], "description": "instead of `model`: the config's default arm, whatever is chosen for decisions on the Engine page, or a job of `/v1/helper`: the alias chosen for it, else that arm"}
_DECISION_MODE = {"type": "string", "enum": ["quality", "performance"], "description": "absent: the live setting `decision-mode`, not the alias's own mode"}
# Why the server closed the thinking itself; absent when it ended on its own
_WRAP_UP = {"type": "string", "enum": ["budget", "loop"],
            "description": "first thinking stop: the token budget, or a loop (repetition, code-block limit or reopening after a forced close)"}


def _ref(name: str) -> dict:
    return {"$ref": f"#/components/schemas/{name}"}


def _err():
    return {"description": "the refusal, in the format of the route", "content": {"application/json": {
        "schema": _ref("Error")}}}


def _schemas() -> dict:
    text_part = {"type": "object", "properties": {"type": {"type": "string"}, "text": {"type": "string"}},
                 "required": ["type"]}
    image_part = {"type": "object", "properties": {"type": {"type": "string"},
                                                   "image_url": {"oneOf": [{"type": "string"},
                                                                           {"type": "object", "properties": {
                                                                               "url": {"type": "string"},
                                                                               "detail": {"type": "string"}}}]}},
                  "required": ["type", "image_url"]}
    image_uuid = {"type": "string", "minLength": 1, "maxLength": 1024,
                  "description": "an image identifier in this caller's image cache; a retained UUID names its original pixels"}
    image_url = {"oneOf": [{"type": "string", "minLength": 1},
                          {"type": "object", "properties": {"url": {"type": "string", "minLength": 1},
                                                           "detail": {"type": "string"}}, "required": ["url"]}]}
    image_types = ["image_url", "input_image", "image"]
    uuid_images = [_ref(name) for name in ("ImageUploadPart", "ImageReferencePart",
                                         "MessagesImageUploadPart", "MessagesImageReferencePart")]
    without_uuid_images = {"not": {"anyOf": [
        {"properties": {"type": {"enum": image_types}}, "required": ["type", "uuid"]},
        {"properties": {"type": {"enum": ["image_url", "input_image"]}, "image_url": {"type": "null"}},
         "required": ["type", "image_url"]}]}}
    return {
        "Error": {"type": "object", "properties": {"error": {"type": "object", "properties": {
            "message": {"type": "string"}, "type": {"type": "string"}, "param": {"type": "string"},
            "code": {"type": "string"}}}}},
        "Usage": {"type": "object", "properties": {
            "prompt_tokens": {"type": "integer"}, "completion_tokens": {"type": "integer"},
            "total_tokens": {"type": "integer"},
            "prompt_tokens_details": {"type": "object", "properties": {"cached_tokens": {"type": "integer"}}},
            "completion_tokens_details": {"type": "object", "properties": {"reasoning_tokens": {"type": "integer"},
                                                                           "reasoning_wrap_up": _WRAP_UP}},
            # /v1/responses reports the same counts under its own names
            "output_tokens_details": {"type": "object", "properties": {"reasoning_tokens": {"type": "integer"},
                                                                       "reasoning_wrap_up": _WRAP_UP}}}},
        "TextPart": text_part,
        "ImagePart": image_part,
        "ImageUploadPart": {"type": "object", "properties": {
            "type": {"enum": ["image_url", "input_image"]}, "image_url": image_url, "uuid": image_uuid},
            "required": ["type", "image_url"],
            "examples": [{"type": "image_url", "uuid": "frame-1",
                          "image_url": {"url": "https://example.com/frame.png"}}]},
        "ImageReferencePart": {"type": "object", "properties": {
            "type": {"enum": ["image_url", "input_image"]}, "image_url": {"type": "null"}, "uuid": image_uuid},
            "required": ["type", "image_url", "uuid"],
            "examples": [{"type": "image_url", "uuid": "frame-1", "image_url": None}]},
        "MessagesImageUploadPart": {"type": "object", "properties": {
            "type": {"const": "image"}, "uuid": image_uuid, "source": {"oneOf": [
                {"type": "object", "properties": {"type": {"const": "base64"}, "data": {"type": "string"},
                                                  "media_type": {"type": "string"}}, "required": ["type", "data"]},
                {"type": "object", "properties": {"type": {"const": "url"}, "url": {"type": "string", "minLength": 1}},
                 "required": ["type", "url"]}]}},
            "required": ["type", "source"],
            "examples": [{"type": "image", "uuid": "frame-1",
                          "source": {"type": "url", "url": "https://example.com/frame.png"}}]},
        "MessagesImageReferencePart": {"type": "object", "properties": {
            "type": {"const": "image"}, "uuid": image_uuid, "source": {"type": "null"}},
            "required": ["type", "uuid"], "examples": [{"type": "image", "uuid": "frame-1"}]},
        # anyOf, not oneOf: a text part matches the text variant and the permissive object alike, and oneOf would
        # refuse it for matching twice
        "ContentPart": {"anyOf": [text_part, image_part, {"type": "object", "properties": {
            "type": {"type": "string"},
            "video_url": {"oneOf": [{"type": "string"},
                                    {"type": "object", "properties": {"url": {"type": "string"}}}]},
            "timestamp_offset": {"type": "number", "minimum": 0, "default": 0,
                                 "description": "Seconds added to this video's time labels in the prompt."},
            "file_data": {"type": "string"}, "file_url": {"type": "string"}}}]},
        "ChatContentPart": {"anyOf": [
            {"allOf": [_ref("ContentPart"), without_uuid_images]}, *uuid_images]},
        "ChatMessage": {"type": "object", "properties": {
            "role": {"type": "string", "enum": ["system", "developer", "user", "assistant", "tool"]},
            "content": {"oneOf": [{"type": "string"}, {"type": "array", "items": _ref("ChatContentPart")},
                                  _ref("ChatContentPart"),
                                  {"type": "null"}]},
            "name": {"type": "string"}, "tool_call_id": {"type": "string"},
            "tool_calls": {"type": "array", "items": {"type": "object"}},
            "reasoning_content": {"type": "string"}, "reasoning": {"type": "string"}}, "required": ["role"]},
        "Tool": {"type": "object", "properties": {
            "type": {"type": "string", "enum": ["function", "custom"]},
            "name": {"type": "string"}, "description": {"type": "string"},
            "parameters": {"type": "object"}, "strict": {"type": "boolean"},
            "format": {"type": "object"}}, "required": ["type", "name"]},
        # Chat Completions names a function tool's shape inside "function"; Responses and the custom tools name
        # it on the tool itself
        "ChatTool": {"anyOf": [
            {"type": "object", "properties": {
                "type": {"const": "function"},
                "function": {"type": "object", "properties": {
                    "name": {"type": "string"}, "description": {"type": "string"},
                    "parameters": {"type": "object"}, "strict": {"type": "boolean"}},
                    "required": ["name"]}},
                "required": ["type", "function"]},
            {"type": "object", "properties": {
                "type": {"type": "string", "enum": ["function", "custom"]},
                "name": {"type": "string"}, "description": {"type": "string"},
                "parameters": {"type": "object"}, "strict": {"type": "boolean"},
                "format": {"type": "object"}},
                "required": ["name"]}],
            "additionalProperties": True},
        "CompletionRequest": {"type": "object", "properties": {
            "model": {"type": "string"},
            "prompt": {"oneOf": [{"type": "string"},
                                 {"type": "array", "items": {"type": "string"}, "minItems": 1, "maxItems": 1}],
                       "description": "the raw prompt the model continues: a string, or a list of exactly one"},
            "suffix": {"type": "string", "description": "the text the model reads after the prompt"},
            "echo": {"type": "boolean"},
            "stream": {"type": "boolean"},
            "stream_options": {"type": "object"},
            "max_tokens": {"type": "integer"}, "max_completion_tokens": {"type": "integer"},
            "stop": {"oneOf": [{"type": "string"}, {"type": "array", "items": {"type": "string"}}]},
            "temperature": {"type": "number"}, "top_p": {"type": "number"}, "top_k": {"type": "integer"},
            "min_p": {"type": "number"}, "seed": {"type": "integer"},
            "presence_penalty": {"type": "number"}, "frequency_penalty": {"type": "number"},
            "repetition_penalty": {"type": "number"}, "penalty_last_n": {"type": "integer"},
            "logprobs": {"type": "boolean"}, "top_logprobs": {"type": "integer", "maximum": 20},
            "grammar": {"type": "string"}, "grammar_schema": {"type": "object"}},
            "required": ["prompt"], "additionalProperties": True},
        # /v1/completions/stream's first body line: what /v1/completions takes, less the prompt - the input
        # arrives as the lines after it. The raw samplers /v1/completions takes are taken as well.
        "SessionRequest": {"type": "object", "properties": {
            "model": {"type": "string"},
            "stream": {"type": "boolean",
                       "description": "true (the default): the session answers as text/event-stream events; "
                                      "false: the whole session as one JSON object"},
            "max_tokens": {"type": "integer"}, "max_completion_tokens": {"type": "integer"},
            "stop": {"oneOf": [{"type": "string"}, {"type": "array", "items": {"type": "string"}}],
                     "description": "string stops; a token-id session (prompt_tokens) takes none - a stop can "
                                    "cut a token, which the session's token-id continuation cannot represent exactly"},
            "grammar": {"type": "string"}, "grammar_schema": {"type": "object"}},
            "additionalProperties": True},
        "ChatRequest": {"type": "object", "properties": {
            "model": {"type": "string", "description": "the loaded model's alias; one model loaded: any name"},
            "messages": {"type": "array", "items": _ref("ChatMessage")},
            "stream": {"type": "boolean", "description": "the reply as server-sent events: one `chat.completion.chunk` per step, a final `usage` chunk under `stream_options`"},
            "stream_options": {"type": "object", "properties": {"include_usage": {"type": "boolean"}}},
            "temperature": {"type": "number"}, "top_p": {"type": "number"}, "top_k": {"type": "integer"},
            "min_p": {"type": "number"}, "seed": {"type": "integer"},
            "max_tokens": {"type": "integer"}, "max_completion_tokens": {"type": "integer"},
            "stop": {"oneOf": [{"type": "string"}, {"type": "array", "items": {"type": "string"}}]},
            "presence_penalty": {"type": "number"}, "frequency_penalty": {"type": "number"},
            "repetition_penalty": {"type": "number", "description": "Basalt's own: the multiplier on the last `penalty_last_n` tokens' picks"},
            "penalty_last_n": {"type": "integer", "description": "Basalt's own: the window `repetition_penalty` reads"},
            "logprobs": {"type": "boolean"}, "top_logprobs": {"type": "integer", "maximum": 20},
            "tools": {"type": "array", "items": _ref("ChatTool")},
            "tool_choice": {"description": "\"auto\", \"none\", \"required\", one tool, or `{\"type\": \"allowed_tools\", \"mode\": ..., \"tools\": [...]}`"},
            "parallel_tool_calls": {"type": "boolean"},
            "response_format": {"type": "object", "properties": {
                "type": {"type": "string", "enum": ["text", "json_object", "json_schema"]},
                "json_schema": {"type": "object"}},
                "description": "`json_object` and `json_schema` are held to their schema by the engine's grammar"},
            "reasoning_effort": {"type": "string", "description": "the model's effort tiers, highest first in `/v1/models`' `reasoning.supported_efforts`; `none` or `minimal` leaves thinking off. For an alias with modes of its own (`defaults.thinking_modes`) one it has not runs in its default; `auto`: chosen for each message, by an alias that has it, else the default. What ran is in the reply's `thinking_mode` when it is not what was asked or was chosen"},
            "expert_mode": {"type": "string", "description": "Basalt's own: a list of `/v1/expert-modes` (the router picks among its experts only), or `full`; the alias's when a request names none"},
            "expert_reads": {"type": "string", "enum": ["list", "full"], "description": "Basalt's own: with a list as `expert_mode`, what the prompt is read with: the list too, or all experts, so that only the reply is held to the list; the alias's when absent, else `list`"},
            "adaptive_k": {"enum": [0, *range(10, 17), "fast", "faster"], "description": "Basalt's own: how many experts a token of the reply uses in each layer. 0: the model's own number; 10 to 16: as many as it needs, 7 to 10, and in the last third of the layers up to this many; `fast`: 2 to 10; `faster`: 1 to 10, without the light ones, less exact, most of all outside code"},
            "expert_prior": {"type": "string", "enum": ["off", "light", "medium", "strong"], "description": "Basalt's own: how far a token of the reply prefers an expert that a card holds to one of nearly the same weight that the CPU would compute: faster, less exact the stronger; prompts, max thinking, tool calls and JSON are left alone; the alias's when absent"},
            "layer_runs": {"type": "integer", "minimum": 1, "maximum": 4, "description": "Basalt's own, for a model whose file holds some layers several times (Agnes-3.1-Pro: layers 20 to 23, three times): how often they run, prompt and reply. All of them when absent and the alias sets none; more than there are is refused"},
            "missed_q2": {"type": "string", "enum": ["off", "drafts", "all"], "description": "Basalt's own: which tokens may use the 2-bit copy of an expert that no card holds and that weighs little: none, those the drafter guessed, or all (faster, slightly less exact); the alias's when absent, and refused by an engine without the copies"},
            "prompt_mode": {"type": "string", "enum": ["quality", "performance"], "description": "Basalt's own: `performance` reads new prompt parts under about 6,000 tokens faster, with the 2-bit copy of every expert that no card holds; what is read so less exactly stays in the conversation. The alias's when absent, and refused by an engine without the copies"},
            "quality_mode": {"type": "string", "enum": ["quality", "performance"], "description": "Basalt's own: `performance` lets the engine leave out experts that weigh little, sooner those that no card holds, to answer faster; the alias's, then the engine's setting when absent"},
            "thinking_template": {"oneOf": [{"type": "string"}, {"type": "array", "items": {"type": "string"}, "minItems": 2, "maxItems": 8}, _ref("ThinkingTemplate")], "description": "Basalt's own: leads the thinking through a few headings, the second and later ones written at a paragraph's end once a phase has used its share (the model begins the first phase by itself): a name of `/v1/thinking/templates`, a whole template that is not saved, `free` for none, or a list of names: the decision model picks one of them, or none, once for each user message and while the reply already runs (no error and no wait comes of it); also inside `chat_template_kwargs`. The alias's (`defaults.thinking_template`) when absent. The headings are part of `reasoning_content`; the chunks then carry `thinking_steer`, the last one `thinking_template`. An unknown name is a 400; ignored with thinking off"},
            "chat_template": {"type": "string", "description": "Basalt's own, in `/v1/responses` and `/v1/messages` too: the id of a chat template of the Chat templates page (`/v1/chat-templates`) that writes this prompt, or `original`; the alias's when absent"},
            "chat_template_source": {"type": "string", "maxLength": 131072, "description": "Basalt's own: the text of a chat template that is not saved. Only with `console: true`, from the server's own page"},
            "bare": {"type": "boolean", "description": "Basalt's own: a reply without notes, knowledge and the server's tools; the alias's instructions stay. Only with `console: true`, from the server's own page"},
            "working_folder": {"type": "boolean", "description": "Basalt's own: this reply has the tools of the working folder, also when its alias has not (`working_folder_on_request` in `/v1/models`); the alias stays as it is. Only with `console: true`, from the server's own page"},
            "chat": {"type": "string", "description": "Basalt's own: the id of the console's conversation (`/v1/chats`), whose sandbox folder (`/v1/folder/<id>`) the tools of this reply work in. Only with `console: true`, from the server's own page"},
            "max_tool_calls": {"oneOf": [{"type": "integer", "minimum": 1}, {"enum": ["none"]}], "description": "Basalt's own: how often this reply may call the server's own tools; the alias's `defaults.max_tool_calls` when absent, and without that no limit. Only with `console: true`, from the server's own page; ignored else"},
            "remind": {"type": "object", "properties": {"after": {"type": "integer", "minimum": 1}, "every": {"type": "integer", "minimum": 1}, "text": {"type": "string", "maxLength": 4000}}, "description": "Basalt's own: the page's words behind the results of so many rounds of the server's own tools, in a system turn, and again after every so many more. Only with `console: true`, from the server's own page; ignored else"},
            "knowledge": {"type": "array", "items": {"type": "string"}, "description": "Basalt's own, in `/v1/responses` and `/v1/messages` too: the knowledge sources (`/v1/knowledge`) that the model may look things up in while it thinks, instead of the alias's; `[]` for none"},
            "reasoning_budget_tokens": {"type": "integer", "description": "Thinking token limit. Omit to use the server settings. An explicit value of zero or less removes the thinking limit and opts out of the answer reserve."},
            "thinking": {"type": "boolean", "description": "Basalt's own: the thinking switch a request names"},
            "thinking_temperature": {"type": "number", "description": "Basalt's own: the thinking block's sampling"},
            "session_id": {"type": "string", "description": "Basalt's own: the conversation the request continues"},
            "enable_thinking": {"type": "boolean", "description": "llama.cpp's name for `thinking`"}},
            "required": ["messages"], "additionalProperties": True},
        "ChatCompletion": {"type": "object", "properties": {
            "id": {"type": "string"}, "object": {"type": "string"}, "created": {"type": "integer"},
            "model": {"type": "string"},
            "choices": {"type": "array", "items": {"type": "object", "properties": {
                "index": {"type": "integer"},
                "message": {"type": "object", "properties": {
                    "role": {"type": "string"}, "content": {"type": ["string", "null"]},
                    "tool_calls": {"type": "array"}, "reasoning_content": {"type": ["string", "null"]}}},
                "finish_reason": {"type": ["string", "null"]}}}},
            "usage": _ref("Usage")}},
        "ChatChunk": {"type": "object", "properties": {
            "id": {"type": "string"}, "object": {"type": "string"}, "created": {"type": "integer"},
            "model": {"type": "string"},
            "choices": {"type": "array", "items": {"type": "object", "properties": {
                "index": {"type": "integer"},
                "delta": {"type": "object", "properties": {
                    "role": {"type": "string"}, "content": {"type": ["string", "null"]},
                    "tool_calls": {"type": "array"}, "reasoning_content": {"type": ["string", "null"]}}},
                "finish_reason": {"type": ["string", "null"]}}}},
            "usage": _ref("Usage")}},
        "ResponsesContentPart": {"anyOf": [
            {"allOf": [_ref("ContentPart"), without_uuid_images]},
            _ref("ImageUploadPart"), _ref("ImageReferencePart")]},
        "ResponsesInputItem": {"oneOf": [
            {"type": "object", "properties": {"type": {"const": "message"}, "role": {"type": "string"},
                                              "content": {"oneOf": [{"type": "string"},
                                                                    {"type": "array", "items": _ref("ResponsesContentPart")}]}}},
            {"type": "object", "required": ["type"], "properties": {"type": {"const": "reasoning"}, "summary": {"type": "array"},
                                              "content": {"type": "array"}}},
            {"type": "object", "required": ["type"], "properties": {"type": {"const": "function_call"}, "call_id": {"type": "string"},
                                              "name": {"type": "string"}, "arguments": {"type": "string"}}},
            {"type": "object", "required": ["type"], "properties": {
                "type": {"enum": ["function_call_output", "custom_tool_call_output"]}, "call_id": {"type": "string"},
                "output": {"description": "Tool output may include input_image parts with UUIDs.",
                           "anyOf": [{"type": "string"}, _ref("ResponsesContentPart"),
                                     {"type": "array", "items": {"anyOf": [
                                         {"type": "string"}, _ref("ResponsesContentPart")]}}]}}}]},
        "ResponsesRequest": {"type": "object", "properties": {
            "model": {"type": "string"},
            "input": {"oneOf": [{"type": "string"}, {"type": "array", "items": _ref("ResponsesInputItem")}]},
            "instructions": {"oneOf": [{"type": "string"},
                                       {"type": "array", "items": _ref("ResponsesContentPart")}]},
            "stream": {"type": "boolean", "description": "the reply as server-sent events of typed `response.*` events; a reasoning item's thinking rides one channel: `reasoning_summary_text` when `reasoning.summary` asks for a summary, else `reasoning_text`"},
            "stream_options": {"type": "object"},
            "tools": {"type": "array", "items": _ref("Tool")},
            "tool_choice": {"description": "as on Chat Completions"},
            "reasoning": {"type": "object", "properties": {
                "effort": {"description": "the model's effort tiers; `none` leaves thinking off"},
                "summary": {"type": ["string", "null"], "enum": ["auto", "concise", "detailed", "none", None], "description": "`auto`, `concise` or `detailed` sends the thinking only on the summary channel (the item's `summary`, the `response.reasoning_summary_*` events), the raw thinking whatever the level; omitted, `null` or `none` sends it only as `reasoning_text` (the item's `content`, the `response.reasoning_text.*` events)"}}},
            "text": {"type": "object", "properties": {"format": {"type": "object"}}},
            "max_output_tokens": {"type": "integer"},
            "include": {"type": "array", "items": {"type": "string"},
                        "description": "`message.output_text.logprobs` and `reasoning.encrypted_content`"},
            "temperature": {"type": "number"}, "top_p": {"type": "number"}, "top_k": {"type": "integer"},
            "seed": {"type": "integer"},
            "store": {"type": "boolean", "description": "the server keeps nothing: a `store: true` is answered and not retrievable"},
            "parallel_tool_calls": {"type": "boolean"},
            "previous_response_id": {"type": "string", "description": "refused: the server is stateless, send the whole conversation"},
            "background": {"type": "boolean", "description": "refused: use `stream` or wait for the answer"}},
            "required": ["input"], "additionalProperties": True},
        "ResponseObject": {"type": "object", "properties": {
            "id": {"type": "string"}, "object": {"const": "response"}, "created_at": {"type": "integer"},
            "status": {"type": "string", "enum": ["completed", "failed", "in_progress"]},
            "error": {"type": ["object", "null"]}, "incomplete_details": {"type": ["object", "null"]},
            "model": {"type": "string"}, "output": {"type": "array", "items": {"type": "object"}},
            "usage": _ref("Usage"), "store": {"type": "boolean"}}},
        "MessagesBlock": {"oneOf": [
            {"type": "object", "properties": {"type": {"const": "text"}, "text": {"type": "string"}}},
            {"type": "object", "properties": {"type": {"const": "thinking"}, "thinking": {"type": "string"},
                                              "signature": {"type": "string"}}},
            {"type": "object", "properties": {"type": {"const": "tool_use"}, "id": {"type": "string"},
                                              "name": {"type": "string"}, "input": {"type": "object"}}},
            {"type": "object", "properties": {"type": {"const": "tool_result"}, "tool_use_id": {"type": "string"},
                                              "content": {}}}]},
        "MessagesInputBlock": {"anyOf": [
            {"allOf": [_ref("MessagesBlock"), without_uuid_images]}, *uuid_images]},
        "MessagesRequest": {"type": "object", "properties": {
            "model": {"type": "string"},
            "messages": {"type": "array", "items": {"type": "object", "properties": {
                "role": {"type": "string", "enum": ["user", "assistant"]},
                "content": {"oneOf": [{"type": "string"}, {"type": "array", "items": _ref("MessagesInputBlock")}]}}},
                "required": ["role"]},
            "max_tokens": {"type": "integer"},
            "stream": {"type": "boolean", "description": "server-sent events of Anthropic's `message_*` events"},
            "system": {"oneOf": [{"type": "string"}, {"type": "array", "items": {"type": "object"}}]},
            "tools": {"type": "array", "items": {"type": "object"}},
            "tool_choice": {"type": "object", "description": "`disable_parallel_tool_use: true` limits a reply to one tool call, as `parallel_tool_calls: false` does on Chat Completions; both hold only where the reply has a grammar (the `grammar` setting on, or `strict: true`)"},
            "thinking": {"type": "object", "properties": {"type": {"type": "string", "enum": ["enabled", "disabled"]},
                                                          "budget_tokens": {"type": "integer"}}},
            "temperature": {"type": "number"}, "top_p": {"type": "number"}, "top_k": {"type": "integer"},
            "stop_sequences": {"type": "array", "items": {"type": "string"}}},
            "required": ["model", "messages", "max_tokens"], "additionalProperties": True},
        "DecisionQuestion": {"type": "object", "properties": {
            "type": {"type": "string", "enum": ["choice", "score", "noul"]},
            "instructions": {"description": "text, an object or an array"},
            "criteria": {"description": "choice: {option: description or null}, 2 to 255; score: 2 to 10 levels, the lowest first; "
                                        "noul: optional, {\"true\": text, \"false\": text}"}},
            "required": ["type", "instructions"]},
        "DecisionRequest": {"type": "object", "properties": {
            "model": _DECIDER, "decider": _BUILT_IN, "quality_mode": _DECISION_MODE,
            "state": {"description": "what is judged: text, an object, or an array of texts, objects and chat parts (text, pictures and videos as data URLs)"},
            "files": {"type": "array", "items": {"type": "string"}, "description": "pictures and videos as data URLs"},
            "images": {"type": "array", "items": {"type": "string"}},
            "questions": {"type": "object", "additionalProperties": _ref("DecisionQuestion"), "description": "1 to 32, by name"}},
            "required": ["state", "questions"]},
        "BetaDecisionRequest": {"type": "object", "properties": {
            "model": _DECIDER, "decider": _BUILT_IN, "quality_mode": _DECISION_MODE,
            "input": {"type": "array", "items": {"type": "object", "properties": {
                "type": {"type": "string", "enum": ["text", "image"]}, "text": {"type": "string"},
                "data": {"type": "string", "description": "base64"}, "mime_type": {"type": "string"}}, "required": ["type"]}},
            "questions": {"type": "object", "additionalProperties": _ref("DecisionQuestion")}},
            "required": ["input", "questions"]},
        "CountTokensRequest": {"type": "object", "properties": {
            "model": {"type": "string"},
            "messages": {"type": "array", "items": {"type": "object", "properties": {
                "role": {"type": "string", "enum": ["user", "assistant"]},
                "content": {"oneOf": [{"type": "string"}, {"type": "array", "items": _ref("MessagesInputBlock")}]}}},
                "required": ["role"]},
            "system": {"oneOf": [{"type": "string"}, {"type": "array", "items": {"type": "object"}}]},
            "tools": {"type": "array", "items": {"type": "object"}},
            "tool_choice": {"type": "object"},
            "thinking": {"type": "object", "properties": {"type": {"type": "string", "enum": ["enabled", "disabled"]},
                                                          "budget_tokens": {"type": "integer"}}}},
            "required": ["model", "messages"], "additionalProperties": True},
        "CountTokensResponse": {"type": "object", "properties": {"input_tokens": {"type": "integer"}}},
        "MessagesResponse": {"type": "object", "properties": {
            "id": {"type": "string"}, "type": {"const": "message"}, "role": {"const": "assistant"},
            "content": {"type": "array", "items": _ref("MessagesBlock")},
            "stop_reason": {"type": ["string", "null"]},
            "stop_sequence": {"type": ["string", "null"]},
            "usage": {"type": "object", "properties": {"input_tokens": {"type": "integer"},
                                                       "output_tokens": {"type": "integer"},
                                                       "reasoning_wrap_up": _WRAP_UP}}}},
        "Model": {"type": "object", "properties": {
            "id": {"type": "string"}, "object": {"const": "model"}, "created": {"type": "integer"},
            "owned_by": {"type": "string"}, "context_length": {"type": "integer", "description": "how long a conversation with this alias may get; `meta.n_ctx` is what one request may hold, prompt and answer"},
            "working_folder": {"type": "boolean", "description": "the model edits files in a folder of the conversation and gives them to the user, in replies that think"},
            "working_folder_on_request": {"type": "boolean", "description": "it does so for a request that asks for it with `working_folder`"},
            "parent": {"type": "string", "description": "an adapter entry: the id of the model whose engine it runs on"},
            "reasoning": {"type": "object", "properties": {
                "supported_efforts": {"type": "array", "items": {"type": "string"}},
                "default_effort": {"type": ["string", "null"], "description": "the level a request naming no effort gets, one of supported_efforts; null for a model with no effort levels"},
                "levels": {"type": "array", "items": {"type": "string"}, "description": "what an alias's thinking_modes can name on this model, lowest first"},
                "own_modes": {"type": "boolean", "description": "true for an alias with thinking_modes: supported_efforts are all it runs in, `auto` included when it has it"}}}}},
        "ModelList": {"type": "object", "properties": {
            "object": {"const": "list"}, "data": {"type": "array", "items": _ref("Model")},
            "models": {"type": "array", "items": _ref("Model")}}},
        "TokenizeRequest": {"type": "object", "properties": {
            "content": {"type": "string"},
            "parse_special": {"type": "boolean", "description": "special-token text read as its token (the default)"}},
            "required": ["content"]},
        "Tokens": {"type": "object", "properties": {"tokens": {"type": "array", "items": {"type": "integer"}}}},
        "DetokenizeRequest": {"type": "object", "properties": {
            "tokens": {"type": "array", "items": {"type": "integer"}}}, "required": ["tokens"]},
        "NotesEmbedRequest": {"type": "object", "properties": {
            "texts": {"type": "array", "items": {"type": "string"}, "minItems": 1, "maxItems": 16},
            "layer": {"type": "integer", "minimum": 0}, "pool": {"type": "string", "enum": ["last", "mean"]}},
            "required": ["texts"]},
        "KoboldRequest": {"type": "object", "properties": {
            "prompt": {"type": "string"}, "token_count": {"type": "integer"}, "template": {"type": "string"},
            "stop": {"oneOf": [{"type": "string"}, {"type": "array", "items": {"type": "string"}}]}},
            "additionalProperties": True},
        "ControlRequest": {"type": "object", "properties": {
            "model": {"type": "string", "description": "the model the control names; one loaded: any name"}},
            "additionalProperties": True},
        "SteerRequest": {"type": "object", "properties": {
            "previous_response_id": {"type": "string", "description": "the running reply, any of the three APIs; or `session_id`, or a session header: the session's newest"},
            "session_id": {"type": "string"},
            "input": {"description": "a text, or a list of user messages with text", "oneOf": [{"type": "string"}, {"type": "array", "items": {"type": "object"}}]},
            "mode": {"type": "string", "enum": ["instant", "next"], "default": "instant"},
            "cancel": {"type": "string", "description": "in place of `input`: the id of a message that still waits, taken back"}}},
        "ToolParam": {"type": "object", "required": ["name", "type"], "properties": {
            "name": {"type": "string"}, "type": {"type": "string", "enum": ["string", "integer", "number", "boolean"]}, "about": {"type": "string"},
            "required": {"type": "boolean", "default": True}, "choices": {"type": ["array", "null"], "items": {}}}},
        "ServerTool": {"type": "object", "description": "a built-in tool takes enabled and default only", "properties": {
            "enabled": {"type": "boolean"}, "default": {"type": "boolean", "description": "what an alias that says nothing gets"},
            "label": {"type": "string"}, "about": {"type": "string"}, "description": {"type": "string", "description": "what the model reads"},
            "kind": {"type": "string", "enum": ["sandbox", "net", "system"]}, "params": {"type": "array", "items": _ref("ToolParam")},
            "code": {"type": "string", "description": "a function run(...) with the params as keyword arguments"},
            **_LIMITS, "rev": {"type": "integer", "description": "of the entry it was made from; none for a new tool"}}},
        "ToolState": {"type": "object", "properties": {"set": {"type": "object", "additionalProperties": True}, "remove": {"type": "array", "items": {"type": "string"}}, "clear": {"type": "boolean"}}},
        "ChatTemplate": {"type": "object", "required": ["source", "rev"], "properties": {
            "name": {"type": "string", "maxLength": 80}, "about": {"type": "string", "maxLength": 400}, "source": {"type": "string", "maxLength": 131072, "description": "the Jinja text; docs/chat-templates.md"},
            "note": {"type": "string", "maxLength": 200, "description": "what this version changes"}, "rev": {"type": ["integer", "null"], "description": "of the version that was read; null for a new template"}}},
        "ChatTemplateCheck": {"type": "object", "required": ["source"], "properties": {"source": {"type": "string", "maxLength": 131072}}},
        "ChatTemplateRender": {"type": "object", "properties": {
            "source": {"type": "string", "maxLength": 131072}, "id": {"type": "string", "description": "a saved one, or `original`, when there is no `source`"},
            "sample": {"type": "string", "description": "one of `/v1/chat-templates/samples`"}, "request": {"type": "object", "description": "or a conversation: `messages` and `tools` as in `/v1/chat/completions`", "additionalProperties": True},
            "settings": {"type": "object", "properties": {"thinking": {"type": "boolean"}, "effort": {"type": "string"}, "preserve_thinking": {"type": "boolean"}, "add_generation_prompt": {"type": "boolean"}}},
            "server_parts": {"type": "boolean", "description": "with what the server adds: the instructions of `alias`, the notes, its own tools"}, "alias": {"type": "string"}}},
        "ThinkingTemplate": {"type": "object", "required": ["target_tokens", "phases"], "properties": {
            "title": {"type": "string"}, "about": {"type": "string", "description": "when to use it; the decision model reads this when it picks one of several"},
            "target_tokens": {"type": "integer", "description": "the thinking tokens the phases share; no hard limit"},
            "phases": {"type": "array", "minItems": 1, "maxItems": 6, "items": {"type": "object", "required": ["text", "share"], "properties": {
                "text": {"type": "string", "maxLength": 200, "description": "the heading: what to think about; the first phase's is only its name and is not written"},
                "share": {"type": "number", "description": "of target_tokens; the shares add up to 1"}}}},
            "max_defers": {"type": "integer", "default": 3, "description": "how often a heading waits while the model is in the middle of a doubt, a question or a list"},
            "total_cap": {"type": "integer", "default": 16000, "description": "against a thinking that never ends: closed at the next paragraph's end"},
            "cap_grace": {"type": "integer", "default": 1000, "description": "or after this many more tokens"}}},
        "KnowledgeSearch": {"type": "object", "properties": {
            "query": {"type": "string", "maxLength": 500}, "sources": {"type": "array", "items": {"type": "string"}, "description": "ids of `/v1/knowledge`; all of them when absent"},
            "limit": {"type": "integer", "minimum": 1, "maximum": 10, "description": "the setting `knowledge-passages` when absent"}}, "required": ["query"]},
        "ThinkingPick": {"type": "object", "properties": {
            "message": {"type": "string", "description": "or `messages`, as a chat request has them"}, "messages": {"type": "array", "items": {"type": "object"}},
            "templates": {"type": "array", "items": {"type": "string"}, "minItems": 2, "maxItems": 8}, "alias": {"type": "string", "description": "instead of `templates`: one with a list of its own"}}},
        "ToolVersion": {"type": "object", "required": ["rev"], "properties": {"rev": {"type": "integer"}}},
        "ToolTry": {"type": "object", "required": ["kind", "code"], "properties": {
            "name": {"type": "string", "description": "the saved tool whose state it starts with"},
            "kind": {"type": "string", "enum": ["sandbox", "net", "system"]}, "code": {"type": "string"}, "params": {"type": "array", "items": _ref("ToolParam")},
            "args": {"type": "object"}, **_LIMITS}},
        "PauseRequest": {"type": "object", "properties": {
            "unload": {"type": "boolean",
                       "description": "unload loaded models too. Retry if busy while a request runs or waits"}},
            "additionalProperties": False},
        "Health": {"type": "object", "properties": {
            "status": {"type": "string"}, "model": {"type": "string"}, "max_context": {"type": "integer"},
            "images": {"type": "boolean"}, "api_key": {"type": "boolean"}, "loaded": {"type": "boolean"},
            "loading": {"type": "boolean"}, "percent": {"type": ["number", "null"]},
            "progress": {"type": ["number", "null"]}, "message": {"type": ["string", "null"]}}},
    }


def _paths() -> dict:
    image_session = {"type": "string", "pattern": "^[0-9a-f]{64}$"}
    image_session_parameter = {
        "name": "X-Basalt-Image-Session", "in": "header", "required": False, "schema": image_session,
        "description": "Optional, case-insensitive HTTP header. Without an API key, send the image-session token "
                       "returned by an earlier UUID image upload. With an API key, images belong to that key."}
    image_session_headers = {"X-Basalt-Image-Session": {
        "required": False, "schema": image_session,
        "description": "Returned for an unkeyed request containing UUID images. Send this token on later image "
                       "requests to retain the same caller scope; absent on ordinary requests and keyed requests."}}

    def post(tag, op, desc, req, extra=None):
        out = {"tags": [tag], "summary": desc, "operationId": op,
               "requestBody": {"required": True, "content": {"application/json": {"schema": _ref(req)}}},
               "responses": {"200": {"description": "the answer"}, "400": _err(), "401": _err()}}
        if extra:
            out.update(extra)
        return out

    def tool(op, desc, req=None, params=("name",), body="the answer", more=("404",)):
        """An operation of the Tools page (serve/api/tools.py)."""
        where = [{"name": n, "in": "path", "required": True, "schema": {"type": "string"}} for n in params]
        return {"tags": ["Tools"], "summary": desc, "operationId": op, **({"parameters": where} if where else {}),
                **({"requestBody": {"required": True, "content": {"application/json": {"schema": _ref(req)}}}} if req else {}),
                "responses": {"200": {"description": body}, **{code: _err() for code in ("401", *more)}}}

    return {
        "/v1/chat/completions": {"post": post(
            "Chat", "createChatCompletion", "one answer, streamed or not", "ChatRequest",
            {"parameters": [image_session_parameter],
             "responses": {"200": {"description": "the completion, or `text/event-stream` chunks under `stream`",
                                   "headers": image_session_headers,
                                   "content": {"application/json": {"schema": _ref("ChatCompletion")},
                                               "text/event-stream": {"schema": _ref("ChatChunk")}}},
                           "400": _err(), "401": _err()}})},
        "/v1/completions": {"post": post("Chat", "createCompletion", "the raw completion path", "CompletionRequest")},
        "/v1/completions/stream": {"post": {
            "tags": ["Chat"], "summary": "a streaming-input session: the body's lines feed it as it runs",
            "operationId": "createCompletionStream",
            "requestBody": {"required": True, "content": {"application/x-ndjson": {
                "schema": _ref("SessionRequest"),
                "description": "NDJSON: the first line is the request object (SessionRequest); every line after "
                               "is one input chunk, {\"prompt\": text} or {\"prompt_tokens\": [ids]}, optionally "
                               "with \"sampling\" overrides or a \"max_tokens\" cap; each chunk continues the "
                               "session's context. The body's end ends the session's input. Chunked or by "
                               "Content-Length."}}},
            "responses": {"200": {"description": "the session: text/event-stream events (\"chunk\"/\"text\", "
                                                  "\"chunk\"/\"done\", \"done\", keep-alives) by default, or one "
                                                  "JSON object under \"stream\": false",
                                   "content": {"text/event-stream": {"schema": {"type": "string"}},
                                               "application/json": {"schema": {"type": "string"}}}},
                          "400": _err(), "401": _err()}}},
        "/v1/messages": {"post": post("Messages", "createMessage", "one answer, streamed or not", "MessagesRequest",
                                      {"parameters": [image_session_parameter],
                                       "responses": {"200": {"description": "the message, or `text/event-stream` events under `stream`",
                                                             "headers": image_session_headers,
                                                             "content": {"application/json": {"schema": _ref("MessagesResponse")},
                                                                         "text/event-stream": {"schema": {"type": "string"}}}},
                                                     "400": _err(), "401": _err()}})},
        "/v1/messages/count_tokens": {"post": post(
            "Messages", "countTokens", "the prompt's token count", "CountTokensRequest",
            {"parameters": [image_session_parameter],
             "responses": {"200": {"description": "the token count", "headers": image_session_headers,
                                   "content": {"application/json": {"schema": _ref("CountTokensResponse")}}},
                           "400": _err(), "401": _err()}})},
        **{path: {"post": post("Decisions", op, "answers to short questions, read from the probabilities of one token each (404 without a `decisions` block in the config)", req,
                               {"responses": {"200": {"description": "the answers by question; the headers `X-Decision-Model` and `X-Decision-Calibrated` say who decided and "
                                                                     "whether a calibration was applied"}, "400": _err(), "401": _err(), "503": _err()}})}
           for path, op, req in (("/v1/systemone", "decide", "DecisionRequest"), ("/v1beta/decisions", "decideBeta", "BetaDecisionRequest"))},
        "/v1/responses/steer": {"post": post("Responses", "steerResponse", "a message of the user to a running, streamed reply; the stream says what became of it", "SteerRequest",
                                             {"responses": {"200": {"description": "`{type: response.steer.accepted, steer: {id, previous_response_id}, state: thinking|answering|tool|prompt|queued}`"},
                                                            **{code: {"description": f"`{{type: response.steer.failed, steer, error: {{code, message}}}}`: {why}"} for code, why in (
                                                                ("400", "invalid_input, steering_not_supported"), ("404", "response_not_found"),
                                                                ("409", "response_not_found (it is over), already_applied (cancel)"), ("429", "too_many_pending_steers"))}, "401": _err()}})},
        "/v1/responses": {"get": {"tags": ["Responses"], "summary": "the Responses API over a WebSocket: response.create and response.steer in, the stream's events out", "operationId": "connectResponses",
                                  "responses": {"101": {"description": "the connection"}, "401": _err(), "403": _err(), "405": {"description": "no WebSocket handshake"}, "426": _err()}},
                          "post": post("Responses", "createResponse", "one stateless response, streamed or not",
                                       "ResponsesRequest",
                                       {"parameters": [image_session_parameter],
                                        "responses": {"200": {"description": "the response object, or `text/event-stream` events under `stream`",
                                                              "headers": image_session_headers,
                                                              "content": {"application/json": {"schema": _ref("ResponseObject")},
                                                                          "text/event-stream": {"schema": {"type": "string"}}}},
                                                      "400": _err(), "401": _err()}})},
        "/v1/models": {"get": {"tags": ["Models"], "summary": "the loaded models", "operationId": "listModels",
                               "responses": {"200": {"description": "the list",
                                                     "content": {"application/json": {"schema": _ref("ModelList")}}},
                                             "401": _err()}}},
        "/v1/models/{model}": {"get": {"tags": ["Models"], "summary": "one loaded model", "operationId": "getModel",
                                       "parameters": [{"name": "model", "in": "path", "required": True,
                                                       "schema": {"type": "string"}}],
                                       "responses": {"200": {"description": "the model",
                                                             "content": {"application/json": {"schema": _ref("Model")}}},
                                                     "401": _err(), "404": _err()}}},
        "/tokenize": {"post": post("Tokenization", "tokenize", "the model's token ids for a text", "TokenizeRequest",
                                   {"responses": {"200": {"description": "the token ids",
                                                          "content": {"application/json": {"schema": _ref("Tokens")}}},
                                                  "400": _err(), "401": _err()}})},
        "/detokenize": {"post": post("Tokenization", "detokenize", "the text of token ids", "DetokenizeRequest")},
        "/notes/embed": {"post": post("Compat", "notesEmbed", "the vectors the note store keeps for texts "
                                      "(404 without --mini-tools-notes)", "NotesEmbedRequest")},
        "/health": {"get": {"tags": ["Server"], "summary": "the server's health", "operationId": "health",
                            "security": [],
                            "responses": {"200": {"description": "ok, or the load in progress",
                                                  "content": {"application/json": {"schema": _ref("Health")}}},
                                          "503": _err()}}},
        "/metrics": {"get": {"tags": ["Server"], "summary": "the engine's figures, or Prometheus text under `Accept` or `?format=prometheus`",
                             "operationId": "metrics",
                             "parameters": [
                                 {"name": "model", "in": "query", "schema": {"type": "string"}},
                                 {"name": "format", "in": "query", "schema": {"type": "string", "enum": ["prometheus"]}}],
                             "responses": {"200": {"description": "the figures"}, "401": _err(), "404": _err()}}},
        "/props": {"get": {"tags": ["Server"], "summary": "llama.cpp's server properties", "operationId": "props",
                           "responses": {"200": {"description": "the properties"}, "404": _err(), "503": _err()}}},
        "/slots": {"get": {"tags": ["Server"], "summary": "the request slots' rows", "operationId": "slots",
                           "responses": {"200": {"description": "the rows"}}}},
        "/status": {"get": {"tags": ["Server"], "summary": "the newest request's state and rate", "operationId": "status",
                            "responses": {"200": {"description": "the state"}, "401": _err()}}},
        "/v1/status": {"get": {"tags": ["Server"], "summary": "the loaded models, queue and engine status",
                               "operationId": "v1Status",
                               "responses": {"200": {"description": "the status"}, "401": _err()}}},
        "/v1/load": {"post": post("Control", "loadModel", "load a model ahead of a request", "ControlRequest")},
        "/v1/unload": {"post": post("Control", "unloadModel", "unload a model", "ControlRequest")},
        "/sleep": {"post": post("Control", "sleep", "put the server or a model to sleep", "ControlRequest")},
        "/wake": {"post": post("Control", "wake", "wake the server or a model", "ControlRequest")},
        "/pause": {"post": post("Control", "pause", "pause the server: new requests are refused with 503 and "
                                                    "Retry-After until POST /wake", "PauseRequest",
                                {"requestBody": {"required": False,
                                                 "content": {"application/json": {"schema": _ref("PauseRequest")}}}})},
        "/v1/vram": {"post": post("Control", "setVramReserve", "resize the VRAM reserve", "ControlRequest")},
        "/v1/trace": {"post": post("Control", "traceDump", "write the flight recorder's dump", "ControlRequest")},
        "/v1/cache/clear": {"post": post("Control", "clearCache", "empty the conversation cache", "ControlRequest")},
        "/v1/answer_now": {"post": post("Control", "answerNow", "end a running reply's thinking and answer",
                                        "ControlRequest")},
        "/v1/thinking/templates": {"get": tool("listThinkingTemplates", "the thinking templates, which aliases use them and what came of them since the start", params=(), more=(), body="{templates, broken, handover, supported}")},
        "/v1/thinking/templates/{name}": {
            "put": tool("saveThinkingTemplate", "make or change one; running replies keep what they began with", "ThinkingTemplate", body="the template", more=("400",)),
            "delete": tool("deleteThinkingTemplate", "delete one that no alias uses", body="{deleted}", more=("404", "409"))},
        "/v1/chat-templates": {"get": tool("listChatTemplates", "the chat templates made here, and the model's original", params=(), more=(), body="{family, supported, original, templates, broken}")},
        "/v1/chat-templates/{id}": {
            "get": tool("getChatTemplate", "one with its text and its versions", params=("id",), body="the template"),
            "put": tool("saveChatTemplate", "save a new version, or a new template", "ChatTemplate", params=("id",), body="{template}", more=("400", "409")),
            "delete": tool("deleteChatTemplate", "delete one that no alias uses", params=("id",), body="{deleted}", more=("404", "409"))},
        "/v1/chat-templates/{id}/versions/{rev}": {"get": tool("getChatTemplateVersion", "an older version", params=("id", "rev"), body="{rev, at, sha, note, source}")},
        "/v1/chat-templates/check": {"post": tool("checkChatTemplate", "whether a template can be used, what breaks if not, and hints", "ChatTemplateCheck", params=(), body="{ok, error, checks, hints}", more=("400",))},
        "/v1/chat-templates/render": {"post": tool("renderChatTemplate", "the prompt that a template makes, its parts and its tokens; nothing is generated", "ChatTemplateRender", params=(), body="{prompt, segments, tokens, count, versus_original}", more=("400",))},
        "/v1/chat-templates/words": {"get": tool("chatTemplateWords", "what a template can be written with", params=(), more=(), body="{variables, settings, filters, tests, functions, statements, markers, snippets}")},
        "/v1/chat-templates/samples": {"get": tool("chatTemplateSamples", "conversations to try a template on", params=(), more=(), body="[{id, title, about, request, settings}]")},
        "/v1/chat-templates/docs": {"get": tool("chatTemplateDocs", "how to write a template", params=(), more=(), body="{markdown}")},
        "/v1/thinking/pick": {"post": tool("pickThinkingTemplate", "which of several templates the decision model would pick for a message, without a reply", "ThinkingPick", params=(),
                                           body="{name, p, probabilities, ms, model, why, sure}", more=("400", "503"))},
        "/v1/knowledge/search": {"post": tool("searchKnowledge", "the passages of the knowledge sources that fit a query", "KnowledgeSearch", (), "{passages: [{id, source, source_name, title, heading, text, link, at, score}], ms, how, reranked, rerank_ms}", ("400", "404"))},
        "/v1/knowledge/passage": {"get": {**tool("knowledgePassage", "one passage, with the ids of those beside it on its page", params=(), body="{id, source, title, heading, text, link, at, before, after, around?}", more=("400", "404")), "parameters": [
            {"name": "id", "in": "query", "required": True, "schema": {"type": "string"}},
            {"name": "around", "in": "query", "schema": {"type": "integer", "minimum": 0, "maximum": 5, "default": 0}}]}},
        "/v1/tools": {"get": tool("listTools", "the server's own internal_ tools, built in and made here", params=(), more=(), body="{available, tools, limits, system}")},
        "/v1/tools/{name}": {
            "put": tool("saveTool", "switch a built-in tool, or make or change one", "ServerTool", body="{tool}", more=("400", "409")),
            "delete": tool("deleteTool", "delete a tool made here; its versions stay for a restore", body="{deleted, rev}", more=("400", "404"))},
        "/v1/tools/{name}/history": {"get": tool("toolHistory", "the kept versions of a tool, the newest first", body="{versions}")},
        "/v1/tools/{name}/restore": {"post": tool("restoreTool", "bring a version back as a new one", "ToolVersion", body="{tool}", more=("400", "404"))},
        "/v1/tools/{name}/state": {"get": {**tool("toolState", "what a tool keeps between runs; the name shared: what all tools share", body="{entries, bytes, max_bytes}")},
                                   "put": tool("setToolState", "change or clear it", "ToolState", body="{entries, bytes, max_bytes}", more=("400", "404"))},
        "/v1/tools/try": {"post": tool("tryTool", "run a tool's code that is not saved", "ToolTry", (), "{ok, result, stdout, error, line, ms}", ("400",))},
        "/v1/tools/runs": {"get": {**tool("toolRuns", "the last runs since the start, the newest first", params=(), body="{runs}", more=("400",)), "parameters": [
            {"name": "name", "in": "query", "schema": {"type": "string"}},
            {"name": "limit", "in": "query", "schema": {"type": "integer", "minimum": 1, "maximum": 200, "default": 50}}]}},
        "/api/v1/generate": {"post": post("Compat", "koboldGenerate", "llama.cpp's generate", "KoboldRequest")},
        "/api/extra/generate/stream": {"post": post(
            "Compat", "koboldGenerateStream", "llama.cpp's streamed generate", "KoboldRequest")},
        "/api/extra/tokencount": {"post": post("Compat", "koboldTokenCount", "the token count of a text",
                                               "KoboldRequest")},
        "/apply-template": {"post": post("Compat", "applyTemplate", "render the chat template without generating",
                                         "ChatRequest")},
    }


def spec(version: str | None = None) -> dict:
    """The document. `version` is the engine's build when the server knows one, else None."""
    return {
        "openapi": OPENAPI,
        "info": {"title": "Basalt", "version": version or "0",
                 "summary": "a local inference engine for NVIDIA Blackwell: one OpenAI-shaped server, three APIs",
                 "license": {"name": "MIT"}},
        "servers": [{"url": "./"}],   # the document's own place: a proxy prefix keeps every API call under it
        "security": [{"bearerAuth": []}, {"apiKey": []}],
        "tags": [{"name": t} for t in ("Chat", "Messages", "Responses", "Decisions", "Models", "Tokenization", "Server",
                                       "Control", "Tools", "Compat")],
        "paths": _paths(),
        "components": {"schemas": _schemas(), "securitySchemes": {
            "bearerAuth": {"type": "http", "scheme": "bearer", "description": "`--api-key KEY`"},
            "apiKey": {"type": "apiKey", "in": "header", "name": "x-api-key", "description": "`--api-key KEY`"}}},
    }


_DOCS = """<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>Basalt API — {title}</title>
{head}
</head>
<body>
<div id="{dom}"></div>
{tail}
</body>
</html>
"""


def docs_page(kind: str) -> str:
    """The /docs and /redoc pages: the UI from a CDN, the spec by a relative URL."""
    spec_url = f'location.pathname.endsWith("{kind}/") ? "../openapi.json" : "openapi.json"'
    if kind == "/docs":
        return _DOCS.format(
            title="Swagger UI",
            head='<link rel="stylesheet" href="https://unpkg.com/swagger-ui-dist@5.36.0/swagger-ui.css" '
                 'integrity="sha384-z/AtSaOHGn5MJ5auAHXUypohywlIWLBZo1jeGmhdpVIbCnFhxAH92cwdV41oyINc" '
                 'crossorigin="anonymous">',
            dom="swagger",
            tail='<script src="https://unpkg.com/swagger-ui-dist@5.36.0/swagger-ui-bundle.js" '
                 'integrity="sha384-fUpRgC19yPykTqzdrUbdAg8NTiu16NEKf9U12J+IJWCg8/1mEI8f2+PEIz60Wyd+" '
                 'crossorigin="anonymous"></script>\n'
                 f'<script>SwaggerUIBundle({{url: {spec_url}, dom_id: "#swagger"}});</script>')
    return _DOCS.format(
        title="ReDoc",
        head="",
        dom="redoc",
        tail='<script src="https://unpkg.com/redoc@2.5.4/bundles/redoc.standalone.js" '
             'integrity="sha384-w447zOpYfw/1Tv/5AK9NfHTlQIqE3RVR6KY62jCyy9zNDgO64cMwGGP1Fj0zJVf5" '
             'crossorigin="anonymous"></script>\n'
             f'<script>Redoc.init({spec_url}, {{scrollingLimit: 600}}, document.getElementById("redoc"));</script>')
