# Chat templates

A chat template turns a conversation into the one text that the model reads. It is a small program in Jinja. The model comes with one, the original. On the console's Chat templates page (under Prompting) you can write your own, look at the text it makes, and give it to an alias. The original always stays.

A template changes what the model reads, not what it has learned. The model was trained on the form of the original, so change the words freely and the markers never.

## A first look

This conversation, with thinking on:

```json
{"messages": [
  {"role": "system", "content": "You answer in one short sentence."},
  {"role": "user", "content": "Why is the sky blue?"}
]}
```

becomes this text with the original:

```text
<|im_start|>system
Reasoning effort is set to xhigh. Please think carefully through the task, validate key assumptions, consider plausible alternatives, and prioritize correctness, consistency, and clarity in the final answer.

You answer in one short sentence.<|im_end|>
<|im_start|>user
Why is the sky blue?<|im_end|>
<|im_start|>assistant
<think>
```

The model goes on writing from there: its thinking, `</think>`, its answer, and `<|im_end|>`, where the server stops.

## The order of a prompt

```text
+--------------------------------------------------------------+
| system turn                                                  |
|   how to think                         from the setting      |
|   the server's own part                put in by the server  |
|     rules of its tools, the alias's instructions, notes      |
|   the tools                            one in each line      |
|   how to write a call                  from the template     |
|   the system messages in front         from the request      |
+--------------------------------------------------------------+
| user turn                                                    |
| assistant turn: thinking, answer, calls                      |
| user turn with the results of the calls                      |
| assistant turn ...                                           |
| system turn in between                 when one was sent     |
+--------------------------------------------------------------+
| opening of the reply                   the model goes on     |
+--------------------------------------------------------------+
```

What changes least stands first. The server keeps what it has read, and reads a new prompt only from the first place where it differs. So a date or a random word at the top makes every message slow.

You write everything here but the server's own part. The server puts it before your tools. The preview shows it with *as the server sends it*.

## What the template is given

| Name | What it is |
|---|---|
| `messages` | The conversation, a list of messages, oldest first. |
| `tools` | The tools that the model may call. Nothing when there are none. |
| `add_generation_prompt` | True when the model is to answer now. |
| `enable_thinking` | False when thinking is off. Else it is not there at all. |
| `reasoning_effort` | `low`, `medium` or `xhigh`. Not there when the request names no level. The level high of the page comes as `xhigh`. |
| `preserve_thinking` | False when the thinking of older replies is to be left out. Mostly not there. |
| `add_vision_id` | Known to the original, never set by this server. |

A setting that is not there is *undefined*. Ask before you use it: `enable_thinking is defined and enable_thinking is false`, or give it a value: `reasoning_effort|default('xhigh')`.

A message has these fields:

| Field | What it is |
|---|---|
| `role` | `system`, `user`, `assistant` or `tool`. |
| `content` | A text. With a picture or a video it is a list of parts, each with a `type`: `text` (with a field `text`), `image` or `video`. It can be empty or none. |
| `reasoning_content` | The thinking of an older reply. Not there when it had none. |
| `tool_calls` | The calls of an older reply. Each has `function.name` and `function.arguments`, an object. |

A real example, as the template is given it:

```json
{"messages": [
  {"role": "user", "content": "Do I need an umbrella in Hue today?"},
  {"role": "assistant", "content": "", "reasoning_content": "I ask for the weather.",
   "tool_calls": [{"function": {"name": "get_weather", "arguments": {"city": "Hue"}}}]},
  {"role": "tool", "content": "{\"rain\": true}"}
 ],
 "tools": [{"type": "function", "function": {"name": "get_weather", "description": "The weather of a city now.",
   "parameters": {"type": "object", "properties": {"city": {"type": "string"}}, "required": ["city"]}}}],
 "add_generation_prompt": true}
```

## Jinja in five minutes

`{{ x }}` writes a value. `{% ... %}` does something and writes nothing. `{# ... #}` is a comment.

```jinja
{%- for message in messages %}
    {%- if message.role == 'user' %}
        {{- '<|im_start|>user\n' + message.content + '<|im_end|>\n' }}
    {%- endif %}
{%- endfor %}
```

- `loop` tells where a loop is: `loop.first`, `loop.last`, `loop.index0`, `loop.previtem`, `loop.nextitem`.
- A value that you `set` inside a loop is lost when the loop ends. Keep it in a `namespace`: `{%- set ns = namespace(found=false) %}`, then `{%- set ns.found = true %}`.
- `trim` takes the white space off both ends: `x|trim`.
- `tojson` writes an object as JSON: `x|tojson`. Without it you get Python's form, with single quotes.
- `default` gives a value to a thing that is not there: `x|default('low')`.
- `raise_exception` refuses a conversation: `raise_exception('why')`. The client gets your words as an error.
- `range`, `dict`, `cycler`, `joiner` and `lipsum` are there too. A prompt hardly needs them.

The list in the editor has every word with its explanation. A template cannot read files, load other templates or reach the network.

### White space

White space counts. One line break more, and the text is not the one that the model knows.

- Write a `-` at the opening of every tag, `{{-` and `{%-`. It takes away all white space before the tag, so you can indent as you like.
- Write the line breaks that you want as `\n` inside a text: `'<|im_end|>\n'`.
- Without the `-`, a line break behind `}}` goes into the prompt. The editor marks such a place.

## The markers

Markers are single tokens. The model learned what each means; nothing can stand in their place.

- `<|im_start|>` opens a turn. The role and a line break follow.
- `<|im_end|>` closes a turn. A line break follows. The server stops a reply here.
- `<think>` and `</think>` stand around the thinking. The server cuts the reply in two there.
- `<tool_call>` and `</tool_call>` stand around a call. The server looks for a call there.
- `<tool_response>` and `</tool_response>` stand around the result of a tool.
- `<|vision_start|>`, `<|image_pad|>` and `<|vision_end|>` together are a picture. The server puts the picture in the place of the middle one.
- `<|vision_start|>`, `<|video_pad|>` and `<|vision_end|>` are a video.

A marker with one wrong letter is only a row of letters to the model. When a user types a marker in a message, the server sees to it that it stays plain text. You need not do anything for it.

## Thinking

- The opening of a reply is `<|im_start|>assistant\n<think>\n`. With thinking off it is `<|im_start|>assistant\n<think>\n\n</think>\n\n`: an empty thinking that is over already.
- An older reply is written `<think>\n`, its thinking, `\n</think>\n\n`, its answer.
- The levels are only sentences at the top of the system turn. You can write them as you like.

## Tools

- Tell the model each tool with its name, what it does, and its arguments. `tool|tojson` does all of it.
- Begin the system turn with the tools, behind the sentence on thinking, and give each tool a line of its own. Then the server finds the place for its own part.
- Show an example of a call. The model writes its calls just so, and the server reads only this form:

```text
<tool_call>
<function=get_weather>
<parameter=city>
Hue
</parameter>
</function>
</tool_call>
```

- A text among the arguments stands as it is. Everything else is written with `tojson`.
- The results stand in a turn of the user, each in `<tool_response>`. Results that follow each other share one turn.

## Why the next prompt must begin with the last one

The server keeps what it has read of a chat. When the next prompt begins with the last prompt and the reply, word for word, it reads only what is new.

```text
prompt 1   [system][user 1][assistant: <think>\n
reply 1                                         thinking </think> answer <|im_end|>
prompt 2   [system][user 1][assistant: <think>\n thinking </think> answer <|im_end|>\n][user 2][assistant: ...
           `---------------------- read already ---------------------------------'
```

So write an old reply just as the model wrote it: the same line breaks, the thinking in its place, the calls in the same form. A chat in which the model uses tools is read again at every step when this is wrong.

## The checks

The checks run while you write. A **stop** means that no alias can use the template. A **warning** means that it works, at a price. The original passes them all.

When a template fails in a chat all the same, the server writes this chat with the original. The reply comes as ever, and the row of the alias says what went wrong. After a template took too long, it rests for ten minutes.

### Check `compiles`

Jinja can read the text.

To mend it: go to the line. Mostly an `endif` or a `%}` is missing.

### Check `samples`

It writes every sample conversation.

To mend it: open the sample. Ask `is defined` before you use a field that can be missing.

### Check `odd-input`

It writes odd conversations: no text, two replies in a row, a result in two parts.

To mend it: allow for `content` that is none or a list.

### Check `settings`

It takes every thinking level, thinking off, and old thinking kept or left out.

To mend it: do not refuse a level. Give an unknown one your longest text.

### Check `repeatable`

The same chat gives the same text each time.

To mend it: take out `random` and `lipsum`.

### Check `content`

Every word of the messages is there, in order.

To mend it: change nothing in `content` but `trim`.

### Check `markers`

It uses no marker that the model does not know.

To mend it: look for a typing error.

### Check `turns`

Each turn is opened with a role and closed.

To mend it: write `'<|im_start|>' + role + '\n'` and `'<|im_end|>\n'` around each.

### Check `generation`

The reply is opened as the server expects.

To mend it: copy the last block of the original.

### Check `thinking`

The thinking of an older reply stands between its marks.

To mend it: write `'<think>\n' + thinking + '\n</think>\n\n'`.

### Check `next-turn`

The next prompt begins with the last one and the reply.

To mend it: compare "expected" and "got". Often it is one line break.

### Check `old-thinking`

Warning: the thinking of older replies is left out.

To mend it: nothing, if you mean it. See the third example.

### Check `private-calls`

A reply in which the server ran its own tools comes back word for word.

To mend it: write `reasoning_content` as it is. Do not shorten or test its words.

### Check `tools`

The name and the arguments of each tool are told. A warning when the descriptions are missing.

To mend it: use `tojson` on the tool.

### Check `taught-form`

The example of a call is one that the server can read.

To mend it: copy the form under Tools above.

### Check `calls`

Older calls can be read back with the same arguments.

To mend it: `tojson` for all arguments that are no text.

### Check `results`

A tool's result is written as the server writes its own.

To mend it: copy the block for `tool` of the original.

### Check `late-system`

A system message in the middle stays there, as a turn of its own.

To mend it: collect only the system messages in front.

### Check `steering`

A message of the user has the form that the server puts into a running reply.

To mend it: write `'<|im_start|>user\n' + content + '<|im_end|>\n'` and nothing more.

### Check `pictures`

Each picture has its three markers.

To mend it: write them for each part of the type `image`.

### Check `plain-text`

A marker that a user types stays text.

To mend it: take nothing out of `content` that could join letters to a marker.

### Check `effort`

Warning: two thinking levels make the same text.

To mend it: give each level a sentence of its own.

### Check `own-part`

Warning: the server finds no place for its own part, so it goes in front of your text.

To mend it: begin the system turn with the tools, one in each line.

### Check `length`

Warning: the prompts are much longer than the original's.

To mend it: say it shorter.

### Check `limits`

A long chat is written in good time.

To mend it: look for a loop inside a loop.

## Example 1: other words for the thinking levels

You find that the model thinks too long at the middle level, where the original says nothing at all.

1. Open the original on the Chat templates page, choose *Make a copy*, and call it `short-effort`.
2. Find the sentence for the level `low`:

```jinja
    {%- elif resolved_reasoning_effort == 'low' %}
        {%- set reasoning_instructions = 'Reasoning effort is set to low. Keep your thinking brief and focused, moving directly to the conclusion without unnecessary elaboration.' %}
```

3. Put these lines in its place:

```jinja
    {%- elif resolved_reasoning_effort == 'medium' %}
        {%- set reasoning_instructions = 'Reasoning effort is set to medium. Think only about what is unclear, and check the result once.' %}
    {%- elif resolved_reasoning_effort == 'low' %}
        {%- set reasoning_instructions = 'Reasoning effort is set to low. Think in one or two sentences, then answer.' %}
```

4. In the preview, set the level to medium. Your sentence stands at the top. At the level high nothing has changed.
5. All checks are green. Save it, and compare it with the original on a few real questions at the level medium.

## Example 2: tools told in a shorter way

The original spends about 190 tokens on how to call a tool. You want less.

1. Find the head of the tools:

```jinja
    {{- "# Tools\n\nYou have access to the following functions:\n\n<tools>" }}
```

2. Put a shorter one in its place:

```jinja
    {{- "# Tools\n\n<tools>" }}
```

3. Find the text behind the tools:

```jinja
    {{- '\n\nIf you choose to call a function ONLY reply in the following format with NO suffix:\n\n<tool_call>\n<function=example_function_name>\n<parameter=example_parameter_1>\nvalue_1\n</parameter>\n<parameter=example_parameter_2>\nThis is the value for the second parameter\nthat can span\nmultiple lines\n</parameter>\n</function>\n</tool_call>\n\n<IMPORTANT>\nReminder:\n- Function calls MUST follow the specified format: an inner <function=...></function> block must be nested within <tool_call></tool_call> XML tags\n- Required parameters MUST be specified\n- You may provide optional reasoning for your function call in natural language BEFORE the function call, but NOT after\n- If there is no function call available, answer the question like normal with your current knowledge and do not tell the user about function calls\n</IMPORTANT>' }}
```

4. Put this in its place. The example of a call must stay whole:

```jinja
    {{- '\n\nTo call a tool, end your reply with this and nothing behind it:\n\n<tool_call>\n<function=tool_name>\n<parameter=argument_name>\nvalue, on as many lines as it needs\n</parameter>\n</function>\n</tool_call>' }}
```

5. The checks `tools`, `taught-form` and `own-part` stay green, and `length` tells what you saved.
6. A green check says that the server can read such calls. It does not say that the model makes good ones. Try it on the tasks that you use tools for, before an alias gets it.

## Example 3: old thinking kept or dropped

The original keeps the thinking of all older replies. The model knows then why it said what it said, and nothing is read twice. In a very long chat you may want the room.

1. Find the condition:

```jinja
        {%- if preserve_thinking is undefined or preserve_thinking is true or loop.index0 > ns.last_query_index %}
```

2. Leave out its first part:

```jinja
        {%- if preserve_thinking is true or loop.index0 > ns.last_query_index %}
```

3. Open the sample *Several turns with thinking*. The older replies have no thinking now. Open *Several calls in one turn*: there it still stands, because the model is in the middle of its work. That is what `loop.index0 > ns.last_query_index` is for. Keep it, or the server reads the chat again at every step.
4. The check `old-thinking` warns: the last reply is read again at every message, since its thinking goes away. That is the price. The template can be used.

To keep the thinking again, go back to the original.

## A whole template, small

It does all that the original does here in half the lines, and passes the checks. Take it to learn from, or to begin with.

```jinja template
{#- The text of a message; a picture or a video becomes its marker. #}
{%- macro text(content) %}
    {%- if content is string %}
        {{- content }}
    {%- else %}
        {%- for part in content or [] %}
            {%- if part.type == 'image' %}
                {{- '<|vision_start|><|image_pad|><|vision_end|>' }}
            {%- elif part.type == 'video' %}
                {{- '<|vision_start|><|video_pad|><|vision_end|>' }}
            {%- else %}
                {{- part.text }}
            {%- endif %}
        {%- endfor %}
    {%- endif %}
{%- endmacro %}

{#- 1. Collect: the system messages in front, and where the last question stands. #}
{%- set top = namespace(count=0, text='', question=-1) %}
{%- for message in messages %}
    {%- if message.role == 'system' and loop.index0 == top.count %}
        {%- set top.count = top.count + 1 %}
        {%- set top.text = (top.text + '\n' + text(message.content))|trim %}
    {%- elif message.role == 'user' %}
        {%- set top.question = loop.index0 %}
    {%- endif %}
{%- endfor %}
{%- set effort = '' %}
{%- if enable_thinking is undefined or enable_thinking %}
    {%- set effort = {'low': 'Think briefly.', 'medium': 'Think as long as the task needs.'}.get(reasoning_effort|default('xhigh'), 'Think carefully and check your result.') %}
{%- endif %}

{#- 2. The system turn: how to think, the tools, the instructions. #}
{%- if effort or tools or top.text %}
    {{- '<|im_start|>system\n' }}
    {{- effort }}
    {%- if tools %}
        {{- '\n\n' if effort }}
        {{- '# Tools\n\n<tools>' }}
        {%- for tool in tools %}
            {{- '\n' }}
            {{- tool.function | tojson }}
        {%- endfor %}
        {{- '\n</tools>\n\nTo call a tool, end your reply with this and nothing behind it:\n\n<tool_call>\n<function=tool_name>\n<parameter=argument_name>\nvalue, on as many lines as it needs\n</parameter>\n</function>\n</tool_call>' }}
    {%- endif %}
    {%- if top.text %}
        {{- '\n\n' if effort or tools }}
        {{- top.text }}
    {%- endif %}
    {{- '<|im_end|>\n' }}
{%- endif %}

{#- 3. The conversation. #}
{%- for message in messages[top.count:] %}
    {%- set content = text(message.content)|trim %}
    {%- if message.role == 'assistant' %}
        {{- '<|im_start|>assistant\n' }}
        {%- if preserve_thinking is undefined or preserve_thinking or loop.index0 + top.count > top.question %}
            {{- '<think>\n' + message.reasoning_content|default('')|trim + '\n</think>\n\n' }}
        {%- endif %}
        {{- content }}
        {%- for call in message.tool_calls|default([]) %}
            {{- '\n' if not loop.first else '\n\n' if content }}
            {{- '<tool_call>\n<function=' + call.function.name + '>\n' }}
            {%- for name, value in call.function.arguments|items %}
                {{- '<parameter=' + name + '>\n' }}
                {{- value if value is string else value | tojson }}
                {{- '\n</parameter>\n' }}
            {%- endfor %}
            {{- '</function>\n</tool_call>' }}
        {%- endfor %}
        {{- '<|im_end|>\n' }}
    {%- elif message.role == 'tool' %}
        {{- '<|im_start|>user' if loop.first or loop.previtem.role != 'tool' }}
        {{- '\n<tool_response>\n' + content + '\n</tool_response>' }}
        {{- '<|im_end|>\n' if loop.last or loop.nextitem.role != 'tool' }}
    {%- else %}
        {{- '<|im_start|>' + message.role + '\n' + content + '<|im_end|>\n' }}
    {%- endif %}
{%- endfor %}

{#- 4. The opening of the reply. #}
{%- if add_generation_prompt %}
    {{- '<|im_start|>assistant\n' }}
    {{- '<think>\n\n</think>\n\n' if enable_thinking is defined and not enable_thinking else '<think>\n' }}
{%- endif %}
```

## Compare before you use it

1. Look at the preview first. It shows the first place where your text and the original's differ, and the number of tokens of both.
2. Use *Try* with a question of your own. The original and your template answer it with the same seed and the same temperature.
3. Take at least five questions, and also a chat with tools if you use tools. One better answer says little: with another seed the original may have written it too.
4. Look at the length of the thinking as well as at the answer.

A single request can name a template too: `"chat_template": "short-effort"`, or `"original"`.

## Go back

- **An alias**: choose the original in its settings. The next message uses it.
- **A template**: open its versions, look at an older one, and save it again. The last 100 versions are kept.
- Each version has a note. Write down what you changed and why.
- A template that an alias uses cannot be deleted, and a text with a stop cannot be saved over it. Save it under another name until it is right.

After a change, the first message of each chat with this alias is slow once: its prompt is new from the first changed word on.
