/** Chat templates on a made-up server, for the development page and the tests: it keeps them, finds a few faults and builds a prompt the way the one template here does. The real one runs Jinja (serve/chat_templates.py). */
import { ORIGINAL, type Asked, type Check, type Checked, type Rendered, type Row, type Sample, type Segment, type Settings, type Version, type Whole, type Word, type Words } from "../src/features/templates/domain"
import { lineOf } from "../src/features/templates/domain"
import { read } from "../src/features/templates/jinja"

export const SOURCE = String.raw`{%- set ns = namespace(last=messages|length - 1, system='') %}
{%- macro text(content) %}
    {%- if content is string %}
        {{- content }}
    {%- elif content is iterable %}
        {%- for item in content %}
            {%- if item.type == 'image_url' %}
                {{- '<|vision_start|><|image_pad|><|vision_end|>' }}
            {%- else %}
                {{- item.text }}
            {%- endif %}
        {%- endfor %}
    {%- endif %}
{%- endmacro %}
{%- if messages[0].role == 'system' %}
    {%- set ns.system = text(messages[0].content)|trim %}
{%- endif %}
{%- if enable_thinking is not defined or enable_thinking %}
    {%- set effort = 'Think carefully and check each step.' if reasoning_effort != 'low' else 'Keep the thinking short.' %}
{%- endif %}
{%- if tools or ns.system or effort %}
    {{- '<|im_start|>system\n' }}
    {%- if effort %}
        {{- effort + '\n\n' }}
    {%- endif %}
    {%- if tools %}
        {{- '# Tools\n\n<tools>' }}
        {%- for tool in tools %}
            {{- '\n' + tool|tojson }}
        {%- endfor %}
        {{- '\n</tools>\n\n' }}
    {%- endif %}
    {{- ns.system + '<|im_end|>\n' }}
{%- endif %}
{%- for message in messages %}
    {%- if message.role == 'user' or (message.role == 'system' and not loop.first) %}
        {{- '<|im_start|>' + message.role + '\n' + text(message.content)|trim + '<|im_end|>\n' }}
    {%- elif message.role == 'assistant' %}
        {{- '<|im_start|>assistant\n<think>\n' + message.reasoning_content|default('')|trim + '\n</think>\n\n' }}
        {{- text(message.content)|trim }}
        {%- for tool_call in message.tool_calls or [] %}
            {{- '\n<tool_call>\n<function=' + tool_call.function.name + '>\n' }}
            {%- for name, value in tool_call.function.arguments|items %}
                {{- '<parameter=' + name + '>\n' }}{{ value if value is string else value|tojson }}{{ '\n</parameter>\n' }}
            {%- endfor %}
            {{- '</function>\n</tool_call>' }}
        {%- endfor %}
        {{- '<|im_end|>\n' }}
    {%- elif message.role == 'tool' %}
        {{- '<|im_start|>user\n<tool_response>\n' + text(message.content) + '\n</tool_response><|im_end|>\n' }}
    {%- endif %}
{%- endfor %}
{%- if add_generation_prompt %}
    {{- '<|im_start|>assistant\n<think>\n' }}
    {%- if enable_thinking is defined and not enable_thinking %}
        {{- '\n</think>\n\n' }}
    {%- endif %}
{%- endif %}
`
const TOOL = { type: "function", function: { name: "get_weather", description: "The weather of a city, now.", parameters: { type: "object", properties: { city: { type: "string" }, days: { type: "integer" } }, required: ["city"] } } }
const call = (id: string, city: string) => ({ id, type: "function", function: { name: "get_weather", arguments: { city, days: 2 } } })
export const SAMPLES: Sample[] = [
  { id: "plain", title: "Plain chat", about: "One question.", request: { messages: [{ role: "user", content: "Why is the sky blue?" }] }, settings: { thinking: true } },
  { id: "system", title: "System message", about: "Instructions before the question.", request: { messages: [{ role: "system", content: "Answer in one sentence." }, { role: "user", content: "Why is the sky blue?" }] }, settings: { thinking: true } },
  { id: "turns", title: "Several turns with thinking", about: "The thinking of an earlier turn is there.", request: { messages: [{ role: "user", content: "Name a prime above 100." }, { role: "assistant", reasoning_content: "101 has no small divisor.", content: "101." }, { role: "user", content: "And the next one?" }] }, settings: { thinking: true } },
  { id: "tool", title: "One tool", about: "A tool that the model may call.", request: { messages: [{ role: "user", content: "How warm is it in Huế?" }], tools: [TOOL] }, settings: { thinking: true } },
  { id: "calls", title: "Several calls in a turn", about: "Two calls and their results.", request: { messages: [{ role: "user", content: "Compare Huế and Oslo." }, { role: "assistant", reasoning_content: "I ask for both.", content: "", tool_calls: [call("a", "Huế"), call("b", "Oslo")] }, { role: "tool", tool_call_id: "a", content: "31 °C" }, { role: "tool", tool_call_id: "b", content: "4 °C" }], tools: [TOOL] }, settings: { thinking: true } },
  { id: "off", title: "Thinking off", about: "The thinking is closed before the reply begins.", request: { messages: [{ role: "user", content: "Say hello." }] }, settings: { thinking: false } },
  { id: "emoji", title: "Vietnamese and emoji", about: "Signs of several bytes.", request: { messages: [{ role: "user", content: "Trời hôm nay đẹp quá 😀🌤️, đi đâu chơi?" }] }, settings: { thinking: true } },
]
const w = (name: string, doc: string, more: Partial<Word> = {}): Word => ({ name, doc, ...more })
const FUNCTION = [w("name", "The name of the tool.", { type: "string" }), w("arguments", "What the model filled in.", { type: "object", example: "tool_call.function.arguments|items" })]
export const WORDS: Words = {
  variables: [
    w("messages", "The conversation, oldest first.", { type: "list of messages", example: "{%- for message in messages %}", fields: [w("role", "Who speaks: system, user, assistant or tool.", { type: "string" }), w("content", "What was said.", { type: "string or list" }), w("reasoning_content", "The thinking of an earlier reply.", { type: "string" }), w("tool_calls", "The calls of an assistant's turn.", { type: "list of calls", fields: [w("id", "Names the call.", { type: "string" }), w("function", "What is called.", { type: "object", fields: FUNCTION })] })] }),
    w("tools", "The tools of the request.", { type: "list of tools", fields: [w("type", "Always function.", { type: "string" }), w("function", "The tool itself.", { type: "object", fields: [w("name", "Its name.", { type: "string" }), w("description", "What it does.", { type: "string" }), w("parameters", "Its arguments as a JSON schema.", { type: "object" })] })] }),
    w("loop", "Where a loop stands.", { type: "object", fields: [w("index0", "The round, from 0.", { type: "number" }), w("first", "True in the first round.", { type: "boolean" }), w("last", "True in the last round.", { type: "boolean" })] }),
  ],
  settings: [w("add_generation_prompt", "True when the reply is to begin.", { type: "boolean" }), w("enable_thinking", "False: answer without thinking.", { type: "boolean" }), w("reasoning_effort", "How long to think.", { type: "string", example: "reasoning_effort == 'low'" }), w("preserve_thinking", "Keep the thinking of earlier turns.", { type: "boolean" })],
  filters: [w("trim", "Takes the space at both ends away.", { example: "content|trim" }), w("tojson", "Writes a value as JSON.", { example: "tool|tojson" }), w("default", "Another value when there is none.", { insert: "default(${value})" }), w("items", "The names and values of an object."), w("length", "How many there are.")],
  tests: [w("defined", "It was passed in."), w("string", "It is a text."), w("mapping", "It is an object."), w("none", "It is empty.")],
  functions: [w("raise_exception", "Stops with a message.", { insert: "raise_exception('${why}')" }), w("namespace", "Keeps values that a loop may change.", { insert: "namespace(${name}=${value})" }), w("range", "Numbers in a row.")],
  statements: [w("if", "Only when it is true.", { insert: "if ${condition}" }), w("elif", "Else, when this is true.", { insert: "elif ${condition}" }), w("else", "In all other cases."), w("for", "Once for each item.", { insert: "for ${item} in ${list}" }), w("set", "Gives a value a name.", { insert: "set ${name} = ${value}" }), w("macro", "A piece to use again.", { insert: "macro ${name}(${arguments})" })],
  markers: [w("<|im_start|>", "A turn begins."), w("<|im_end|>", "A turn is over."), w("<think>", "The thinking begins."), w("</think>", "The thinking is over."), w("<tool_call>", "A call begins."), w("</tool_call>", "A call is over."), w("<|vision_start|>", "A picture begins."), w("<|image_pad|>", "Where a picture stands."), w("<|vision_end|>", "A picture is over.")],
  snippets: [w("loop over messages", "Every message, by who speaks.", { insert: "{%- for message in messages %}\n    {%- if message.role == '${user}' %}\n        ${}\n    {%- endif %}\n{%- endfor %}" }), w("a turn", "One turn with its marks.", { insert: "{{- '<|im_start|>' + ${message.role} + '\\n' + ${message.content} + '<|im_end|>\\n' }}" })],
}
const DOCS = "# Chat templates\n\nA template turns a conversation into the one text that the model reads.\n\n## What comes in\n\nThe conversation is in `messages`, the tools are in `tools`. A message has a `role` and a `content`.\n\n```jinja\n{%- for message in messages %}\n{{- message.role }}\n{%- endfor %}\n```\n\n## The markers\n\n`<|im_start|>` and `<|im_end|>` stand around each turn. They are single tokens: with one letter changed they are only text.\n\n## The thinking\n\nThe reply begins behind `<think>` and one line end (`thinking_opens`). A template without that line end renders, but the next turn no longer begins with the last one (`next_turn`), so long chats are read again.\n\n## Length\n\n`length` compares the prompt with the original's.\n\n## An example: shorter words for the effort\n\nThis is a whole template.\n\n```jinja template\n" + SOURCE.replace("Think carefully and check each step.", "Think it through.") + "```\n"

const check = (id: string, title: string, over: Partial<Check> = {}): Check => ({ id, level: "ok", title, detail: "", line: null, sample: null, expected: null, got: null, ...over })
/** Two faults that the real checks find too, an unknown field and a block that was not closed. */
export function checked(source: string): Checked {
  const r = read(source), at = (pos: number): [number, number] => { const l = lineOf(source, pos); return [l, pos - (source.lastIndexOf("\n", pos - 1) + 1) + 1] }
  const open = r.blocks.find((b) => !b.close), stray = r.stray[0], hints: Checked["hints"] = []
  if (open || stray) {
    const [line, column] = at((open?.open ?? stray).from)
    if (open) { const [l, c] = at(source.length); hints.push({ line, column, end_line: line, end_column: column + (open.open.to - open.open.from), message: `This ${open.open.word} is never closed.`, fix: { label: `Close it at the end`, insert: `{%- end${open.open.word} %}`, from: [l, c], to: [l, c] } }) }
    return { ok: false, error: { line, column, message: open ? `Unexpected end of template. The innermost block that needs to be closed is '${open.open.word}'.` : `Encountered unknown tag '${stray.word}'.` }, checks: [], hints }
  }
  for (const m of source.matchAll(/\.reasoning\b(?!_)/g)) { const [line, column] = at(m.index + 1); hints.push({ line, column, end_line: line, end_column: column + 9, message: "A message has no field reasoning. The thinking is in reasoning_content.", fix: { label: "Use reasoning_content", insert: "reasoning_content", from: [line, column], to: [line, column + 9] } }) }
  const opens = source.lastIndexOf("assistant\\n<think>"), good = source.startsWith("assistant\\n<think>\\n'", opens), line = opens < 0 ? null : lineOf(source, opens), long = source.length > SOURCE.length * 1.3
  const checks = [
    check("compiles", "It can be read"), check("samples", "Every example gives a prompt"),
    good ? check("next_turn", "The next turn begins with the last one") : check("next_turn", "The next turn begins with the last one", { level: "stop", detail: "Long chats are read again from the start with every message, so each reply waits longer.", line, sample: "turns", expected: "<|im_start|>assistant\n<think>\n101 has no small divisor.", got: "<|im_start|>assistant\n<think>101 has no small divisor." }),
    good ? check("thinking_opens", "The thinking opens as the server expects") : check("thinking_opens", "The thinking opens as the server expects", { level: "stop", detail: "The first words of the thinking are taken for the answer.", line, sample: "plain", expected: "<think>\n", got: "<think>" }),
    check("calls", "A tool call is read back as it was written"),
    long ? check("length", "It is not much longer than the original", { level: "warn", detail: "Every request reads some 40 tokens more." }) : check("length", "It is not much longer than the original"),
  ]
  return { ok: !checks.some((c) => c.level === "stop"), error: null, checks, hints }
}

const size = (s: string) => Math.max(1, Math.round([...s].length / 4))
export function rendered(source: string, asked: Asked, settings: Partial<Settings>, alias?: string): Rendered {
  let prompt = ""
  const segments: Segment[] = [], lineAt = (part: string) => { const at = source.indexOf(part); return at < 0 ? null : lineOf(source, at) }, length = (s: string) => [...s].length
  const put = (kind: Segment["kind"], message: number | null, part: string, text: string) => { if (!text) return; const from = length(prompt); prompt += text; segments.push({ from, to: length(prompt), kind, message, line: lineAt(part) }) }
  const turn = (kind: Segment["kind"], n: number | null, role: string, part: string, inside: () => void) => { put("marker", n, part, "<|im_start|>"); put(kind, n, part, `${role}\n`); inside(); put("marker", n, part, "<|im_end|>"); put(kind, n, part, "\n") }
  const messages = asked.messages as { role: string; content?: unknown; reasoning_content?: string; tool_calls?: { function: { name: string; arguments: Record<string, unknown> } }[] }[], words = (c: unknown) => (typeof c === "string" ? c : Array.isArray(c) ? c.map((x) => x.text ?? "<|vision_start|><|image_pad|><|vision_end|>").join("") : "").trim()
  const effort = settings.thinking === false ? "" : (settings.effort === "low" ? /else '([^']+)'/ : /effort = '([^']+)'/).exec(source)?.[1] ?? "", first = messages[0]?.role === "system" ? 0 : null
  if (effort || first !== null || asked.tools || alias) turn("system", first, "system", "<|im_start|>system", () => {
    if (effort) put("system", first, "effort + ", `${effort}\n\n`)
    if (asked.tools) { put("tools", first, "# Tools", "# Tools\n\n<tools>"); for (const t of asked.tools) put("tools", first, "tool|tojson", `\n${JSON.stringify(t)}`); put("tools", first, "</tools>", "\n</tools>\n\n") }
    if (alias) put("system", null, "ns.system + ", `These are the instructions of ${alias}.\n`)
    if (first !== null) put("system", 0, "ns.system + ", words(messages[0].content))
  })
  const opens = /assistant\\n(<think>(?:\\n)?)'/.exec(source.slice(source.indexOf("message.role == 'assistant'")))?.[1].replaceAll("\\n", "\n") ?? "<think>\n"
  messages.forEach((m, n) => {
    if (n === first) return
    if (m.role === "tool") return turn("tool_result", n, "user", "<tool_response>", () => put("tool_result", n, "<tool_response>", `<tool_response>\n${words(m.content)}\n</tool_response>`))
    if (m.role !== "assistant") return turn(m.role as "user", n, m.role, "'<|im_start|>' + message.role", () => put(m.role as "user", n, "'<|im_start|>' + message.role", words(m.content)))
    turn("assistant", n, "assistant", "message.reasoning_content", () => {
      put("marker", n, "message.reasoning_content", "<think>"); put("thinking", n, "message.reasoning_content", `\n${m.reasoning_content ?? ""}\n`); put("marker", n, "message.reasoning_content", "</think>"); put("assistant", n, "text(message.content)|trim }}", `\n\n${words(m.content)}`)
      for (const c of m.tool_calls ?? []) { const args = typeof c.function.arguments === "string" ? JSON.parse(c.function.arguments) as object : c.function.arguments; put("tool_call", n, "<tool_call>", `\n<tool_call>\n<function=${c.function.name}>\n${Object.entries(args).map(([k, v]) => `<parameter=${k}>\n${typeof v === "string" ? v : JSON.stringify(v)}\n</parameter>\n`).join("")}</function>\n</tool_call>`) }
    })
  })
  if (settings.add_generation_prompt !== false) put("generation", null, "{%- if add_generation_prompt %}", `<|im_start|>assistant\n${opens}${settings.thinking === false ? "\n</think>\n\n" : ""}`)
  const tokens = (prompt.match(/<\|\w+\|>|<\/?think>|<\/?tool_call>|\s?[\p{L}\p{N}]{1,6}|\s|[^\s\p{L}\p{N}]/gu) ?? []).map((text) => ({ text, id: [...text].reduce((n, c) => (n * 31 + c.codePointAt(0)!) % 151_000, 7), special: /^<.+>$/.test(text) }))
  const versus = source === SOURCE ? { same: true, first: null, count: tokens.length } : (() => { const o = rendered(SOURCE, asked, settings, alias), a = [...o.prompt], b = [...prompt], at = a.findIndex((c, i) => c !== b[i]); return { same: o.prompt === prompt, first: o.prompt === prompt ? null : at < 0 ? a.length : at, count: o.count } })()
  return { prompt, segments, tokens, count: tokens.length, versus_original: versus }
}

const now = () => Date.now() / 1000, sha = (s: string) => size(s).toString(16).padStart(8, "0")
interface Kept { row: Omit<Row, "used_by" | "status">; versions: (Version & { source: string })[] }
export interface Answer { status: number; body: unknown }
export function templatesServer(uses: () => { name: string; defaults?: Record<string, unknown> }[] = () => []) {
  const all = new Map<string, Kept>()
  const source = (k: Kept) => k.versions[0].source, usedBy = (id: string) => uses().filter((a) => a.defaults?.chat_template === id).map((a) => a.name)
  const status = (s: string): Row["status"] => { const c = checked(s); return c.error || c.checks.some((x) => x.level === "stop") ? "stop" : c.checks.some((x) => x.level === "warn") ? "warn" : "ok" }
  const row = (k: Kept): Row => ({ ...k.row, status: status(source(k)), used_by: usedBy(k.row.id) })
  const save = (id: string, b: { name: string; about: string; source: string; note?: string }, at = now()) => {
    const was = all.get(id), rev = (was?.row.rev ?? 0) + 1
    all.set(id, { row: { id, name: b.name, about: b.about, sha: sha(b.source), rev, updated: at, base_sha: sha(SOURCE), fits: was?.row.fits ?? true }, versions: [{ rev, at, sha: sha(b.source), note: b.note, source: b.source }, ...(was?.versions ?? [])] })
    return row(all.get(id)!)
  }
  save("short-effort", { name: "Shorter words for the effort", about: "Says in four words what the original says in seven.", source: SOURCE }, now() - 90_000)
  save("short-effort", { name: "Shorter words for the effort", about: "Says in four words what the original says in seven.", source: SOURCE.replace("Think carefully and check each step.", "Think it through first."), note: "Shorter" }, now() - 7200)
  save("no-line-end", { name: "Without the line end", about: "", source: SOURCE.replaceAll("<think>\\n'", "<think>'") }, now() - 3600)
  const error = (status: number, message: string, more: object = {}): Answer => ({ status, body: { error: { message, ...more } } })
  return {
    all, save, row: (id: string) => row(all.get(id)!), use: usedBy, source: (id: string) => (id === ORIGINAL ? SOURCE : source(all.get(id)!)),
    answer(method: string, path: string, b: any = {}): Answer {
      const [id = "", versions, rev] = path.replace(/^\/v1\/chat-templates\/?/, "").split("/").map(decodeURIComponent), k = all.get(id), ok = (body: unknown): Answer => ({ status: 200, body })
      if (!id) return ok({ family: "qwen3.8", supported: true, original: { source: SOURCE, sha: sha(SOURCE), lines: SOURCE.trimEnd().split("\n").length }, templates: [...all.values()].map(row), broken: [] })
      if (id === "words") return ok(WORDS)
      if (id === "samples") return ok(SAMPLES)
      if (id === "docs") return ok({ markdown: DOCS })
      if (id === "check") return ok(checked(b.source))
      if (id === "render") {
        const s = b.source ?? this.source(b.id), c = checked(s), sample = SAMPLES.find((x) => x.id === b.sample)
        return c.error ? error(400, c.error.message, { line: c.error.line, column: c.error.column }) : ok(rendered(s, b.request ?? sample!.request, { ...sample?.settings, ...b.settings }, b.server_parts ? b.alias : undefined))
      }
      if (method === "PUT") {
        if ((k?.row.rev ?? null) !== (b.rev ?? null)) return { status: 409, body: { error: { message: "it was saved somewhere else in the meantime" }, template: k ? row(k) : null } }
        const c = checked(b.source)
        if (k && usedBy(id).length && !c.ok) return { status: 409, body: { error: { message: "an alias uses it, and a check stops this text" }, checks: c.checks } }
        return ok({ template: save(id, b) })
      }
      if (!k) return error(404, "no such template")
      if (method === "DELETE") { if (usedBy(id).length) return { status: 409, body: { error: { message: "an alias uses it" }, used_by: usedBy(id) } }; all.delete(id); return ok({ deleted: true }) }
      if (versions) { const v = k.versions.find((x) => x.rev === Number(rev)); return v ? ok(v) : error(404, "no such version") }
      const whole: Whole = { ...row(k), source: source(k), versions: k.versions.map(({ source: _, ...v }) => v) }
      return ok(whole)
    },
  }
}

/** The pieces of a reply to a question; with a tool the model calls it. */
export function replyTo(body: { messages: { content: unknown }[]; tools?: unknown[]; chat_template?: string; chat_template_source?: string }): object[] {
  const own = !!body.chat_template_source || (!!body.chat_template && body.chat_template !== ORIGINAL), out: object[] = [], delta = (d: object, finish: string | null = null) => out.push({ choices: [{ delta: d, finish_reason: finish }] })
  const thought = own ? "Short light is scattered more, so blue." : "The question is about scattering. Short waves are scattered far more than long ones by the molecules of the air. So blue light comes from every side, and the sky looks blue.", answer = "Air scatters blue light more than red light, so blue reaches you from every part of the sky."
  for (const t of thought.match(/.{1,12}/g)!) delta({ reasoning_content: t })
  if (body.tools?.length) delta({ tool_calls: [{ index: 0, id: "call_1", function: { name: "get_weather", arguments: '{"city": "Huế"}' } }] })
  else for (const t of answer.match(/.{1,12}/g)!) delta({ content: t })
  delta({}, body.tools?.length ? "tool_calls" : "stop")
  out.push({ choices: [], usage: { prompt_tokens: own ? 31 : 48, completion_tokens: size(thought + answer), completion_tokens_details: { reasoning_tokens: size(thought) } }, timings: { predicted_per_second: own ? 41.2 : 40.4 } })
  return out
}
