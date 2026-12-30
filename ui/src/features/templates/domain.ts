/** What the server says about chat templates (/v1/chat-templates), and what follows from it. No React here. */
export type Level = "ok" | "warn" | "stop"
export interface Row { id: string; name: string; about: string; sha: string; rev: number; updated: number; base_sha: string; status: Level | "unchecked"; used_by: string[]; /** Made for the family of models that runs now. */ fits: boolean }
/** `supported`: false for a model whose prompt is not made by a template. */
export interface TemplatesData { family: string; supported?: boolean; original: { source: string; sha: string; lines: number }; templates: Row[]; broken?: { id: string; error: string }[] }
export interface Version { rev: number; at: number; sha: string; note?: string }
export interface Whole extends Row { source: string; versions: Version[] }
export interface Fault { line: number | null; column: number | null; message: string }
export interface Check { id: string; level: Level; title: string; detail: string; line: number | null; sample: string | null; expected: string | null; got: string | null }
/** Lines and columns begin with 1 and count code points; an end is the first place behind it. */
export type Spot = [line: number, column: number]
export interface Hint { line: number; column: number; end_line: number; end_column: number; message: string; fix: { label: string; insert: string; from: Spot; to: Spot } | null }
export interface Checked { ok: boolean; error: Fault | null; checks: Check[]; hints: Hint[] }

export const PART = { system: "System", user: "User", assistant: "Assistant", thinking: "Thinking", tool_call: "Tool call", tool_result: "Tool result", tools: "Tools", generation: "Where the reply begins", marker: "Marker", other: "Other text" } as const
export type PartKind = keyof typeof PART
/** Offsets count code points. `line`: of the template. */
export interface Segment { from: number; to: number; kind: PartKind; message: number | null; line: number | null }
export interface Tok { text: string; id: number; special: boolean }
export interface Rendered { prompt: string; segments: Segment[]; tokens: Tok[]; count: number; versus_original: { same: boolean; first: number | null; count: number } }
export interface Settings { thinking: boolean; effort?: string; preserve_thinking?: boolean; add_generation_prompt?: boolean }
export interface Asked { messages: Record<string, unknown>[]; tools?: unknown[] }
export interface Sample { id: string; title: string; about: string; request: Asked; settings: Partial<Settings> }

export interface Word { name: string; type?: string; doc: string; example?: string; insert?: string; fields?: Word[] }
export const GROUPS = ["variables", "settings", "filters", "tests", "functions", "statements", "markers", "snippets"] as const
export type Words = Record<(typeof GROUPS)[number], Word[]>
export const NO_WORDS: Words = { variables: [], settings: [], filters: [], tests: [], functions: [], statements: [], markers: [], snippets: [] }

export const ORIGINAL = "original", NEW = "new"
export const link = (id = ""): string => `/templates${id && `/${encodeURIComponent(id)}`}`

/** Names that the addresses of the server and of the page have for themselves. */
const KEPT = [ORIGINAL, NEW, "check", "render", "words", "samples", "docs"]
/** The most that the server takes. */
export const MOST = { name: 80, about: 400, source: 131_072 }
/** The id that a name gives, free among those that are there. */
export function idFrom(name: string, taken: readonly string[]): string {
  const id = name.normalize("NFD").replace(/\p{M}/gu, "").replace(/đ/gi, "d").toLowerCase().replace(/[^a-z0-9]+/g, "-").slice(0, 36).replace(/^-+|-+$/g, "") || "template", all = [...taken, ...KEPT]
  if (!all.includes(id)) return id
  for (let n = 2; ; n++) if (!all.includes(`${id}-${n}`)) return `${id}-${n}`
}

const WORST: Record<Level, number> = { stop: 0, warn: 1, ok: 2 }
/** Those that stop first, then the warnings; else as the server has them. */
export const inOrder = (checks: readonly Check[]): Check[] => [...checks].sort((a, b) => WORST[a.level] - WORST[b.level])
export function statusOf(c: Checked): Level { return c.error || c.checks.some((x) => x.level === "stop") ? "stop" : c.checks.some((x) => x.level === "warn") ? "warn" : "ok" }
export const STATUS: Record<Row["status"], { word: string; tone: "ok" | "warn" | "err" | "neutral" }> = { ok: { word: "Passes", tone: "ok" }, warn: { word: "Warnings", tone: "warn" }, stop: { word: "Cannot be used", tone: "err" }, unchecked: { word: "Not checked", tone: "neutral" } }
/** Why an alias cannot take it; "" when it can. */
export const whyNot = (t: Pick<Row, "fits" | "status">): string => (!t.fits ? "It was made for another family of models." : t.status === "stop" ? "A check stops it. Checks, in the Template studio, says how to repair it." : t.status === "unchecked" ? "It was not checked yet: open it in the Template studio." : "")

/** Where a line and column of the server's stand in a text of the page's. Past the end of a line it is its end. */
export function offsetOf(text: string, line: number, column: number): number {
  let from = 0
  for (let n = 1; n < line; n++) { const at = text.indexOf("\n", from); if (at < 0) return text.length; from = at + 1 }
  const end = text.indexOf("\n", from), of = text.slice(from, end < 0 ? text.length : end)
  return from + [...of].slice(0, Math.max(0, column - 1)).join("").length
}
export const lineOf = (text: string, pos: number): number => { let n = 1; for (let at = text.indexOf("\n"); at >= 0 && at < pos; at = text.indexOf("\n", at + 1)) n++; return n }

/** The settings as a request of the chat names them. */
export const asRequest = (s: Partial<Settings>): Record<string, unknown> => {
  const kwargs = { ...(s.preserve_thinking === undefined ? {} : { preserve_thinking: s.preserve_thinking }) }
  return { ...(s.thinking === false ? { reasoning_effort: "none" } : s.effort ? { reasoning_effort: s.effort } : {}), ...(Object.keys(kwargs).length ? { chat_template_kwargs: kwargs } : {}) }
}
/** A conversation that was typed as JSON: the object, a list of messages alone, or what is wrong with it. */
export function readAsked(json: string): { asked: Asked } | { wrong: string } {
  let got: unknown
  try { got = JSON.parse(json) } catch (e) { return { wrong: `This is not JSON: ${e instanceof Error ? e.message : String(e)}` } }
  const all = (Array.isArray(got) ? { messages: got } : got) as Partial<Asked> | null
  if (!all || typeof all !== "object" || !Array.isArray(all.messages)) return { wrong: "It needs a list named messages." }
  const bad = all.messages.findIndex((m) => !m || typeof m !== "object" || typeof m.role !== "string")
  if (bad >= 0) return { wrong: `Message ${bad + 1} needs a role: system, user, assistant or tool.` }
  if (all.tools !== undefined && !Array.isArray(all.tools)) return { wrong: "tools must be a list." }
  return { asked: { messages: all.messages, ...(all.tools?.length ? { tools: all.tools } : {}) } }
}
/** Messages of a chat as a request has them: nothing that belongs to the page, no pictures. */
export function askedFrom(messages: readonly { role: string; content?: unknown; reasoning_content?: string; tool_calls?: { id: string; type?: string; function: { name: string; arguments: unknown } }[]; tool_call_id?: string }[]): Asked {
  return { messages: messages.map((m) => ({ role: m.role, content: typeof m.content === "string" ? m.content : "", ...(m.reasoning_content ? { reasoning_content: m.reasoning_content } : {}), ...(m.tool_calls?.length ? { tool_calls: m.tool_calls.map((c) => ({ id: c.id, type: "function", function: c.function })) } : {}), ...(m.tool_call_id ? { tool_call_id: m.tool_call_id } : {}) })) }
}
