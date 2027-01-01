/**
 * The request monitor's data as the page shows it: states in words, token counts under either API's names, the
 * conversation read out of a request body (whole or cut short) and the match of a running request to its slot.
 */
import type { MetricsRequest, MonitorRequestRecord, MonitorToolCall, MonitorToolDef, PrivateStep, Session, SessionsResponse, SlotRow, Who, Origin } from "@/api/types"
import type { Tone } from "@/components/ui/badge"
import { ledName, type Led } from "@/features/thinking/domain"
import type { RanIn } from "@/features/thinking/modes"
import { finder } from "@/lib/find"
import { aliasName, duration, fixed, int, isNum, percent } from "@/lib/format"

/** One record of /api/monitor; the text fields come with the detail only. */
export type Rec = MonitorRequestRecord & {
  id: string
  path: string
  model: string
  state: string
  started_at: number
  /** The first words of the question; empty for pictures alone, absent from older servers. */
  asked?: string
  /** The server's own work: the dream, the curator, the writer of facts. */
  background?: boolean
  /** Absent from older servers, as `task`: whose work a background request is, and `tail`: the last words of a running one. */
  kind?: string
  task?: string
  tail?: string
  /** Seconds until the answer itself began, after the thinking; and the engine's own account, once it is over. */
  wrote_s?: number | null
  engine?: MetricsRequest | null
  stream?: boolean
  response_format?: string | null
  error?: { message?: string } | null
  first_token_s?: number | null
  input?: string
  output?: string
  reasoning?: string
  response?: string
  input_truncated?: boolean
  output_truncated?: boolean
  reasoning_truncated?: boolean
  response_truncated?: boolean
  tool_calls_truncated?: boolean
  tools?: MonitorToolDef[]
  tool_calls?: MonitorToolCall[]
  /** The tools that the engine ran inside the thinking. */
  steps?: PrivateStep[]
  /** The conversation it belongs to. */
  session?: string
  /** The client that sent it; absent from older servers. */
  who?: Who
  from?: Origin | null
}

export type Kind = "chat" | "completion" | "background" | "decision"
export const KINDS: Record<Kind, { one: string; many: string; about: string }> = {
  chat: { one: "Chat", many: "Chats", about: "Messages with roles, from chats and agents." }, completion: { one: "Completion", many: "Completions", about: "Plain text that the model goes on with." },
  background: { one: "Background", many: "Background work", about: "The server's own jobs: notes, learning texts." }, decision: { one: "Decision", many: "Decisions", about: "One pick among given answers." },
}
export const kindOf = (r: Pick<Rec, "kind" | "background">): Kind => (r.kind && r.kind in KINDS ? (r.kind as Kind) : r.background ? "background" : "chat")

/** What came since, put behind what is there. An older server's whole record (it has the request in it) stands for itself. */
export const readOn = (had: Rec, more: Rec): Rec => (more.input !== undefined ? more
  : { ...had, ...more, output: (had.output ?? "") + (more.output ?? ""), reasoning: (had.reasoning ?? "") + (more.reasoning ?? ""), steps: [...done(had.steps), ...(more.steps ?? [])] })
/** The private calls that change no more: over, and found in the text. */
export const done = (steps: PrivateStep[] = []): PrivateStep[] => { const open = steps.findIndex((s) => s.ms === null || s.to === null); return open < 0 ? steps : steps.slice(0, open) }

/* ---------- a decision ---------- */

export interface Question { id: string; ask: string; type: string; yes?: string; no?: string; /** The probability of yes. */ noul?: number; answer: string }
const isRec = (v: unknown): v is Record<string, unknown> => !!v && typeof v === "object" && !Array.isArray(v)
const words = (v: unknown): string => (typeof v === "string" ? v : v === undefined || v === null ? "" : JSON.stringify(v, null, 2))

/** What a decision was asked about, its questions and their answers; null when the request cannot be read. */
export function decision(d: Pick<Rec, "input" | "response">): { about: string; questions: Question[] } | null {
  let req: unknown, res: unknown
  try { req = JSON.parse(d.input ?? "") } catch { req = parsePartial(d.input ?? "") }
  try { res = JSON.parse(d.response ?? "") } catch { /* not there yet */ }
  if (!isRec(req) || !isRec(req.questions)) return null
  const answers = isRec(res) && isRec(res.answers) ? res.answers : {}
  const about = req.state !== undefined ? words(req.state) : (Array.isArray(req.input) ? req.input : []).map((b) => (isRec(b) && typeof b.text === "string" ? b.text : "[image]")).join("\n")
  return { about, questions: Object.entries(req.questions).map(([id, v]) => {
    const q = isRec(v) ? v : {}, a = answers[id], c = isRec(q.criteria) ? q.criteria : {}, p = isRec(a) && isNum(a.noul) ? a.noul : undefined
    return { id, ask: words(q.instructions), type: words(q.type), yes: words(c.true) || undefined, no: words(c.false) || undefined, noul: p, answer: p === undefined ? words(a) : "" }
  }) }
}

export const isLive = (r: Pick<Rec, "state">) => r.state === "queued" || r.state === "generating"

/* ---------- counts ---------- */

type Num = number | null | undefined
interface Usage {
  total_input_tokens?: Num; cached_tokens?: Num
  prompt_tokens?: Num; input_tokens?: Num; completion_tokens?: Num; output_tokens?: Num; cache_read_input_tokens?: Num
  prompt_tokens_details?: { cached_tokens?: Num } | null; input_tokens_details?: { cached_tokens?: Num } | null
  completion_tokens_details?: { reasoning_tokens?: Num } | null; output_tokens_details?: { reasoning_tokens?: Num } | null
}
interface Timings { cache_n?: Num; predicted_per_second?: Num; prompt_ms?: Num; generated?: Num; decode_ms?: Num }

export function counts(r: Rec) {
  const u = (r.usage ?? {}) as Usage, t = (r.timings ?? {}) as Timings
  const cached: number = t.cache_n || u.prompt_tokens_details?.cached_tokens || u.input_tokens_details?.cached_tokens || u.cache_read_input_tokens || u.cached_tokens || 0
  // Anthropic's input_tokens leaves out the cached part
  const prompt = u.prompt_tokens ?? u.total_input_tokens ?? (isNum(u.input_tokens) ? u.input_tokens + (u.cache_read_input_tokens ?? 0) : null)
  return {
    prompt,
    cached,
    out: u.completion_tokens ?? u.output_tokens ?? null,
    thinking: u.completion_tokens_details?.reasoning_tokens ?? u.output_tokens_details?.reasoning_tokens ?? null,
    rate: t.predicted_per_second ?? (isNum(t.generated) && t.decode_ms ? t.generated / (t.decode_ms / 1000) : null),
    read: isNum(t.prompt_ms) ? t.prompt_ms / 1000 : null,
  }
}

export const took = (r: Rec, now: number): number => r.wallclock_s ?? Math.max(0, now - r.started_at)

const TIME = new Intl.DateTimeFormat("en-GB", { hour: "numeric", minute: "numeric", second: "numeric", hour12: false }), SHORT = new Intl.DateTimeFormat("en-GB", { hour: "2-digit", minute: "2-digit", hour12: false })
const DAY = new Intl.DateTimeFormat("en-GB", { day: "numeric", month: "short" })
/** A request's start as a time of day, with the date when it was not today. */
export function when(epoch: number, seconds = true): string {
  const d = new Date(epoch * 1000)
  const time = (seconds ? TIME : SHORT).format(d)
  return d.toDateString() === new Date().toDateString() ? time : `${DAY.format(d)}, ${time}`
}

/* ---------- what the engine adds while a request runs, and how it ended ---------- */

/** The monitor and the engine stamp a request's start separately, a few tens of milliseconds apart. */
const near = (a: unknown, b: number) => (isNum(a) && Math.abs(a - b) < 1 ? Math.abs(a - b) : Infinity)
const closest = <T,>(rows: T[], gap: (x: T) => number): T | undefined =>
  rows.reduce<[T | undefined, number]>((best, x) => (gap(x) < best[1] ? [x, gap(x)] : best), [undefined, Infinity])[0]

export const slotOf = (r: Rec, slots: SlotRow[] = []): SlotRow | undefined =>
  isLive(r) ? closest(slots, (s) => (s.model === r.model && s.path === r.path ? near(s.started, r.started_at) : Infinity)) : undefined

/** The engine's record of a finished request, kept with it (an older server: looked up among its last ones): it has the finish reason, which a streamed reply does not keep. */
export const endedOf = (r: Rec, ended: MetricsRequest[] = []): MetricsRequest | undefined => {
  if (isLive(r)) return undefined
  if (r.engine) return r.engine
  const out = counts(r).out
  return closest(ended, (e) => (e.model === r.model && e.path === r.path && (out === null || e.output_tokens === out) ? near(e.time, r.started_at) : Infinity))
}

const FINISH: Record<string, { word: string; tone: Tone }> = {
  stop: { word: "Finished", tone: "neutral" }, end_turn: { word: "Finished", tone: "neutral" }, completed: { word: "Finished", tone: "neutral" },
  length: { word: "Hit the limit", tone: "warn" }, max_tokens: { word: "Hit the limit", tone: "warn" }, incomplete: { word: "Hit the limit", tone: "warn" },
  tool_calls: { word: "Tool call", tone: "neutral" }, tool_use: { word: "Tool call", tone: "neutral" },
  cancel: { word: "Cancelled", tone: "neutral" }, cancelled: { word: "Cancelled", tone: "neutral" }, error: { word: "Failed", tone: "err" },
}

/** The finish reason from the engine's record, or else from a reply that was sent as one body. */
export function finishOf(r: Rec, ended?: MetricsRequest): { word: string; tone: Tone } | null {
  let reason: unknown = ended?.finish
  if (!reason && r.response) {
    try {
      const body = JSON.parse(r.response)
      reason = body.choices?.[0]?.finish_reason ?? body.stop_reason ?? body.status
    } catch { /* cut short */ }
  }
  return typeof reason === "string" ? FINISH[reason] ?? { word: reason, tone: "neutral" } : null
}

export interface RowState { word: string; tone: Tone; busy: boolean }

export function rowState(r: Rec, slot?: SlotRow, ended?: MetricsRequest): RowState {
  if (r.state === "error") return { word: "Failed", tone: "err", busy: false }
  if (isLive(r) && slot?.state === "preempted") return { word: "Paused", tone: "warn", busy: false }
  if (isLive(r) && r.paused) return { word: "Paused", tone: "warn", busy: false }
  // the engine can be writing before the monitor has seen text (thinking that the client gets only as a summary)
  if (r.state === "generating" || (r.state === "queued" && slot?.state === "decoding")) return { word: "Generating", tone: "ember", busy: true }
  if (r.state === "queued") {
    if (slot?.state !== "prefill") return { word: "Waiting", tone: "read", busy: true }
    const done = slot.prompt_tokens ? Math.floor(((slot.prefill_done ?? 0) / slot.prompt_tokens) * 100) : 0
    const part = done ? ` ${done}%` : ""
    return { word: `Reading${part}`, tone: "read", busy: true }
  }
  const end = finishOf(r, ended)
  return end && end.word !== "Finished" && end.word !== "Tool call" ? { ...end, busy: false } : { word: "Done", tone: "neutral", busy: false }
}

/* ---------- its way through the engine ---------- */

export interface Stage {
  key: "waiting" | "reading" | "thinking" | "writing"
  /** `none`: this request had or has no such stage. */
  state: "done" | "now" | "next" | "none"
  seconds: number | null
  /** The page did not see it begin: it was this long at most. */
  upTo?: boolean
  /** 0..1 of the prompt, while it is read. */
  part: number | null
  tokens: number | null
}

/** Until the first token: the time it waited and the time its prompt was read. Null where the engine did not say. */
function before(r: Rec): { waited: number | null; read: number | null } {
  const { read } = counts(r), first = r.first_token_s
  return { read, waited: isNum(first) && read !== null ? Math.max(0, first - read) : null }
}

const writes = (r: Rec, slot?: SlotRow) => r.state === "generating" || (r.state === "queued" && slot?.state === "decoding")

/** The stage a running request is at: 0 waiting, 1 reading, 2 thinking, 3 writing. */
const stageAt = (r: Rec, slot?: SlotRow): number => (writes(r, slot) ? (r.reasoning && !r.output && !r.tool_calls?.length ? 2 : 3) : slot?.state === "prefill" ? 1 : 0)

/** What the page saw of a running request, in seconds after its start. The engine says how long a stage took only when the request is over. */
export interface Seen {
  at: number
  /** The last look that could tell. */
  look: number
  /** This look could tell whether it waits or is read: only the slots say so. */
  known: boolean
  /** When its prompt began to be read, and its answer to be written. */
  read?: Mark
  wrote?: Mark
}
/** It began after the look at `after` (0: no look before) and not later than the one at `s`. */
interface Mark { after: number; s: number }
/** Two looks this close together count as having seen what began between them. */
const CLOSE = 2

export function watch(before: Seen | undefined, r: Rec, slot: SlotRow | undefined, now: number, known: boolean): Seen | undefined {
  if (!isLive(r)) return before
  const at = Math.max(before?.at ?? 0, stageAt(r, slot)), s = took(r, now), mark = { after: before?.look ?? 0, s }
  return { at, known, look: known || at > 1 ? s : mark.after, read: before?.read ?? (at >= 1 ? mark : undefined), wrote: before?.wrote ?? (at >= 3 ? mark : undefined) }
}

const sawBegin = (m: Mark) => m.after > 0 && m.s - m.after <= CLOSE
/** How long from a begin until `to`: to one look where the page saw it, else (or under a second) the most it can have been. */
function since(m: Mark | undefined, to: number | null | undefined): Partial<Stage> {
  if (!m || !isNum(to)) return {}
  return sawBegin(m) && to - m.s >= 1 ? { seconds: to - m.s } : { seconds: Math.max(0, to - m.after), upTo: true }
}
/** How long from `from` until a begin. */
const until = (from: number, m: Mark | undefined, most = Infinity): Partial<Stage> => (m ? { seconds: Math.max(0, Math.min(m.s, most) - from), upTo: !sawBegin(m) } : {})

/** The four stages of a request. A finished one has the engine's times; it does not measure thinking and writing apart, so these two have tokens then. */
export function journey(r: Rec, slot: SlotRow | undefined, now: number, seen?: Seen): Stage[] {
  const c = counts(r), live = isLive(r), { waited, read } = before(r), said = !!r.output || !!r.tool_calls?.length
  const at = live ? Math.max(stageAt(r, slot), seen?.at ?? 0) : 4, total = took(r, now), first = r.first_token_s
  const thought = !!r.reasoning || !!c.thinking
  const stage = (i: number, key: Stage["key"], more: Partial<Stage>): Stage => ({ key, state: i < at ? "done" : i === at ? "now" : "next", seconds: null, part: null, tokens: null, ...more })
  const list = live ? [
    stage(0, "waiting", at > 0 ? until(0, seen?.read, first ?? undefined) : seen?.known === false ? {} : { seconds: total }),
    stage(1, "reading", { ...since(seen?.read, at === 1 ? total : first), part: at === 1 && slot?.prompt_tokens ? Math.min(1, (slot.prefill_done ?? 0) / slot.prompt_tokens) : null }),
    stage(2, "thinking", isNum(first) ? (at === 2 ? { seconds: total - first } : until(first, seen?.wrote)) : {}),
    stage(3, "writing", at === 3 && isNum(first) ? (thought ? since(seen?.wrote, total) : { seconds: total - first }) : {}),
  ] : [
    stage(0, "waiting", { seconds: waited }),
    stage(1, "reading", { seconds: read }),
    stage(2, "thinking", { tokens: c.thinking, seconds: thought && isNum(first) && isNum(r.wrote_s) ? r.wrote_s - first : null }),
    stage(3, "writing", { tokens: c.out === null ? null : c.out - (c.thinking ?? 0), seconds: isNum(r.wrote_s) ? Math.max(0, total - r.wrote_s) : null }),
  ]
  if (at > 2 && !thought) list[2].state = "none"
  if (at === 4 && !said && c.out === c.thinking) list[3].state = "none"
  return list
}

/** Where the time went so far, in seconds: waiting, reading, answering. */
export function spans(r: Rec, slot: SlotRow | undefined, now: number): [Stage["key"], number][] {
  const total = took(r, now), { waited, read } = before(r), first = r.first_token_s
  if (r.state === "error" || kindOf(r) === "decision") return []
  if (isLive(r) && !writes(r, slot)) return [[slot?.state === "prefill" ? "reading" : "waiting", total]]
  if (!isNum(first)) return [["writing", total]]
  return waited === null ? [["waiting", first], ["writing", Math.max(0, total - first)]] : [["waiting", waited], ["reading", read!], ["writing", Math.max(0, total - first)]]
}

/* ---------- the list ---------- */

export type Filter = "all" | "running" | "failed"

const passes: Record<Filter, (r: Rec) => boolean> = { all: () => true, running: isLive, failed: (r) => r.state === "error" }

/** A request, or (`count`) so many alike. */
export type Counted = Pick<Rec, "state" | "model" | "kind" | "background"> & { who?: string | Who; count?: number }
const whoOf = (r: Counted) => (typeof r.who === "string" ? r.who : r.who?.id ?? "")
const sum = (list: Counted[]) => list.reduce((n, r) => n + (r.count ?? 1), 0)
export const filterCounts = (list: Counted[]) => ({ all: sum(list), running: sum(list.filter(isLive)), failed: sum(list.filter((r) => r.state === "error")) })

/** The models in the list by how often they are there, the kinds and the clients; the one chosen is always among them. */
export function facets(list: Counted[], kind: string, model: string, who = ""): { kinds: [Kind, number][]; models: [string, number][]; whos: [string, number][] } {
  const count = <K extends string>(of: (r: Counted) => K, chosen: string): [K, number][] => {
    const n = new Map<K, number>(chosen ? [[chosen as K, 0]] : [])
    for (const r of list) n.set(of(r), (n.get(of(r)) ?? 0) + (r.count ?? 1))
    return [...n].sort((a, b) => b[1] - a[1] || (a[0] < b[0] ? -1 : 1))
  }
  return { kinds: count(kindOf, kind), models: count((r) => r.model, model), whos: count(whoOf, who).filter(([id]) => id) }
}
export const within = <T extends Counted>(list: T[], kind: string, model: string, who = ""): T[] => list.filter((r) => (!kind || kindOf(r) === kind) && (!model || r.model === model) && (!who || whoOf(r) === who))
/** All that say only their library or nothing, as one; the server knows the id as a filter (serve/clients.py). */
const OTHER: Who = { id: "other", name: "Other", kind: "unknown" }
/** The counts with those put together. One of them that the address asks for by its own id stays by itself. */
export function together<T extends { who?: string | Who }>(groups: readonly T[], whos: readonly Who[] = [], chosen = ""): T[] {
  const ids = new Set(whos.filter((w) => w.other && w.id !== chosen).map((w) => w.id))
  return groups.map((g) => (typeof g.who === "string" && ids.has(g.who) ? { ...g, who: OTHER.id } : g))
}
/** The clients that were counted, by name, the others at the end. */
export const named = (list: [string, number][], whos: readonly Who[] = []): [Who, number][] =>
  list.map(([id, n]): [Who, number] => [id === OTHER.id ? OTHER : whos.find((w) => w.id === id) ?? { id, name: id, kind: "unknown" }, n]).sort(([a], [b]) => Number(a === OTHER) - Number(b === OTHER))

/** The same for conversations, each of which may have been answered by several aliases. */
export function sessionFacets(groups: NonNullable<SessionsResponse["groups"]>, asked: { model: string; who: string }) {
  const all = groups.filter((g) => (!asked.model || g.models.includes(asked.model)) && (!asked.who || g.who === asked.who)), many = (list: typeof groups) => list.reduce((n, g) => n + g.count, 0)
  const count = (of: (g: (typeof groups)[number]) => string[], chosen: string) => { const n = new Map(chosen ? [[chosen, 0]] : []); for (const g of groups) for (const k of of(g)) n.set(k, (n.get(k) ?? 0) + g.count); return [...n].sort((a, b) => b[1] - a[1] || (a[0] < b[0] ? -1 : 1)) }
  return { all: many(all), running: many(all.filter((g) => g.state === "running")), failed: many(all.filter((g) => g.state === "failed")), models: count((g) => g.models, asked.model), whos: count((g) => [g.who], asked.who) }
}
export const endOf = (s: Session) => s.last

export function filtered<T extends Rec>(list: readonly T[], filter: Filter, query: string, base?: string | null): T[] {
  const hit = finder(query)
  return list.filter((r) => passes[filter](r) && hit([r.asked, r.task, aliasName(r.model, base), r.model, r.path, r.id]))
}

/* ---------- a request body that was cut short ---------- */

/** Reads JSON that stops in the middle: everything before the cut, strings shortened where it fell. */
export function parsePartial(text: string): unknown {
  let i = 0
  const END = Symbol()
  const space = () => { while (" \n\r\t,:".includes(text[i] ?? "x")) i++ }
  const string = (): string => {
    let j = text.indexOf('"', i + 1)
    for (; j >= 0; j = text.indexOf('"', j + 1)) {
      let k = j
      while (text[k - 1] === "\\") k--
      if ((j - k) % 2 === 0) break
    }
    // a cut may fall inside an escape: drop the unfinished one
    const body = j >= 0 ? text.slice(i + 1, j) : text.slice(i + 1).replace(/(?<!\\)((?:\\\\)*)\\(u[0-9a-fA-F]{0,3})?$/, "$1")
    i = j >= 0 ? j + 1 : text.length
    try { return JSON.parse(`"${body}"`) as string } catch { return body }
  }
  const value = (): unknown => {
    space()
    const c = text[i]
    if (c === undefined) return END
    if (c === '"') return string()
    if (c === "{" || c === "[") {
      const list: unknown[] = [], map: Record<string, unknown> = {}
      i++
      for (;;) {
        space()
        if (i >= text.length) break
        if (text[i] === "}" || text[i] === "]") { i++; break }
        if (c === "[") {
          const v = value()
          if (v === END) break
          list.push(v)
        } else {
          if (text[i] !== '"') { i = text.length; break }
          const key = string(), v = value()
          if (v === END) break
          map[key] = v
        }
      }
      return c === "[" ? list : map
    }
    const word = /^(-?\d+(\.\d+)?([eE][+-]?\d+)?|true|false|null)/.exec(text.slice(i, i + 40))
    if (!word || i + word[0].length >= text.length) { i = text.length; return END }
    i += word[0].length
    return JSON.parse(word[0])
  }
  const out = value()
  return out === END ? undefined : out
}

/* ---------- the conversation ---------- */

export interface Turn {
  kind: "text" | "thinking" | "call" | "result"
  /** Who spoke: "System", "User", "Tool call"… */
  who: string
  text: string
  /** The tool's name, for a call. */
  name?: string
  /** Of a call and its result: which belong together. */
  id?: string
  /** Of a result: what the call was given. */
  given?: string
}

const WHO: Record<string, string> = { system: "System", developer: "Developer", user: "User", assistant: "Assistant" }
const whoIs = (role: string) => WHO[role] ?? role

interface Part { id?: string; tool_use_id?: string; type?: string; text?: string; thinking?: string; name?: string; input?: unknown; content?: unknown; output?: unknown; summary?: unknown; source?: { data?: string }; image_url?: unknown }

/** A picture of a message: the server's note of what it was, or its address, which the page loads only when it is one of its own. */
function pictureIn(p: Part): string {
  const url = p.source?.data ?? (typeof p.image_url === "string" ? p.image_url : (p.image_url as { url?: string } | undefined)?.url) ?? (p.source as { url?: string } | undefined)?.url ?? ""
  return /^https?:\/\/\S+$/.test(url) ? `![Picture](${url})` : /^\[[\w.+/-]+, [\d,]+ KB\]$/.test(url) ? url : "[image]"
}

/** Text of a content value: a string, or the blocks of the three APIs. */
export function plain(c: unknown): string {
  if (typeof c === "string") return c
  if (c == null) return ""
  if (!Array.isArray(c)) return JSON.stringify(c, null, 2)
  return c.map((raw) => {
    if (typeof raw === "string") return raw
    const p = (raw ?? {}) as Part
    if (p.type === "text" || p.type === "input_text" || p.type === "output_text" || p.type === "summary_text" || p.type === "reasoning_text") return p.text ?? ""
    if (p.type === "tool_result" || p.type === "function_call_output") return plain(p.content ?? p.output)
    if (/image/.test(p.type ?? "")) return pictureIn(p)
    return JSON.stringify(raw, null, 2)
  }).filter(Boolean).join("\n\n")
}

/** A tool call's arguments laid out; anything that is not JSON (or a cut stream) stays as sent. */
export function argsText(raw: unknown): string {
  if (typeof raw !== "string") return raw == null ? "" : JSON.stringify(raw, null, 2)
  try { return JSON.stringify(JSON.parse(raw), null, 2) } catch { return raw }
}

export const pretty = argsText

interface Message {
  role?: string; type?: string; content?: unknown; output?: unknown; name?: string; arguments?: unknown; input?: unknown; summary?: unknown
  call_id?: string; tool_call_id?: string; reasoning_content?: unknown; tool_calls?: { id?: string; function?: { name?: string; arguments?: unknown } }[] | null
}
interface Body {
  system?: unknown; instructions?: unknown; messages?: unknown; input?: unknown; prompt?: unknown
  temperature?: number; top_p?: number; max_tokens?: number; max_output_tokens?: number; max_completion_tokens?: number
  reasoning_effort?: string; quality_mode?: string; reasoning?: { effort?: string } | null; response_format?: { type?: string } | null
}

export interface Conversation {
  turns: Turn[]
  /** The stored body stops in the middle. */
  cut: boolean
  /** What the client asked for besides the messages. */
  asked: string[]
}

const call = (name: unknown, args: unknown, id?: string): Turn => ({ kind: "call", who: "Tool call", name: String(name || "tool"), text: argsText(args), id })
const result = (content: unknown, id?: string): Turn => ({ kind: "result", who: "Result", text: plain(content), id })

function messageTurns(m: Message): Turn[] {
  if (m.type === "function_call" || m.type === "custom_tool_call") return [call(m.name, m.arguments ?? m.input, m.call_id)]
  if (m.type === "function_call_output" || m.type === "custom_tool_call_output") return [result(m.output, m.call_id)]
  if (m.type === "reasoning") return [{ kind: "thinking", who: "Thinking", text: plain(m.summary) || plain(m.content) }]
  if (m.role === "tool") return [result(m.content, m.tool_call_id)]
  const who = whoIs(m.role || m.type || "message"), out: Turn[] = []
  if (typeof m.reasoning_content === "string") out.push({ kind: "thinking", who: "Thinking", text: m.reasoning_content })
  if (Array.isArray(m.content)) {
    // text blocks stay one turn; thinking and tool blocks each get their own
    let text: unknown[] = []
    const flush = () => { if (text.length) out.push({ kind: "text", who, text: plain(text) }); text = [] }
    for (const raw of m.content) {
      const p = (raw ?? {}) as Part
      if (p.type === "tool_use") { flush(); out.push(call(p.name, p.input, p.id)) }
      else if (p.type === "tool_result") { flush(); out.push(result(p.content, p.tool_use_id)) }
      else if (p.type === "thinking") { flush(); out.push({ kind: "thinking", who: "Thinking", text: p.thinking ?? "" }) }
      else text.push(raw)
    }
    flush()
  } else out.push({ kind: "text", who, text: plain(m.content ?? m.output ?? (m.type ? m : "")) })
  for (const t of m.tool_calls ?? []) out.push(call(t.function?.name, t.function?.arguments, t.id))
  return out
}

/** The conversation in a request body (chat, Anthropic, Responses or plain completion); null when it cannot be read. */
export function conversation(input: string, truncated = false): Conversation | null {
  let body: Body, cut = false
  try { body = JSON.parse(input) as Body }
  catch {
    if (!truncated) return null
    body = parsePartial(input) as Body
    cut = true
  }
  if (!body || typeof body !== "object") return null
  const turns: Turn[] = []
  for (const s of [body.system, body.instructions]) if (s) turns.push({ kind: "text", who: "System", text: plain(s) })
  if (body.messages != null && !Array.isArray(body.messages)) turns.push({ kind: "text", who: "Messages", text: plain(body.messages) })
  const messages: unknown[] = Array.isArray(body.messages) ? body.messages : typeof body.input === "string" ? [{ role: "user", content: body.input }] : Array.isArray(body.input) ? body.input : []
  for (const m of messages) {
    if (m && typeof m === "object") turns.push(...messageTurns(m as Message))
    else turns.push({ kind: "text", who: "Message", text: plain(m) })
  }
  if (typeof body.prompt === "string") turns.push({ kind: "text", who: "Prompt", text: body.prompt })
  const effort = body.reasoning_effort ?? body.reasoning?.effort, max = body.max_output_tokens ?? body.max_completion_tokens ?? body.max_tokens
  const asked = [
    effort ? `${effort} effort` : "", body.quality_mode ? `${body.quality_mode} mode` : "", isNum(max) ? `up to ${int(max)} tokens` : "",
    isNum(body.temperature) ? `temperature ${body.temperature}` : "", isNum(body.top_p) ? `top p ${body.top_p}` : "",
    body.response_format?.type ? `${body.response_format.type} answer` : "",
  ].filter(Boolean)
  const calls = new Map(turns.filter((t) => t.kind === "call" && t.id).map((t) => [t.id, t.text]))
  for (const t of turns) if (t.kind === "result" && t.id) t.given = calls.get(t.id)
  return { turns: turns.filter((t) => t.text || t.kind === "call"), cut, asked }
}

/** The mode a request ran in, when it is one that leaves something out. */
/** What leads the thinking, or was to: the slot says it while the request runs, the engine's account of it afterwards. */
export function ledOf(r: Rec, slot?: SlotRow, ended?: MetricsRequest): Led | null {
  const led = (isLive(r) ? slot?.thinking_template : (r.engine ?? ended)?.thinking_template) as Led | null | undefined
  return led?.phases ? led : null
}
/** The thinking mode it ran in, when there is more to say than its effort: auto, or another one than the client asked for. */
export function ranInOf(r: Rec, slot?: SlotRow, ended?: MetricsRequest): RanIn | null {
  const ran = (isLive(r) ? slot?.thinking_mode : (r.engine ?? ended)?.thinking_mode) as RanIn | null | undefined
  return ran?.mode ? ran : null
}
/** That in a few words, for the list. */
export const ledShort = (l: Led): string => (l.pending ? "picking a template" : l.picked && !l.name ? "no template picked" : `${ledName(l)}${isNum(l.phase) ? `, ${l.phase + 1} of ${l.phases.length}` : ""}`)

export const lossyMode = (slot?: SlotRow, ended?: MetricsRequest): string => {
  const mode = slot?.quality_mode ?? ended?.quality_mode
  return [mode && mode !== "quality" ? `${mode} mode` : "", (slot?.loop ?? ended?.loop) ? `looped (${slot?.loop ?? ended?.loop} passes)` : ""].filter(Boolean).join(", ")
}

const LEFT: Record<string, string> = { adaptive_k: "experts for each word", quality_mode: "the quality mode", wide: "more than ten experts", expert_prior: "the preference for experts on a card", missed_q2: "the 2-bit copies while it ran alone or looped" }
/** Settings that the engine could not follow in this reply (`left_out`; serve/expert_modes.py). */
export const leftOut = (slot?: SlotRow, ended?: MetricsRequest): string => {
  const names = (slot?.left_out ?? ended?.left_out ?? []).map((n) => LEFT[n] ?? n)
  return names.length ? `Not applied: ${names.join(", ")}` : ""
}
/** Whether what was left out is all by the engine's own rule (the copies serve several chats at once), so nothing went wrong. */
export const leftByRule = (slot?: SlotRow, ended?: MetricsRequest): boolean => (slot?.left_out ?? ended?.left_out ?? []).every((n) => n === "missed_q2")

/** What the engine says of a finished request beyond the figures: how it ran. */
export function ran(e: MetricsRequest | undefined): string[] {
  if (!e) return []
  const n = (k: string) => (isNum(e[k]) ? (e[k] as number) : null), offered = n("drafts_offered"), hit = n("hit_rate"), pcie = n("pcie_share"), ssd = n("ssd_share"), slot = n("slot")
  return [
    e.reasoning_effort ? (e.reasoning_effort === "off" ? "no thinking" : `${e.reasoning_effort} effort`) : "",
    slot !== null ? `slot ${slot + 1}` : "",
    offered ? `${percent(n("drafts_accepted"), offered)} of the drafts accepted` : "",
    hit !== null ? `${percent(hit)} of the experts found on the cards` : "",
    isNum(e.experts?.k?.mean) ? `${fixed(e.experts.k.mean, 1)} experts for each word` : "",
    pcie ? `${percent(pcie)} read over PCIe` : "",
    ssd ? `${percent(ssd)} from the SSD` : "",
    isNum(e.vision_encode_ms) ? `pictures read in ${duration(e.vision_encode_ms / 1000)}` : "",
  ].filter(Boolean)
}

/* ---------- copying ---------- */

export type View = "conversation" | "tools" | "request" | "response"

export function copyable(d: Rec, view: View): { what: string; text: string } {
  if (view === "request") return { what: "request", text: d.input ?? "" }
  if (view === "response") return { what: "response", text: d.response ?? "" }
  if (d.output) return { what: "answer", text: d.output }
  if (d.reasoning) return { what: "thinking", text: d.reasoning }
  const calls = (d.tool_calls ?? []).map((c) => `${c.name}\n${argsText(c.arguments)}`).join("\n\n")
  return { what: calls ? "tool calls" : "answer", text: calls }
}

/** Plain http on a LAN address has no clipboard API: select a hidden field instead. */
export async function copyText(text: string): Promise<boolean> {
  try {
    if (navigator.clipboard && window.isSecureContext) { await navigator.clipboard.writeText(text); return true }
  } catch { /* below */ }
  const ta = document.createElement("textarea")
  ta.value = text
  ta.style.cssText = "position:fixed;opacity:0"
  document.body.append(ta)
  ta.select()
  try { return document.execCommand("copy") } catch { return false } finally { ta.remove() }
}
