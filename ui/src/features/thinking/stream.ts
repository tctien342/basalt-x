/** One reply with its thinking, read as it comes: the text, and what the template did to it (`thinking_steer`). No React here. */
import { api } from "@/api/client"
import { isNum } from "@/lib/format"
import type { Led, Template } from "./domain"

export type Why = "question" | "hedge" | "list"
/** `pick`: which of several templates the engine chose, before "start"; without a name none, and `why`. */
export interface Steer { kind: "pick" | "start" | "insert" | "self" | "defer" | "cap" | "done"; phase: number; text?: string; at?: number; used?: number; why?: Why; name?: string | null; p?: number | null }
/** `pos`: how much of the thinking was there before the piece that brought it. */
export type Mark = Steer & { pos: number }
export interface Reply {
  thinking: string; answer: string; marks: Mark[]
  /** Seconds: until the first word, until the answer began, and in all. */
  first: number | null; answered: number | null; took: number | null
  led: Led | null; thinkingTokens: number | null; answerTokens: number | null
  state: "waiting" | "thinking" | "answering" | "done" | "stopped" | "failed"; error?: string
}
export const NEW_REPLY: Reply = { thinking: "", answer: "", marks: [], first: null, answered: null, took: null, led: null, thinkingTokens: null, answerTokens: null, state: "waiting" }
export const isOver = (r: Reply): boolean => r.state === "done" || r.state === "stopped" || r.state === "failed"

interface Chunk {
  error?: { message?: string } | string; choices?: { delta?: Record<string, unknown>; finish_reason?: string | null }[]; thinking_steer?: Steer; thinking_template?: Led
  usage?: { completion_tokens?: number; completion_tokens_details?: { reasoning_tokens?: number } } | null
}
/** The reply after one more piece, `s` seconds after it was asked for. */
export function take(r: Reply, chunk: Chunk, s: number): Reply {
  const choice = chunk.choices?.[0], delta = choice?.delta ?? {}, more = String(delta.reasoning_content ?? delta.reasoning ?? ""), said = String(delta.content ?? "")
  const steer = chunk.thinking_steer ?? (delta.thinking_steer as Steer | undefined), led = chunk.thinking_template, u = chunk.usage
  const out = { ...r }
  if (steer) out.marks = [...r.marks, { ...steer, pos: r.thinking.length }]
  if (more) { out.thinking += more; out.first ??= s; if (out.state === "waiting") out.state = "thinking" }
  if (said) { out.answer += said; out.first ??= s; out.answered ??= s; out.state = "answering" }
  if (u && isNum(u.completion_tokens)) {
    const thought = u.completion_tokens_details?.reasoning_tokens
    if (isNum(thought)) { out.thinkingTokens = thought; out.answerTokens = Math.max(0, u.completion_tokens - thought) }
  }
  // the usage goes first: it counts both sides of a comparison the same way
  if (led?.phases) { out.led = led; if (!isNum(u?.completion_tokens_details?.reasoning_tokens)) { out.thinkingTokens ??= led.thinking_tokens; out.answerTokens ??= led.answer_tokens } }
  return out
}

/* ---- the thinking in pieces ---- */

/** `inserted`: put there by the template. `closing`: the sentence at the limit. `defer`: nothing was put there yet, and why. */
export interface Piece { kind: "model" | "inserted" | "closing" | "defer"; phase: number; text: string; at?: number; why?: Why }

/** Cuts the thinking where the template put something in, or did not yet. The words of an insertion may come in the piece with the mark or in the next one: they are looked for from there. */
export function pieces(thinking: string, marks: readonly Mark[]): Piece[] {
  const out: Piece[] = []
  let from = 0, phase = 0
  const upTo = (to: number) => { if (to > from) { out.push({ kind: "model", phase, text: thinking.slice(from, to) }); from = to } }
  for (const m of marks) {
    if (m.kind === "done" || m.kind === "pick") continue
    if (m.kind === "defer") { upTo(Math.max(from, m.pos)); out.push({ kind: "defer", phase, text: "", at: m.at, why: m.why }); continue }
    if (m.kind === "self") {
      // it opened the phase in its own words: that begins with the paragraph
      const at = thinking.lastIndexOf("\n\n", Math.max(0, m.pos - 1))
      upTo(Math.max(from, at < 0 ? m.pos : at + 2)); phase = m.phase; continue
    }
    const text = (m.text ?? "").trim(), near = Math.max(from, m.pos - text.length - 4), at = text ? thinking.indexOf(text, near) : -1
    if (at < 0) { upTo(Math.max(from, m.pos)); if (m.kind !== "cap") phase = m.phase; continue }
    upTo(at)
    if (m.kind !== "cap") phase = m.phase
    out.push({ kind: m.kind === "cap" ? "closing" : "inserted", phase, text, at: m.at })
    from = at + text.length
  }
  upTo(thinking.length)
  return out
}

/** Characters a token has, until the server says how many there are. */
const CHARS = 4.2
export interface Count { tokens: number; /** Worked out from the length of the text. */ about: boolean }
/** Tokens of each phase so far: counted where the server said, estimated where the text is still coming. */
export function phaseCounts(r: Reply, phases: number): Count[] {
  if (r.led) return Array.from({ length: phases }, (_, i) => ({ tokens: r.led!.phases[i]?.tokens ?? 0, about: false }))
  const out = Array.from({ length: phases }, (): Count => ({ tokens: 0, about: true })), text = pieces(r.thinking, r.marks)
  for (const p of text) if (p.kind === "model" && out[p.phase]) out[p.phase].tokens += p.text.length / CHARS
  let now = 0
  for (const m of r.marks) {
    if (m.kind === "defer" || m.kind === "pick") continue
    if (m.kind !== "start" && isNum(m.used) && out[now]) out[now] = { tokens: m.used, about: false }
    if (m.kind === "insert" || m.kind === "self") now = m.phase
  }
  return out.map((c) => ({ ...c, tokens: Math.round(c.tokens) }))
}
export const phaseNow = (r: Reply): number => r.marks.reduce((n, m) => (m.kind === "insert" || m.kind === "self" ? m.phase : n), 0)
export const thinkingSoFar = (r: Reply): Count => (r.thinkingTokens !== null ? { tokens: r.thinkingTokens, about: false } : { tokens: Math.round(r.thinking.length / CHARS), about: true })
export const answerSoFar = (r: Reply): Count => (r.answerTokens !== null ? { tokens: r.answerTokens, about: false } : { tokens: Math.round(r.answer.length / CHARS), about: true })
export const insertsOf = (r: Reply): number => r.led?.inserts ?? r.marks.filter((m) => m.kind === "insert").length
export const defersOf = (r: Reply): number => r.led?.defers ?? r.marks.filter((m) => m.kind === "defer").length

/* ---- asking ---- */

export interface Ask { model: string; effort: string; question: string; /** Null: without one, also where the alias has one. */ template: Template | null; /** Without the tools that the server gives a model that thinks (its notes among them). */ bare?: true }
/** Asks once. Never throws: how it ended is in the reply. `show` gets every state, the last one too. */
export async function ask({ model, effort, question, template, bare }: Ask, signal: AbortSignal, show: (r: Reply) => void): Promise<Reply> {
  const began = performance.now(), s = () => (performance.now() - began) / 1000
  let r = NEW_REPLY
  try {
    const stream = await api.chat.stream({ model, messages: [{ role: "user", content: question }], ...(effort ? { reasoning_effort: effort } : {}), thinking_template: template ?? "free", ...(bare ? { tool_choice: "none" } : {}), stream_options: { include_usage: true } }, signal)
    for await (const event of stream.read()) {
      let chunk: Chunk
      try { chunk = JSON.parse(event.data) as Chunk } catch { continue }
      if (chunk.error) throw new Error((typeof chunk.error === "string" ? chunk.error : chunk.error.message) || "The reply stopped with an error.")
      r = take(r, chunk, s())
      show(r)
    }
    if (!r.thinking && !r.answer) throw new Error("The model answered with nothing. Run it again.")
    r = { ...r, state: "done", took: s() }
  } catch (e) {
    r = signal.aborted ? { ...r, state: "stopped", took: s() } : { ...r, state: "failed", took: s(), error: e instanceof Error ? e.message : String(e) }
  }
  show(r)
  return r
}
