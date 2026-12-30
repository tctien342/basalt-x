/** The same questions to the original and to a template, one reply after another. The runs of this session last until the page is loaded anew; nothing goes into the user's chats, and a tool that is called is only shown. */
import { useSyncExternalStore } from "react"

import { api } from "@/api/client"
import { isOver, NEW_REPLY, take, type Reply } from "@/features/thinking/stream"
import { isNum } from "@/lib/format"
import { paced } from "@/lib/paced"
import { ORIGINAL } from "./domain"

export interface Call { name: string; arguments: string }
export interface Answered extends Reply { calls: Call[]; /** Tokens of the prompt. */ prompt: number | null; /** Tokens a second while it wrote. */ speed: number | null }
export const NONE: Answered = { ...NEW_REPLY, calls: [], prompt: null, speed: null }
interface Chunk { choices?: { delta?: { tool_calls?: { index?: number; function?: { name?: string; arguments?: string } }[] } }[]; usage?: { prompt_tokens?: number; completion_tokens?: number } | null; timings?: { predicted_per_second?: number | null } | null; error?: { message?: string } | string }

/** The reply after one more piece, `s` seconds after it was asked for. */
export function more(r: Answered, chunk: Chunk, s: number): Answered {
  const out: Answered = { ...r, ...take(r, chunk as Parameters<typeof take>[1], s) }
  for (const c of chunk.choices?.[0]?.delta?.tool_calls ?? []) {
    const at = c.index ?? Math.max(0, out.calls.length - 1), was = out.calls[at] ?? { name: "", arguments: "" }
    out.calls = [...out.calls]
    out.calls[at] = { name: was.name + (c.function?.name ?? ""), arguments: was.arguments + (c.function?.arguments ?? "") }
  }
  if (isNum(chunk.usage?.prompt_tokens)) out.prompt = chunk.usage.prompt_tokens
  if (isNum(chunk.timings?.predicted_per_second)) out.speed = chunk.timings.predicted_per_second
  return out
}
/** Whether the server read the calls: `none`: there are none; `lost`: one was written, and it came as text or with arguments that are no JSON. */
export function callsRead(r: Answered, marker = "<tool_call>"): "none" | "read" | "lost" {
  if (r.answer.includes(marker)) return "lost"
  if (!r.calls.length) return "none"
  return r.calls.every((c) => { try { JSON.parse(c.arguments || "{}"); return !!c.name } catch { return false } }) ? "read" : "lost"
}

export interface Order { questions: string[]; model: string; /** Thinking and effort as a request names them. */ settings: Record<string, unknown>; temperature: number; tools?: unknown[]; /** What is compared with the original: a saved one by its id, a draft by its text. */ mine: { id: string } | { source: string }; name: string }
export interface Round { question: string; original: Answered; mine: Answered }
export interface Run extends Order { id: number; rounds: Round[]; over: boolean }

/** `bare`: no notes, no knowledge and none of the server's own tools, so a try leaves nothing behind. */
export const bodyOf = (o: Order, question: string, side: "original" | "mine", seed: number): Record<string, unknown> => ({
  model: o.model, messages: [{ role: "user", content: question }], ...o.settings, seed, temperature: o.temperature, console: true, bare: true, stream_options: { include_usage: true },
  ...(o.tools?.length ? { tools: o.tools, tool_choice: "auto" } : { tool_choice: "none" }), ...(side === "original" ? { chat_template: ORIGINAL } : "id" in o.mine ? { chat_template: o.mine.id } : { chat_template_source: o.mine.source }),
})
async function ask(body: Record<string, unknown>, signal: AbortSignal, show: (r: Answered) => void): Promise<void> {
  const began = performance.now(), s = () => (performance.now() - began) / 1000
  let r = NONE
  try {
    for await (const event of (await api.chat.stream(body as unknown as Parameters<typeof api.chat.stream>[0], signal)).read()) {
      let chunk: Chunk
      try { chunk = JSON.parse(event.data) as Chunk } catch { continue }
      if (chunk.error) throw new Error((typeof chunk.error === "string" ? chunk.error : chunk.error.message) || "The reply stopped with an error.")
      show(r = more(r, chunk, s()))
    }
    if (!r.thinking && !r.answer && !r.calls.length) throw new Error("The model answered with nothing.")
    r = { ...r, state: "done", took: s() }
  } catch (e) {
    r = signal.aborted ? { ...r, state: "stopped", took: s() } : { ...r, state: "failed", took: s(), error: e instanceof Error ? e.message : String(e) }
  }
  show(r)
}

let run: Run | null = null, ctl: AbortController | null = null, next = 1
const subscribers = new Set<() => void>(), set = (to: Run | null) => { run = to; for (const f of subscribers) f() }
export const useRun = (): Run | null => useSyncExternalStore((f) => (subscribers.add(f), () => { subscribers.delete(f) }), () => run)
export const stopRun = () => ctl?.abort()
export const clearRun = () => { stopRun(); set(null) }
/** One reply at a time, so that none slows another down; the two sides take turns at being first. */
export async function startRun(order: Order): Promise<void> {
  stopRun()
  const mine = ctl = new AbortController(), id = next++
  set({ ...order, id, rounds: order.questions.map((question) => ({ question, original: NONE, mine: NONE })), over: false })
  const change = (f: (r: Run) => Run) => { if (run?.id === id) set(f(run)) }
  for (let n = 0; n < order.questions.length; n++) {
    const seed = Math.floor(Math.random() * 2 ** 31)
    for (const side of n % 2 ? (["mine", "original"] as const) : (["original", "mine"] as const)) {
      if (mine.signal.aborted) break
      let last = NONE
      const put = () => change((r) => ({ ...r, rounds: r.rounds.map((x, i) => (i === n ? { ...x, [side]: last } : x)) })), drawn = paced(put, 66)
      await ask(bodyOf(order, order.questions[n], side, seed), mine.signal, (r) => { last = r; if (isOver(r)) { drawn.stop(); put() } else drawn.ask() })
    }
  }
  change((r) => ({ ...r, over: true }))
  if (ctl === mine) ctl = null
}
/** Questions as they are typed: a line of three dashes begins the next one. */
export const questionsOf = (text: string): string[] => text.split(/^\s*---+\s*$/m).map((q) => q.trim()).filter(Boolean)
