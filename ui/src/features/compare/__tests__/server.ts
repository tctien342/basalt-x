// A made-up client for the tests: each alias's reply is written by hand, piece by piece.
import type { ChatCompletionRequest, SseEvent } from "@/api/types"
import type { Kept } from "../kept"
import type { Run } from "../domain"

export const settle = (ms = 0) => new Promise((r) => setTimeout(r, ms))

export interface Line { body: ChatCompletionRequest; stopped: boolean; /** One event of the stream. */ send(event: object): void; say(text: string): void; think(text: string): void; end(more?: object): void; /** The connection breaks. */ cut(): void }
export function server(ids = ["m-base", "m-coder", "m-writer", "m-agent", "m-uncen", "m-teacher"]) {
  const lines: Line[] = []
  let refuse: Error | null = null
  const stream = async (body: ChatCompletionRequest, signal?: AbortSignal) => {
    if (refuse) throw refuse
    const waiting: (SseEvent | Error | null)[] = []
    let wake = () => {}
    const put = (e: SseEvent | Error | null) => { waiting.push(e); wake() }
    const send = (event: object) => put({ data: JSON.stringify(event) })
    const line: Line = {
      body, stopped: false, send, say: (content) => send({ choices: [{ delta: { content } }] }), think: (t) => send({ choices: [{ delta: { reasoning_content: t } }] }), cut: () => put(null),
      end(more = {}) { send({ choices: [{ delta: {}, finish_reason: "stop" }] }); send({ choices: [], usage: { completion_tokens: 40, completion_tokens_details: { reasoning_tokens: 10 } }, timings: { predicted_per_second: 50 }, ...more }); put(null) },
    }
    signal?.addEventListener("abort", () => { line.stopped = true; put(new DOMException("stopped", "AbortError")) })
    lines.push(line)
    return {
      response: new Response(), close() {},
      async *read() {
        for (;;) {
          while (!waiting.length) await new Promise<void>((r) => { wake = r })
          const e = waiting.shift()!
          if (e === null) return
          if (e instanceof Error) throw e
          yield e
        }
      },
    }
  }
  const client = { chat: { stream, completions: async () => ({}) }, models: async () => ({ data: ids.map((id) => ({ id, reasoning: { supported_efforts: ["high", "none"], default_effort: "high" } })) }), lora: { aliases: async () => ({ aliases: [{ name: "m-coder", about: "For code" }] }) } }
  return { client: client as never, lines, of: (model: string) => lines.filter((l) => l.body.model === model).at(-1)!, refuse(e: Error | null) { refuse = e } }
}

export function memory(rows: Run[] = [], full = false): Kept & { rows: Map<string, Run> } {
  const all = new Map(rows.map((r) => [r.id, r]))
  return { rows: all, list: async () => [...all.values()], put: async (r) => { if (full) throw new DOMException("full", "QuotaExceededError"); all.set(r.id, structuredClone(r)) }, remove: async (id) => { all.delete(id) } }
}
