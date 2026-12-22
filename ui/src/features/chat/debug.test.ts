import { expect, test } from "bun:test"
import { chat, resetChatInternals } from "../chatStore"

const d = (delta: Record<string, unknown>, finish: string | null = null) => ({ choices: [{ index: 0, delta, finish_reason: finish }] })
const enc = new TextEncoder()
const sse = (...chunks: Array<Record<string, unknown>>) =>
  new Response(new ReadableStream<Uint8Array>({ start(c) { for (const ch of chunks) c.enqueue(enc.encode(`data: ${JSON.stringify(ch)}\n\n`)); c.enqueue(enc.encode("data: [DONE]\n\n")); c.close() } }), { status: 200 })

test("debug the tool loop", async () => {
  resetChatInternals()
  chat.messages = []
  const calls: string[] = []
  let n = 0
  globalThis.fetch = (async (input: string | URL | Request) => {
    const url = String(input)
    calls.push(url)
    if (url === "/v1/chat/completions")
      return ++n === 1
        ? sse(d({ role: "assistant", content: "" }), d({ tool_calls: [{ index: 0, id: "c1", type: "function", function: { name: "get_stats", arguments: '{"section":"health"}' } }] }), d({}, "tool_calls"))
        : sse(d({ role: "assistant", content: "" }), d({ content: "done" }), d({}, "stop"))
    if (url === "/health") return new Response(JSON.stringify({ status: "ok" }), { status: 200 })
    return new Response("{}", { status: 404 })
  }) as typeof globalThis.fetch
  const run = chat.sendMessage({ text: "hi" })
  for (let i = 0; i < 100; i++) await new Promise((r) => setTimeout(r, 5))
  await run
  console.log("calls:", JSON.stringify(calls))
  console.log("status:", chat.status)
  for (const m of chat.messages) {
    console.log("MSG", m.role, JSON.stringify(m.parts.map((p: Record<string, unknown>) => ({ type: p.type, state: (p as { state?: unknown }).state, toolCallId: (p as { toolCallId?: unknown }).toolCallId, text: typeof p.text === "string" ? p.text.slice(0, 20) : undefined, output: (p as { output?: unknown }).output }))))
  }
  expect(true).toBe(true)
})
