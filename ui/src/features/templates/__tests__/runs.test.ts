import { afterEach, beforeEach, expect, test } from "bun:test"

import { replyTo } from "../../../../dev/templates-server"
import { bodyOf, callsRead, clearRun, more, NONE, questionsOf, startRun, stopRun, type Answered, type Order } from "../runs"

const real = globalThis.fetch, base: Order = { questions: ["a", "b"], model: "m", settings: { enable_thinking: true }, temperature: 0, mine: { source: "{{ x }}" }, name: "Mine" }
let sent: any[] = [], hang = false
beforeEach(() => {
  sent = []; hang = false
  globalThis.fetch = (async (_: string, init: RequestInit) => {
    const body = JSON.parse(String(init.body)); sent.push(body)
    return new Response(new ReadableStream({ start(c) {
      init.signal?.addEventListener("abort", () => { try { c.error(new DOMException("x", "AbortError")) } catch { /* over */ } })
      c.enqueue(new TextEncoder().encode(replyTo(body).map((x) => `data: ${JSON.stringify(x)}\n\n`).join("")))
      if (!hang) c.close()
    } }) as never)
  }) as unknown as typeof fetch
})
afterEach(() => { clearRun(); globalThis.fetch = real })

test("both sides get the same seed and heat, one after another, taking turns, and leave nothing behind", async () => {
  await startRun(base)
  expect(sent.map((b) => [b.messages[0].content, b.chat_template ?? b.chat_template_source])).toEqual([["a", "original"], ["a", "{{ x }}"], ["b", "{{ x }}"], ["b", "original"]])
  expect(sent[0].seed).toBe(sent[1].seed)
  expect(sent.every((b) => b.console === true && b.bare === true && b.temperature === 0 && b.tool_choice === "none")).toBe(true)
})

test("Stop ends the reply and asks nothing more", async () => {
  hang = true
  const over = startRun(base)
  while (!sent.length) await new Promise((r) => setTimeout(r, 5))
  stopRun(); await over
  expect(sent).toHaveLength(1)
})

test("a saved one goes by its name, the tools of a sample go along and are never run", () => {
  const b = bodyOf({ ...base, mine: { id: "mine" }, tools: [{ type: "function" }] }, "q", "mine", 7)
  expect(b).toMatchObject({ chat_template: "mine", seed: 7, tool_choice: "auto", tools: [{ type: "function" }] })
  expect("chat_template_source" in b).toBe(false)
})

test("a call in pieces is put together, and one that was not read is told", () => {
  const all = (body: object) => (replyTo(body as never) as any[]).reduce((r: Answered, c, i) => more(r, c, i), NONE), r = all({ messages: [], tools: [{}] })
  expect(r.calls).toEqual([{ name: "get_weather", arguments: '{"city": "Huế"}' }])
  expect([callsRead(r), callsRead(NONE), callsRead({ ...NONE, answer: "<tool_call>\n<function=f>" }), callsRead({ ...NONE, calls: [{ name: "f", arguments: '{"a": ' }] })]).toEqual(["read", "none", "lost", "lost"])
  expect([r.prompt, r.speed]).toEqual([48, 40.4])
})

test("a line of dashes begins the next question", () => {
  expect(questionsOf("a\nb\n---\n\nc\n-----\n")).toEqual(["a\nb", "c"])
})
