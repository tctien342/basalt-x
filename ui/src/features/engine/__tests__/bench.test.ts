import { beforeEach, expect, test } from "bun:test"

import type { Api } from "@/api/client"
import { body, createBench, figures, filler, ORDER } from "../bench"

beforeEach(() => sessionStorage.clear())
const rig = { model: "m", gpu: "g", cpu: "c", build: "v1" }
const answer = (tps: number) => ({ timings: { predicted_n: 100, predicted_per_second: tps, prompt_n: 17000, prompt_per_second: tps * 10, draft_n: 40, draft_n_accepted: 20 } })
const client = (reply: (n: number, signal?: AbortSignal) => unknown) => {
  const sent: { model?: string; max_tokens?: number }[] = []
  const api = { chat: { completions: async (b: object, signal?: AbortSignal) => { sent.push(b); return reply(sent.length, signal) } } } as unknown as Api
  return { api, sent }
}

test("the payloads are the earlier console's, so results compare", () => {
  expect(body("conv", "m", 1)).toEqual({ model: "m", messages: [{ role: "user", content: "Explain how a B-tree differs from an LSM tree, with a worked example of each. About 600 words." }], max_tokens: 1200, temperature: 0.6, chat_template_kwargs: { enable_thinking: false } })
  expect([body("struct", "m", 1).max_tokens, body("struct", "m", 1).temperature, body("prefill", "m", 1).max_tokens]).toEqual([8192, 0, 32])
  expect(filler()).toHaveLength(32700)
  expect(filler()).toBe(filler())
  expect(body("prefill", "m", 7).messages[0].content.startsWith("Document 7:\n")).toBe(true)
  expect(body("prefill", "m", 7).messages[0].content).not.toBe(body("prefill", "m", 8).messages[0].content)
  // the bytes the earlier console sent (serve/web/bench.js)
  expect(new Bun.CryptoHasher("sha256").update(filler()).digest("hex")).toBe("ce2ee52182e24b6a7297421ba346f74c7f40194f36ac7e016ecbadac2811cef3")
})
test("figures use the server's timings, else the wall clock", () => {
  expect(figures("conv", answer(50), 1000)).toEqual({ tps: 50, n: 100, est: false, acc: 50, len: 1.25 })
  expect(figures("prefill", answer(50), 1000)).toEqual({ tps: 500, n: 17000, est: false })
  expect(figures("prose", { usage: { completion_tokens: 200 } }, 2000)).toEqual({ tps: 100, n: 200, est: true, acc: null, len: null })
  expect(figures("prose", {}, 2000)).toBeNull()
})
test("a run goes in the fixed order and keeps the run before it", async () => {
  const c = client((n) => answer(n)), b = createBench(c.api)
  await b.start(rig, false)
  expect(c.sent.map((s) => s.max_tokens)).toEqual([1200, 8192, 1200, 32])
  expect(b.snapshot().previous).toBeNull()
  await b.start(rig, true)
  const s = b.snapshot()
  expect([s.running, s.last!.rows.conv.tps, s.previous!.rows.conv.tps, s.last!.shared, s.previous!.shared]).toEqual([false, 5, 1, true, undefined])
  expect(createBench(c.api).snapshot().last!.rows.conv.tps).toBe(5) // survives a reload of the page
})
test("a failed step saves nothing and says why", async () => {
  const b = createBench(client((n) => { if (n === 2) throw new Error("model is asleep"); return answer(1) }).api)
  await b.start(rig, false)
  expect([b.snapshot().last, b.snapshot().note]).toEqual([null, "The benchmark stopped: model is asleep"])
})
test("cancel stops the requests and saves nothing", async () => {
  let release!: (v: unknown) => void, aborted: AbortSignal | undefined
  const c = client((_, signal) => { aborted = signal; return new Promise((r) => { release = r }) }), b = createBench(c.api)
  const run = b.start(rig, false)
  b.cancel()
  release(answer(1))
  await run
  expect([aborted!.aborted, c.sent.length, b.snapshot().last, b.snapshot().running]).toEqual([true, 1, null, false])
  expect(ORDER).toEqual(["conv", "struct", "prose", "prefill"])
})
