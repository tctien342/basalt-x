import { expect, test } from "bun:test"

import type { Api } from "@/api/client"
import type { AliasRow } from "@/features/models/domain"
import { before, body, createBench, figures, filler, newest, ORDER, together, type Result } from "../bench"
import { setupOf } from "../setup-of"

const rig = { gpu: "g", cpu: "c", build: "v1" }, plan = (...names: string[]) => names.map((model) => ({ model, setup: [`of ${model}`] }))
const answer = (tps: number) => ({ timings: { predicted_n: 100, predicted_per_second: tps, prompt_n: 17000, prompt_per_second: tps * 10, draft_n: 40, draft_n_accepted: 20 } })
/** The server: replies count from 1 without the warm-ups, which are kept apart. */
const client = (reply: (n: number, signal?: AbortSignal) => unknown, save?: () => never) => {
  const sent: { model?: string; max_tokens?: number }[] = [], warm: string[] = [], kept: Result[] = []
  const api = {
    chat: { completions: async (b: { model: string; max_tokens: number }, signal?: AbortSignal) => { if (b.max_tokens === 4) { warm.push(b.model); return answer(1) } sent.push(b); return reply(sent.length, signal) } },
    benchmarks: {
      list: async () => ({ available: true, runs: [...kept] }),
      save: async (r: Result) => { save?.(); const run = { ...r, id: kept.length + 1, at: 1000 + kept.length }; kept.unshift(run); return run },
      remove: async (id: number) => { kept.splice(kept.findIndex((r) => r.id === id), 1) },
    },
  } as unknown as Api
  return { api, sent, warm, kept }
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
test("each alias gets the four prompts in the fixed order, after a warm-up, and is kept with its set-up", async () => {
  const c = client((n) => answer(n)), b = createBench(c.api)
  await b.start(rig, plan("a", "b"), false)
  expect(c.sent.map((s) => [s.model, s.max_tokens])).toEqual(["a", "b"].flatMap((m) => [1200, 8192, 1200, 32].map((n) => [m, n])))
  expect(c.warm).toEqual(["a", "b"])
  const { runs, running } = b.snapshot()
  expect([running, runs!.map((r) => [r.model, r.id, r.setup, r.rows.conv.tps, r.shared])]).toEqual([false, [["b", 2, ["of b"], 5, false], ["a", 1, ["of a"], 1, false]]])
  const later = createBench(c.api)
  await later.load()
  expect(later.snapshot().runs).toEqual(runs) // another browser sees the same
})
test("another request during one alias marks only that one", async () => {
  const b = createBench(client((n) => { if (n === 2) b.noteTraffic(); return answer(n) }).api)
  await b.start(rig, plan("a", "b"), false)
  expect(b.snapshot().runs!.map((r) => r.shared)).toEqual([false, true])
})
test("the run before is the same alias's, and the newest of each stand fastest first", () => {
  const run = (id: number, model: string, tps: number) => ({ id, model, at: id, rows: Object.fromEntries(ORDER.map((o) => [o, { tps, n: 1, est: false }])) }) as unknown as Result
  const runs = [run(4, "a", 50), run(3, "b", 80), run(2, "a", 40), run(1, "a", 90)]
  expect([before(runs, runs[0])?.id, before(runs, runs[1])?.id, newest(runs).map((r) => r.id)]).toEqual([2, undefined, [3, 4]])
})
test("a failed step keeps what was finished and says where it stopped", async () => {
  const b = createBench(client((n) => { if (n === 6) throw new Error("model is asleep"); return answer(1) }).api)
  await b.start(rig, plan("a", "b", "c"), false)
  expect([b.snapshot().runs!.map((r) => r.model), b.snapshot().note, b.snapshot().running]).toEqual([["a"], "The benchmark stopped at b: model is asleep", false])
})
test("a result the server cannot keep is still shown, also after the list is read again", async () => {
  const b = createBench(client(() => answer(3), () => { throw new Error("disk full") }).api)
  await b.start(rig, plan("a"), false)
  await b.load()
  expect([b.snapshot().runs!.map((r) => [r.model, r.id]), b.snapshot().note]).toEqual([[["a", undefined]], "The result of a was not saved; it is gone when the page is reloaded: disk full"])
  await b.remove(b.snapshot().runs![0])
  expect(b.snapshot().runs).toEqual([])
})
test("a run can be deleted", async () => {
  const c = client(() => answer(3)), b = createBench(c.api)
  await b.start(rig, plan("a", "b"), false)
  await b.remove(b.snapshot().runs![0])
  expect([b.snapshot().runs!.map((r) => r.model), c.kept.map((r) => r.model)]).toEqual([["a"], ["a"]])
})
test("cancel stops the requests and saves nothing", async () => {
  let release!: (v: unknown) => void, aborted: AbortSignal | undefined, begun!: () => void
  const first = new Promise<void>((r) => { begun = r })
  const c = client((_, signal) => { aborted = signal; begun(); return new Promise((r) => { release = r }) }), b = createBench(c.api)
  const run = b.start(rig, plan("a", "b"), false)
  await first
  b.cancel()
  release(answer(1))
  await run
  expect([aborted!.aborted, c.sent.length, c.kept, b.snapshot().running, b.snapshot().note]).toEqual([true, 1, [], false, "Cancelled. Nothing was saved."])
})
test("what was set for an alias, in words", () => {
  const alias = (adapters: string[], defaults: AliasRow["defaults"]) => ({ adapters, defaults, looped: false }) as unknown as AliasRow
  expect(setupOf(alias(["ucen", "swift"], { expert_mode: "auto-256-512", missed_q2: "drafts", prompt_mode: "performance", quality_mode: "quality", thinking_template: "chat" })))
    .toEqual(["Adapters ucen, swift", "Auto 256 to 512 experts", "2-bit copies for drafts", "Short prompts in Performance", "Quality mode"])
  expect(setupOf(alias([], { expert_mode: "code", adaptive_k: 16 }), { expert_modes: [{ id: "code", name: "Code" }] as never })).toEqual(["Code experts", "Adaptive K up to 16"])
  // as the server stores it: "full"; an automatic list always reads so, and does not say it
  expect(setupOf(alias([], { expert_mode: "code", expert_reads: "full" }))).toEqual(["code experts", "Prompts read with all experts"])
  expect(setupOf(alias([], { expert_mode: "auto-256-512", expert_reads: "full" }))).toEqual(["Auto 256 to 512 experts"])
  expect([setupOf(alias([], {})), setupOf(undefined)]).toEqual([[], []])
})

test("several at once: all tokens over the time they took together, and the mean of one", () => {
  const one = (predicted_ms: number, prompt_ms = 0) => ({ timings: { predicted_n: 100, predicted_ms, predicted_per_second: 1e5 / predicted_ms, prompt_n: 1000, prompt_ms, prompt_per_second: 1e6 / (prompt_ms || 1), draft_n: 40, draft_n_accepted: 20 } })
  // the first writes from 1 s to 3 s, the second from 2 s to 6 s: 200 tokens in 5 s
  expect(together("conv", [{ answer: one(2000), end: 3000 }, { answer: one(4000), end: 6000 }], 0)).toEqual({ tps: 40, n: 200, est: false, each: 37.5, acc: 50, len: 1.25 })
  // read from 1 s to 2 s and from 2 s to 4 s, then written for 0.5 s
  expect(together("prefill", [{ answer: one(500, 1000), end: 2500 }, { answer: one(500, 2000), end: 4500 }], 0)).toEqual({ tps: 2000 / 3, n: 2000, est: false, each: 750 })
  expect(together("prose", [{ answer: { usage: { completion_tokens: 50 } }, end: 3000 }, { answer: { usage: { completion_tokens: 50 } }, end: 3000 }], 1000)).toMatchObject({ tps: 50, n: 100, est: true })
  expect(together("prose", [{ answer: {}, end: 1 }], 0)).toBeNull()
})
test("four at once send each prompt four times, documents that differ, and are held against runs of four", async () => {
  const c = client((n) => answer(n)), b = createBench(c.api)
  await b.start(rig, plan("a"), false)
  await b.start(rig, plan("a"), false, 4)
  expect([c.sent.length, new Set(c.sent.slice(-4).map((s) => JSON.stringify(s))).size]).toEqual([20, 4])
  const runs = b.snapshot().runs!
  expect([runs.map((r) => r.parallel), before(runs, runs[0]), newest(runs).length]).toEqual([[4, undefined], undefined, 2])
})
test("one of several that fails ends the others", async () => {
  let gone = 0
  const b = createBench(client((n, signal) => { if (n === 2) throw new Error("full"); return new Promise((_, no) => signal!.addEventListener("abort", () => { gone++; no(new Error("aborted")) })) }).api)
  await b.start(rig, plan("a"), false, 4)
  expect([gone, b.snapshot().note]).toEqual([3, "The benchmark stopped at a: full"])
})
