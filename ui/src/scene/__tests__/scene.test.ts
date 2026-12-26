import { expect, test } from "bun:test"

import type { Frame } from "@/app/engine"
import type { Overview, Summary } from "@/features/train/domain"
import { copies, createFollower, filled, heat, places, rests, showOf, streams, training } from "../feed"
import { blocks, flights, LATE, pass, PILE, seats, copySheets, spread, type TrainingMode } from "../training"

test("every sampled expert gets its own place, layers from left to right", () => {
  const { side, at } = blocks(576)
  expect(side).toBe(6)
  expect(new Set(at.map(String)).size).toBe(576)
  expect([at[0][0], at[575][0]]).toEqual([-5.25, 5.25])
  expect(blocks(0).at).toEqual([])
})
test("a slot's stream follows its state, and its rate stays in 0..1", () => {
  const f = { live: { prefill_tok_s_mean: 5000 }, slots: [{ state: "prefill" }, { state: "decoding", tok_s: 50 }, { state: "idle" }, { state: "decoding", tok_s: null }] } as unknown as Frame
  expect(streams(f)).toEqual([{ mode: "read", rate: 1 }, { mode: "write", rate: 0.5 }, { mode: "off", rate: 0 }, { mode: "write", rate: 0 }])
  expect(streams({ live: {} } as unknown as Frame)).toEqual([])
})
test("a slot that may pick a part of the experts sends that along; one that chooses reads with all of them", () => {
  const at = (state: string, experts: object) => streams({ live: {}, slots: [{ state, tok_s: 50, experts }] } as unknown as Frame)[0]
  expect(at("decoding", { kept: 256, of: 512 })).toEqual({ mode: "write", rate: 0.5, keep: 0.5 })
  expect(at("prefill", { kept: 256, of: 512 }).keep).toBe(0.5)
  expect([at("prefill", { kept: 256, of: 512, auto: true }).keep, at("decoding", { kept: 256, of: 512, auto: true }).keep]).toEqual([1, 0.5])
  expect(streams({ live: {}, slots: [{ state: "decoding", tok_s: 50, loras: ["a", "b"] }] } as unknown as Frame)[0]).toEqual({ mode: "write", rate: 0.5, loras: 2 })
  const k = { least: 7, most: 16, mean: 9 }
  expect(at("decoding", { kept: 512, of: 512, k })).toEqual({ mode: "write", rate: 0.5, fan: k })
  expect(at("prefill", { kept: 512, of: 512, k })).toEqual({ mode: "read", rate: 0 })
})
test("a share of the experts is the same share of the blocks in every layer", () => {
  const own = spread(576, 36)
  for (let l = 0; l < 16; l++) expect([0.25, 0.5, 0.75].map((k) => own.slice(l * 36, l * 36 + 36).filter((v) => v < k).length)).toEqual([9, 18, 27])
  expect(spread(40, 36).length).toBe(40)
})
test("the piles of copies are as high as their memory, a new sheet slides out of the one under it, and more use sends more of them", () => {
  const f = (expert_copies: object | null, copies_lately: object | null = null) => copies({ live: {}, expert_copies, copies_lately } as unknown as Frame), c = { room: 500, held: 250, experts: 1000, bytes: 1 }
  expect([f(null), f(c), f(c, { used: 300, read_used: 100, seconds: 4 })]).toEqual([null, { room: 0.5, held: 0.25, used: 0 }, { room: 0.5, held: 0.25, used: 100 }])
  expect([copySheets(0).length, copySheets(32).length, copySheets(999).length]).toEqual([0, 32, PILE.sheets])
  const top = (many: number) => copySheets(many).find((s) => s.n === 32)!.at[1], under = copySheets(33).find((s) => s.n === 28)!.at[1]
  expect(top(32.01) - under).toBeCloseTo(0.01 * PILE.gap)
  expect(top(33) - under).toBeCloseTo(PILE.gap)
  expect(flights(0)).toBe(0)
  expect([flights(10) >= 2, flights(3000) > flights(300), flights(1e6)]).toEqual([true, true, 18])
})
test("held work stands still, whatever its slot says", () => {
  expect(streams({ live: {}, slots: [{ state: "decoding", tok_s: 50, held: true }] } as unknown as Frame)).toEqual([{ mode: "hold", rate: 0 }])
})
test("the blocks are in place as far as the model is: none without one, some while it loads, all else", () => {
  const at = (live: object) => filled({ live } as unknown as Frame)
  expect([at({ state: "unloaded" }), at({ state: "loading", load: { percent: 40 } }), at({ state: "loading" }), at({ state: "asleep" }), at({ state: "generating" })]).toEqual([0, 0.4, 0, 1, 1])
})
test("heat has a value per expert even when use is missing", () => {
  expect(heat([4, 1], 3)).toEqual([1, 0.5, 0])
  expect(heat(undefined, 2)).toEqual([0, 0])
})
test("a map with hardly any lookups does not repaint the blocks", () => {
  expect(places({ tier: [1, 1], routed: [0, 0.4] }, [0, 1])).toEqual([0, 1])
  expect(places({ tier: [1, 1], routed: [80, 90] }, [0, 1])).toEqual([1, 1])
  expect(places({ tier: [1, 1], routed: [0, 0] }, [])).toEqual([1, 1])
})
const job = (over: object = {}) => ({ id: "a", name: "a", state: "running", mode: "now", pack: false, progress: null, why: null, ...over }) as unknown as Summary
const overview = (j: Summary, runner: object = {}) => ({ available: true, runner: { state: "training", job: "a", why: null, ...runner }, jobs: [j] }) as unknown as Overview

test("only the job that holds the cards is shown, and the engine rests for it unless the result is tried", () => {
  expect(showOf(undefined)).toBeNull()
  expect(showOf(overview(job({ state: "queued" }), { state: "waiting" }))).toBeNull()
  expect(showOf(overview(job({ state: "paused", pack: true }), { state: "waiting" }))).toBeNull()   // a server without `card`: the engine is simply awake again
  const lora = showOf(overview(job()))!
  expect([lora.card, lora.over, rests(lora)]).toEqual([null, false, true])
  expect(rests(showOf(overview(job({ state: "evaluating" }))))).toBe(false)
  expect(rests(showOf(overview(job({ pack: true }))))).toBe(true)
})
test("a pack beside the engine: the engine never rests, and a pause for a chat stays in the picture", () => {
  const lent = showOf(overview(job({ pack: true }), { card: "lent" }))!
  expect([lent.card, rests(lent)]).toEqual(["lent", false])
  expect(showOf(overview(job({ pack: true, state: "paused" }), { state: "waiting", card: "engine" }))?.card).toBe("engine")
  expect(showOf(overview(job({ pack: true, state: "paused", mode: "night" }), { state: "waiting", card: "engine" }))).toBeNull()
  expect(showOf(overview(job(), { card: "lent" }))?.card).toBeNull()   // a LoRA has both cards, whatever is said
})
test("an ended training stays for a moment and says how it ended; one that ended before is not brought back", () => {
  const follow = createFollower(), idle = { state: "idle", job: null }
  expect(follow(overview(job({ state: "done" }), idle), 0)).toBeNull()
  expect(follow(overview(job()), 1000)?.over).toBe(false)
  const end = follow(overview(job({ state: "failed" }), idle), 2000)
  expect([end?.over, training(end)?.mode]).toEqual([true, "failed"])
  expect(follow(overview(job({ state: "failed" }), idle), 13_000)?.over).toBe(true)
  expect(follow(overview(job({ state: "failed" }), idle), 14_001)).toBeNull()
  expect(follow(overview(job({ state: "failed" }), idle), 15_000)).toBeNull()
})
test("the picture says loading, learning, resting and trying apart", () => {
  const of = (j: object, runner: object = {}) => { const t = training(showOf(overview(job(j), runner))); return t && [t.kind, t.mode, t.done] }
  expect(training(null)).toBeNull()
  expect(of({})).toEqual(["lora", "start", 0])
  expect(of({ progress: { step: 42, total: 168 } })).toEqual(["lora", "learn", 0.25])
  expect(of({ pack: true, progress: { step: 0, total: 26, tok_s: 184 } }, { card: "lent" })).toEqual(["pack", "learn", 0])   // its first round takes ten minutes
  expect(of({ pack: true, progress: { step: 0, total: 26, tok_s: 0 } }, { card: "lent" })).toEqual(["pack", "start", 0])
  expect(of({ state: "pausing", progress: { step: 42, total: 168 } })).toEqual(["lora", "rest", 0.25])
  expect(of({ state: "evaluating" })).toEqual(["lora", "test", 1])
  expect(of({ pack: true, progress: { step: 4, total: 40 } }, { card: "lent" })).toEqual(["pack", "learn", 0.1])
  expect(of({ pack: true, progress: { step: 4, total: 40 } }, { card: "returning" })).toEqual(["pack", "rest", 0.1])
})
test("names come one by one from the trainer, or are only counted; a LoRA has none", () => {
  const show = showOf(overview(job({ pack: true, progress: { step: 3, total: 41, names: { all: 3, learnt: 2 } } })))
  expect(training(show, { names: { all: 2, learnt: 1, each: [{ name: "x", learnt: true }, { name: "y", learnt: false }] } })?.names).toEqual([{ key: "x", learnt: true }, { key: "y", learnt: false }])
  expect(training(show)?.names.map((n) => n.learnt)).toEqual([true, true, false])
  expect(training(showOf(overview(job())))?.names).toEqual([])
})
test("a LoRA's light runs forward and then back; a test only forward; a pause and an end have none", () => {
  const ways = (mode: TrainingMode) => new Set(Array.from({ length: 60 }, (_, i) => pass("lora", mode, i / 10)).filter((p) => p.strength > 0).map((p) => p.way))
  expect((["learn", "test", "rest", "done", "failed", "start"] as const).map((m) => [...ways(m)])).toEqual([[1, -1], [1], [], [], [], []])
  expect(pass("lora", "learn", 1).at).toBeGreaterThan(pass("lora", "learn", 0.5).at)
  expect(pass("lora", "learn", 4).at).toBeLessThan(pass("lora", "learn", 3).at)
})
test("a pack's light leaves the bowl, goes up through the layers and comes back stronger, until the last ray is in the bowl", () => {
  const all = Array.from({ length: 58 }, (_, i) => pass("pack", "learn", i / 10)).filter((p) => p.strength > 0), up = all.filter((p) => p.way === 1), down = all.filter((p) => p.way === -1)
  expect(up.every((p, i) => !i || p.lift > up[i - 1].lift)).toBe(true)
  expect(down.every((p, i) => !i || p.lift < down[i - 1].lift)).toBe(true)
  expect([up[0].lift, Math.max(...all.map((p) => p.lift)) > 1.8, down.at(-1)!.lift < 0.1 - LATE, down[0].strength > up[0].strength]).toEqual([0, true, true, true])
})
test("a pack that computes has plates for its light before its names are sent", () => {
  const names = (job_: object) => training(showOf(overview(job({ pack: true, ...job_ }), { card: "lent" })))!.names
  expect(names({ progress: { step: 2, tok_s: 170 } }).length).toBeGreaterThan(100)
  expect(names({ progress: { step: 2, names: { all: 3, learnt: 1 } } }).map((n) => n.learnt)).toEqual([true, false, false])
  expect(names({ progress: {} })).toEqual([])
})
test("a name keeps its plate, and no two names share one while there are plates left", () => {
  const many = Array.from({ length: 400 }, (_, i) => `name ${i}`), all = seats(many, 651)
  expect([new Set(all).size, all.every((n) => n >= 0 && n < 651)]).toEqual([400, true])
  expect(seats(["a", "b"], 651)).toEqual(seats(["a", "b"], 651))
  expect(new Set(seats(["same", "same"], 651)).size).toBe(2)
  expect(seats(many, 50).every((n) => n < 50)).toBe(true)   // more names than plates: they share
})
test("the system slot beats while it decides and rests else", () => {
  const f = { live: {}, slots: [{ state: "prefill", system: true, is_processing: true }, { state: "idle", system: true }] } as unknown as Frame
  expect(streams(f)).toEqual([{ mode: "read", rate: 1, system: true }, { mode: "off", rate: 0, system: true }])
})
