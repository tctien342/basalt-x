import { expect, test } from "bun:test"

import type { Frame } from "@/app/engine"
import type { Overview, Summary } from "@/features/train/domain"
import { createFollower, filled, heat, lentBlocks, places, rests, showOf, streams, training } from "../feed"
import { blocks, cells, deck, pass, SIDE, type TrainingMode } from "../training"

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
test("the lent blocks are those of card 1 before it was lent, whatever the engine says of them since", () => {
  const lent = showOf(overview(job({ pack: true }), { card: "lent" }))
  expect(lentBlocks(lent, [0, 1, 1], [0, 2, 0])).toEqual([false, true, true])
  expect(lentBlocks(lent, [], [0, 2, 0])).toEqual([false, true, false])
  expect(lentBlocks(showOf(overview(job({ pack: true }), { card: "returning" })), [0, 1, 1], [0, 1, 1])).toBeNull()
})

test("a LoRA's light runs forward and then back; a test only forward; a pause and an end have none", () => {
  const ways = (mode: TrainingMode) => new Set(Array.from({ length: 60 }, (_, i) => pass("lora", mode, i / 10)).filter((p) => p.strength > 0).map((p) => p.way))
  expect((["learn", "test", "rest", "done", "failed", "start"] as const).map((m) => [...ways(m)])).toEqual([[1, -1], [1], [], [], [], []])
  expect(pass("lora", "learn", 1).at).toBeGreaterThan(pass("lora", "learn", 0.5).at)
  expect(pass("lora", "learn", 4).at).toBeLessThan(pass("lora", "learn", 3).at)
})
test("a pack's light leaves the table, goes up through the layers and comes back stronger into the table", () => {
  const all = Array.from({ length: 43 }, (_, i) => pass("pack", "learn", i / 10)).filter((p) => p.strength > 0), up = all.filter((p) => p.way === 1), down = all.filter((p) => p.way === -1)
  expect(up.every((p, i) => !i || p.lift > up[i - 1].lift)).toBe(true)
  expect(down.every((p, i) => !i || p.lift < down[i - 1].lift)).toBe(true)
  expect([up[0].lift, Math.max(...all.map((p) => p.lift)) > 1.8, down.at(-1)!.lift < 0.1, down[0].strength > up[0].strength]).toEqual([0, true, true, true])
})
test("a name keeps its cell, no two names share one, and few names keep apart", () => {
  const many = Array.from({ length: 400 }, (_, i) => `name ${i}`)
  expect(new Set(cells(many).map(String)).size).toBe(400)
  expect(cells(["a", "b"])).toEqual(cells(["a", "b"]))
  expect(new Set(cells(["same", "same"]).map(String)).size).toBe(2)
  const few = cells(many.slice(0, 40))
  expect(few.every(([x, z], i) => few.every(([u, v], j) => i === j || Math.max(Math.abs(x - u), Math.abs(z - v)) > 0.5))).toBe(true)
})
test("lent blocks go under the pipe, in their layer, each to a place of its own", () => {
  const { at, side } = blocks(576), lent = at.map((_, i) => i % 2 === 1), { by, top, bottom } = deck(at, lent, side)
  expect(by.filter((_, i) => !lent[i]).every((v) => v.every((n) => n === 0))).toBe(true)
  const there = at.map((p, i) => p.map((v, k) => (v + by[i][k]).toFixed(3))).filter((_, i) => lent[i])
  expect(new Set(there.map(String)).size).toBe(288)
  expect(there.every(([, y]) => Number(y) < top && Number(y) > bottom)).toBe(true)
  expect(top).toBeLessThan(-SIDE / 2)
})
