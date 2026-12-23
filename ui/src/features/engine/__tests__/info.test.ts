import { expect, test } from "bun:test"

import type { Frame } from "@/app/engine"
import { byPlace, drafting, machineFacts, modelView, pauses, shortCpu, took, type Model } from "../info"
import { priceBody, priceDraft } from "../prices"
import { bests, rig } from "../rig"

const loaded = (over: object = {}): Model => ({ id: "m", status: { value: "loaded" }, asleep: false, ...over }) as Model
const frame = (over: object = {}) => ({ engine: { model: "m" }, live: { state: "idle", queued: 0, slots: { active: 0, total: 4 } }, requests: [], gaps: null, models: [loaded()], ...over }) as unknown as Frame
const actions = (m: Model, f = frame()) => modelView(m, f, null).actions.map((a) => [a.label, a.path, a.off])

test("sleep and unload are off while the engine serves, and the reason is said", () => {
  expect(actions(loaded())).toEqual([["Sleep", "sleep", false], ["Unload", "unload", false]])
  const busy = frame({ live: { state: "generating", queued: 1, slots: { active: 2, total: 4 } } })
  const v = modelView(loaded(), busy, null)
  expect(v.actions.map((a) => a.off)).toEqual([true, true])
  expect([v.word, v.blocked]).toEqual(["Generating", "2 running, 1 waiting. The engine refuses to sleep or unload until they finish."])
})
test("with several models loaded each one's own counts decide", () => {
  const busy = frame({ live: { state: "generating", slots: { active: 1 } } })
  expect(modelView(loaded({ id: "other", running: 0, queued: 0 }), busy, null).actions.map((a) => a.off)).toEqual([false, false])
})
test("an asleep model wakes, a parked one wakes through a load, a missing one loads", () => {
  expect(actions(loaded({ asleep: true }))[0]).toEqual(["Wake", "wake", false])
  expect(actions(loaded({ parked_mib: 100 }))[0]).toEqual(["Wake", "load", false])
  expect(actions(loaded({ status: { value: "unloaded" } }))).toEqual([["Load", "load", false]])
  expect(actions(loaded({ status: { value: "failed", error: "no such file" } }))).toEqual([["Load", "load", true]])
})
test("one control at a time, and the models list says when it took", () => {
  const v = modelView(loaded(), frame(), { path: "unload", id: "m" })
  expect([v.word, v.actions.map((a) => a.off)]).toEqual(["Unloading", [true, true]])
  expect(took({ path: "unload", id: "m" }, [loaded()])).toBe(false)
  expect(took({ path: "unload", id: "m" }, [loaded({ status: { value: "unloaded" } })])).toBe(true)
  expect(took({ path: "sleep", id: "m" }, [loaded({ asleep: true })])).toBe(true)
  expect(took({ path: "wake", id: "m" }, [loaded({ asleep: true })])).toBe(false)
  expect(took({ path: "load", id: "m" }, [loaded({ status: { value: "loading" } })])).toBe(true)
})
test("loading shows its percentage", () => {
  const v = modelView(loaded({ status: { value: "loading" } }), frame({ live: { state: "loading", load: { percent: 40 }, slots: {} } }), null)
  expect([v.word, v.percent, v.actions[0].off]).toEqual(["Loading", 40, true])
})
test("machine facts leave out what the engine does not say and what a setting already says", () => {
  const facts = (engine: object) => Object.fromEntries(machineFacts(frame({ engine: { model: "m", quant: "Q5_K", ...engine } })).map((f) => [f.label, f.value]))
  expect("Quantisation" in facts({ quant: "Unknown" })).toBe(false)
  expect(facts({ batch_slots: 4, batch_slots_asked: 4 })).toEqual({ Quantisation: "Q5_K" })
  expect(facts({ batch_slots: 3, batch_slots_asked: 4 })).toEqual({ Quantisation: "Q5_K", "Conversations at the same time": "3" })
  expect(shortCpu("Intel(R) Xeon(R) CPU E5-2683 v4 @ 2.10GHz")).toBe("Intel Xeon E5-2683 v4")
})
test("drafting counts only requests that drafted; pauses are newest first", () => {
  const d = drafting(frame({ requests: [{ id: "a", drafts_offered: 10, drafts_accepted: 5 }, { id: "b" }, { id: "c", drafts_offered: 30, drafts_accepted: 30 }] }))
  expect([d.rows.map((r) => r.id), d.accepted, d.offered]).toEqual([["a", "c"], 35, 40])
  const p = pauses(frame({ gaps: { counts: { kv: 0, command: 2, window_gpu: 5 }, last: [{ t: 1, gap_ms: 60 }, { t: 2, gap_ms: 70 }] } }))!
  expect([p.total, p.causes[0].n, p.rows.map((r) => r.t)]).toEqual([7, 5, [2, 1]])
})
test("a pause keeps its key when its time shifts, also beside a twin; the newest is first", () => {
  const at = (dt: number, more: object[] = []) => pauses(frame({ gaps: { counts: { command: 2 }, last: [{ slot: 0, t: 1 + dt, gap_ms: 60, cause: "command" }, { slot: 0, t: 2 + dt, gap_ms: 60, cause: "command" }, ...more] } }))!.rows.map((r) => r.key)
  const first = at(0)
  expect(new Set(first).size).toBe(2)
  expect(at(0.004)).toEqual(first)
  expect(at(0, [{ slot: 1, t: 3, gap_ms: 80, cause: "kv" }]).slice(1)).toEqual(first)
})
test("guesses by place: the mean over the slots that wrote that far", () => {
  expect(byPlace(frame({ slots: [{ accept_pos: [0.8, 0.4] }, { accept_pos: [0.6] }, { accept_pos: [] }, {}] })).map((v) => +v.toFixed(3))).toEqual([0.7, 0.4])
  expect(byPlace(frame())).toEqual([])
})
test("prices: empty cache prices mean the input price", () => {
  expect(priceBody({ cost_input_per_million: "1,5", cost_output_per_million: "", cost_cache_write_per_million: "", cost_cache_hit_per_million: "0" }))
    .toEqual({ cost_input_per_million: 1.5, cost_output_per_million: 0, cost_cache_write_per_million: null, cost_cache_hit_per_million: 0 })
  expect(priceBody({ cost_input_per_million: "-1", cost_output_per_million: "", cost_cache_write_per_million: "", cost_cache_hit_per_million: "" })).toBeNull()
  expect(priceDraft({ cost_input_per_million: 2, cost_cache_write_per_million: 2, cost_cache_hit_per_million: 0 }))
    .toEqual({ cost_input_per_million: "2", cost_output_per_million: "", cost_cache_write_per_million: "", cost_cache_hit_per_million: "0" })
})
test("without a server best for reading, the fastest real read counts", () => {
  const f = frame({ best: {}, requests: [{ prompt_tokens: 3000, reused: 1000, prompt_ms: 1000 }, { prompt_tokens: 100, reused: 0, prompt_ms: 1 }] })
  expect(bests(f).prefill).toEqual({ rate: 2000, tokens: 2000, time: null, recent: true })
  expect(rig(frame({ models: [loaded({ asleep: true })] })).ready).toBe(false)
})
