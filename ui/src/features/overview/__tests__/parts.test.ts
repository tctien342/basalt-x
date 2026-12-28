// The words and figures to the parts of the 3D picture.
import { expect, test } from "bun:test"

import type { Frame } from "@/app/engine"
import { explained, lookedUp } from "../parts"

const frame = (over: object) => ({ engine: { model: "qwen", expert_slots: 90, expert_slots_primary: 30, expert_total: 200 }, live: { state: "idle", slots: { active: 0, total: 4, system: 1 } }, slots: [], requests: [], experts_map: { tier: [0, 1, 2, 2], routed: [0, 0, 0, 0], recent: [] }, gaps: null, ...over }) as unknown as Frame
const part = (f: Frame, id: string) => explained(f, null).find((p) => p.id === id)!
const figures = (f: Frame, id: string) => Object.fromEntries(part(f, id).figures.map((x) => [x.label, x.value]))

test("at rest the blocks are there, and what does not go on says so", () => {
  const all = explained(frame({}), null)
  expect(all.filter((p) => p.on).map((p) => p.id)).toEqual(["blocks", "table"])
  expect(all.filter((p) => !p.on && !p.rests)).toEqual([])
  expect(figures(frame({}), "wind")).toEqual({ "Slots at work": "0 of 3" })
})
test("a card has the number it has in the machine", () => {
  expect(figures(frame({ hardware: { gpus: [{ index: 1 }, { index: 0 }] } }), "blocks")).toEqual({ "On Card 1": "30", "On Card 0": "60", "Only in RAM": "110" })
})
test("lookups are shares of the places they went to", () => {
  expect(lookedUp(frame({}))).toBeNull()
  expect(lookedUp(frame({ experts_map: { tier: [0, 1, 2, 2], routed: [2, 0, 1, 1] } }))).toEqual([{ place: 0, share: 0.5 }, { place: 2, share: 0.5 }])
})
test("slots at work are strands in their colours, with their speed, and light their rings", () => {
  const f = frame({ live: { state: "generating", tok_s: 88, slots: { total: 4 } }, reading: 1700, slots: [{ state: "decoding", is_processing: true, tok_s: 88, model: "qwen" }, { state: "prefill", is_processing: true, prompt_tokens: 100, prefill_done: 40, model: "qwen-coder" }] })
  expect(part(f, "wind").figures.map((x) => [x.value, x.color])).toEqual([["Generating 88.0 tok/s", "var(--s0)"], ["Reading 40% read", "var(--s1)"]])
  expect(figures(f, "rings")).toEqual({ Reading: "1,700 tok/s", Writing: "88 tok/s" })
  expect(["wind", "rings", "table"].map((id) => part(f, id).on)).toEqual([true, true, true])
})
test("expert lists, words that take more, and adapters are named by slot", () => {
  const f = frame({ slots: [{ state: "decoding", is_processing: true, loras: ["swift"], experts: { name: "coder", kept: 256, of: 512, k: { least: 10, most: 16, mean: 11.5 } } }] })
  expect(figures(f, "picks")).toEqual({ "Slot 1 may use": "256 of 512", "Slot 1, experts a word": "11.5", "Slot 1, LoRA": "swift" })
})
test("what is throttled is a part of its own, and a power limit is only told", () => {
  const f = (throttle: string, throttled: number) => frame({ hardware: { gpus: [{ throttle, temp: 60 }], thermals: { ram: [{ cpu: 0, channel: 0, temp: 78, throttled }], cpu: [], ssd: [], ram_errors: null } } })
  expect([part(f("", 0), "heat").on, part(f("power cap", 0), "heat").on, part(f("", 0.2), "heat").on]).toEqual([false, false, true])
  expect(figures(f("", 0.2), "heat")).toEqual({ RAM: "Throttled 20%, 78 °C" })
})
test("copies: memory, use and hits of now", () => {
  const c = { held: 50, room: 100, target: 100, experts: 200, bytes: 1048576, linked: 0, loading: 0, loaded: 0, missed: 10, allowed: 10, used: 5, read_missed: 0, read_used: 0 }
  expect(figures(frame({ expert_copies: c }), "copies")).toMatchObject({ Copies: "50 of 200 experts", "Used a second": "0", "Hits since the start": "50%" })
  expect(figures(frame({ expert_copies: c, copies_lately: { seconds: 5, missed: 100, allowed: 100, used: 90, read_missed: 0, read_used: 0 } }), "copies")).toMatchObject({ "Used a second": "18", "Hits now": "90%" })
})
test("vectors that are made say how far, and those that wait say why", () => {
  const f = (waits: string | null) => frame({ live: { state: "idle", slots: { total: 4 }, indexing: { source: "a", name: "Docs", done: 45, total: 100, per_s: 12, waits, layers: [16, 48] } } })
  expect([part(f(null), "vectors").rests, figures(f(null), "vectors")]).toEqual([undefined, { Docs: "45 of 100", Speed: "12 a second", "Layers used": "16 of 48" }])
  expect([part(f("a request is running"), "vectors").on, part(f("a request is running"), "vectors").rests]).toEqual([false, "They wait until nobody asks"])
})
test("a part that can be seen now does not say that it rests", () => {
  const slot = { id: 0, n_ctx: 1000, is_processing: true, state: "decoding", tok_s: 40, experts: { kept: 512, of: 512, k: { least: 7, most: 16, mean: 9 } } }, f = frame({ live: { state: "generating", tok_s: 40, slots: { total: 4 } }, slots: [slot] })
  for (const id of ["wind", "rings", "picks"]) expect([id, part(f, id).on, part(f, id).rests]).toEqual([id, true, undefined])
  for (const id of ["wind", "rings", "picks", "training"]) expect([part(frame({}), id).on, !!part(frame({}), id).rests]).toEqual([false, true])
})
