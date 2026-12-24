import { expect, test } from "bun:test"

import type { SlotRow } from "@/api/types"
import { createReadMeter } from "../read-meter"

const T = 1_000_000_000
const row = (over: object) => ({ state: "prefill", started: T / 1000, prompt_tokens: 60_000, prefill_done: null, reused: null, prompt_ms: null, ttft_s: null, ...over }) as unknown as SlotRow
const idle = { state: "idle", started: null } as unknown as SlotRow

test("what came from the cache never counts as read", () => {
  const m = createReadMeter()
  m.push([idle], T)
  m.push([row({})], T + 200)
  m.push([row({ prefill_done: 59_900 })], T + 1000)
  expect(m.last60(T + 1000)[0].slice(-2)).toEqual([0, 0])
  m.push([row({ state: "decoding", prefill_done: 60_000, reused: 59_500, prompt_ms: 1000, ttft_s: 2 })], T + 2000)
  expect(m.last60(T + 2000)[0].slice(-3)).toEqual([0, 500, 0])
})
test("marks seconds apart are spread over the time between them, then the exact figures take their place", () => {
  const m = createReadMeter()
  m.push([row({ prefill_done: 10_000 })], T)
  m.push([row({ prefill_done: 18_000 })], T + 4000)
  expect(m.last60(T + 4000)[0].slice(-5)).toEqual([2000, 2000, 2000, 2000, 0])
  m.push([row({ state: "decoding", prefill_done: 60_000, reused: 0, prompt_ms: 6000, ttft_s: 6 })], T + 6000)
  m.push([row({ state: "decoding", prefill_done: 60_000, reused: 0, prompt_ms: 6000, ttft_s: 6 })], T + 7000)   // counted once
  expect(m.last60(T + 7000)[0].slice(-8)).toEqual([10_000, 10_000, 10_000, 10_000, 10_000, 10_000, 0, 0])
})
test("the speed now is that of the last seconds, not the mean since the read began", () => {
  const m = createReadMeter(), at = (s: number, ...done: (number | null)[]) => { m.push(done.map((d) => (d === null ? idle : row({ prefill_done: d }))), T + s * 1000); return m.speed() }
  expect([at(0, 0), at(1, 1000)]).toEqual([null, null])                       // one mark says nothing: what came from the cache may be in it
  expect(at(3, 2000)).toBe(500)                                               // a slow start ...
  expect([at(4, 2000), at(5, 6000), at(8, 12_000), at(11, 18_000)]).toEqual([500, 1250, 2000, 2000])   // ... is forgotten soon; no news keeps the last figure
  expect(at(12, 18_000, 5000)).toBe(2000)                                     // a second slot adds its own once it is known
  expect(at(13, 22_000, 6000)).toBe(3000)
  m.push([row({ state: "decoding", prefill_done: 60_000, reused: 0, prompt_ms: 20_000, ttft_s: 20 })], T + 20_000)
  expect(m.speed()).toBeNull()                                                // the read is over
})
test("nothing is made up for the time before the page was open", () => {
  const m = createReadMeter()
  m.push([idle, idle], T)
  const [a, b] = m.last60(T + 1000)
  expect([a.length, a.slice(-3), b.slice(-3)]).toEqual([60, [null, 0, 0], [null, 0, 0]])
})
