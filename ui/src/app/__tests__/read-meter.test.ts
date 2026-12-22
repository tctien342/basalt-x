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
test("nothing is made up for the time before the page was open", () => {
  const m = createReadMeter()
  m.push([idle, idle], T)
  const [a, b] = m.last60(T + 1000)
  expect([a.length, a.slice(-3), b.slice(-3)]).toEqual([60, [null, 0, 0], [null, 0, 0]])
})
