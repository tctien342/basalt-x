import { expect, test } from "bun:test"

import type { SlotRow } from "@/api/types"
import { createReadMeter } from "../read-meter"

const slot = (over: object) => ({ started: 5, prefill_done: 0, reused: 0, ...over }) as unknown as SlotRow
const T = 1_000_000

test("each slot's reading is what its prompt gained, and nothing is made up for the time before", () => {
  const m = createReadMeter()
  m.push([slot({ prefill_done: 4000 }), slot({ started: null })], T)                                       // already half way when the page opened
  m.push([slot({ prefill_done: 6000 }), slot({ started: 9, prefill_done: 10_500, reused: 10_000 })], T + 1000)   // the second began meanwhile
  m.push([slot({ prefill_done: 6000 }), slot({ started: 9, prefill_done: 11_500, reused: 10_000 })], T + 2000)
  const [a, b] = m.last60(T + 2000)
  expect([a.length, a.slice(-4), b.slice(-4)]).toEqual([60, [null, 0, 2000, 0], [null, 0, 500, 1000]])
})
test("two frames in one second add up, and a new request does not count the old one's tokens", () => {
  const m = createReadMeter()
  m.push([slot({ prefill_done: 100 })], T)
  m.push([slot({ prefill_done: 300 })], T + 1000)
  m.push([slot({ prefill_done: 700 })], T + 1700)
  m.push([slot({ started: 6, prefill_done: 50, reused: 50 })], T + 2100)
  expect(m.last60(T + 2100)[0].slice(-3)).toEqual([0, 600, 0])
})
