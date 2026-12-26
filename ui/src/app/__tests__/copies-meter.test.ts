import { expect, test } from "bun:test"

import type { ExpertCopies } from "@/api/types"
import { createCopiesMeter } from "../copies-meter"

const at = (n: number, over: Partial<ExpertCopies> = {}): ExpertCopies => ({ held: 10, room: 20, target: 20, experts: 100, bytes: 1000, linked: 0, loading: 0, loaded: 10, missed: 10 * n, allowed: 5 * n, used: 4 * n, read_missed: 0, read_used: 0, ...over })
const T = 1_000_000_000

test("the last seconds are the difference of two readings; one reading says nothing", () => {
  const m = createCopiesMeter()
  m.push(at(100), T)
  expect(m.lately()).toBeNull()
  m.push(at(110), T + 1000); m.push(at(130), T + 2000)
  expect(m.lately()).toEqual({ missed: 300, allowed: 150, used: 120, read_missed: 0, read_used: 0, seconds: 2 })
})
test("what is older than five seconds does not count, so that use that ended is over", () => {
  const m = createCopiesMeter()
  m.push(at(100), T); m.push(at(200), T + 1000)
  for (let s = 2; s <= 7; s++) m.push(at(200), T + s * 1000)
  expect(m.lately()).toMatchObject({ allowed: 0, used: 0, seconds: 5 })
  m.push(at(900), T + 60_000)                                         // the page was hidden: no rate over a minute as if it were now
  expect(m.lately()).toBeNull()
})
test("a total that went back is an engine that started again: nothing is compared with the one before", () => {
  const m = createCopiesMeter()
  m.push(at(100), T); m.push(at(120), T + 1000); m.push(at(1), T + 2000)
  expect(m.lately()).toBeNull()
  m.push(at(3), T + 3000)
  expect(m.lately()).toMatchObject({ allowed: 10, used: 8, seconds: 1 })
  m.push(at(3, { loaded: 2 }), T + 4000)
  expect(m.lately()).toBeNull()
})
test("an engine without copies has no reading, and none is kept from before", () => {
  const m = createCopiesMeter()
  m.push(at(1), T); m.push(null, T + 1000); m.push(at(2), T + 2000)
  expect(m.lately()).toBeNull()
  m.push(undefined, T + 3000)
  expect(m.lately()).toBeNull()
})
