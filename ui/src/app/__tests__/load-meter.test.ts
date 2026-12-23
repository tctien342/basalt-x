import { expect, test } from "bun:test"

import { createLoadMeter } from "../load-meter"

test("a reading stands until the next one, and a silence becomes a gap", () => {
  const m = createLoadMeter(), t = 1_000_000_000
  m.push(10, t); m.push(null, t + 1000); m.push(30, t + 3000)
  expect(m.last60(t + 3500).slice(-5)).toEqual([null, 10, 10, 10, 30])
  expect(m.last60(t + 10_000).slice(-4)).toEqual([30, null, null, null])
  expect(m.last60(t + 3500)).toHaveLength(60)
})
