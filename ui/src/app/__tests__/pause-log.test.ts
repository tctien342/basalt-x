import { expect, test } from "bun:test"

import { createPauseLog, together, type Gap } from "../pause-log"

const step = (t: number, ms: number, slots: number[], cause = "window_gpu"): Gap[] => slots.map((slot) => ({ slot, t, gap_ms: ms, cause }))

test("slots that waited in the same step are one pause, as long as the longest; the next step is another", () => {
  expect(together([...step(10.06, 58, [0, 1, 2, 4]), ...step(10, 63, [4, 0]), { slot: 1, t: 10.004, gap_ms: 80, cause: "kv" }])).toEqual([
    { t: 10, ms: 80, cause: "kv", slots: [0, 1, 4] }, { t: 10.06, ms: 58, cause: "window_gpu", slots: [0, 1, 2, 4] }])
})
test("what the engine tells again, some ms off, is the same pause; what it forgets stays, up to 60 of them", () => {
  const log = createPauseLog(), a = log.push({ engine_start: 5, last: [...step(10, 63, [2, 4]), ...step(10.06, 58, [0, 1])] })
  expect(a.map((p) => p.slots)).toEqual([[2, 4], [0, 1]])
  expect(log.push({ engine_start: 5.0006, last: step(10.063, 58, [0, 1]) })).toBe(a)
  const b = log.push({ engine_start: 5, last: [...step(10.06, 58, [1, 2]), ...step(11, 70, [0])] })
  expect(b.map((p) => [p.key, p.slots])).toEqual([[a[0].key, [2, 4]], [a[1].key, [0, 1, 2]], [b[2].key, [0]]])
  for (let i = 0; i < 100; i++) log.push({ engine_start: 5, last: step(20 + i, 70, [0]) })
  const full = log.push(null)
  expect([full.length, full[59].t, new Set(full.map((p) => p.key)).size]).toEqual([60, 119, 60])
  expect(log.push({ engine_start: 200, last: step(201, 70, [3]) }).map((p) => p.slots)).toEqual([[3]])   // the engine has started again
})
