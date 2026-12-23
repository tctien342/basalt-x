import { expect, it } from "bun:test"

import { spent, step, type Way } from "../way"

it("adds up each part over all rounds, and stands still while it waits for the user", () => {
  let w: Way = { at: "reading", since: 0, spent: {} }
  for (const [at, now] of [["thinking", 1000], ["tool", 3000], [null, 4000], ["tool", 60_000], ["reading", 61_000], ["writing", 61_500]] as const) w = step(w, at, now)
  expect((["reading", "thinking", "tool", "writing"] as const).map((p) => spent(w, p, 63_500))).toEqual([1.5, 2, 2, 2])
  expect(step(w, "writing", 70_000)).toBe(w)
  w = step(w, null, 64_000)
  expect(spent(w, "writing", 99_000)).toBe(2.5)
})
