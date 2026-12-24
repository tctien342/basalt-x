import { expect, test } from "bun:test"

import { squares } from "../sketch"
import { BOWL, heldPlates, LAYERS, lookups, plates, SIDE, waves } from "../training"

test("a square of the flat picture has the place of most of its experts and their use", () => {
  const tier = Array.from({ length: 576 }, (_, i) => (i < 36 ? 2 : i % 6 === 0 ? 1 : 0)), all = squares(tier, tier.map(() => 0.5))
  expect(all).toHaveLength(LAYERS * 6)
  expect(all.slice(0, 6).every((c) => c.tier === 2)).toBe(true)
  expect(all.slice(6).every((c) => c.tier === 0 && c.heat === 0.5)).toBe(true)
  expect(squares([], []).every((c) => c.tier === -1 && c.heat === 0)).toBe(true)
})
test("only a slot at work looks something up, and a faster one more", () => {
  expect([lookups("off", 1), lookups("hold", 1)]).toEqual([0, 0])
  expect(lookups("read", 1)).toBeGreaterThan(lookups("read", 0))
  expect(lookups("write", 0)).toBeGreaterThan(0)
})
test("more lookups make more and faster waves, and there is one at rest too", () => {
  const rest = waves(0), some = waves(15), many = waves(500)
  expect(rest.every).toBeLessThan(10)
  expect(some.every).toBeLessThan(rest.every); expect(many.every).toBeLessThan(some.every)
  expect(some.speed).toBeGreaterThan(rest.speed); expect(many.speed).toBeGreaterThan(some.speed)
})
test("the plates stand apart on a bowl under the pipe, look to its middle and come from far to near, also after a while", () => {
  for (const all of [plates(), plates(1234.5)]) {
  for (const [i, { at: [x, y, z], up }] of all.entries()) {
    expect(y).toBeLessThan(-SIDE / 2); expect(y).toBeGreaterThanOrEqual(BOWL.bottom)
    expect(Math.hypot(...up)).toBeCloseTo(1); expect(up[0] * x + up[2] * z).toBeLessThanOrEqual(0)
    for (const other of all.slice(i + 1)) expect(Math.hypot(other.at[0] - x, other.at[2] - z)).toBeGreaterThan(0.3)
  }
  expect(all[0].at[0]).toBeGreaterThan(all.at(-1)!.at[0])
  expect(all.every(({ at: [x, , z] }) => Math.hypot(x / BOWL.x, z / BOWL.z) > BOWL.hole - 0.01)).toBe(true)
  expect(new Set(all.map((p) => p.id)).size).toBe(all.length)
  }
})
test("the plates held in RAM grow with the row cache and leave the last ring to the SSD", () => {
  const all = plates(), rim = Math.max(...all.map((p) => p.r))
  expect([heldPlates(0), heldPlates(-1)]).toEqual([0, 0])
  expect(heldPlates(0.5)).toBeGreaterThan(0); expect(heldPlates(5)).toBe(heldPlates(1))
  expect(all.filter((p) => p.r === rim).every((p) => p.id >= heldPlates(1))).toBe(true)
})
