import { expect, test } from "bun:test"

import { squares } from "../sketch"
import { LAYERS, lookups, plates, SHELF } from "../training"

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
test("the plates come from far to near", () => {
  const all = plates()
  expect(all).toHaveLength(SHELF.cols * SHELF.rows)
  expect(all[0][0]).toBeGreaterThan(all.at(-1)![0])
})
