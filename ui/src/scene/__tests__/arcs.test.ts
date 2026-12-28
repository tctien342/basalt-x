import { expect, test } from "bun:test"

import { arcs, glare, GLOW, zigzag } from "../arcs"

test("the lightning reaches every expert once, from one it has already reached, and the near ones first", () => {
  const places = Array.from({ length: 16 }, (_, i) => [(i * 7) % 5, (i * 3) % 7]), all = arcs(places), lit = new Map([[0, 0]])
  expect(all).toHaveLength(15)
  for (const { from, to, wait } of all) { expect(lit.get(from)).toBe(wait); expect(lit.has(to)).toBe(false); lit.set(to, wait + 1) }
  expect(lit.size).toBe(16)
  expect(arcs([[0, 0], [9, 0], [1, 0], [2, 0]]).map((a) => a.to)).toEqual([2, 3, 1])
  expect([arcs([]), arcs([[1, 1]])]).toEqual([[], []])
})
test("a jump shines at once and goes out, and its way keeps its ends", () => {
  expect([glare(-0.1), glare(0), glare(GLOW)]).toEqual([0, 0, 0])
  expect(glare(0.01)).toBeGreaterThan(0.9); expect(glare(0.3)).toBeLessThan(glare(0.1))
  const way = zigzag([0, 0], [10, 0], 3)
  expect([way[0], way.at(-1)]).toEqual([[0, 0], [10, 0]])
  expect(way.some(([, y]) => Math.abs(y) > 0.2)).toBe(true); expect(way.every(([, y]) => Math.abs(y) < 3)).toBe(true)
  expect(zigzag([0, 0], [10, 0], 3)).toEqual(way); expect(zigzag([0, 0], [10, 0], 4)).not.toEqual(way)
})
