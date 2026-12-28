import { expect, test } from "bun:test"

import { coal, createEmbers, deep } from "../embers"

const tier = Array.from({ length: 300 }, (_, i) => i % 3)
test("embers leave only what is hot, more of them the hotter it is, and go out", () => {
  const run = (hot: number[]) => { const e = createEmbers(Math.random, false); for (let n = 0; n < 200; n++) e.step(0.05, tier, hot); return e }
  const much = run([0, 0, 1]), little = run([0, 0, 0.3])
  expect(much.all.length).toBeGreaterThan(little.all.length); expect(much.all.length).toBeLessThanOrEqual(120)
  expect(much.all.every((e) => tier[e.block] === 2 && e.life < 1)).toBe(true)
  for (let n = 0; n < 100; n++) much.step(0.05, tier, [0, 0, 0])
  expect(much.all).toEqual([])
})
test("without motion they stand, and go with the heat; blocks that are gone leave none", () => {
  const e = createEmbers(Math.random, true); e.step(0, tier, [1, 0, 0]); const first = [...e.all]
  e.step(0, tier, [1, 0, 0]); expect(e.all).toEqual(first); expect(first.length).toBeGreaterThan(10)
  e.step(0, [], [1, 0, 0]); expect(e.all).toEqual([])
})
test("coal never goes out and never leaves its bounds", () => { for (let t = 0; t < 60; t += 0.13) for (const own of [0, 0.4, 0.99]) { expect(coal(t, own)).toBeGreaterThan(0.2); expect(coal(t, own)).toBeLessThanOrEqual(1) } })
test("the red of the dark page loses its pink", () => { const [r, g, b] = deep([0.97, 0.44, 0.47]); expect(r).toBeCloseTo(0.97); expect(g).toBeLessThan(0.15); expect(b).toBeLessThan(0.2) })
