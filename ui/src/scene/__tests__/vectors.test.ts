import { expect, test } from "bun:test"

import type { Frame } from "@/app/engine"
import { indexed } from "../feed"
import { afterglow, createDarts, DART, DARTS, endX, FLIGHT } from "../vectors"
import { blocks, LAYERS, layerX } from "../training"

const toward = (speed: number) => 1 - Math.exp(-speed / 60), now = { done: 0.45, pace: 1.5, depth: 16 / 48 }
const { side, at } = blocks(576), each = side * side
const lit = (s: ReturnType<typeof createDarts>) => { const out = new Map<number, number>(); s.light(at, each, (b, much) => out.set(b, much)); return out }
const run = (s: ReturnType<typeof createDarts>, seconds: number, what: typeof now | null = now, quick = false) => { for (let i = 0; i < seconds * 60; i++) s.step(1 / 60, what, quick, toward) }

test("what the engine says becomes the picture: how far, volleys of eight a second, how deep", () => {
  const f = (over: object) => ({ live: { state: "idle", indexing: { source: "a", name: "A", done: 45, total: 100, per_s: 12, waits: null, layers: [16, 48], ...over } }, slots: [] }) as unknown as Frame
  expect(indexed(f({}))).toEqual({ done: 0.45, pace: 1.5, depth: 1 / 3 })
  expect(indexed(f({ per_s: null, layers: null }))).toEqual({ done: 0.45, pace: 0.5, depth: 1 })
  expect(indexed(f({ waits: "a request is running" }))).toBeNull()
})
test("only blocks of the layers that are computed light up, most next to a ray", () => {
  const s = createDarts(() => 0.5, false), seen = new Map<number, number>()
  for (let i = 0; i < 180; i++) { run(s, 1 / 60); for (const [b, much] of lit(s)) seen.set(b, Math.max(seen.get(b) ?? 0, much)) }
  const layers = new Set([...seen.keys()].map((b) => Math.floor(b / each)))
  expect(layers.size).toBeGreaterThan(3)
  expect(Math.max(...layers)).toBeLessThan(LAYERS / 2)
  for (const l of layers) expect(layerX(l)).toBeLessThanOrEqual(endX(16 / 48) + 0.05)
  const first = [...seen].filter(([b]) => b < each).map(([, much]) => much)
  expect(Math.max(...first)).toBeGreaterThan(2 * Math.min(...first))
})
test("a ray is through all layers in under a second, and its way fades behind it", () => {
  expect(FLIGHT).toBeLessThan(0.7)
  expect([afterglow(0, 0), afterglow(FLIGHT, DARTS.gate)]).toEqual([0, 1])
  expect(afterglow(FLIGHT, 0)).toBeLessThan(afterglow(FLIGHT, DARTS.gate))
})
test("a volley has eight rays, as many volleys come as the engine makes, and all of it ends", () => {
  const s = createDarts(Math.random, false)
  run(s, 12)
  const n = s.darts().length / DART / DARTS.each, lasts = DARTS.apart + FLIGHT + DARTS.life
  expect(Math.abs(n - lasts * 1.5)).toBeLessThan(2)
  const slow = createDarts(Math.random, false)
  run(slow, 1, { ...now, pace: 0.1 })
  expect(slow.darts().length).toBe(DARTS.each * DART)
  run(slow, 7.5, { ...now, pace: 0 })
  expect(slow.darts().length).toBe(0)
})
test("a request ends it within half a second, and then nothing is left to draw", () => {
  const s = createDarts(() => 0.5, false)
  run(s, 3)
  expect(s.show).toBeGreaterThan(0.9)
  run(s, 0.55, null, true)
  expect([s.show, s.darts().length, lit(s).size]).toEqual([0, 0, 0])
})
test("with reduced motion it is one picture that stands: rays under way and motes", () => {
  const s = createDarts(() => 0.5, true), all = () => 1
  s.step(1, now, false, all)
  const before = [...s.darts()]
  s.step(1, now, false, all)
  expect([...s.darts()]).toEqual(before)
  expect(before.length).toBe(3 * DARTS.each * DART)
  s.step(1, null, false, all)
  expect(s.darts().length).toBe(0)
})
