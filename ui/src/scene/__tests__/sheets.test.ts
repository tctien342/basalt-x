import { expect, test } from "bun:test"

import type { Frame } from "@/app/engine"
import { indexed } from "../feed"
import { createSheets, endX, groupX, POINTS, ringPoints, SHEET, SHEETS } from "../sheets"
import { blocks, LAYERS, layerX } from "../training"

const toward = (speed: number) => 1 - Math.exp(-speed / 30), now = { done: 0.45, pace: 1.5, depth: 16 / 48 }
const { side, at } = blocks(576), each = side * side
const lit = (s: ReturnType<typeof createSheets>) => { const out = new Map<number, number>(); s.light(at, each, (b, much) => out.set(b, much)); return out }

test("what the engine says becomes the picture: how far, groups of eight a second, how deep", () => {
  const f = (over: object) => ({ live: { state: "idle", indexing: { source: "a", name: "A", done: 45, total: 100, per_s: 12, waits: null, layers: [16, 48], ...over } }, slots: [] }) as unknown as Frame
  expect(indexed(f({}))).toEqual({ done: 0.45, pace: 1.5, depth: 1 / 3 })
  expect(indexed(f({ per_s: null, layers: null }))).toEqual({ done: 0.45, pace: 0.5, depth: 1 })
  expect(indexed(f({ waits: "a request is running" }))).toBeNull()
})
test("only the layers that are computed light up, all blocks of a layer alike", () => {
  const s = createSheets(() => 0.5, false)
  for (let i = 0; i < 300; i++) s.step(1 / 30, now, false, toward)
  const layers = new Set([...lit(s).keys()].map((b) => Math.floor(b / each)))
  expect(layers.size).toBeGreaterThan(2)
  for (const l of layers) expect(layerX(l)).toBeLessThanOrEqual(endX(16 / 48) + 0.05)
  expect(Math.max(...layers)).toBeLessThan(LAYERS / 2)
  const [first] = layers, of = [...lit(s)].filter(([b]) => Math.floor(b / each) === first)
  expect([of.length, new Set(of.map(([, much]) => much)).size]).toEqual([each, 1])
  expect(s.rests(layerX(0))).toBe(1)
  expect(s.rests(layerX(LAYERS - 1))).toBeLessThan(0.5)
})
test("sheets come eight together, and a group is in the pipe between the side and the ring", () => {
  const s = createSheets(() => 0.5, false)
  s.step(1 / 30, now, false, toward)
  const n = s.sheets().length / SHEET
  expect(n % SHEETS.each).toBe(0)
  expect(n).toBeGreaterThan(SHEETS.each)                       // it has gone on for a while: they are under way everywhere
  expect([groupX(0, endX(1)), groupX(SHEETS.come, endX(1)), groupX(60, endX(1))]).toEqual([null, SHEETS.mouth, null])
})
test("a request ends it within half a second, and then nothing is left to draw", () => {
  const s = createSheets(() => 0.5, false)
  for (let i = 0; i < 90; i++) s.step(1 / 30, now, false, toward)
  expect(s.show).toBeGreaterThan(0.9)
  for (let i = 0; i < 16; i++) s.step(1 / 30, null, true, toward)
  expect([s.show, s.sheets().length, lit(s).size]).toEqual([0, 0, 0])
  expect(s.rests(layerX(LAYERS - 1))).toBe(1)
})
test("with reduced motion it is one picture that stands, filled as far as it is", () => {
  const s = createSheets(() => 0.5, true), all = () => 1
  s.step(1, now, false, all)
  const before = [...s.sheets()]
  s.step(1, now, false, all)
  expect([...s.sheets()]).toEqual(before)
  expect([s.fill, s.turn, before.length]).toEqual([0.45, 0, 3 * SHEETS.each * SHEET])
})
test("the ring has a turn for every point, from none lit to all", () => {
  const spots = ringPoints(Math.random), turns = Array.from({ length: POINTS }, (_, i) => spots[i * 4 + 3])
  expect(Math.min(...turns)).toBeGreaterThanOrEqual(0)
  expect(Math.max(...turns)).toBeLessThan(1)
  expect(turns.filter((t) => t < 0.45).length / POINTS).toBeCloseTo(0.45, 1)
})
