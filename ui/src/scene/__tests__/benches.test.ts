import { expect, it } from "bun:test"

import type { Frame } from "@/app/engine"
import { AWAY, beside, createBenches, CUBE, GUST, gustAt, HALF, PLACES, seen, SMALL, STAND, type Bench } from "../benches"
import { blocks } from "../training"
import { benches } from "../feed"

const box = (id: string, more: Partial<Bench> = {}): Bench => ({ id, running: false, busy: false, slot: null, rest: 1, ran: 1, ...more })
const HUES = [1, 0, 0, 0, 1, 0], REST = [0.5, 0.5, 0.5]
const run = (b: ReturnType<typeof createBenches>, all: Bench[], seconds: number) => { for (let t = 0; t < seconds; t += 0.05) b.step(0.05, all, HUES, REST, 0) }
const rows = (b: ReturnType<typeof createBenches>) => { const d = b.large(); return Array.from({ length: d.length / CUBE }, (_, i) => [...d.slice(i * CUBE, (i + 1) * CUBE)]) }

it("gives every conversation a place of its own, keeps it there, and lets it go out when it is gone", () => {
  const b = createBenches(false), all = [box("a", { busy: true, running: true, slot: 1 }), box("b", { rest: 0.5 })]
  run(b, all, 4)
  const [a, rest] = rows(b)
  a.slice(0, 3).forEach((v, n) => expect(v).toBeCloseTo(PLACES[0][n], 4))
  expect(a[7]).toBeGreaterThan(0.95); expect(a[8]).toBeGreaterThan(0.95); expect(a[5]).toBeGreaterThan(0.95)      // there, at work, in the colour of its slot
  expect(rest[7]).toBeLessThan(0.6); expect(rest[8]).toBeLessThan(0.05)
  expect(b.working).toBe(true)
  run(b, [all[1]], 4)
  expect(rows(b).length).toBe(1); expect(rows(b)[0][0]).toBeCloseTo(PLACES[1][0], 4)
  expect(b.working).toBe(false)
  run(b, [], 6)
  expect(rows(b)).toEqual([])
})

it("shows a call that was over between two looks, and never more cubes than there are places", () => {
  const b = createBenches(false)
  run(b, [box("a")], 3); run(b, [box("a", { ran: 2 })], 0.1)
  expect(rows(b)[0][8]).toBeGreaterThan(0.6)
  run(b, Array.from({ length: 60 }, (_, i) => box(`x${i}`)), 3)
  expect(rows(b).length).toBe(PLACES.length)
})

it("knows the slot by when its request began", () => {
  const f = { slots: [{ is_processing: true, started: 100 }, { is_processing: true, started: 205.1 }, { is_processing: false, started: 300 }], sandboxes: [
    { id: "a", tool: "bash", ran: 3, running: true, busy: true, idle_s: 0, started: 205 }, { id: "b", tool: "read", ran: 1, running: false, busy: false, idle_s: 150, started: null }, { id: "c", tool: "read", ran: 1, running: false, busy: true, idle_s: 0, started: 300 }] } as unknown as Frame
  expect(benches(f).map((x) => [x.slot, x.rest])).toEqual([[1, 1], [null, 0.5], [null, 1]])
  expect(benches({} as Frame)).toEqual([])
})

it("moves small cubes only while a tool runs, into free cells next to them, and never two into one", () => {
  const b = createBenches(false), at = () => { const d = b.small(); return Array.from({ length: SMALL }, (_, i) => [...d.slice(i * CUBE, i * CUBE + 3)].map((v, n) => Math.round((v - PLACES[0][n]) / (0.57 * HALF)) + 1).join("")) }
  run(b, [box("a")], 3)
  const before = at()
  run(b, [box("a")], 3)
  expect(at()).toEqual(before)
  run(b, [box("a", { running: true, busy: true })], 6); run(b, [box("a")], 6)
  expect(at()).not.toEqual(before)
  expect(new Set(at()).size).toBe(SMALL)
  expect(at().every((cell) => /^[012]{3}$/.test(cell))).toBe(true)
  expect(b.working).toBe(false)
  expect([beside(0), beside(13).length]).toEqual([[1, 3, 9], 6])
})

it("blows between a cube at work and the experts, both ways, and tells which one it reached", () => {
  const b = createBenches(false), hit: number[] = [], at = blocks(576).at, all = [box("a", { running: true, busy: true, slot: 0 })]
  let out = 0, back = 0
  for (let t = 0; t < 5; t += 0.05) { b.step(0.05, all, HUES, REST, 0, at, (n) => hit.push(n)); const d = b.wind(); for (let i = 0; i < d.length; i += GUST) if (Math.hypot(...[0, 1, 2].map((n) => d[i + n] - PLACES[0][n])) < 2 * HALF) out++; else back++ }
  expect(out).toBeGreaterThan(20); expect(back).toBeGreaterThan(20)
  expect(hit.length).toBeGreaterThan(5); expect(hit.every((n) => n >= 0 && n < 576)).toBe(true)
  for (let t = 0; t < 6; t += 0.05) b.step(0.05, [box("a")], HUES, REST, 0, at)
  expect(b.wind().length).toBe(0)
  for (const [u, end] of [[0, [1, 2, 3]], [1, [4, 1, -2]]] as const) gustAt([1, 2, 3], [4, 1, -2], 0.3, u, 7).forEach((v, n) => expect(v).toBeCloseTo(end[n], 5))
})

it("stands outside the outline of the blocks as the camera sees them, also when it sways", () => {
  for (const sway of [-0.1, 0, 0.1]) {
    const [turn, tilt, , high] = [STAND[0] + sway, STAND[1], 0, STAND[3]], fwd = [-Math.sin(turn) * Math.cos(tilt), -Math.sin(tilt), -Math.cos(turn) * Math.cos(tilt)], right = [Math.cos(turn), 0, -Math.sin(turn)]
    const up = [right[1] * fwd[2] - right[2] * fwd[1], right[2] * fwd[0] - right[0] * fwd[2], right[0] * fwd[1] - right[1] * fwd[0]], dot = (a: readonly number[], b: readonly number[]) => a[0] * b[0] + a[1] * b[1] + a[2] * b[2]
    const flat = (p: readonly number[]) => { const q = [p[0], p[1] - high, p[2]], far = dot(q, fwd) + AWAY; return [(dot(q, right) / far) * AWAY, (dot(q, up) / far) * AWAY] }
    if (!sway) flat(seen(3, -2, 17)).forEach((v, n) => expect(v).toBeCloseTo([3, -2][n], 5))
    const seenBlocks = blocks(576).at.map(flat)
    expect(PLACES.map(flat).filter((p) => Math.min(...seenBlocks.map((q) => Math.hypot(q[0] - p[0], q[1] - p[1]))) < 1)).toEqual([])
  }
})
