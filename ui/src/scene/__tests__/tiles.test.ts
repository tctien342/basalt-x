import { expect, it } from "bun:test"

import type { Frame } from "@/app/engine"
import { beside, BENCH, CELL, createBenches, PLACES, SQUARES } from "../tiles"
import type { Bench } from "../benches"
import { benches } from "../feed"

const box = (id: string, more: Partial<Bench> = {}): Bench => ({ id, running: false, busy: false, slot: null, rest: 1, ran: 1, ...more })
const HUES = [1, 0, 0, 0, 1, 0], REST = [0.5, 0.5, 0.5]
const run = (b: ReturnType<typeof createBenches>, all: Bench[], seconds: number) => { for (let t = 0; t < seconds; t += 0.05) b.step(0.05, all, HUES, REST, 0) }
const rows = (b: ReturnType<typeof createBenches>) => { const d = b.tiles(); return Array.from({ length: d.length / BENCH }, (_, i) => [...d.slice(i * BENCH, (i + 1) * BENCH)]) }

it("gives every conversation a square of its own, keeps it there, and lets it go out when it is gone", () => {
  const b = createBenches(false), all = [box("a", { busy: true, running: true, slot: 1 }), box("b", { rest: 0.5 })]
  run(b, all, 4)
  const [a, rest] = rows(b)
  expect(a.slice(0, 2)).toEqual([...PLACES[0]])
  expect(a[2]).toBeGreaterThan(0.95); expect(a[3]).toBeGreaterThan(0.95); expect(a[5]).toBeGreaterThan(0.95)      // there, at work, in the colour of its slot
  expect(rest[2]).toBeLessThan(0.6); expect(rest[3]).toBeLessThan(0.05)
  expect(b.working).toBe(true)
  run(b, [all[1]], 4)
  expect(rows(b).map((r) => r.slice(0, 2))).toEqual([[...PLACES[1]]])
  expect(b.working).toBe(false)
  run(b, [], 6)
  expect(rows(b)).toEqual([])
})

it("shows a call that was over between two looks, and never more tiles than there are squares", () => {
  const b = createBenches(false)
  run(b, [box("a")], 3); run(b, [box("a", { ran: 2 })], 0.1)
  expect(rows(b)[0][3]).toBeGreaterThan(0.6)
  run(b, Array.from({ length: 60 }, (_, i) => box(`x${i}`)), 3)
  expect(rows(b).length).toBe(PLACES.length)
})

it("knows the slot by when its request began", () => {
  const f = { slots: [{ is_processing: true, started: 100 }, { is_processing: true, started: 205.1 }, { is_processing: false, started: 300 }], sandboxes: [
    { id: "a", tool: "bash", ran: 3, running: true, busy: true, idle_s: 0, started: 205 }, { id: "b", tool: "read", ran: 1, running: false, busy: false, idle_s: 150, started: null }, { id: "c", tool: "read", ran: 1, running: false, busy: true, idle_s: 0, started: 300 }] } as unknown as Frame
  expect(benches(f).map((x) => [x.slot, x.rest])).toEqual([[1, 1], [null, 0.5], [null, 1]])
  expect(benches({} as Frame)).toEqual([])
})

it("lets small squares change places only while a tool runs, two neighbours at a time, and none is lost", () => {
  const b = createBenches(false), at = () => { const d = b.squares(); return Array.from({ length: SQUARES }, (_, i) => `${d[i * CELL].toFixed(2)} ${d[i * CELL + 1].toFixed(2)}`) }
  run(b, [box("a")], 3)
  const before = at()
  run(b, [box("a")], 3)
  expect(at()).toEqual(before)
  run(b, [box("a", { running: true, busy: true })], 6); run(b, [box("a")], 6)
  expect(at()).not.toEqual(before)
  expect([...at()].sort()).toEqual([...before].sort())
  for (let i = 0; i < SQUARES; i++) for (const c of [0, 0.3, 0.6, 0.99]) { const n = beside(i, c); expect(Math.abs((n % 4) - (i % 4)) + Math.abs(Math.floor(n / 4) - Math.floor(i / 4))).toBe(1) }
})
