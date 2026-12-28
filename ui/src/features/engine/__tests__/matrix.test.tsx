/** The expert matrix: its data without React, then the panel against a fake /v1/engine/experts. */
import { act, cleanup, fireEvent, render, screen } from "@testing-library/react"
import { afterEach, expect, test } from "bun:test"

import type { ExpertsResponse } from "@/api/types"
import { cellsOf, cornersOf, decode, describe as say, describeLayer, divide, hit, layerGrid, layerOf, layerSquares, modelGrid, modelSquares, moved, numbered, PLACES, square, squaresWith, summary, swept, tally, tokenOf, type Matrix } from "../matrix"
import { paint, pixel } from "../matrix-draw"
import { ExpertMatrix } from "../matrix-panel"

const pack = (bytes: number[]) => btoa(String.fromCharCode(...bytes))
// 2 layers x 4 experts
const reply: ExpertsResponse = { layers: 2, experts: 4, seq: 1, home: pack([2, 0, 1, 0, 3, 3, 4, 1]), heat: pack([0, 255, 0, 0, 0, 0, 0, 0]), counts: {}, window_s: 60 }

const realFetch = globalThis.fetch
const serve = (body: unknown, status = 200) => { globalThis.fetch = (async () => Response.json(body as object, { status })) as unknown as typeof fetch }
afterEach(() => { cleanup(); globalThis.fetch = realFetch })
const tick = () => act(() => new Promise((r) => setTimeout(r, 5)))

test("places are counted, compared and said", () => {
  const m = decode(reply)!
  // the two bytes 3 are read as CPU
  expect(tally(m)).toEqual([2, 2, 3, 0, 1])
  expect(tally(m, 1)).toEqual([0, 1, 2, 0, 1])
  expect(moved(m, decode({ ...reply, home: pack([0, 0, 1, 0, 3, 3, 4, 2]) })!)).toEqual([0, 7])
  expect(say(m, 0, 1)).toBe("Layer 0, expert 1: Card 0, use level 100 of 100 in the last 60 s")
  expect(say(m, 1, 2)).toBe("Layer 1, expert 2: In the file, not used in the last 60 s")
  expect(describeLayer(m, 1)).toBe("Layer 1: Card 1 1 (25%), CPU 2 (50%), In the file 1 (25%)")
  expect(summary(m)).toBe("8 experts in 2 layers. Card 0 2 (25%), Card 1 2 (25%), CPU 3 (38%), In the file 1 (13%). 1 used in the last 60 s.")
  expect(decode({ ...reply, experts: 5 })).toBeNull()
})

test("the square of an expert that moved is one of its place, and with one expert a square its very own", () => {
  const small = decode(reply)!, g = modelGrid(2, 4, 300, 1), s = modelSquares(small, g), own = [0, 1, 2, 3, 4, 5, 6, 7].map((e) => [...squaresWith(small, g, [e]).keys()])
  expect(own.map((at) => at.length)).toEqual(Array(8).fill(1))
  expect(new Set(own.flat()).size).toBe(8)
  expect(own.map(([at]) => [s.home[at], s.heat[at]])).toEqual([...small.home].map((h, e) => [h, small.heat[e]]))
  const n = 48 * 512, big: Matrix = { layers: 48, experts: 512, window: 60, home: Uint8Array.from({ length: n }, (_, i) => (i * 7 + (i >> 9)) % 3), heat: Uint8Array.from({ length: n }, (_, i) => (i * 31) % 256) }
  const wide = modelGrid(48, 512, 1150, 1), squares = modelSquares(big, wide)
  for (const e of [0, 511, 512, 9000, n - 1]) expect(squares.home[[...squaresWith(big, wide, [e]).keys()][0]]).toBe(big.home[e])
  // every expert is counted once
  expect([...squaresWith(big, wide, big.home.subarray(0, 512).reduce<number[]>((all, _, e) => [...all, e], [])).values()].reduce((a, b) => a + b)).toBe(512)
})

test("the model's grid fills the width: one line on a desktop, two on a phone, other models too", () => {
  // [layers, experts, room, dpr] -> [lines, columns, rows of a line]
  const shape = (...a: Parameters<typeof modelGrid>) => { const g = modelGrid(...a); return [g.rows / g.lineRows, g.cols, g.lineRows] }
  expect([shape(48, 512, 1150, 1), shape(48, 512, 1630, 2), shape(48, 512, 326, 3), shape(40, 256, 1150, 1), shape(2, 4, 300, 1)])
    .toEqual([[1, 96, 12], [1, 96, 12], [2, 48, 12], [1, 80, 12], [1, 4, 2]])
  for (const [room, dpr] of [[1150, 1], [326, 3]]) {
    const g = modelGrid(48, 512, room, dpr)
    const last = square(g, g.cols - 1, 0)
    expect([last.x + last.w, g.width]).toEqual([room * dpr, room * dpr])
    for (let row = 0; row < g.rows; row++) for (let col = 0; col < g.cols; col++) {
      const s = square(g, col, row)
      // square to a pixel, at least 4 CSS pixels, and found again where it is drawn
      expect(Math.abs(s.w - s.h) <= 1 && s.w >= 4 * dpr).toBe(true)
      expect([hit(g, s.x, s.y), hit(g, s.x + s.w - 1, s.y + s.h - 1)]).toEqual([{ col, row }, { col, row }])
    }
    for (let l = 0; l < 48; l++) expect(cornersOf(g, l).map((c) => layerOf(g, c))).toEqual([l, l])
  }
  expect(numbered(48)).toEqual([0, 8, 16, 24, 32, 40, 47])
  expect(numbered(42)).toEqual([0, 8, 16, 24, 32, 41])
})

test("an enlarged layer has a square an expert", () => {
  const g = layerGrid(512, 1150, 900, 1)
  expect([g.cols, g.rows, g.step - g.gap > 25, g.width <= 1150]).toEqual([32, 16, true, true])
  const s = square(g, 4, 3)
  expect([hit(g, s.x, s.y), hit(g, s.x + s.w, s.y + s.h), hit(g, 1, 1)]).toEqual([{ col: 4, row: 3 }, { col: 4, row: 3 }, null])
})

test("a layer's squares are divided by largest remainder, one at least for a place with any expert", () => {
  expect(divide([100, 160, 252, 0], 24)).toEqual([5, 7, 12, 0])
  expect(divide([1, 1, 510, 0], 24)).toEqual([1, 1, 22, 0])
  expect(divide([0, 0, 512, 0], 24)).toEqual([0, 0, 24, 0])
  for (let a = 0; a <= 512; a += 7) for (let b = 0; a + b <= 512; b += 11) {
    const got = divide([a, b, 512 - a - b, 0], 24)
    expect(got.reduce((x, y) => x + y)).toBe(24)
    expect([a, b, 512 - a - b, 0].every((n, i) => (n > 0) === (got[i] > 0))).toBe(true)
  }
})

test("a layer is filled from the bottom by place, the busiest first, each square the mean of its experts", () => {
  // one layer of 48 experts, two a square: 4 on card 0, 12 on card 1, 32 on the CPU
  const home = new Uint8Array(48).fill(2), heat = new Uint8Array(48)
  home.set([0, 0, 0, 0], 40); heat.set([10, 200, 100, 30], 40)
  home.fill(1, 0, 12); heat[5] = 9
  const m: Matrix = { layers: 1, experts: 48, home, heat, window: 60 }, g = modelGrid(1, 48, 100, 1), s = modelSquares(m, g)
  const fromBottom = (a: Uint8Array) => Array.from({ length: 12 }, (_, r) => [...a.subarray((11 - r) * 2, (11 - r) * 2 + 2)]).flat()
  expect(fromBottom(s.home)).toEqual([0, 0, ...Array(6).fill(1), ...Array(16).fill(2)])
  expect(fromBottom(s.heat).slice(0, 4)).toEqual([150, 20, 5, 0])
  expect(cellsOf(48)).toBe(24)
})

test("painting: a square has its place's colour, brighter when used; a moved one glows, a filtered one is faint", () => {
  const m = decode(reply)!, g = layerGrid(4, 1024, 900, 1), out = new Uint32Array(g.width * g.height)
  const tones = [[1, 0, 0], [2, 0, 0], [3, 0, 0], [4, 0, 0], [5, 0, 0]], ember = [9, 9, 9]
  const draw = (only: number | null, light = 1) => paint(out, g, layerSquares(m, 0), { use: true, only, lit: new Map([[2, light]]), tones, ember, dark: false })
  const at = (slot: number) => { const s = square(g, slot % g.cols, Math.floor(slot / g.cols)); return out[(s.y + (s.h >> 1)) * g.width + s.x + (s.w >> 1)] }
  draw(null)
  // slot 0: CPU, unused; slot 1: card 0, at the top of use; slot 2 has just moved
  expect([at(0), at(1), at(2)]).toEqual([pixel(tones[2], 0.15), pixel(tones[0].map((c) => Math.round(c * 0.7)), 1), pixel(ember, 1)])
  // beside a busy one the gap glows, under a resting one it is empty; the bar of shares closes the picture
  const busy = square(g, 1, 0), rest = square(g, 1, 1)
  expect([out[busy.y * g.width + busy.x - 1] !== 0, out[(rest.y + rest.h) * g.width + rest.x + (rest.w >> 1)]]).toEqual([true, 0])
  expect(out[(g.height - 1) * g.width]).toBe(pixel(tones[0], 0.8))
  draw(2)
  expect([at(0), at(1)]).toEqual([pixel(tones[2], 0.15), pixel(tones[0], 0.07)])
  // cooling, it is on the way to its own colour
  draw(null, 0.5)
  expect([at(2) >>> 24, at(2) & 255]).toEqual([147, 8])
  draw(null, 0)
  expect(at(2)).toBe(pixel(tones[1], 0.15))
})

test("a new reading comes in column by column from the left", () => {
  const was = { home: new Uint8Array(8).fill(0), heat: new Uint8Array(8).fill(1), first: 4 }, now = { home: new Uint8Array(8).fill(2), heat: new Uint8Array(8).fill(9), first: 4 }
  const at = (front: number) => { const s = swept(was, now, 4, front); return [[...s.home], [...s.heat], s.first] }
  expect(at(0)).toEqual([Array(8).fill(0), Array(8).fill(1), 4])
  expect(at(1.5)).toEqual([[2, 2, 0, 0, 2, 2, 0, 0], [9, 9, 1, 1, 9, 9, 1, 1], 4])
  expect(swept(was, now, 4, 4)).toBe(now)
})

test("an older server is named", async () => {
  serve({ error: { message: "not found" } }, 404)
  render(<ExpertMatrix />)
  await tick()
  expect(screen.getByText("No picture of the experts")).toBeTruthy()
})

test("legend filter, keyboard and click: an expert is named, a layer enlarged and left again", async () => {
  serve(reply)
  render(<ExpertMatrix />)
  await tick()
  await tick()
  expect(screen.queryByRole("button", { name: /In the file/ })).toBeTruthy()
  const card = screen.getByRole("button", { name: /Card 0/ })
  fireEvent.click(card)
  expect(card.getAttribute("aria-pressed")).toBe("true")
  const grid = screen.getByRole("application"), said = () => screen.getByRole("status").textContent
  const key = (k: string) => fireEvent.keyDown(grid, { key: k })
  const shown = () => [...grid.querySelectorAll("span")].map((s) => s.textContent)
  key("ArrowRight")
  expect(said()).toBe("Layer 0: Card 0 2 (50%), Card 1 1 (25%), CPU 1 (25%)")
  key("ArrowRight")
  expect(said()).toContain("Layer 1: ")
  expect(grid.querySelector("[data-tip]")!.textContent).toBe("L1Card 11CPU2In the file1")
  key("Enter")
  expect(shown().filter((s) => /^L\d/.test(s!))).toEqual(["L1"])
  key("ArrowRight")
  expect(said()).toContain("Layer 1, expert 0: CPU,")
  expect(grid.querySelector("[data-tip]")!.textContent).toContain("L1 · expert 0")
  key("ArrowLeft")                              // past the edge: the layer before
  expect(said()).toContain("Layer 0, expert 1: ")
  key("Escape")
  expect(shown().filter((s) => /^L\d/.test(s!))).toEqual(["L0", "L1"])
  expect(screen.queryByText("One cell is 1 expert")).toBeTruthy()
  // happy-dom lays nothing out: the grid starts at the window's corner
  fireEvent.click(grid, { clientX: 2, clientY: 2 })
  expect(screen.getByRole("button", { name: "All layers" })).toBeTruthy()
  fireEvent.click(screen.getByRole("button", { name: "All layers" }))
  expect(screen.queryByRole("button", { name: "All layers" })).toBeNull()
})

test("a place nobody is in has no legend entry", async () => {
  serve({ ...reply, home: pack([2, 0, 1, 0, 2, 2, 0, 1]) })
  render(<ExpertMatrix />)
  await tick()
  await tick()
  expect(screen.queryByRole("button", { name: /In the file/ })).toBeNull()
})

test("the main card has the same colour here as on the other pages, whatever its number", () => {
  const token = (home: number, main: number) => tokenOf(PLACES.find((p) => p.home === home)!, main)
  expect([token(0, 0), token(1, 0), token(0, 1), token(1, 1), token(2, 1)]).toEqual(["--gpu0", "--matrix-gpu1", "--matrix-gpu1", "--gpu0", "--ram"])
})
