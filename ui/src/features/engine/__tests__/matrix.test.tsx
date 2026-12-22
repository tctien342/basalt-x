/** The expert matrix: its data without React, then the panel against a fake /v1/engine/experts. */
import { act, cleanup, fireEvent, render, screen } from "@testing-library/react"
import { afterEach, expect, test } from "bun:test"

import type { ExpertsResponse } from "@/api/types"
import { columns, decode, describe as say, hit, moved, spot, summary, tally, tiles } from "../matrix"
import { paint, pixel } from "../matrix-draw"
import { ExpertMatrix } from "../matrix-panel"

const pack = (bytes: number[]) => btoa(String.fromCharCode(...bytes))
// 2 layers x 4 experts
const reply: ExpertsResponse = { layers: 2, experts: 4, seq: 1, home: pack([2, 0, 1, 0, 3, 3, 4, 1]), heat: pack([0, 255, 0, 0, 0, 0, 0, 0]), counts: {}, window_s: 60 }

const realFetch = globalThis.fetch
const serve = (body: unknown, status = 200) => { globalThis.fetch = (async () => Response.json(body as object, { status })) as unknown as typeof fetch }
afterEach(() => { cleanup(); globalThis.fetch = realFetch })
const tick = () => act(() => new Promise((r) => setTimeout(r, 5)))

test("places are counted, ordered, compared and said", () => {
  const m = decode(reply)!
  // the two bytes 3 are read as CPU
  expect(tally(m)).toEqual([2, 2, 3, 0, 1])
  expect(tally(m, 1)).toEqual([0, 1, 2, 0, 1])
  expect([...columns(m, false)]).toEqual([0, 1, 2, 3, 0, 1, 2, 3])
  // card 0, card 1, CPU, file
  expect([...columns(m, true)]).toEqual([1, 3, 2, 0, 3, 0, 1, 2])
  expect(moved(m, decode({ ...reply, home: pack([0, 0, 1, 0, 3, 3, 4, 2]) })!)).toEqual([0, 7])
  expect(say(m, 0, 1)).toBe("Layer 0, expert 1: Card 0, use level 100 of 100 in the last 60 s")
  expect(say(m, 1, 2)).toBe("Layer 1, expert 2: In the file, not used in the last 60 s")
  expect(summary(m)).toBe("8 experts in 2 layers. Card 0 2 (25%), Card 1 2 (25%), CPU 3 (38%), In the file 1 (13%). 1 used in the last 60 s.")
  expect(decode({ ...reply, experts: 5 })).toBeNull()
})

test("tiles: eight a row on a laptop and on a wide screen, two on a phone, one when enlarged", () => {
  // [room, screen, dpr] -> [tiles a row, square]
  expect([tiles(48, 512, 1150, 900, 1), tiles(48, 512, 1630, 1080, 1), tiles(48, 512, 326, 844, 3)].map((t) => [t.perRow, t.size, t.gap])).toEqual([[8, 3, 1], [8, 5, 1], [2, 11, 3]])
  const t = tiles(48, 512, 1150, 900, 1)
  expect([t.cols, t.rows, t.width <= 1150, t.height <= 675]).toEqual([32, 16, true, true])
  expect(tiles(1, 512, 1150, 900, 1).size).toBeGreaterThan(25)
  // what is drawn at a square is found there again, its gap included
  const at = spot(t, 9, 100)
  expect([hit(t, at.x, at.y, 512), hit(t, at.x + t.size, at.y + t.size, 512)]).toEqual([{ tile: 9, slot: 100 }, { tile: 9, slot: 100 }])
  expect(hit(t, 1, 1, 512)).toEqual({ tile: 0, slot: null })
  expect(hit(t, t.tileW + 1, 30, 512)).toBeNull()
})

test("painting: a square has its place's colour, brighter when used; a moved one is lit, a filtered one faint", () => {
  const m = decode(reply)!, t = tiles(2, 4, 1024, 900, 1), out = new Uint32Array(t.width * t.height)
  const tones = [[1, 0, 0], [2, 0, 0], [3, 0, 0], [4, 0, 0], [5, 0, 0]], fg = [9, 9, 9]
  const draw = (only: number | null) => paint(out, t.width, m, t, { layers: [0, 1], order: columns(m, false), use: true, only, lit: new Set([2]), tones, fg, dark: false })
  const at = (tile: number, slot: number) => { const p = spot(t, tile, slot); return out[p.y * t.width + p.x] }
  draw(null)
  // slot 0: CPU, unused; slot 1: card 0, at the top of use; slot 2 has just moved
  expect([at(0, 0), at(0, 1), at(0, 2)]).toEqual([pixel(tones[2], 0.15), pixel(tones[0], 1), pixel(fg, 1)])
  // all of a square has the value, the gap beside a resting one is empty, beside a busy one it glows
  const p = spot(t, 0, 0), busy = spot(t, 0, 1)
  expect([out[(p.y + t.size - 1) * t.width + p.x + t.size - 1], out[p.y * t.width + p.x - 0 + t.size]]).toEqual([pixel(tones[2], 0.15), out[busy.y * t.width + busy.x - 1]])
  expect(out[busy.y * t.width + busy.x + t.size]).not.toBe(0)
  draw(2)
  expect([at(0, 0), at(0, 1)]).toEqual([pixel(tones[2], 0.15), pixel(tones[0], 0.07)])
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
  expect(said()).toContain("Layer 0, expert 0: CPU")
  key("ArrowRight"); key("ArrowRight")          // past the tile's edge: the next layer
  expect(said()).toContain("Layer 1, expert 0: CPU,")
  expect(grid.querySelector("[data-tip]")!.textContent).toContain("L1 · expert 0")
  key("Enter")
  expect(shown().filter((s) => /^L\d/.test(s!))).toEqual(["L1"])
  key("Escape")
  expect(shown().filter((s) => /^L\d/.test(s!))).toEqual(["L0", "L1"])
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
