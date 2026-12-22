/** The expert matrix: its data without React, then the panel against a fake /v1/engine/experts. */
import { act, cleanup, fireEvent, render, screen } from "@testing-library/react"
import { afterEach, expect, test } from "bun:test"

import type { ExpertsResponse } from "@/api/types"
import { columns, decode, describe as say, moved, summary, tally } from "../matrix"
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
  expect(tally(m)).toEqual([2, 2, 1, 2, 1])
  expect(tally(m, 1)).toEqual([0, 1, 0, 2, 1])
  expect([...columns(m, false)]).toEqual([0, 1, 2, 3, 0, 1, 2, 3])
  // card 0, card 1, CPU cached, CPU, file
  expect([...columns(m, true)]).toEqual([1, 3, 2, 0, 3, 0, 1, 2])
  expect(moved(m, decode({ ...reply, home: pack([0, 0, 1, 0, 3, 3, 4, 2]) })!)).toEqual([0, 7])
  expect(say(m, 0, 1)).toBe("Layer 0, expert 1: Card 0, use level 100 of 100 in the last 60 s")
  expect(say(m, 1, 2)).toBe("Layer 1, expert 2: In the file, not used in the last 60 s")
  expect(summary(m)).toBe("8 experts in 2 layers. Card 0 2 (25%), Card 1 2 (25%), CPU, cached 2 (25%), CPU 1 (13%), In the file 1 (13%). 1 used in the last 60 s.")
  expect(decode({ ...reply, experts: 5 })).toBeNull()
})

test("an older server is named", async () => {
  serve({ error: { message: "not found" } }, 404)
  render(<ExpertMatrix />)
  await tick()
  expect(screen.getByText("No picture of the experts")).toBeTruthy()
})

test("the legend filters by press and the arrow keys name an expert", async () => {
  serve(reply)
  render(<ExpertMatrix />)
  await tick()
  await tick()
  const card = screen.getByRole("button", { name: /Card 0/ })
  fireEvent.click(card)
  expect(card.getAttribute("aria-pressed")).toBe("true")
  const grid = screen.getByRole("application")
  fireEvent.keyDown(grid, { key: "ArrowRight" })
  expect(screen.getByRole("status").textContent).toContain("Layer 0, expert 0: CPU")
  fireEvent.keyDown(grid, { key: "ArrowRight" })
  fireEvent.keyDown(grid, { key: "ArrowDown" })
  expect(screen.getByRole("status").textContent).toContain("Layer 1, expert 1: CPU, cached")
})
