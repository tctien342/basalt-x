import { afterEach, expect, test } from "bun:test"
import { cleanup, render } from "@testing-library/react"

import type { SlotRow } from "@/api/types"
import { engineState, markState, type Frame } from "@/app/engine"
import { begin, Mark, next, pose, type Course, type MarkState } from "../mark"

afterEach(cleanup)
const after = (c: Course, n: number) => Array.from({ length: n }).reduce<Course>((x) => next(x), c)
const places = (c: Course) => pose(c).outer.map((b) => `${b.x} ${b.y}`)

test("writing goes round clockwise, one place at a time, from the X to the + and on", () => {
  let c = begin("write")
  expect(places(c)).toEqual(["0 0", "46 0", "46 46", "0 46"])
  for (let n = 0; n < 16; n++) {
    const was = pose(c).outer; c = next(c)
    const by = pose(c).outer.map((b, i) => Math.abs(b.x - was[i].x) + Math.abs(b.y - was[i].y))
    expect(by).toEqual(n % 2 ? [0, 0, 0, 0] : [23, 23, 23, 23])
  }
  expect(places(after(begin("write"), 1))).toEqual(["23 0", "46 23", "23 46", "0 23"])
  expect(places(c)).toEqual(["0 0", "46 0", "46 46", "0 46"])   // 16 ticks of 350 ms: one round in 5.6 s
})

test("a new state begins where the blocks are, and all of them are seen", () => {
  const left = after(begin("write"), 3)
  for (const s of ["idle", "read", "load", "off"] as MarkState[]) {
    const c = begin(s, left.turn)
    expect([s, places(c)]).toEqual([s, places(left)])
    expect(pose(c).outer.concat(pose(c).middle as never).every((b) => b.opacity === 1)).toBe(true)
  }
})

test("loading: the blocks go together and drop in one after the other", () => {
  const seen = Array.from({ length: 16 }, (_, n) => { const p = pose(after(begin("load"), n)); return [...p.outer, p.middle].filter((b) => b.opacity).length })
  expect(seen).toEqual([5, 0, 0, 0, 0, 1, 2, 3, 4, 5, 5, 5, 5, 5, 5, 5])
})

test("its state is that of the live slots, and dim without an engine", () => {
  const slot = (state: string, more = {}) => ({ state, ...more }) as SlotRow
  const at = (state: string, slots: SlotRow[] = [], status = "live") => markState({ frame: { live: { state }, slots, engine: {} } as unknown as Frame, status: status as never })
  expect(at("reading", [slot("prefill"), slot("idle")])).toBe("read")
  expect(at("generating", [slot("prefill"), slot("decoding")])).toBe("write")
  expect(at("generating", [slot("decoding", { tool: { name: "bash", calls: 1 } })])).toBe("idle")   // a tool runs, nothing is written
  expect(at("idle", [slot("idle")])).toBe("idle")
  expect(at("generating")).toBe("write")                                                              // a server that sends no slots
  expect([at("loading"), at("asleep"), at("unloaded"), at("generating", [slot("decoding")], "offline"), markState({ frame: null, status: "connecting" as never })]).toEqual(["load", "off", "off", "off", "off"])
  expect(engineState({ frame: null, status: "offline" as never }).word).toBe("Offline")
})

test("is only a picture: the word stands beside it", () => {
  const { container, rerender } = render(<Mark state="idle" />), svg = container.querySelector("svg")!
  expect([svg.getAttribute("aria-hidden"), svg.querySelectorAll("rect").length]).toEqual(["true", 14])
  rerender(<Mark state="off" />); expect(svg.getAttribute("class")).toContain("opacity-40")
})
