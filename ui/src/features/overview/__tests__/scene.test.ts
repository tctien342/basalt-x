import { expect, test } from "bun:test"

import type { Frame } from "@/app/engine"
import { streams } from "../readings"
import { cells } from "../scene"

test("every sampled expert gets its own place, layers from left to right", () => {
  const { side, at } = cells(576)
  expect(side).toBe(6)
  expect(new Set(at.map(String)).size).toBe(576)
  expect([at[0][0], at[575][0]]).toEqual([-5, 5])
  expect(cells(0).at).toEqual([])
})
test("a slot's stream follows its state, and its rate stays in 0..1", () => {
  const f = { live: { prefill_tok_s_mean: 5000 }, slots: [{ state: "prefill" }, { state: "decoding", tok_s: 50 }, { state: "idle" }, { state: "decoding", tok_s: null }] } as unknown as Frame
  expect(streams(f)).toEqual([{ mode: "read", rate: 1 }, { mode: "write", rate: 0.5 }, { mode: "off", rate: 0 }, { mode: "write", rate: 0 }])
  expect(streams({ live: {} } as unknown as Frame)).toEqual([])
})
