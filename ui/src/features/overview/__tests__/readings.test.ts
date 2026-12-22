import { expect, test } from "bun:test"

import type { Frame } from "@/app/engine"
import { heat, last60, placement, readings } from "../readings"

const frame = (over: object) => ({ engine: {}, live: { state: "idle", slots: { active: 0, total: 4 } }, requests: [], experts_map: null, gaps: null, ...over }) as unknown as Frame

test("idle shows the last request, and a tiny read does not count as reading speed", () => {
  const f = frame({ requests: [{ decode_tok_s: 80, prompt_tokens: 100, reused: 90, prompt_ms: 1 }, { decode_tok_s: 60, prompt_tokens: 3000, reused: 1000, prompt_ms: 1000 }] })
  const [gen, read] = readings(f)
  expect([gen.value, gen.note, gen.dim]).toEqual(["80.0", "Last request", true])
  expect(read.value).toBe("2,000")
})
test("a slot that reads beside a generating one counts as reading now", () => {
  const f = frame({ live: { state: "generating", tok_s: 120, prefill_tok_s_mean: 900, slots: { active: 2, total: 4 } }, slots: [{ state: "decoding" }, { state: "prefill" }] })
  expect(readings(f).slice(0, 2).map((r) => [r.value, r.dim])).toEqual([["120.0", false], ["900", false]])
})
test("no reading yet is a dash", () => { expect(readings(frame({}))[0].value).toBe("–") })
test("placement counts every sampled expert once", () => {
  expect(placement(frame({ experts_map: { tier: [0, 1, 1, 2] } }))).toEqual({ local: 1, peer: 2, ram: 1, disk: 0, total: 4 })
  expect(placement(frame({}))).toBeNull()
})
test("heat has a value per expert even when use is missing", () => {
  expect(heat([4, 1], 3)).toEqual([1, 0.5, 0])
  expect(heat(undefined, 2)).toEqual([0, 0])
})
test("history keeps the newest reading at the right", () => { const v = last60([1, 2]); expect([v.length, v[57], v[59]]).toEqual([60, null, 2]) })
