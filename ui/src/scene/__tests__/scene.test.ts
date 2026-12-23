import { expect, test } from "bun:test"

import type { Frame } from "@/app/engine"
import type { Overview, Summary } from "@/features/train/domain"
import { heat, places, streams, training, trainingJob } from "../feed"
import { blocks, trainingPass, type Training } from "../scene"

test("every sampled expert gets its own place, layers from left to right", () => {
  const { side, at } = blocks(576)
  expect(side).toBe(6)
  expect(new Set(at.map(String)).size).toBe(576)
  expect([at[0][0], at[575][0]]).toEqual([-5.25, 5.25])
  expect(blocks(0).at).toEqual([])
})
test("a slot's stream follows its state, and its rate stays in 0..1", () => {
  const f = { live: { prefill_tok_s_mean: 5000 }, slots: [{ state: "prefill" }, { state: "decoding", tok_s: 50 }, { state: "idle" }, { state: "decoding", tok_s: null }] } as unknown as Frame
  expect(streams(f)).toEqual([{ mode: "read", rate: 1 }, { mode: "write", rate: 0.5 }, { mode: "off", rate: 0 }, { mode: "write", rate: 0 }])
  expect(streams({ live: {} } as unknown as Frame)).toEqual([])
})
test("heat has a value per expert even when use is missing", () => {
  expect(heat([4, 1], 3)).toEqual([1, 0.5, 0])
  expect(heat(undefined, 2)).toEqual([0, 0])
})
test("a map with hardly any lookups does not repaint the blocks", () => {
  expect(places({ tier: [1, 1], routed: [0, 0.4] }, [0, 1])).toEqual([0, 1])
  expect(places({ tier: [1, 1], routed: [80, 90] }, [0, 1])).toEqual([1, 1])
  expect(places({ tier: [1, 1], routed: [0, 0] }, [])).toEqual([1, 1])
})
test("training shows only the job that holds the cards", () => {
  const job = (state: string, progress = {}) => ({ id: "a", state, progress }) as unknown as Summary
  const of = (runner: string, j: Summary) => trainingJob({ runner: { state: runner, job: "a" }, jobs: [j] } as unknown as Overview)
  expect(of("waiting", job("queued"))).toBeNull()
  expect(trainingJob(undefined)).toBeNull()
  expect(of("training", job("running"))?.id).toBe("a")
  expect(training(null)).toBeNull()
  expect(training(job("running"))).toEqual({ mode: "start", done: 0 })
  expect(training(job("running", { step: 42, total: 168 }))).toEqual({ mode: "learn", done: 0.25 })
  expect(training(job("pausing", { step: 42, total: 168 }))).toEqual({ mode: "rest", done: 0.25 })
  expect(training(job("evaluating"))).toEqual({ mode: "test", done: 1 })
})
test("a training wave runs forward and then back; a test only forward; a pause has none", () => {
  const ways = (mode: Training["mode"]) => new Set(Array.from({ length: 60 }, (_, i) => trainingPass(mode, i / 10)).filter((p) => p[1] > 0).map((p) => p[2]))
  expect([ways("learn"), ways("test"), ways("rest")]).toEqual([new Set([1, -1]), new Set([1]), new Set()])
  expect(trainingPass("learn", 1)[0]).toBeGreaterThan(trainingPass("learn", 0.5)[0])
  expect(trainingPass("learn", 4)[0]).toBeLessThan(trainingPass("learn", 3)[0])
})
