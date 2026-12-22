import { describe, expect, it } from "bun:test"

import { asTurns, curve, estimateSeconds, guessMapping, isSetup, jobDetail, mappingReady, rowLines, stepsOf, typedConfig, verbsOf } from "../domain"
import { CONFIG } from "./fixtures"

describe("training jobs", () => {
  it("reads the job's state beside the trainer's state file, under either name", () => {
    expect(jobDetail({ state: "paused", versions: 2 })).toMatchObject({ state: "paused", versions: [], trainer: null })
    expect(jobDetail({ state: { phase: "training", step: 4 }, versions: [] })).toMatchObject({ state: "running", trainer: { step: 4 } })
    expect(jobDetail({ job_state: "queued", state: { phase: "paused" } }).state).toBe("queued")
  })
  it("offers the setup only before the first run, and pause only while it runs", () => {
    expect(isSetup({ state: "ready", versions: 0 })).toBe(true)
    expect(isSetup({ state: "ready", versions: [{}] })).toBe(false)
    expect(isSetup({ state: "stopped", versions: 0 })).toBe(false)
    expect(verbsOf("running")).toEqual(["pause", "stop"])
    expect(verbsOf("paused")[0]).toBe("resume")
    expect(verbsOf("queued", "night")[0]).toBe("start")
    expect(verbsOf("queued", "now")).toEqual(["unqueue", "duplicate"])      // already started: no second Start now
  })
  it("estimates from the passes over the data, cut at the step limit", () => {
    expect(stepsOf(CONFIG, 409_600)).toBe(300)
    expect(stepsOf({ ...CONFIG, max_steps: 100 }, 409_600)).toBe(100)
    expect(stepsOf(CONFIG, null)).toBe(2000)
    expect(estimateSeconds(CONFIG, 409_600, 1024)).toBe(1200)
    expect(estimateSeconds(CONFIG, 409_600, null)).toBeNull()
  })
  it("names a setting that is not a fitting number and keeps the rest", () => {
    const got = typedConfig(CONFIG, { rank: "8", lr: "0", max_steps: "1.5", patience: "3", epochs: "" }, ["gdn"])
    expect(Object.keys(got.errors).sort()).toEqual(["epochs", "lr", "max_steps"])
    expect(got.config).toMatchObject({ rank: 8, targets: ["gdn"], early_stop: { patience: 3, metric: "eval_loss" }, max_steps: 2000 })
    expect(typedConfig(CONFIG, {}, []).errors.targets).toBeDefined()
  })
  it("guesses the columns and shows a row as the chat it becomes", () => {
    expect(guessMapping(["id", "messages"])).toEqual({ messages: "messages" })
    const pair = guessMapping(["instruction", "output"])
    expect(pair).toMatchObject({ user: "instruction", assistant: "output" })
    expect(mappingReady(pair)).toBe(true)
    expect(mappingReady({ user: "a", assistant: "a" })).toBe(false)
    expect(rowLines(asTurns({ instruction: "Hi", output: "Hello" }, pair))).toEqual([["user", "Hi"], ["assistant", "Hello"]])
  })
  it("puts both loss curves on one row of steps and keeps the newest point", () => {
    const train = Array.from({ length: 1000 }, (_, i) => [i + 1, 2 - i / 1000, 0.0001, 1])
    const got = curve({ train, eval: [[50, 1.9], [1000, 1.1]] }, 100)
    expect(got.steps.length).toBeLessThanOrEqual(102)
    expect(got.steps.at(-1)).toBe(1000)
    expect(got.train.at(-1)).toBeCloseTo(1.001)
    expect(got.eval[got.steps.indexOf(50)]).toBe(1.9)
  })
})
