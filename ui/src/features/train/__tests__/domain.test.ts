import { describe, expect, it } from "bun:test"

import { asTurns, canSetUp, changesOf, curve, flatConfig, fromOwn, guessMapping, isSetup, jobDetail, mappingReady, partsText, planText, roundText, rowLines, settingsText, stepsMade, toOwn, verbsOf } from "../domain"
import { CONFIG, PLAN } from "./fixtures"

describe("training jobs", () => {
  it("reads the job's state beside the trainer's state file, under either name", () => {
    expect(jobDetail({ state: "paused", versions: 2 })).toMatchObject({ state: "paused", versions: [], trainer: null })
    expect(jobDetail({ state: { phase: "training", step: 4 }, versions: [] })).toMatchObject({ state: "running", trainer: { step: 4 } })
    expect([roundText({ step: 3, total: 26, round: { done: 30, all: 40 } }), stepsMade({ step: 3, round: { done: 30, all: 40 } })]).toEqual(["Round 4 of at most 26, 75 % of it done", 3.75])
    expect([roundText({ step: 3, total: 26 }), stepsMade({ step: 3 })]).toEqual(["Round 3 of at most 26", 3])            // an older trainer, or all is learnt
    expect(jobDetail({ job_state: "queued", state: { phase: "paused" } }).state).toBe("queued")
    // as the trainer sends a pack's names: in its first round without their count
    const each = [{ name: "x", learnt: true }, { name: "y", learnt: false }]
    expect(jobDetail({ state: "running", versions: [], trainer: { step: 0, each } }).trainer?.names).toMatchObject({ all: 2, learnt: 1, each })
    expect(jobDetail({ state: "running", versions: [], trainer: { step: 3, names: { all: 9, learnt: 4 }, each } }).trainer?.names).toMatchObject({ all: 9, learnt: 4, each })
  })
  it("offers the setup only before the first run, and pause only while it runs", () => {
    expect(isSetup({ state: "ready", versions: 0 })).toBe(true)
    expect(isSetup({ state: "ready", versions: [{}] })).toBe(false)
    expect(isSetup({ state: "stopped", versions: 0 })).toBe(false)
    expect(verbsOf("running")).toEqual(["pause", "stop"])
    expect(verbsOf("paused")[0]).toBe("resume")
    expect(["ready", "done", "stopped", "failed"].flatMap((s) => verbsOf(s)).some((v) => v === "start" || v === "queue")).toBe(false)     // a new run goes through the setup
    expect(["ready", "done", "failed", "queued", "running", "paused"].filter((s) => canSetUp(s))).toEqual(["ready", "done", "failed"])
    expect(verbsOf("queued", "night")[0]).toBe("start")
    expect(verbsOf("queued", "now")).toEqual(["unqueue", "duplicate"])      // already started: no second Start now
  })
  it("sends only the settings that differ, and text that is no number as it is", () => {
    const saved = flatConfig(CONFIG)
    expect(saved).toMatchObject({ "early_stop.patience": 5, rank: 16 })
    expect("early_stop" in saved).toBe(false)
    expect(changesOf(saved, { rank: "8", lr: "1e-4", epochs: "", "early_stop.patience": "3" }, ["gdn", "attention"])).toEqual({ rank: 8, epochs: "", "early_stop.patience": 3 })
    expect(changesOf(saved, {}, ["attention", "lm_head"])).toEqual({ targets: ["attention", "lm_head"] })
    expect(changesOf(saved, {}, [])).toEqual({ targets: [] })
  })
  it("says what is trained, with which settings and for how long", () => {
    expect(partsText(["Attention layers", "Recurrent (GDN) layers", "Shared experts"])).toBe("Attention layers, recurrent (GDN) layers and shared experts")
    expect(settingsText(CONFIG)).toBe("rank 16, alpha 32, learning rate 0.0001, 3 passes, batch 1,024 tokens × 4, examples up to 4,096 tokens")
    expect(planText(PLAN)).toMatch(/^About 2.* of training, 290 steps at 136 tokens a second$/)
    expect(planText({ ...PLAN, seconds: null, tok_s: null })).toContain("no training speed has been measured here")
    expect(planText({ ...PLAN, measured: false })).toMatch(/290 steps at 136 tokens a second, the usual speed here: this trainer has not run yet$/)
    expect(planText({ ...PLAN, steps: null })).toContain("not prepared")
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
  it("turns the night's hours into the viewer's own and back", () => {
    expect(toOwn("23:00", "Asia/Ho_Chi_Minh", "UTC")).toBe("16:00")
    expect(toOwn("07:00", "Asia/Ho_Chi_Minh", "Asia/Kolkata")).toBe("05:30")
    expect(fromOwn(toOwn("23:15", "Asia/Ho_Chi_Minh"), "Asia/Ho_Chi_Minh")).toBe("23:15")
    expect(toOwn("23:00", "No/Such")).toBe("23:00")
  })
})
