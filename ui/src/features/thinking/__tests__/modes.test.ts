import { describe, expect, it } from "bun:test"

import { ranFacts, ranShort, settingsOf, withSettings } from "../modes"

const LEVELS = ["off", "low", "medium", "xhigh", "max"], to = (d: Record<string, unknown>, change: Parameters<typeof withSettings>[3]) => withSettings(d, LEVELS, "xhigh", change)

describe("an alias's modes", () => {
  it("stay together with the default", () => {
    expect(to({ temperature: 0.6 }, { modes: ["medium", "off"] })).toEqual({ temperature: 0.6, thinking_modes: ["off", "medium"], reasoning_effort: "medium" })
    expect(to({ thinking_modes: ["off", "low", "xhigh"], reasoning_effort: "low" }, { modes: ["off", "xhigh"] })).toMatchObject({ reasoning_effort: "off" })
    expect(to({ thinking_modes: ["low"], reasoning_effort: "low" }, { modes: [] })).toEqual({ reasoning_effort: "low" })
    expect(to({ reasoning_effort: "low" }, { usual: "" })).toEqual({})
  })
  it("get auto as their default, without max unless it was chosen", () => {
    expect(to({}, { by: "model" })).toEqual({ thinking_modes: ["off", "low", "medium", "xhigh"], auto_thinking: { by: "model", start: "xhigh" }, reasoning_effort: "auto" })
    const auto = to({ thinking_modes: ["low", "medium", "max"], reasoning_effort: "medium" }, { by: "decision" })
    expect(auto).toEqual({ thinking_modes: ["low", "medium", "max"], auto_thinking: { by: "decision", start: "medium" }, reasoning_effort: "auto" })
    expect(to(auto, { usual: "low" })).toMatchObject({ reasoning_effort: "low", auto_thinking: { by: "decision", start: "medium" } })
    expect(to(auto, { by: "model" })).toMatchObject({ reasoning_effort: "auto", auto_thinking: { by: "model", start: "medium" } })
    expect(to(auto, { modes: ["low", "max"] })).toMatchObject({ auto_thinking: { by: "decision", start: "low" } })
    expect(to(auto, { by: "" })).toEqual({ thinking_modes: ["low", "medium", "max"], reasoning_effort: "medium" })
    expect(to(auto, { modes: ["max"] })).toEqual({ thinking_modes: ["max"], reasoning_effort: "max" })
  })
  it("are read by the names of this model", () => {
    expect(settingsOf({ thinking_modes: ["none", "high"], reasoning_effort: "auto", auto_thinking: { by: "model", start: "high" } }, LEVELS)).toEqual({ modes: ["off", "xhigh"], auto: { by: "model", start: "xhigh" }, usual: "auto" })
  })
})

describe("what ran", () => {
  it("is said with who chose it", () => {
    const picked = { mode: "xhigh", auto: "decision" as const, p: 0.82 }, moved = { mode: "low", auto: "model" as const, steps: [{ mode: "medium", at: 0 }, { mode: "xhigh", at: 148 }, { mode: "low", at: 2300 }] }
    expect([ranShort(picked), ranFacts(picked)]).toEqual(["auto: xhigh", ["chosen before the reply, 82% sure"]])
    expect([ranShort(moved), ranFacts(moved)]).toEqual(["auto: medium, then xhigh, then low", ["the model changed it after 148 tokens and after 2,300 tokens"]])
    expect(ranFacts({ mode: "medium", auto: "decision", why: "unsure", p: 0.4 })).toEqual(["the fixed mode: not sure enough, the likeliest had 0.40"])
    expect(ranFacts({ mode: "medium", auto: "model", steps: [{ mode: "medium", at: 0 }] })).toEqual(["the model left it there"])
    expect([ranShort({ mode: "low", asked: "max", why: "not_a_mode" }), ranFacts({ mode: "low", asked: "max", why: "not_a_mode" })]).toEqual(["low", ["max was asked for, which this alias does not have"]])
    expect(ranFacts({ mode: "off", asked: "auto", why: "no_auto" })).toEqual(["auto was asked for, which this alias does not have"])
  })
})
