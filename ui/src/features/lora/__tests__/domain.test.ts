/**
 * The LoRA domain ports (serve/tests/test_web_lora.cjs assertions, one for
 * one) plus the shared weight rules (aliases.js weight helpers + the plan's
 * >1.5-warn / 0-off / {}-clear contract).
 */
import { describe, expect, it } from "bun:test"

import {
  addFormBody,
  agoText,
  canLoad,
  canUnload,
  canUpdate,
  engineChip,
  formatSize,
  isOpRunning,
  opLine,
  shortRev,
  statusLevel,
  visibleRows,
  whereText,
  type LoraAdapter,
} from "../domain"
import { clampWeight, defaultWeight, draftWeights, weightText, WEIGHT_DEFAULTS, WEIGHT_MAX, WEIGHT_WARN_ABOVE } from "../weights"

const ad = (o: Partial<LoraAdapter> = {}): LoraAdapter => ({
  id: "x",
  status: "live",
  kind: "lora",
  engine: { state: "loaded", pinned: false, vram_bytes: 2097152, idle_s: 3 },
  update: { available: true, latest: "f".repeat(40) },
  aliases: ["al"],
  source: { repo: "o/r", subfolder: "" },
  revision: "a".repeat(40),
  ...o,
})

describe("formatting", () => {
  it("sizes, revisions and ago text", () => {
    expect(formatSize(1048576 * 17.7)).toBe("17.7 MiB")
    expect(formatSize(null)).toBe("-")
    expect(formatSize(1073741824 * 2)).toBe("2.00 GiB")
    expect(formatSize(2048)).toBe("2 KiB")
    expect(shortRev("0123456789abcdef")).toBe("01234567")
    expect(shortRev("")).toBe("-")
    expect(agoText(5)).toBe("5 s ago")
    expect(agoText(600)).toBe("10 min ago")
    expect(agoText(7200)).toBe("2 h ago")
    expect(agoText(200000)).toBe("2 d ago")
    expect(agoText(null)).toBe("-")
  })
})

describe("row state", () => {
  it("visible() filters served vs all", () => {
    const rows = [ad({ id: "a", status: "live" }), ad({ id: "b", status: "testing" }), ad({ id: "c", status: "planned" }), ad({ id: "d", status: "removed" })]
    expect(visibleRows(rows, "served").map((r) => r.id)).toEqual(["a", "b"])
    expect(visibleRows(rows, "all").length).toBe(4)
  })

  it("status and engine chips carry word + level", () => {
    expect(statusLevel("live")).toBe("ok")
    expect(statusLevel("testing")).toBe("warn")
    expect(statusLevel("rejected")).toBe("err")
    expect(statusLevel("planned")).toBe("plain")
    expect(engineChip(ad()).tone).toBe("ok")
    expect(engineChip(ad({ engine: { state: "retired" } })).tone).toBe("warn")
    expect(engineChip(ad({ engine: { state: "retiring" } })).tone).toBe("warn")
    expect(engineChip(ad({ engine: { state: "absent" } })).label).toBe("not in engine")
    expect(engineChip(ad({ engine: { state: "unloaded" } })).label).toBe("unloaded")
  })

  it("canUpdate/canLoad/canUnload gate on kind, status, engine state and busy", () => {
    expect(canUpdate(ad(), false)).toBe(true)
    expect(canUpdate(ad(), true)).toBe(false)
    expect(canUpdate(ad({ update: { available: false } }), false)).toBe(false)
    expect(canUpdate(ad({ status: "planned" }), false)).toBe(false)
    expect(canUnload(ad(), false)).toBe(true)
    expect(canUnload(ad({ engine: { state: "loaded", pinned: true } }), false)).toBe(false)
    expect(canLoad(ad({ engine: { state: "unloaded" } }), false)).toBe(true)
    expect(canLoad(ad(), false)).toBe(false)
  })

  it("where() and addBody() ports", () => {
    expect(whereText({ source: { repo: "o/r", subfolder: "run4" } })).toBe("o/r · run4")
    expect(whereText({ source: { repo: "o/r" } })).toBe("o/r")
    expect(whereText({ source: { repo: "" } })).toBe("local")
    expect(whereText({})).toBe("local")
    expect(addFormBody({ repo: " o/r ", id: "x", revision: "", subfolder: "  ", file: "w.gguf" })).toEqual({ repo: "o/r", id: "x", file: "w.gguf" })
  })

  it("opLine ports", () => {
    expect(opLine({ kind: "update", adapter: "x", state: "failed", error: "canary failed" })).toBe("Updating x · failed: canary failed")
    expect(opLine({ kind: "check", adapter: "*", state: "running", step: "asking the HF API" })).toBe("Checking for updates · asking the HF API")
    expect(opLine({ kind: "add", adapter: "y", state: "done" })).toBe("Adding y · done")
    expect(isOpRunning({ state: "running" })).toBe(true)
    expect(isOpRunning({ state: "done" })).toBe(false)
    expect(isOpRunning(null)).toBe(false)
  })
})

describe("weight rules", () => {
  it("recommended defaults incl. stem 0.5", () => {
    expect(WEIGHT_DEFAULTS.stem).toBe(0.5)
    expect(defaultWeight("stem")).toBe(0.5)
    expect(defaultWeight("multi")).toBe(1.0)
  })

  it("weightText trims to the fixed-3 text", () => {
    expect(weightText(1.5)).toBe("1.5")
    expect(weightText(0.5)).toBe("0.5")
    expect(weightText(0.05000000000000001)).toBe("0.05")
    expect(weightText(1)).toBe("1")
  })

  it("clampWeight bounds [0, 4] at 3 decimals; a non-number falls back to 1", () => {
    expect(clampWeight(-1)).toBe(0)
    expect(clampWeight(9)).toBe(WEIGHT_MAX)
    expect(clampWeight(2.5)).toBe(2.5)
    expect(clampWeight(1.23456)).toBe(1.235)
    expect(clampWeight(NaN)).toBe(1)
  })

  it(">1.5 warns, 0 stays (the adapter turns off), 1.0 and unlisted ids clear", () => {
    expect(WEIGHT_WARN_ABOVE).toBe(1.5) // the engine's validate warns above this
    // the "{} clear" rule: only listed adapters, only ≠ 1.0 are ever sent
    expect(draftWeights(["a", "b"], { a: 1.5, b: 1.0, gone: 0.5 })).toEqual({ a: 1.5 })
    expect(draftWeights(["a"], { a: 0 })).toEqual({ a: 0 }) // 0 is kept: weight 0 turns the adapter off
    expect(draftWeights(["a"], {})).toEqual({})
    // a removed adapter loses its weight: recompute after the splice
    const before: Record<string, number> = { a: 1.5, b: 1.5 }
    delete before.a
    expect(draftWeights(["b"], before)).toEqual({ b: 1.5 })
  })
})
