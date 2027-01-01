import { blocksFor, plan, seated } from "../picture"
import { expect, test } from "bun:test"

import type { AliasRow } from "@/features/models/domain"
import type { EngineSetting } from "@/api/types"
import type { Result } from "../bench"
import { markdown, reportOf, writing } from "../report"
import { speedupsOf } from "../setup-of"

const row = (tps: number, more: object = {}) => ({ tps, n: 1000, est: false, ...more })
const run = (model: string, conv: number, more: Partial<Result> = {}): Result => ({
  model, gpu: "2 × RTX 5060 Ti", cpu: "Xeon, 200 GB RAM", build: "v1", base: "flash", pack: "Flash-DQ8.basalt", setup: ["Looped"], speedups: ["MTP drafting, up to 8 tokens ahead", "Repeated text drafted from its copy"], at: 1_798_600_000,
  rows: { conv: row(conv, { acc: 60, len: 2.5 }), prose: row(conv, { acc: 50, len: 2 }), struct: row(conv * 2, { acc: 97, len: 7.7 }), prefill: row(1000) }, ...more,
})

test("writing is the time that as many tokens of each text take, not the plain mean", () => {
  // 100 tokens of each: 1 + 1 + 0.5 s
  expect(writing(run("a", 100))).toBeCloseTo(300 / 2.5)
})
test("one run: its adapters, what was on with its drafts, and no comparison", () => {
  const r = reportOf([run("flash", 100, { size: 132e9, setup: ["Adapter ucen", "Looped", "Short prompts in Performance", "2-bit copies for all tokens", "Quality mode"] })], "flash")
  expect([r.against, r.entries[0].faster, r.entries[0].differs]).toEqual(["", null, ["Adapter ucen"]])
  expect(r.on).toEqual(["MTP drafting, up to 8 tokens ahead (50 to 97 % of drafts kept, 2.0 to 7.7 tokens a step)", "2-bit copies for all tokens", "Repeated text drafted from its copy"])
  expect([r.machine, r.model, r.mind]).toEqual(["2 × RTX 5060 Ti; Xeon, 200 GB RAM", "Flash-DQ8, 132 GB", []])
})
test("several: the fastest first, held against the model itself; what all have is said once, the rest at its alias", () => {
  const r = reportOf([run("flash", 100), run("coder", 150, { setup: ["Adapter ucen", "Coding experts"] }), run("writer", 50, { setup: ["Adapter ucen", "Looped"] })], "flash")
  expect(r.entries.map((e) => [e.name, e.differs, e.faster && Math.round(e.faster.writing)])).toEqual([["coder", ["Adapter ucen", "Coding experts"], 50], ["flash", ["The model itself"], null], ["writer", ["Adapter ucen"], -50]])
  expect([r.against, r.on.length, r.mind]).toEqual(["flash", 2, []])
})
test("what makes figures hard to compare is said", () => {
  const old = run("flash", 100, { build: "v0", pack: undefined, base: undefined, at: 1_798_000_000 })
  delete old.speedups
  const r = reportOf([run("flash", 120, { shared: true, parallel: 4 }), old, run("coder", 90, { rows: { ...run("x", 90).rows, prefill: row(900, { est: true }) } })], "flash")
  expect(r.mind).toEqual(["Other work was running during flash, so its figures are too low.", "Some figures of coder are estimated from the clock.", "Not measured alike: different requests at once, model packs and releases.", "Of older runs not every setting is known."])
  const then = r.entries.find((e) => e.run === old)!
  expect([then.differs, then.faster]).toEqual([["The model itself", "1 at once", "pack not known", "v0", "23 December 2026"], null].slice(0, 2)) // two runs of the model itself: the oldest is the measure
  expect([r.release, r.day]).toEqual(["", "23 December 2026 to 30 December 2026"])
})
test("a card's memory in its name makes no other machine", () => {
  expect(reportOf([run("flash", 100), run("coder", 100, { gpu: "2 × RTX 5060 Ti, 16 GB each" })]).machine).toBe("2 × RTX 5060 Ti, 16 GB each; Xeon, 200 GB RAM")
})
test("the text has the picture's facts, and no name breaks its table", () => {
  const text = markdown(reportOf([run("flash", 100), run("a|b", 110, { shared: true })], "flash")), lines = text.split("\n")
  expect(lines[2]).toBe("| Alias | Writing | Conversation | Prose | Structured JSON | Prompt reading | Against flash | Drafts | Its settings | Mind |")
  expect(lines[4]).toBe("| a\\|b | 132.0 | 110.0 | 110.0 | 220.0 | 1,000 | writing +10 %, reading 0 % | 50 to 97 % kept, 2.0 to 7.7 tokens a step | – | Other work was running |")
  expect(text).toContain("- Machine: 2 × RTX 5060 Ti; Xeon, 200 GB RAM\n- Model: Flash-DQ8\n- On: MTP drafting")
  expect(text.endsWith("\n\nbasalt-x.botlm.app\n")).toBe(true)
})
test("only what helps these prompts and is on counts as an acceleration", () => {
  const set = (o: Record<string, unknown>) => Object.entries({ drafter: "mtp", gpu: "0,1", "gpu-mode": "peer", "expert-preload": 64, "expert-preload-all": 0, "quality-mode": 0, ...o }).map(([key, value]) => ({ key, value })) as EngineSetting[]
  const auto = { defaults: { expert_mode: "auto-256-512" } } as unknown as AliasRow, engine = { mtp_max: 8, spec: 8, lookup: 3 }
  expect(speedupsOf(undefined, engine, set({}), 1)).toEqual(["MTP drafting, up to 8 tokens ahead", "Repeated text drafted from its copy", "Second card computes experts too"])
  expect(speedupsOf(auto, engine, set({ "quality-mode": 2 }), 1).slice(3)).toEqual(["Experts fetched ahead", "Performance mode"])
  expect(speedupsOf(auto, { mtp_max: 8, spec: 0, lookup: 0 }, set({ gpu: "0" }), 4)).toEqual([])
  expect(speedupsOf(undefined, engine, null, 1)).toEqual(["MTP drafting, up to 8 tokens ahead", "Repeated text drafted from its copy"]) // settings not read
})

test("who made the picture, with the address, and what it is of have room beside each other in every shape", () => {
  const pen = { font: "", letterSpacing: "", measureText: (t: string) => ({ width: t.length * parseFloat(/ ([\d.]+)px/.exec(pen.font)![1]) * 0.55 }) } as unknown as CanvasRenderingContext2D
  for (const build of ["v1", "v0.11.0-a-long-name-of-a-release-candidate · 5b057857c3 and so on and so on and so on and on"]) for (const n of [1, 2, 8]) for (const shape of ["wide", "tall", "full"] as const) {
    const p = plan(pen, reportOf(Array.from({ length: n }, (_, i) => run(`m${i}`, 100, { build, parallel: 4 }))), shape), rule = p.marks.find((m) => m.kind === "rule")!, [left, ...rows] = p.calm.filter((b) => b.y > rule.y)
    expect([left.x, rows.length > 0, rows.filter((r) => left.x + left.w >= r.x || Math.round(r.x + r.w) !== p.w - p.left || r.y + r.h >= p.h)]).toEqual([p.left, true, []])
  }
})
test("a run keeps its colour when others come and go", () => {
  expect(seated(["a"], ["a", "b", "c"])).toEqual(["a", "b", "c"])
  expect(seated(["a", "b", "c"], ["c", "b"])).toEqual(["", "b", "c"])
  expect(seated(["", "b", "c"], ["c", "b", "d"])).toEqual(["d", "b", "c"])
})

test("the blocks of a bar hold the longest one, at slow and fast engines", () => {
  for (const most of [6, 40, 169, 900, 4200]) {
    const b = blocksFor(most, 880, 50)
    expect(b.cols * b.rows * b.unit).toBeGreaterThanOrEqual(most)
    expect(b.cols * b.pitch).toBeLessThanOrEqual(880.001)
    expect(b.rows * b.pitch).toBeLessThan(68)
  }
  expect(blocksFor(169, 880, 50).unit).toBe(1)
})
