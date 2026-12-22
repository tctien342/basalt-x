/**
 * The Aliases domain ports (serve/tests/test_web_aliases.cjs pure-function
 * assertions) plus the skills-library helpers the ported components lean on.
 */
import { describe, expect, it } from "bun:test"

import {
  adapterLabel,
  baseAlias,
  draftBody,
  draftSkillList,
  instrCount,
  limitsText,
  maxPacked,
  normalizeSkill,
  packGroups,
  protectedText,
  rankText,
  skillLabel,
  skillMeta,
  stackSize,
  statusLabel,
  targetsText,
  testAliases,
  updateText,
  MAX_INSTR,
  type AliasRow,
  type SkillEntry,
} from "../domain"

describe("alias row helpers", () => {
  it("rank/targets/label/status/protected ports", () => {
    expect(rankText({ rank: 32 })).toBe("r32")
    expect(rankText({})).toBe("-")
    expect(targetsText({ targets: "lm_head×1" })).toBe("lm_head×1")
    expect(targetsText({ kind: "ucen" })).toBe("ucen")
    expect(adapterLabel({ id: "multi", rank: 37, targets: "lm_head×1", engine_bytes: 18874368 })).toBe("multi · r37 · lm_head×1 · 18.0 MiB")
    expect(statusLabel({ status: "testing" })).toBe("testing · hidden")
    expect(statusLabel({ status: "live" })).toBe("live")
    expect(protectedText({ protected: "a hidden alias" })).toBe("a hidden alias")
    expect(protectedText({})).toBe("")
  })

  it("testAliases offers served rows; baseAlias prefers the registry base", () => {
    const rows = [
      { name: "base", status: "live", served: true, hidden: false, adapters: [] },
      { name: "mix", status: "live", served: true, hidden: false, adapters: ["a"] },
      { name: "test", status: "testing", served: true, hidden: true, adapters: ["a"] },
      { name: "gone", status: "removed", served: false, adapters: ["x"] },
    ] as AliasRow[]
    expect(testAliases(rows).map((r) => r.name)).toEqual(["base", "mix", "test"])
    expect(baseAlias(rows, undefined)).toBe("base")
    expect(baseAlias(rows, "qwen4-35b-base")).toBe("qwen4-35b-base")
    expect(baseAlias([], undefined)).toBe("")
    expect(stackSize(["a", "b"], { a: { id: "a", engine_bytes: 10 }, b: { id: "b", engine: { table_bytes: 5 } } })).toBe(15)
  })
})

describe("draft body", () => {
  it("trims, normalises skills, keeps weights ≠ 1.0 only", () => {
    expect(
      draftBody({
        name: " n ",
        adapters: ["a"],
        weights: {},
        display: " d ",
        purpose: "p",
        about: "a",
        instructions: " be kind ",
        skills: ["s1", { id: "s2", force: true }, { id: "s3", force: false }, "s1"],
        status: "testing",
        looped: true,
        editingName: "n",
      }),
    ).toEqual({
      name: "n",
      adapters: ["a"],
      weights: {},
      display: "d",
      purpose: "p",
      about: "a",
      instructions: "be kind",
      skills: ["s1", { id: "s2", force: true }, "s3"],
      status: "testing",
      looped: true,
    })
    expect(
      draftBody({ name: "w", adapters: ["a", "b"], weights: { a: 1.5, b: 1.0, gone: 0.5 }, display: "", purpose: "", about: "", instructions: "", skills: [], status: "live", looped: false, editingName: null }),
    ).toEqual({ name: "w", adapters: ["a", "b"], weights: { a: 1.5 }, display: "", purpose: "", about: "", instructions: "", skills: [], status: "live", looped: false })
  })

  it("instructions cap + counter", () => {
    expect(MAX_INSTR).toBe(8000)
    expect(instrCount("abc")).toBe(3)
    expect(instrCount(null)).toBe(0)
  })

  it("skill normalisation dedupes and folds force", () => {
    expect(draftSkillList([{ id: "a", force: true }, "a", { id: "b", force: false }])).toEqual([{ id: "a", force: true }, "b"])
    expect(normalizeSkill({ id: "a", force: true })).toEqual({ id: "a", force: true })
    expect(normalizeSkill("")).toBeNull()
    expect(normalizeSkill(3)).toBeNull()
  })

  it("maxPacked picks the biggest module rank", () => {
    expect(maxPacked({ q_proj: 64, o_proj: 128 })).toEqual(["o_proj", 128])
    expect(maxPacked({})).toBeNull()
  })
})

describe("skills library helpers", () => {
  const lib: SkillEntry[] = [
    { id: "s1", name: "find-skills", pack: "o/r", source: { commit: "a".repeat(40) }, files: [{ path: "SKILL.md" }], bytes: 4096, skill_md_bytes: 2048, update: { available: true, checked_at: "now" }, users: [] },
    { id: "s2", name: "react", pack: "o/r", source: { commit: "a".repeat(40) }, files: [{ path: "SKILL.md" }], bytes: 2048, update: { available: false }, users: ["pol"] },
    { id: "s3", name: "next", pack: "", source: { commit: "b".repeat(40) }, files: [], update: { error: "boom" }, users: [] },
  ]

  it("packGroups groups by pack, name-sorted", () => {
    const groups = packGroups(lib)
    expect(groups.length).toBe(2)
    const pack = groups.find((g) => g.pack === "o/r")!
    expect(pack.rows.map((e) => e.id)).toEqual(["s1", "s2"])
    expect(groups.find((g) => g.pack === "")!.rows.map((e) => e.id)).toEqual(["s3"])
  })

  it("updateText and meta lines", () => {
    expect(updateText(lib[0])).toBe("update available")
    expect(updateText(lib[1])).toBe("not checked")
    expect(updateText(lib[2])).toBe("check failed")
    expect(updateText(undefined)).toBe("not checked")
    expect(skillLabel(lib[0], "s1")).toBe("find-skills")
    expect(skillLabel(undefined, "s9")).toBe("s9")
    expect(skillMeta(lib[0]!)).toBe("1 files · 4 KiB · SKILL.md 2 KiB · aaaaaaaa")
    expect(limitsText(1536, [{ dev: 0, total_mib: 256 }, { dev: 1, total_mib: 112 }])).toBe("r cap 1536 · CUDA0 256 MiB · CUDA1 112 MiB")
    expect(limitsText(undefined, [])).toBe("")
  })
})
