import { describe, expect, it } from "bun:test"

import {
  addBody, addErrors, adapterState, canUnload, copyOf, draftBody, draftOf, groupAliases, NO_ADD, pickNames, sameDraft, sectionOf, showOperation,
  type Adapter, type AliasRow,
} from "../domain"

const alias = (over: Partial<AliasRow>): AliasRow => ({
  name: "m-x", adapters: ["a"], weights: {}, display: "", purpose: "", about: "", instructions: "", skills: [], status: "live", looped: false,
  routing_mode: "explicit", served: true, protected: null, ...over,
})
const adapter = (state: string, over: Partial<Adapter> = {}): Adapter => ({
  id: "a", status: "live", kind: "lora", about: "", source: {}, targets: "", engine_bytes: 1, revision: "", rank: 1,
  engine: { state, vram_bytes: 0, table_bytes: 0, pinned: false, last_used: null }, aliases: [], update: { available: false, latest: null, error: null }, ...over,
})

describe("alias form", () => {
  it("sends only strengths that differ from 1.0, only for listed adapters, and forced skills as objects", () => {
    const d = draftOf(alias({ adapters: ["a", "b"], weights: { a: 1, b: 0.5, gone: 2 }, skills: ["s", { id: "t", force: true }], display: " D " }))
    expect(draftBody(d)).toMatchObject({ display: "D", weights: { b: 0.5 }, skills: ["s", { id: "t", force: true }] })
  })
  it("drops looped on a hidden alias, and sees no change in trailing spaces", () => {
    const d = draftOf(alias({ looped: true }))
    expect(draftBody({ ...d, status: "testing" }).looped).toBe(false)
    expect(sameDraft(d, { ...d, purpose: "  " })).toBe(true)
    expect(sameDraft(d, { ...d, adapters: [] })).toBe(false)
  })
  it("copies under a free name", () => {
    expect(copyOf(alias({}), ["m-x", "m-x-copy"]).name).toBe("m-x-copy2")
  })
  it("puts server messages in their section", () => {
    expect(sectionOf("name 'x': an alias with this name already exists")).toBe("basics")
    expect(sectionOf("at most one adapter targeting lm_head may be in a stack: a, b")).toBe("adapters")
    expect(sectionOf("packed rank for o_proj is 9, over the engine's --lora-r-cap 8")).toBe("adapters")
    expect(sectionOf("skills.x: cannot read SKILL.md")).toBe("skills")
    expect(sectionOf("alias 'x' is a canary alias and cannot be edited")).toBe("other")
  })
})

describe("lists", () => {
  it("groups by what can be done with an alias", () => {
    const { groups, off } = groupAliases([
      alias({ name: "base", protected: "the model's base alias" }), alias({ name: "pi", routing_mode: "harness" }),
      alias({ name: "cad", routing_mode: "specialist" }), alias({ name: "mine" }), alias({ name: "old", status: "removed", protected: "a removed alias" }),
    ])
    expect(groups.map((g) => [g.title, g.rows.map((a) => a.name)])).toEqual([
      ["Mixes", ["mine"]], ["Coding agents", ["pi"]], ["Specialists", ["cad"]], ["Built in, cannot be changed", ["base"]],
    ])
    expect(off.map((a) => a.name)).toEqual(["old"])
  })
  it("says an adapter's state in words and never unloads a pinned one", () => {
    expect(adapterState(adapter("loaded")).word).toBe("On the card")
    expect(adapterState(adapter("unloaded")).word).toBe("Ready to load")
    expect(adapterState(adapter("not served", { status: "removed" })).word).toBe("Removed")
    expect(canUnload(adapter("loaded", { engine: { state: "loaded", vram_bytes: 1, table_bytes: 1, pinned: true, last_used: null } }))).toBe(false)
  })
  it("keeps a failed operation on show and lets a finished one age out", () => {
    const op = { id: 1, kind: "check", adapter: "*", state: "done", step: "", steps: [], error: null, finished: "2026-01-01T00:00:00Z" }
    const later = Date.parse(op.finished) + 16 * 60_000
    expect(showOperation(op, later)).toBe(false)
    expect(showOperation({ ...op, state: "failed" }, later)).toBe(true)
  })
  it("checks the add form as the server will", () => {
    expect(addBody({ ...NO_ADD, repo: " o/n ", id: "z" })).toEqual({ repo: "o/n", id: "z" })
    expect(Object.keys(addErrors({ ...NO_ADD, repo: "nope", id: "a", revision: "abc", file: "d/x.gguf", alias: "m" }, ["a"], ["m"])).sort())
      .toEqual(["alias", "file", "id", "repo", "revision"])
  })
  it("picks a skill by folder when two share a name", () => {
    expect(pickNames([{ name: "a", path: "x/a" }, { name: "a", path: "y/a" }, { name: "b", path: "b" }], [1, 2])).toEqual(["y/a", "b"])
  })
})
