import { describe, expect, it } from "bun:test"

import {
  addBody, addErrors, adapterState, bitsSizes, operationTitle, canRemove, canUnload, copyOf, defaultStrengths, draftBody, draftOf, groupAliases, isHidden, NO_ADD, pickNames, sameDraft, seatsLine, sectionOf, shownWeight, showOperation,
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
  it("sends only strengths that differ from the adapter's default, only for listed adapters, and forced skills as objects", () => {
    const d = draftOf(alias({ adapters: ["a", "b", "stem", "new"], weights: { a: 1, b: 0.5, stem: 1, new: 1, gone: 2 }, skills: ["s", { id: "t", force: true }], display: " D " }))
    const defaults = defaultStrengths([adapter("loaded", { strength: 1 }), adapter("loaded", { id: "b", strength: 0.5 }), adapter("loaded", { id: "stem", strength: 0.5 })])
    // an adapter whose default is not known keeps what the draft names
    expect(draftBody(d, defaults)).toMatchObject({ display: "D", weights: { stem: 1, new: 1 }, skills: ["s", { id: "t", force: true }] })
    expect(sameDraft(d, { ...d, weights: { stem: 1, new: 1 } }, defaults)).toBe(true)
    expect(sameDraft(d, { ...d, weights: { new: 1 } }, defaults)).toBe(false)
  })
  it("shows the weight an alias runs at when it is not 1 or the alias says it", () => {
    const a = alias({ adapters: ["a", "stem", "one"], weights: { one: 1 }, effective: { a: 1, stem: 0.5, one: 1 } })
    expect(a.adapters.map((id) => shownWeight(a, id))).toEqual([undefined, 0.5, 1])
  })
  it("sends looped as it was saved: false, true or the passes", () => {
    for (const looped of [false, true, 2, 3]) expect(draftBody(draftOf(alias({ looped }))).looped).toBe(looped)
    expect(draftBody({ ...draftOf(alias({ looped: 3 })), status: "testing" }).looped).toBe(false)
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
    expect(canRemove(adapter("loaded", { engine: { state: "loaded", vram_bytes: 1, table_bytes: 1, pinned: true, last_used: null } }))).toBe(false)
    expect([canRemove(adapter("no seat")), canRemove(adapter("loaded", { kind: "ucen" }))]).toEqual([true, false])
    expect(adapterState(adapter("no seat")).word).toBe("No seat yet")
    expect([seatsLine({ total: 29, used: 12 }), seatsLine({ total: null, used: null }), seatsLine(undefined)]).toEqual(["12 of 29 seats used", "", ""])
  })
  it("keeps a failed operation on show and lets a finished one age out", () => {
    const op = { id: 1, kind: "check", adapter: "*", state: "done", step: "", steps: [], error: null, finished: "2026-01-01T00:00:00Z" }
    const later = Date.parse(op.finished) + 16 * 60_000
    expect(showOperation(op, later)).toBe(false)
    expect(showOperation({ ...op, state: "failed" }, later)).toBe(true)
  })
  it("checks the add form as the server will", () => {
    expect(addBody({ ...NO_ADD, repo: " o/n ", id: "z" })).toEqual({ repo: "o/n", id: "z" })
    expect(addBody({ ...NO_ADD, repo: "o/n", id: "z", strength: " 0.8 " })).toEqual({ repo: "o/n", id: "z", strength: 0.8 })
    expect(addErrors({ ...NO_ADD, strength: "5" }, [], []).strength).toBeString()
    expect(addErrors({ ...NO_ADD, strength: "x" }, [], []).strength).toBeString()
    expect(Object.keys(addErrors({ ...NO_ADD, repo: "nope", id: "a", revision: "abc", file: "d/x.gguf", alias: "m" }, ["a"], ["m"])).sort())
      .toEqual(["alias", "file", "id", "repo", "revision"])
  })
  it("sends 8-bit only when chosen, and says what each choice takes", () => {
    expect(addBody({ ...NO_ADD, repo: "o/n", id: "z", bits: "16" })).toEqual({ repo: "o/n", id: "z" })
    expect(addBody({ ...NO_ADD, repo: "o/n", id: "z", bits: "8" })).toEqual({ repo: "o/n", id: "z", bits: 8 })
    // pi-agent as the library lists it: the engine's figure is for both cards and must not be used
    const a = { bits: 16, bits_choice: true, rank: 32, engine_bytes: 13763536, table_bytes_other: 12716605, engine: { table_bytes: 23068672 } }
    const mib = (v: number | undefined) => Math.round((v ?? 0) / 2 ** 20)
    const got = bitsSizes(a as never)
    expect([mib(got?.[16]), mib(got?.[8]), got?.exact]).toEqual([13, 7, false])
    expect(bitsSizes({ ...a, bits: 8, q8_error: { median: 0, max: 0, bytes16: 200, bytes8: 110 } } as never)).toEqual({ 16: 200, 8: 110, exact: true })
    expect(bitsSizes({ ...a, rank: 1, engine_bytes: 500 } as never)![8]).toBeGreaterThan(500)
    expect(bitsSizes({ ...a, bits_choice: false } as never)).toBeNull()
    expect(operationTitle({ kind: "convert", adapter: "stem" } as never)).toBe("Converting stem")
  })
  it("picks a skill by folder when two share a name", () => {
    expect(pickNames([{ name: "a", path: "x/a" }, { name: "a", path: "y/a" }, { name: "b", path: "b" }], [1, 2])).toEqual(["y/a", "b"])
  })
})

describe("isHidden", () => {
  it("follows the aliases, not the adapter's own status", () => {
    const a = adapter("loaded", { status: "testing", aliases: ["m", "m2"] }), rows = (...status: string[]) => status.map((x, i) => alias({ name: ["m", "m2"][i], status: x }))
    expect(isHidden(a, rows("testing", "testing"))).toBe(true)
    expect(isHidden(a, rows("testing", "live"))).toBe(false)
    expect(isHidden(a, [])).toBe(false)
    expect(isHidden(a, undefined)).toBe(false)
  })
})
