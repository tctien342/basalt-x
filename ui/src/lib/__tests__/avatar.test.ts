import { examples } from "open-bot-avatar"
import { expect, test } from "bun:test"

import { modelLooks } from "@/features/chat/store"
import { aliasLooks, inListOrder, withDraft, type AliasRow } from "@/features/models/domain"
import { anotherLook, COLOURS, lookOf, looksOf, looksWith, partsOf, SHAPES } from "../avatar"

const names = Array.from({ length: 40 }, (_, i) => ({ name: `fam-${["code", "assistant", "writer", "vi"][i % 4]}-${i}` }))
const look = (rows: Parameters<typeof looksOf>[0], name: string) => lookOf(looksOf(rows), name)

test("the shapes are the package's own", () => {
  expect(examples.map((e) => e.id)).toEqual(SHAPES)
  expect(Object.values(COLOURS).every((c) => /^#[0-9a-f]{6}$/.test(c))).toBe(true)
})

test("a name has the same look in every session", () => {
  // written down: another hash or another order of the shapes would give every alias of every user a new one
  expect(["qwen3.8-flash-next", "assistant", "code-lead", "mô-hình"].map((name) => look([{ name }], name))).toEqual(["sprout/teal", "barbell/green", "watering-can/orange", "barbell/green"])
})

test("no twins among 40 names, and a name that is added moves none", () => {
  const all = looksOf(names)
  expect(new Set(all.values()).size).toBe(40)
  for (const n of [1, 9, 25]) expect([...looksOf(names.slice(0, n))]).toEqual([...all].slice(0, n))
})

test("more names than looks still all have one", () => {
  const many = Array.from({ length: 100 }, (_, i) => ({ name: `m-${i}` }))
  expect([...looksOf(many).values()].every((l) => SHAPES.includes(partsOf(l)[0]) && partsOf(l)[1] in COLOURS)).toBe(true)
  expect(anotherLook(many)).toContain("/")
})

test("a looped variant looks like its base, also with a picked one", () => {
  const rows = [{ name: "a" }, { name: "a:looped" }, { name: "b", avatar: "mug/teal" }, { name: "b:looped", avatar: "mug/teal" }], looks = looksOf(rows)
  expect(lookOf(looks, "a:looped")).toBe(lookOf(looks, "a")!)
  expect([lookOf(looks, "b"), lookOf(looks, "b:looped"), looks.size]).toEqual(["mug/teal", "mug/teal", 2])
  expect(lookOf(looks, "gone")).toBeUndefined()
})

test("a picked one is shown, moves nobody else and is given to nobody else", () => {
  const before = looksOf(names)
  for (let i = 0; i < 50; i++) {
    const avatar = anotherLook(names), after = looksOf(names.map((r, at) => (at === 3 ? { ...r, avatar } : r)))
    expect([...before.values()]).not.toContain(avatar)
    expect([...after].filter(([name, l]) => before.get(name) !== l)).toEqual([[names[3].name, avatar]])
  }
  const own = look([{ name: "x" }], "x")!
  expect(look([{ name: "x" }, { name: "y", avatar: own }], "x")).not.toBe(own)
})

test("a shape or a colour that this page does not know counts as none", () => {
  const own = look([{ name: "x" }], "x")!
  for (const avatar of ["dragon/teal", "mug/ultraviolet", "mug", "", null, "mug/teal/x", "mug/constructor", "<svg>/teal"]) expect(look([{ name: "x", avatar }], "x")).toBe(own)
})

const row = (name: string, over: object = {}) => ({ name, status: "live", served: true, ...over }) as AliasRow
test("the chat's list and the Models page agree, whatever only one of them has", () => {
  const aliases = [row("fam-hidden", { hidden: true }), row("fam-test", { status: "testing" }), ...names.slice(0, 20).map((n) => row(n.name)), row("fam"), row("fam-late")]
  const chat = modelLooks([{ id: "fam" }, { id: "another-model" }, ...[...names.slice(0, 20).map((n) => n.name), "fam-late"].flatMap((id) => [{ id, alias: true }, { id: `${id}:looped`, alias: true }])])
  const page = aliasLooks({ aliases, base: "fam" })
  expect(inListOrder({ aliases, base: "fam" }).map((a) => a.name).slice(0, 2)).toEqual(["fam", names[0].name])
  for (const [name, l] of chat) if (name !== "another-model") expect([name, page.get(name)]).toEqual([name, l])
  expect([new Set(page.values()).size, new Set(chat.values()).size]).toEqual([24, 23])
})

test("a draft stands in its alias's place, a new one at the end", () => {
  const data = { aliases: [row("a"), row("b")], base: "a" }
  expect(withDraft(data, { name: "b", avatar: "mug/teal" })).toEqual([row("a"), { name: "b", avatar: "mug/teal" }])
  expect(withDraft(data, { name: " c " }).at(-1)).toEqual({ name: "c", avatar: undefined })
})

test("the aliases of a model that does not run have a look beside those of the one that does", () => {
  const now = looksOf([{ name: "agnes" }, { name: "agnes-b", avatar: "mug/teal" }]), all = looksWith(now, ["code-lead", "agnes", "agnes-b", "code-worker:looped"])
  expect([all.get("agnes"), all.get("agnes-b")]).toEqual([now.get("agnes"), "mug/teal"])
  expect([lookOf(all, "code-lead"), lookOf(all, "code-worker:looped")]).toEqual([look([{ name: "code-lead" }], "code-lead"), look([{ name: "code-worker" }], "code-worker")])
  expect(now.size).toBe(2)
  const many = Array.from({ length: 40 }, (_, i) => `gone-${i}`)
  expect(new Set(looksWith(now, many).values()).size).toBeGreaterThanOrEqual(40)
  expect(new Set(many.map((n) => lookOf(looksWith(now, many), n))).size).toBe(40)
})
