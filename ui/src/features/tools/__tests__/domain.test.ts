import { expect, test } from "bun:test"

import { BUILTIN, own } from "../../../../dev/tools-server"
import { argsOf, bodyOf, differences, draftOf, isChanged, isOn, lineAt, problems, runKeys, sameDraft, switchBody, valuesOf, withTool, type Run } from "../domain"

test("a tool goes into the form and back out as it was, with its rev and its switches", () => {
  const t = own({ default: true })
  expect(bodyOf(draftOf(t), t)).toEqual({ name: t.name, label: t.label, about: "", kind: "system", description: t.description!, params: t.params!, code: t.code!, timeout_s: 15, enabled: true, default: true, rev: 3 })
  expect(bodyOf(draftOf(), null)).not.toHaveProperty("rev")          // a new one
  expect(sameDraft(draftOf(t), draftOf(t))).toBe(true)               // the rows of the form have other ids
})

test("a switch sends the two switches of a built-in tool, and all of an own one", () => {
  expect(switchBody(BUILTIN[0], { default: false })).toEqual({ enabled: true, default: false })
  expect(switchBody(own(), { enabled: false })).toMatchObject({ enabled: false, default: false, rev: 3, code: own().code })
})

test("what is wrong with a draft, by its field", () => {
  const d = draftOf(own()), of = (to: object, taken: string[] = []) => problems({ ...d, ...to }, taken)
  expect(of({})).toEqual({})
  expect(of({ name: "Price" }).name).toContain("small letters")
  expect(of({}, ["internal_price"]).name).toContain("already")
  expect(Object.keys(of({ description: " ", timeout: "1.5", code: "def other():\n    pass\n" }))).toEqual(["description", "timeout", "code"])
  expect(of({ code: "async def run():\n    pass\n" }).code).toBeTruthy()       // the server calls run, it does not wait for it
  expect([of({ timeout: "60" }).timeout, problems({ ...d, timeout: "61" }, [], { timeout_s: 60 }).timeout, problems({ ...d, kind: "sandbox", timeout: "21" }, [], { timeout_s: 60, sandbox_timeout_s: 20 }).timeout])
    .toEqual([undefined, "Whole seconds, 1 to 60.", "Whole seconds, 1 to 20."])
  const [a, b] = d.params
  for (const name of ["Symbol", "class", "args"]) expect(Object.keys(of({ params: [{ ...a, name }] }))).toHaveLength(1)
  expect(Object.values(of({ params: [a, { ...b, name: a.name }] }))[0]).toContain("already")
  expect(Object.values(of({ params: [a, { ...b, choices: "7, many" }] }))[0]).toBe("Each choice must be a whole number.")
})

test("arguments have the type of their parameter; an empty optional one is left out", () => {
  const params = [...own().params!, { name: "raw", type: "boolean" as const, about: "", required: false, choices: null }]
  expect(argsOf(params, { symbol: "NVDA", days: "30", raw: "false" })).toEqual({ args: { symbol: "NVDA", days: 30, raw: false }, errors: {} })
  expect(argsOf(params, { days: "x" })).toEqual({ args: {}, errors: { symbol: "Needed", days: "Must be a whole number" } })
  expect(argsOf(params, valuesOf({ symbol: "A", days: 7 })).args).toEqual({ symbol: "A", days: 7 })
})

test("differences name only the fields that changed", () => {
  const d = draftOf(own())
  expect(differences(d, d)).toEqual([])
  expect(differences(d, { ...d, timeout: "20", kind: "sandbox" }).map((x) => x.label)).toEqual(["Kind", "Time limit"])
  expect(lineAt("a\n  b\n", 2)).toBe("b")
})

test("an alias keeps only its differences from the default", () => {
  const [calc] = BUILTIN, advisor = BUILTIN.at(-1)!
  expect(withTool({}, calc, false)).toEqual({ internal_calculate: false })
  expect(withTool({ internal_calculate: false }, calc, true)).toEqual({})
  expect([isOn(calc, {}), isOn(advisor, {}), isOn(advisor, { internal_ask_advisor: true }), isOn({ ...calc, enabled: false }, { internal_calculate: true })]).toEqual([true, false, true, false])
  expect([isChanged(calc, {}), isChanged(calc, { internal_calculate: true }), isChanged(calc, { internal_calculate: false })]).toEqual([false, false, true])
})

test("a run keeps its key when newer ones come in on top", () => {
  const r = (at: number): Run => ({ at, name: "a", alias: null, args: {}, ok: true, ms: 1, result: null, error: null })
  const keys = runKeys([r(5), r(5)])
  expect(new Set(keys).size).toBe(2)
  expect(runKeys([r(6), r(5), r(5)]).slice(1)).toEqual(keys)
})
