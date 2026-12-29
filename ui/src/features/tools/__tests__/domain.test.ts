import { expect, test } from "bun:test"

import { BUILTIN, own } from "../../../../dev/tools-server"
import { argsOf, bodyOf, coming, differences, draftOf, isChanged, isOn, exampleCall, jsonOf, keptText, lacksShared, lineAt, limitsText, problems, promptLine, runKeys, sameDraft, soFar, switchBody, valuesOf, withTool, type Run } from "../domain"

test("a tool goes into the form and back out as it was, with its rev and its switches", () => {
  const t = own({ default: true })
  expect(bodyOf(draftOf(t), t)).toEqual({ name: t.name, label: t.label, about: "", kind: "system", description: t.description!, params: t.params!, code: t.code!, timeout_s: 15, memory_mib: null, cpus: null, shared: "write", env: [], async: false, state_mib: 10, enabled: true, default: true, rev: 3 })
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
  expect(Object.keys(of({ description: " ", code: "def other():\n    pass\n" }))).toEqual(["description", "code"])
  expect(of({ code: "async def run():\n    pass\n" }).code).toBeTruthy()       // the server calls run, it does not wait for it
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
  expect(differences(d, { ...d, limits: { ...d.limits, memory_mib: "512" }, kind: "sandbox" }).map((x) => x.label)).toEqual(["Kind", "Limits"])
  expect(lineAt("a\n  b\n", 2)).toBe("b")
})

test("the amount of state is always a number: an empty field sends the usual one, and says nothing", () => {
  const d = draftOf(own()), of = (state_mib: string) => ({ ...d, limits: { ...d.limits, timeout_s: "", state_mib } })
  expect([d.limits.state_mib, bodyOf(of("")).state_mib, bodyOf(of("5")).state_mib]).toEqual(["", 10, 5])
  expect([limitsText(of("")), limitsText(of("5"))]).toEqual(["none", "5 MiB of state"])
  expect(["0", "21", "1.5"].map((x) => Object.keys(problems(of(x), [], { state_mib: 20 })))).toEqual([["state_mib"], ["state_mib"], ["state_mib"]])
})

test("code that goes to the shared state is seen when the tool does not say so", () => {
  const d = draftOf(own({ shared: "none" })), lacks = (code: string, shared: "none" | "read" = "none") => lacksShared({ ...d, shared, code })
  expect([lacks('x = shared["a"]'), lacks("shared.get(1)"), lacks("if k in shared:")]).toEqual([true, true, true])
  expect([lacks('x = shared["a"]', "read"), lacks('# shared["a"]'), lacks("a shared file"), lacks("my_shared[1]")]).toEqual([false, false, false, false])
})

test("a value is JSON, and no number that this page would round", () => {
  expect([jsonOf('{"a": [1, "b"]}'), jsonOf("null")]).toEqual([{ value: { a: [1, "b"] } }, { value: null }])
  expect([jsonOf("hello"), jsonOf('{"id": [1234567890123456789]}')].map((x) => "why" in x)).toEqual([true, true])
  expect(keptText({ set: { n: 1, t: "a", long: '[1, 2…' }, gone: ["old"] })).toBe('n: 1\nt: "a"\nlong: [1, 2…\nold: removed')
  expect(keptText(null)).toBe("")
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

test("a limit is a number in its range, or none: an empty field sends null", () => {
  const d = draftOf(own()), of = (limits: object) => ({ ...d, limits: { timeout_s: "", memory_mib: "", cpus: "", state_mib: "", ...limits } })
  const wrong = (limits: object, most = {}) => Object.keys(problems(of(limits), [], most))
  expect(wrong({ timeout_s: "1", memory_mib: "64", cpus: "0.1" })).toEqual([])
  expect(wrong({ timeout_s: "1.5", memory_mib: "63", cpus: "0" })).toEqual(["timeout_s", "memory_mib", "cpus"])
  expect(wrong({ timeout_s: "61", cpus: "x" }, { timeout_s: 60 })).toEqual(["timeout_s", "cpus"])
  expect(bodyOf(of({ cpus: "1.5" }))).toMatchObject({ timeout_s: null, memory_mib: null, cpus: 1.5 })
  expect([limitsText(of({})), limitsText(of({ timeout_s: "30", memory_mib: "512" }))]).toEqual(["none", "30 s, 512 MiB"])
  expect(sameDraft(of({}), of({ timeout_s: "x" }))).toBe(false)      // a text that is wrong is a change all the same
})

test("the model's line and call are as the server writes them", () => {
  const d = draftOf(own())
  expect(promptLine(d)).toBe("- internal_price (symbol: string, ticker, such as NVDA; days: integer (7, 30, 90), optional, how many days back): The closing prices of a share. Use it when the user asks what a share cost.")
  expect(promptLine({ ...d, params: [] })).toContain("(no args)")
  expect(JSON.parse(exampleCall(d, { days: "30" }))).toEqual({ id: "a", tool: "internal_price", args: { symbol: "…", days: 30 } })
})

test("a draft can be read at every point while it is written, and only grows", () => {
  const whole = { name: "internal_x", description: 'Says "hi"\n', kind: "system", params: [{ name: "a", type: "integer", required: false }], code: 'def run(a: int = 1):\n    return "é\\n"\n' }, json = JSON.stringify(whole).replace("é", "\\u00e9")
  let code = 0
  for (let n = 1; n <= json.length; n++) {
    const got = soFar(json.slice(0, n))
    if (!got) continue
    const d = coming(draftOf(), got)
    expect(whole.code.startsWith(d.code)).toBe(true)
    expect(d.code.length).toBeGreaterThanOrEqual(code)
    code = d.code.length
  }
  expect(coming(draftOf(), soFar(json)!)).toMatchObject({ name: "x", kind: "system", code: whole.code, params: [{ name: "a", type: "integer", required: false }] })
})
