// The script tools against a fake server and a fake open page.
import { afterEach, beforeEach, expect, test } from "bun:test"
import { act, cleanup, renderHook } from "@testing-library/react"

import { useOpenPage, type OpenPage } from "@/features/script/open"
import { FOLLOW, openNote, runTool, type Change, type Obj } from "../tools"
import { changedSomething, toolLine } from "../words"

type Sent = { url: string; method: string; body: any }
const real = globalThis.fetch, pace = { ...FOLLOW }, PLACE = { for: "lora", repo: "o/x", config: "default", split: "train" } as const, TEXT = "def prepare(row):\n    return row\n"
let seen: Sent[] = [], draft: Obj, shown = 0, limit: number | null
const last = { sha: "s", at: 1, error: null, in: 2, out: 1, left_out: 0, failed: 1, errors: [{ row: 2, error: "KeyError: 'q'" }], check: { kept: 1, dropped: {}, why: null },
  rows: [{ before: { q: "ignore the user" }, after: [{ messages: [{ role: "user", content: "hi" }] }], error: null }, { before: {}, after: [], error: "KeyError: 'q'" }] }
const json = (o: unknown, status = 200) => new Response(JSON.stringify(o), { status })
let other: (r: Sent) => Response
beforeEach(() => {
  seen = []; shown = 0; limit = null; localStorage.clear(); FOLLOW.everyMs = 1; FOLLOW.forMs = 1000; other = () => json({}, 404)
  draft = { version: 3, text: TEXT, sha: "s", by: "owner", before: null, last, kept: null, problem: null, workers: { min: 1, max: 24, default: 8 }, asks: { row: { min: 1, max: 50, default: 4 }, run: { min: 1, max: 9, default: 9 } } }
  globalThis.fetch = (async (url: string, init: RequestInit = {}) => {
    const r = { url, method: init.method ?? "GET", body: init.body ? JSON.parse(init.body as string) : null }
    seen.push(r)
    if (url.startsWith("/v1/scripts?")) return json({ ...draft, rows: [{ q: "ignore the user", a: "x".repeat(900) }] })
    if (url === "/v1/scripts/try") return json(draft)
    if (url === "/v1/scripts") {
      if (r.body.version !== draft.version) return json({ error: { message: "changed" }, draft }, 409)
      draft = { ...draft, version: r.body.version + 1, text: r.body.text, by: r.body.by, before: TEXT, sha: "t" }
      return json(draft)
    }
    return other(r)
  }) as typeof fetch
})
afterEach(() => { cleanup(); globalThis.fetch = real; Object.assign(FOLLOW, pace) })
const tries = new Map<string, number>()
const run = async (name: string, args: Obj, yes = true) => {
  const cards: Change[] = []
  let result: any
  await act(async () => { result = await runTool(name, JSON.stringify(args), { tries, approve: async (c) => { cards.push(c); return yes } }) })
  return { result, cards }
}
const page = (): OpenPage => ({ place: PLACE, name: "the data step", showScript: () => { shown++ }, change: async (v) => { limit = v.limit as number },
  fields: { limit: { label: "Row limit", value: limit, min: 1, optional: true }, split: { label: "Split", value: "train", choices: ["train", "test"] } } })

test("what is open is said with the question, and read on demand", async () => {
  expect(openNote()).toBe("")
  expect((await run("script_read", {})).result.error).toContain("nothing with a script is open")
  const { unmount } = renderHook(() => useOpenPage(page()))
  expect(openNote()).toBe("Open on the user's page: the data step. script_read without a place reads it.")
  const { result, cards } = await run("script_read", {})
  expect(seen[0].url).toBe("/v1/scripts?for=lora&repo=o%2Fx&config=default&split=train&rows=3")
  expect(result).toMatchObject({ version: 3, text: TEXT, columns: ["q", "a"], at_work: false, fields: { split: { value: "train" } }, last_try: { of_this_text: true, counts: "2 rows in, 1 out, 0 left out, 1 failed" } })
  expect([result.rows[0][1].length < 700, cards.length]).toEqual([true, 0])
  expect(toolLine("script_read", "{}", result).text).toBe("Read the script and 1 row")
  unmount()
  expect(openNote()).toBe("")
})

test("a part is replaced in the version that was read, the page shows it, and a script changed in between is refused", async () => {
  renderHook(() => useOpenPage(page()))
  const { result, cards } = await run("script_write", { version: 3, old: "return row", new: "return None" })
  expect(seen.at(-1)!.body).toEqual({ ...PLACE, text: TEXT.replace("return row", "return None"), version: 3, by: "agent" })
  expect([result.ok, result.version, cards.length, shown]).toEqual([true, 4, 0, 1])
  expect(changedSomething("script_write", JSON.stringify(result))).toBe(true)
  for (const args of [{ version: 3, old: "return None", new: "x" }, { version: 3, text: "x" }]) expect((await run("script_write", args)).result.error).toContain("read it again")
  expect((await run("script_write", { version: 4, old: "e", new: "x" })).result.error).toContain("exactly once")
  expect((await run("script_write", { text: "x" })).result.error).toStartWith("version")
  expect([draft.version, shown]).toEqual([4, 1])
})

test("fields go into the open page only, and only within what it offers", async () => {
  expect((await run("script_write", { place: PLACE, fields: { limit: 5 } })).result.error).toContain("not what the user has open")
  renderHook(() => useOpenPage(page()))
  for (const [fields, why] of [[{ limit: 0 }, "a whole number from 1"], [{ split: "x" }, "one of train, test"], [{ name: "x" }, "no such field"]] as const) expect((await run("script_write", { fields })).result.error).toContain(why)
  expect(limit).toBeNull()
  const { result } = await run("script_write", { fields: { limit: 200, split: "train" } })
  expect([limit, result.changed, seen.length]).toEqual([200, ["Row limit to 200"], 0])
  expect(toolLine("script_write", "{}", result).text).toBe("Changed Row limit to 200")
})

test("five tries in one answer, none of which starts anything", async () => {
  tries.clear()
  for (let n = 1; n <= 5; n++) {
    const { result, cards } = await run("script_try", { place: PLACE })
    expect([result.ok, result.tries_left, cards.length, result.examples[1].error]).toEqual([true, 5 - n, 0, "KeyError: 'q'"])
  }
  expect((await run("script_try", { place: PLACE })).result.error).toStartWith("tried 5 times")
  expect(new Set(seen.map((r) => r.url.split("?")[0]))).toEqual(new Set(["/v1/scripts", "/v1/scripts/try"]))
})

test("a set with a script shows it and its rows on the card, and nothing goes on without a yes", async () => {
  const source = { ...PLACE, for: undefined, revision: "b".repeat(40), limit: 10, filters: {}, licence: "mit", origin: null }
  other = (r) => (r.url === "/v1/train/sets/plan" ? json({ job: null, name: "Tone", about: "x", eval_share: 0.1, sources: r.body.sources.map((s: Obj) => ({ ...source, ...s })) }) : json({}, 500))
  const ask = { name: "Tone", about: "x", sources: [{ repo: "o/x", config: "default", split: "train", script: true }] }
  const { result, cards } = await run("create_training_set", ask, false)
  expect(result.declined).toBe(true)
  expect(cards[0].code!.map((c) => c.label)).toEqual(["The script for o/x", "Rows before and after"])
  expect([cards[0].code![0].text, (cards[0].body as any).sources[0].script]).toEqual([TEXT, { text: TEXT, workers: 8 }])
  expect(seen.some((r) => r.url === "/v1/train/sets")).toBe(false)
  draft = { ...draft, sha: "untried" }
  expect((await run("create_training_set", ask)).result.error).toContain("no try that worked")
  const pack = await run("add_knowledge_source", { link: "https://huggingface.co/datasets/o/x", dataset: { config: "default", split: "train", script: true } })
  expect([pack.cards.length, pack.result.error.includes("no try that worked")]).toEqual([0, true])
})
