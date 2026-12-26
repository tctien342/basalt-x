// The assistant's tools for the Tools page, against a server made up from the contract and a page that is open.
import { afterEach, beforeEach, expect, test } from "bun:test"
import { cleanup, renderHook } from "@testing-library/react"

import { bodyOf, draftOf, type Tool, type ToolDraft, type Tried } from "@/features/tools/domain"
import { useOpenPage } from "@/features/script/open"
import { draftOf as templateDraft } from "@/features/thinking/domain"
import { row } from "../../../../dev/think-server"
import { own, toolsServer } from "../../../../dev/tools-server"
import { doubt } from "../permit"
import { openNote, runTool, type Change, type Obj } from "../tools"

const real = globalThis.fetch
let sent: { method: string; url: string; body: any }[], draft: ToolDraft, tried: Tried | null, saved: Tool | null
beforeEach(() => {
  sent = []; tried = null; localStorage.clear()
  const server = toolsServer()
  globalThis.fetch = (async (url: string, init: RequestInit = {}) => {
    const body = init.body ? JSON.parse(String(init.body)) : {}
    sent.push({ method: init.method ?? "GET", url, body })
    const got = server.answer(init.method ?? "GET", url, body)
    return new Response(JSON.stringify(got.body), { status: got.status })
  }) as typeof fetch
})
afterEach(() => { cleanup(); globalThis.fetch = real })

function page(tool: Tool | null) {
  saved = tool; draft = draftOf(tool ?? undefined)
  renderHook(() => useOpenPage({ name: "the editor", tool: {
    get draft() { return draft }, get saved() { return saved }, system: { ready: true, why: null, user: "basalt-tools" }, waits: false, get tried() { return tried },
    change: (to) => { draft = to }, showTry: (_, __, got) => { tried = got }, showSaved: (_, now) => { saved = now },
  } }))
}
const run = async (name: string, args: Obj = {}, yes = true, tries = new Map<string, number>()) => {
  const cards: Change[] = []
  const result = await runTool(name, JSON.stringify(args), { tries, approve: async (c) => { cards.push(c); return yes } }) as any
  return { result, cards }
}
const SLUG = own({ name: "internal_slug", kind: "sandbox", rev: 1, params: [], code: "def run():\n    return 1\n" })

test("reads the open tool, and says so when none is open", async () => {
  expect((await run("tool_read")).result.error).toBeTruthy()
  page(own())
  expect((await run("tool_read")).result).toMatchObject({ name: "internal_price", kind: "system", limits: "15 s", saved: true, problems: [] })
  expect(openNote()).toContain("tool_read")
})

test("a change goes into the editor only: nothing is sent", async () => {
  page(own())
  const { result, cards } = await run("tool_write", { old: "timeout=10", new: "timeout=20" })
  expect([result.ok, cards.length, sent.length, draft.code.includes("timeout=20")]).toEqual([true, 0, 0, true])
  expect((await run("tool_write", { old: "nowhere", new: "x" })).result.error).toContain("0 times")
  expect((await run("tool_write", { name: "internal_other" })).result.error).toContain("keeps its name")
  await run("tool_write", { timeout_s: null, memory_mib: 512, cpus: 1.5 })
  expect(bodyOf(draft)).toMatchObject({ timeout_s: null, memory_mib: 512, cpus: 1.5 })
  expect((await run("tool_write", { code: "def run(symbol, other):\n    return 1\n" })).result.problems).toEqual(["The code needs other, which is not in this list.", "The code does not take days."])
})

test("the assistant learns how state works and which keys there are, not what is in them", async () => {
  page(own())
  const { result } = await run("tool_read")
  expect(result.state.keys).toEqual(["NVDA 30", "asked", "history", "last_order"])
  expect(result.state.keys_in_shared).toEqual(["exchange_open", "rates"])
  expect(JSON.stringify(result)).not.toContain("188.4")
  await run("tool_write", { shared: "none", state_mib: 5 })
  expect(bodyOf(draft)).toMatchObject({ shared: "none", state_mib: 5 })
  expect((await run("tool_write", { shared: "all" })).result.error).toContain("none, read or write")
  expect((await run("tool_write", { code: "def run(symbol, days=7):\n    return shared['a']\n" })).result.problems).toHaveLength(1)
})

test("System code runs only after a yes, which Ask and Auto both ask for; the card shows the code", async () => {
  page(own())
  const no = await run("tool_try", { args: { symbol: "NVDA" } }, false)
  expect([no.cards.length, sent.length, tried]).toEqual([1, 0, null])
  expect(no.cards[0].code?.[0].text).toBe(own().code!)
  expect(await doubt(no.cards[0], [])).toBeTruthy()
  const yes = await run("tool_try", { args: { symbol: "NVDA" } })
  expect(sent.map((s) => [s.method, s.url, s.body.args])).toEqual([["POST", "/v1/tools/try", { symbol: "NVDA" }]])
  expect([yes.result.ok, tried!.ok]).toEqual([true, true])
})

test("sandboxed code is tried without a card, a few times in one answer", async () => {
  page(SLUG)
  const tries = new Map<string, number>()
  let last: any
  for (let i = 0; i < 40 && !last?.error; i++) { const got = await run("tool_try", {}, false, tries); expect(got.cards).toEqual([]); last = got.result }
  expect(last.error).toContain("stop here")
  expect(sent.length).toBeLessThan(40)
})

test("every save asks with the whole code, and sends the rev it was made from", async () => {
  page(own())
  expect((await run("tool_save")).result.error).toContain("nothing to save")
  await run("tool_write", { description: "Newest first." })
  const no = await run("tool_save", {}, false)
  expect([no.cards.length, sent.length]).toEqual([1, 0])
  expect(no.cards[0].what).toContain("runs commands on this machine as the user basalt-tools")
  expect(await doubt(no.cards[0], [])).toBeTruthy()
  expect((await run("tool_save")).result).toMatchObject({ ok: true, version: 4 })
  expect(sent[0]).toMatchObject({ method: "PUT", url: "/v1/tools/internal_price", body: { rev: 3, description: "Newest first." } })
  saved = own()                                                       // the page still holds the older one
  await run("tool_write", { description: "Again." })
  expect((await run("tool_save")).result.error).toContain("somewhere else")
})

test("the open thinking template is read and changed in the editor only", async () => {
  let at = templateDraft(row())
  expect((await run("thinking_read")).result.error).toBeTruthy()
  renderHook(() => useOpenPage({ name: "the thinking template fix-bug", thinking: { get draft() { return at }, saved: true, problems: [], change: (to) => { at = to } } }))
  expect(openNote()).toContain("thinking_read")
  expect((await run("thinking_read")).result).toMatchObject({ name: "fix-bug", target_tokens: 700, saved: true })
  expect((await run("thinking_write", { phases: [{ text: "A:", share: 0.5 }] })).result.error).toContain("together 1")
  expect((await run("thinking_write", { target_tokens: 700 })).result.error).toContain("nothing is different")
  expect((await run("thinking_write", { target_tokens: 500, phases: [{ text: "A:", share: 0.4 }, { text: "B:", share: 0.6 }] })).result.ok).toBe(true)
  expect([at.target, at.phases.map((p) => p.text), sent.length]).toEqual([500, ["A:", "B:"], 0])
})
