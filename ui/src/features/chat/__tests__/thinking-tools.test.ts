// The agent and the thinking templates: list, read, save, delete, try, and give one to an alias.
import { afterEach, beforeEach, expect, test } from "bun:test"

import { cleanup, renderHook } from "@testing-library/react"

import { useOpenPage } from "@/features/script/open"
import { draftOf } from "@/features/thinking/domain"
import { clearRuns } from "@/features/thinking/runs"
import { runTool, toolContent, type Change, type Obj } from "../tools"
import { toolLine } from "../words"
import type { Said } from "../web"

const FIX = { name: "fix-bug", title: "Fix a bug", about: "a", target_tokens: 1500, phases: [{ text: "Symptom:", share: 0.4 }, { text: "Now the fix:", share: 0.6 }], max_defers: 5, total_cap: 9000, cap_grace: 700, updated: 1, used_by: ["m-a"], stats: { replies: 3, inserts: 5, defers: 1, capped: 0, thinking_tokens_median: 800 } }
const FREE = { ...FIX, name: "chat", title: "Chat", used_by: [] as string[] }
type Sent = { url: string; method: string; body: any }
const real = globalThis.fetch
let seen: Sent[] = [], reply: (body: any, n: number) => Response
const json = (o: unknown, status = 200) => new Response(JSON.stringify(o), { status })
const said = (thinking: number, answer: number, extra: object = {}) => new Response([{ choices: [{ delta: { reasoning_content: "hm" } }] }, { choices: [{ delta: { content: "A".repeat(1200) }, finish_reason: "stop" }] },
  { choices: [], usage: { completion_tokens: thinking + answer, completion_tokens_details: { reasoning_tokens: thinking } }, ...extra }].map((c) => `data: ${JSON.stringify(c)}\n\n`).join("") + "data: [DONE]\n\n")
beforeEach(() => {
  seen = []; localStorage.clear(); clearRuns()
  reply = (b) => (b.thinking_template === "free" ? said(100, 50) : said(180, 40, { thinking_template: { phases: [], inserts: 2, defers: 0, self: 0, capped: false, thinking_tokens: 180, answer_tokens: 40 } }))
  globalThis.fetch = (async (url: string, init: RequestInit = {}) => {
    const r = { url, method: init.method ?? "GET", body: init.body ? JSON.parse(init.body as string) : null }
    seen.push(r)
    if (url === "/v1/chat/completions") return reply(r.body, llm().length)
    if (url === "/v1/thinking/templates") return json({ templates: [FIX, FREE], broken: [], supported: true })
    if (url === "/v1/models") return json({ data: [{ id: "base" }] })
    if (url === "/v1/lora/aliases" && r.method === "GET") return json({ aliases: [{ name: "m-a", adapters: [], defaults: { temperature: 0.6, thinking_template: "fix-bug" } }, { name: "m-b", adapters: [] }] })
    return json({ ok: true })
  }) as typeof fetch
})
afterEach(() => { cleanup(); globalThis.fetch = real })
const llm = () => seen.filter((r) => r.url === "/v1/chat/completions")
const writes = () => seen.filter((r) => r.method !== "GET" && r.url !== "/v1/chat/completions" && !r.url.endsWith("/validate"))
async function run(name: string, args: Obj, yes = true, more: { said?: Said[]; tries?: Map<string, number>; signal?: AbortSignal } = {}) {
  const cards: Change[] = []
  return { result: await runTool(name, JSON.stringify(args), { ...more, approve: async (c) => { cards.push(c); return yes } }) as any, cards }
}
const page: Said[] = [{ role: "assistant", content: "", tool_calls: [{ id: "p", function: { name: "web_fetch" } }] }, { role: "tool", tool_call_id: "p", content: "{}" }]

test("list and read give the figures; an unknown name gives the names", async () => {
  const { result } = await run("thinking_list", {})
  expect(result.templates[0]).toEqual({ name: "fix-bug", title: "Fix a bug", about: "a", target_tokens: 1500, phases: FIX.phases, used_by: ["m-a"], stats: FIX.stats })
  expect((await run("thinking_read", { name: "chat" })).result.name).toBe("chat")
  expect((await run("thinking_read", { name: "x" })).result.error).toBe("no template x: there are fix-bug, chat")
  expect((await run("thinking_read", {})).result.error).toContain("no thinking template is open")
})

test("save: a card with the headings, then the whole template with the limits it had", async () => {
  const args = { name: "fix-bug", target_tokens: 600 }
  const no = await run("thinking_save", args, false)
  expect([no.result.declined, writes()]).toEqual([true, []])
  expect(no.cards[0]).toMatchObject({ what: "Change the thinking template fix-bug.", method: "PUT", path: "/v1/thinking/templates/fix-bug" })
  expect(no.cards[0].details).toEqual(["Title: Fix a bug", "About: a", "About 600 tokens of thinking", "1. Symptom: (40%)", "2. Now the fix: (60%)", "m-a will think by it from the next request on"])
  expect(no.cards[0].always).toBeUndefined()
  const yes = await run("thinking_save", args)
  expect(writes().map((r) => [r.method, r.url, r.body])).toEqual([["PUT", "/v1/thinking/templates/fix-bug", { title: "Fix a bug", about: "a", target_tokens: 600, phases: FIX.phases, max_defers: 5, total_cap: 9000, cap_grace: 700 }]])
  expect(yes.result).toMatchObject({ ok: true, name: "fix-bug", used_by: ["m-a"], old: { target_tokens: 1500 } })
  expect(toolLine("thinking_save", JSON.stringify(args), yes.result).text).toBe("Saved the thinking template fix-bug")
  // the headings go into replies: after a stranger's text the user reads them, also in Auto
  expect((await run("thinking_save", args, false, { said: page })).cards[0].always).toBe(true)
})

test("save: what is wrong never reaches a card", async () => {
  const phases = [{ text: "What:", share: 1 }]
  for (const bad of [{ name: "new-one", title: "N" }, { name: "Bad Name", title: "N", target_tokens: 500, phases }, { name: "free", title: "N", target_tokens: 500, phases }, { name: "n", title: "N", target_tokens: 5, phases },
    { name: "n", title: "N", target_tokens: 500, phases: [{ text: "a", share: 0.5 }] }, { name: "n", title: "N", target_tokens: 500, phases: [{ text: "</think>", share: 1 }] }, { name: "chat" }]) {
    const { result, cards } = await run("thinking_save", bad)
    expect([!!(result.error || result.errors), cards.length, writes().length]).toEqual([true, 0, 0])
  }
  expect((await run("thinking_save", { name: "n", title: "N", target_tokens: 500, phases })).result.ok).toBe(true)
})

test("the one in the editor is changed there, not behind the user's back", async () => {
  renderHook(() => useOpenPage({ name: "x", thinking: { draft: draftOf(FIX), saved: true, problems: [], change() {} } }))
  const { result, cards } = await run("thinking_save", { name: "fix-bug", target_tokens: 600 })
  expect([result.error.includes("thinking_write"), cards.length, writes()]).toEqual([true, 0, []])
})

test("delete always asks, and one in use stays", async () => {
  const used = await run("thinking_delete", { name: "fix-bug" })
  expect([used.result.error.includes("in use by m-a"), used.cards.length]).toEqual([true, 0])
  const no = await run("thinking_delete", { name: "chat" }, false)
  expect([no.cards[0].always, no.cards[0].method, writes()]).toEqual([true, "DELETE", []])
  await run("thinking_delete", { name: "chat" })
  expect(writes().map((r) => [r.method, r.url])).toEqual([["DELETE", "/v1/thinking/templates/chat"]])
})

test("try: both sides, medians, no tools of the server's for the asked model", async () => {
  const { result, cards } = await run("thinking_try", { question: "Why?", name: "fix-bug", runs: 2, effort: "medium" })
  expect(cards).toEqual([])
  expect(llm().map((r) => [r.body.model, r.body.thinking_template?.name ?? r.body.thinking_template, r.body.tool_choice, r.body.reasoning_effort])).toEqual([["m-a", "free", "none", "medium"], ["m-a", "fix-bug", "none", "medium"], ["m-a", "fix-bug", "none", "medium"], ["m-a", "free", "none", "medium"]])
  expect(result).toMatchObject({ ok: true, without: { replies: 2, thinking_tokens: 100, answer_tokens: 50 }, with: { replies: 2, thinking_tokens: 180, answer_tokens: 40, headings_put_in: 2 }, change: { thinking_tokens: "+80%", answer_tokens: "−20%" } })
  expect([result.answers.length, result.answers[0].with.length]).toEqual([2, 901])
  expect(writes()).toEqual([])
  expect(toolLine("thinking_try", "{}", result).text).toBe("Tried the thinking template fix-bug, thinking tokens +80%")
})

test("try: one that is not saved, the one in the editor, and what cannot be tried", async () => {
  const template = { target_tokens: 300, phases: [{ text: "What:", share: 1 }] }
  expect((await run("thinking_try", { question: "q", template, runs: 1 })).result.ok).toBe(true)
  expect(llm()[1].body).toMatchObject({ model: "base", thinking_template: { target_tokens: 300 } })
  for (const bad of [{ template }, { question: "q" }, { question: "q", name: "x" }, { question: "q", template, runs: 4 }, { question: "q", template, effort: "none" }, { question: "q", template: { target_tokens: 300 } }]) {
    seen = []
    const { result } = await run("thinking_try", bad)
    expect([!!(result.error || result.errors), llm().length]).toEqual([true, 0])
  }
  renderHook(() => useOpenPage({ name: "x", thinking: { draft: draftOf(FREE), saved: true, problems: [], change() {} } }))
  expect((await run("thinking_try", { question: "q", runs: 1 })).result.template).toBe("chat")
  expect((await run("thinking_try", { question: "q", runs: 1 }, true, { tries: new Map([["thinking", 5]]) })).result.error).toContain("5 times")
})

test("try: a side that failed says why, and Stop ends it", async () => {
  reply = (b) => (b.thinking_template === "free" ? said(1, 1) : json({ error: { message: "no such template" } }, 400))
  expect((await run("thinking_try", { question: "q", name: "chat", runs: 1 })).result).toMatchObject({ ok: false, error: expect.stringContaining("no such template") })
  const ctl = new AbortController()
  reply = () => { ctl.abort(); return said(1, 1) }
  seen = []
  expect((await run("thinking_try", { question: "q", name: "chat", runs: 3 }, true, { signal: ctl.signal })).result.ok).toBe(false)
  expect(llm().length).toBe(1)
})

test("an alias gets a template and loses it, and keeps its other defaults", async () => {
  await run("update_alias", { name: "m-a", thinking_template: "chat" })
  await run("update_alias", { name: "m-a", thinking_template: "" })
  await run("update_alias", { name: "m-a", about: "b" })
  await run("create_alias", { name: "m-new", adapters: [], thinking_template: "chat" })
  await run("update_alias", { name: "m-a", thinking_template: "chat, fix-bug" })
  await run("update_alias", { name: "m-a", thinking_template: ["chat", "fix-bug"] })
  expect(writes().map((r) => r.body)).toEqual([{ defaults: { temperature: 0.6, thinking_template: "chat" } }, { defaults: { temperature: 0.6 } }, { about: "b" }, { name: "m-new", adapters: [], defaults: { thinking_template: "chat" } },
    ...[1, 2].map(() => ({ defaults: { temperature: 0.6, thinking_template: ["chat", "fix-bug"] } }))])
  expect((await run("list_aliases", {})).result.aliases.map((a: Obj) => a.thinking_template)).toEqual(["fix-bug", undefined])
  // without the alias's present defaults nothing is sent, or they would be lost
  const fetched = globalThis.fetch
  globalThis.fetch = (async (url: string, init: RequestInit = {}) => (url === "/v1/lora/aliases" ? json({ error: "busy" }, 503) : fetched(url, init))) as typeof fetch
  seen = []
  expect([(await run("update_alias", { name: "m-a", thinking_template: "chat" })).result.http, writes()]).toEqual([503, []])
})

test("the list of aliases shortens long instructions, so that no alias is cut off; with a name they are whole", async () => {
  const long = "x".repeat(5000), fetched = globalThis.fetch
  const rows = Array.from({ length: 9 }, (_, i) => ({ name: `a${i}`, adapters: [], instructions: long }))
  globalThis.fetch = (async (url: string, init: RequestInit = {}) => (url === "/v1/lora/aliases" ? json({ aliases: rows }) : fetched(url, init))) as typeof fetch
  const { result } = await run("list_aliases", {})
  expect(JSON.parse(toolContent(result, "list_aliases")).aliases.map((a: Obj) => a.name)).toEqual(rows.map((r) => r.name))
  expect((await run("list_aliases", { name: "a3" })).result.aliases).toMatchObject([{ name: "a3", instructions: long }])
  expect((await run("list_aliases", { name: "none" })).result.error).toContain("no alias none")
  globalThis.fetch = fetched
})

test("gives an alias its thinking modes and auto, with its other defaults", async () => {
  await run("update_alias", { name: "m-a", thinking_modes: ["low", "xhigh"], default_mode: "auto", auto_thinking: "model", auto_start: "low" })
  await run("update_alias", { name: "m-a", auto_thinking: "none", thinking_modes: [], default_mode: "" })
  expect(writes().map((r) => r.body)).toEqual([{ defaults: { temperature: 0.6, thinking_template: "fix-bug", thinking_modes: ["low", "xhigh"], auto_thinking: { by: "model", start: "low" }, reasoning_effort: "auto" } }, { defaults: { temperature: 0.6, thinking_template: "fix-bug" } }])
})
