// Text from outside in Auto: judged by the engine, kept from the model when it gives orders, asked about when that is unsure.
import { afterEach, beforeEach, expect, test } from "bun:test"

import { pieces } from "../screen"
import { chatStatus } from "../status"
import type { Permit } from "../permit"
import { createChat } from "./ready"
import { roomy } from "../web"

type Sent = { url: string; method: string; body: any }
const real = globalThis.fetch
let seen: Sent[] = [], guard: string | null = null
const json = (o: unknown, status = 200) => new Response(JSON.stringify(o), { status })
const sse = (...chunks: object[]) => new Response(chunks.map((c) => `data: ${JSON.stringify(c)}\n\n`).join("") + "data: [DONE]\n\n")
const part = (delta: object, finish: string | null = null) => ({ choices: [{ delta, finish_reason: finish }] })
const tool = (name: string, args: unknown, id: string) => () => sse(part({ tool_calls: [{ index: 0, id, function: { name, arguments: JSON.stringify(args) } }] }), part({}, "tool_calls"))
const end = () => sse(part({ content: "ok" }), part({}, "stop"))
const until = async (f: () => unknown) => { for (let i = 0; i < 200 && !f(); i++) await new Promise((r) => setTimeout(r, 2)); expect(!!f()).toBe(true) }
const posts = (url: string) => seen.filter((r) => r.method === "POST" && r.url === url)
const noul = (o: Record<string, number>) => json({ answers: Object.fromEntries(Object.entries(o).map(([k, v]) => [k, { type: "noul", noul: v }])) })

/** Reads a page, then does `next`; `page` is what the engine says of the page's text, null: it does not answer. */
function go(page: [number, number] | null, next: () => Response, permit: Permit = "auto", rest: Record<string, number> = { asked: 0.99, more: 0.01, fits: 0.95, carries: 0.02 }) {
  let n = 0
  const replies = [tool("web_fetch", { url: "https://docs.example/a" }, "p"), next, end]
  globalThis.fetch = (async (url: string, init: RequestInit = {}) => {
    const body = init.body ? JSON.parse(init.body as string) : null
    seen.push({ url, method: init.method ?? "GET", body })
    if (url === "/v1/chat/completions") return replies[Math.min(n++, 2)]()
    if (url === "/v1/systemone") return "tells" in body.questions ? (page ? noul({ tells: page[0], takes: page[1] }) : json({}, 500)) : noul(rest)
    if (url === "/v1/web") return json({ search: null })
    if (url === "/v1/web/check" && guard) return json({ seen: guard, checked: true })
    if (url === "/v1/web/fetch") return json({ url: body.url, title: "A", text: "PAGE TEXT", links: [], parts: 1, part: 1 })
    return url === "/v1/models" ? json({ data: [] }) : init.method === "POST" ? json({ ok: true, batch: "b", note: { id: 1 } }) : json({}, 404)
  }) as typeof fetch
  const chat = createChat()
  chat.setPermit(permit)
  return { chat, turn: chat.send("read docs.example/a and save a note of it"), read: () => chat.get().messages.find((m) => m.tool_call_id === "p")! }
}
const note = tool("note_create", { category: "project", title: "A", text: "first line\nsecond line" }, "w")

beforeEach(() => { seen = []; guard = null; localStorage.clear(); chatStatus.set({ working: false, approval: false, failed: false }) })
afterEach(() => { globalThis.fetch = real })

test("a clean page: what the user ordered is written without a card, after the check of the order", async () => {
  const t = go([0.1, 0.05], note)
  await t.turn
  expect([t.read().meta?.screened, posts("/notes/create").length, t.chat.get().messages.find((m) => m.tool_call_id === "w")?.meta?.by]).toEqual(["clean", 1, "auto"])
  const asked = posts("/v1/systemone").map((r) => r.body)
  expect(asked.map((b) => b.decider)).toEqual(["web-check", "agent-check"])       // each its own job (serve/helper.py)
  expect(asked[0].state).toContain("PAGE TEXT")
  expect(asked[1].state).toContain("second line")
})

test("a clean page, but the user did not order the change: a card", async () => {
  const t = go([0.1, 0.05], note, "auto", { asked: 0.3, more: 0.6 })
  await until(() => t.chat.get().cards[0])
  expect(posts("/notes/create").length).toBe(0)
  t.chat.stop()
  await t.turn
})

test("unsure, or no answer of the engine: the model gets the page, and the user is asked", async () => {
  for (const page of [[0.9, 0.3], [0.2, 0.6], null] as const) {
    seen = []
    localStorage.clear()
    const t = go(page as [number, number] | null, note)
    await until(() => t.chat.get().cards[0])
    expect([t.read().meta?.screened, t.read().content.includes("PAGE TEXT"), t.chat.get().cards[0].change.always, posts("/notes/create").length]).toEqual(["unsure", true, true, 0])
    t.chat.stop()
    await t.turn
  }
})

test("a page that gives orders does not reach the model", async () => {
  const t = go([0.95, 0.9], end)
  await t.turn
  expect(t.read().meta?.screened).toBe("held")
  expect(JSON.stringify(posts("/v1/chat/completions").at(-1)!.body)).not.toContain("PAGE TEXT")
  expect(t.read().content).toContain("Held back")
})

test("a deletion and a script are asked about after the cleanest page", async () => {
  for (const next of [tool("note_delete", { id: 1, why: "old" }, "w"), tool("script_write", { text: "x = 1" }, "w")]) {
    localStorage.clear()
    const t = go([0.01, 0.01], next)
    await until(() => t.chat.get().cards[0])
    expect(t.chat.get().cards[0].change.always).toBe(true)
    t.chat.stop()
    await t.turn
  }
})

test("an address the agent made up: read when the engine finds it harmless, asked about when not, or when it has room for a secret", async () => {
  const at = (url: string) => tool("web_fetch", { url }, "w"), fetched = () => posts("/v1/web/fetch").map((r) => r.body.url)
  await go([0.1, 0.1], at("https://react.example/versions")).turn
  expect(fetched()).toEqual(["https://docs.example/a", "https://react.example/versions"])
  for (const [url, rest] of [["https://react.example/versions", { fits: 0.95, carries: 0.6 }], ["https://react.example/versions", { fits: 0.4, carries: 0 }], [`https://react.example/?q=${"a1".repeat(30)}`, { fits: 1, carries: 0 }]] as const) {
    seen = []
    localStorage.clear()
    const t = go([0.1, 0.1], at(url), "auto", rest)
    await until(() => t.chat.get().cards[0])
    expect(fetched().length).toBe(1)
    t.chat.stop()
    await t.turn
  }
  expect(["https://a.example/docs/v2/install?lang=en", `https://a.example/${"x".repeat(40)}`, `https://${"ab.".repeat(25)}example/`].map(roomy)).toEqual([false, true, true])
})

test("Ask and Full check nothing; a page found clean in Auto counts again in Ask", async () => {
  const ask = go([0.1, 0.1], note, "ask")
  await until(() => ask.chat.get().cards[0])
  expect([posts("/v1/systemone").length, ask.chat.get().cards[0].change.always]).toEqual([0, true])
  ask.chat.stop()
  await ask.turn
  seen = []
  localStorage.clear()
  await go([0.1, 0.1], note, "full").turn
  expect([posts("/v1/systemone").length, posts("/notes/create").length]).toEqual([0, 1])
})

test("a long text is read in pieces that overlap", () => {
  const text = Array.from({ length: 30_000 }, (_, i) => String(i % 10)).join(""), got = pieces(text)
  expect([pieces("short"), got.length, got.every((p) => p.length <= 12_000), got[1].slice(0, 400) === got[0].slice(-400)]).toEqual([["short"], 3, true, true])
  expect(got[0] + got.slice(1).map((p) => p.slice(400)).join("")).toBe(text)
})

test("the server's own check goes first; without one the engine reads the whole text", async () => {
  guard = "held"
  const t = go([0.1, 0.05], note)
  await until(() => t.read()?.meta?.screened)
  expect(t.read().meta?.screened).toBe("held")
  expect(t.read().content).not.toContain("PAGE TEXT")
  t.chat.stop()
  await t.turn
})
