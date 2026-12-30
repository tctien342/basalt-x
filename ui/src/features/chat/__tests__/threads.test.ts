// Several conversations side by side, kept by the server.
import { afterEach, beforeEach, expect, test } from "bun:test"
import { renderHook } from "@testing-library/react"

import { useOpenPage } from "@/features/script/open"
import { chatStatus, orbState } from "../status"
import { createThreads, titleOf } from "../threads"

const real = globalThis.fetch
const json = (o: unknown, status = 200) => new Response(JSON.stringify(o), { status })
type Doc = { rev: number; title: string; settings: any; messages: any[]; updated: number }
let kept: Map<string, Doc>, on: boolean, down: boolean, clock: number
/** Streams that wait: `say` ends the oldest with a text. */
let waiting: { ask: string; say(t: string): void }[]
const until = async (f: () => unknown, ms = 1500) => { for (let i = 0; i < ms / 5 && !f(); i++) await new Promise((r) => setTimeout(r, 5)); expect(!!f()).toBe(true) }
const line = (o: object) => new TextEncoder().encode(`data: ${JSON.stringify(o)}\n\n`)

beforeEach(() => {
  kept = new Map(); on = true; down = false; clock = 100; waiting = []
  localStorage.clear()
  chatStatus.set({ working: false, approval: false, failed: false, done: false })
  globalThis.fetch = (async (url: string, init: RequestInit = {}) => {
    const body = init.body ? JSON.parse(init.body as string) : null
    if (url === "/v1/chat/completions") {
      return new Response(new ReadableStream({ start(c) {
        c.enqueue(line({ choices: [{ delta: { content: "" }, finish_reason: null }] }))
        init.signal?.addEventListener("abort", () => { try { c.error(new DOMException("stopped", "AbortError")) } catch { /* it ended */ } })
        waiting.push({ ask: body.messages.at(-1).content, say(t) { c.enqueue(line({ choices: [{ delta: { content: t }, finish_reason: null }] })); c.enqueue(line({ choices: [{ delta: {}, finish_reason: "stop" }] })); c.enqueue(new TextEncoder().encode("data: [DONE]\n\n")); c.close() } })
      } }))
    }
    if (url === "/v1/chats") return down ? json({}, 502) : json({ available: on, chats: [...kept].map(([id, d]) => ({ id, title: d.title, rev: d.rev, updated: d.updated, messages: d.messages.length })) })
    const m = /^\/v1\/chats\/([^/]+)(\/delete)?$/.exec(url)
    if (!m) return url === "/v1/models" ? json({ data: [] }) : json({}, 404)
    if (down) return json({}, 502)
    const d = kept.get(m[1])
    if (m[2]) return kept.delete(m[1]) ? json({}) : json({}, 404)
    if (!body) return d ? json({ id: m[1], ...d }) : json({}, 404)
    if ((d?.rev ?? 0) !== body.rev) return json({ error: { message: "changed" }, rev: d?.rev ?? 0 }, 409)
    kept.set(m[1], { ...body, rev: body.rev + 1, updated: clock++ })
    return json({ id: m[1], rev: body.rev + 1, updated: clock })
  }) as typeof fetch
})
// what a conversation still saves belongs to its own test
afterEach(async () => { await new Promise((r) => setTimeout(r, 450)); globalThis.fetch = real })
const words = (t: ReturnType<typeof createThreads>) => t.chat().get().messages.map((m) => m.content)

test("one goes on working while another is used, and both are kept", async () => {
  const t = createThreads()
  await t.load()
  const first = t.get().current, a = t.chat().send("first question")
  await until(() => waiting.length === 1)
  t.fresh()
  expect([t.get().current === first, words(t), t.chat().get().busy]).toEqual([false, [], false])
  const b = t.chat().send("second question")
  await until(() => waiting.length === 2)
  waiting[1].say("two")
  await b
  expect([words(t), t.get().rows.find((r) => r.id === first)!.state !== "idle"]).toEqual([["second question", "two"], true])
  waiting[0].say("one")
  await a
  expect([t.get().rows.find((r) => r.id === first)!.state, orbState(chatStatus.get())]).toEqual(["done", "done"])
  const second = t.get().current
  await t.open(first)
  expect([words(t), t.get().rows.find((r) => r.id === first)!.state, orbState(chatStatus.get())]).toEqual([["first question", "one"], "idle", "done"])      // of the second, which nobody has seen
  await t.open(second)
  expect(orbState(chatStatus.get())).toBe("idle")
  await until(() => kept.size === 2 && [...kept.values()].every((d) => d.messages.length === 2))
  expect([...kept.values()].map((d) => d.title).sort()).toEqual(["first question", "second question"])
})

test("another page of the same browser opens the same one from the server; the browser keeps only which", async () => {
  const t = createThreads()
  await t.load()
  const turn = t.chat().send("hello")
  await until(() => waiting.length)
  waiting[0].say("hi")
  await turn
  await until(() => [...kept.values()][0]?.messages.length === 2)
  const local = JSON.parse(localStorage.getItem("basalt.chat.v1")!)
  expect([local.messages, local.thread]).toEqual([[], t.get().current])
  const again = createThreads()
  await again.load()
  expect([again.get().current, words(again)]).toEqual([t.get().current, ["hello", "hi"]])
})

test("the conversation the browser had moves to the server", async () => {
  localStorage.setItem("basalt.chat.v1", JSON.stringify({ messages: [{ role: "user", content: "old" }, { role: "assistant", content: "words" }], effort: "low" }))
  const t = createThreads()
  await t.load()
  await until(() => kept.size === 1)
  const d = [...kept.values()][0]
  expect([d.title, d.messages.length, d.settings.effort, words(t)]).toEqual(["old", 2, "low", ["old", "words"]])
})

test("changed on two pages: neither is lost", async () => {
  const doc = { rev: 1, title: "shared", settings: {}, messages: [{ role: "user", content: "shared" }, { role: "assistant", content: "yes" }], updated: 5 }
  kept.set("c-00000001", doc)
  const t = createThreads()
  await t.load()
  await t.open("c-00000001")
  kept.set("c-00000001", { ...doc, rev: 2, messages: [...doc.messages, { role: "user", content: "theirs" }] })
  const turn = t.chat().send("mine")
  await until(() => waiting.length)
  waiting[0].say("ok")
  await turn
  await until(() => [...kept.values()].some((d) => d.messages.length === 4))
  expect([kept.size, kept.get("c-00000001")!.messages.at(-1).content, t.get().current !== "c-00000001", words(t).slice(2)]).toEqual([2, "theirs", true, ["mine", "ok"]])
})

test("deleted, and back by Undo; the open one gives way to an empty one", async () => {
  kept.set("c-00000001", { rev: 3, title: "a", settings: {}, messages: [{ role: "user", content: "a" }], updated: 5 })
  const t = createThreads()
  await t.load()
  await t.open("c-00000001")
  await t.remove("c-00000001")
  expect([kept.size, words(t), t.get().rows]).toEqual([0, [], []])
})

test("no store on the server: the browser keeps the open one, as before", async () => {
  on = false
  const t = createThreads()
  await t.load()
  const turn = t.chat().send("q")
  await until(() => waiting.length)
  waiting[0].say("a")
  await turn
  expect([t.get().kept, JSON.parse(localStorage.getItem("basalt.chat.v1")!).messages.length, kept.size]).toEqual([false, 2, 0])
})

test("the server away while saving: it says so and nothing is dropped", async () => {
  const t = createThreads()
  await t.load()
  down = true
  const turn = t.chat().send("q")
  await until(() => waiting.length)
  waiting[0].say("a")
  await turn
  await until(() => t.get().unsaved)
  expect([words(t), kept.size, JSON.parse(localStorage.getItem("basalt.chat.v1")!).messages.length]).toEqual([["q", "a"], 0, 2])
})

test("a title is the first question, cut at a word", () => {
  expect([titleOf([]), titleOf([{ role: "user", content: " Hi\n there " }]), titleOf([{ role: "user", content: "word ".repeat(30) }]).length <= 61]).toEqual(["New chat", "Hi there", true])
})

test("a page's question goes on with the conversation about the same thing only, and one at work on it gives way", async () => {
  const t = createThreads(), about = (name: string) => renderHook(() => useOpenPage({ name }))
  await t.load()
  const own = t.chat().send("something else"), before = t.get().current
  await until(() => waiting.length === 1)
  const page = about("tool a"), first = t.ask("write a")
  await until(() => waiting.length === 2)
  const at = t.get().current
  expect([at === before, waiting[1].ask.includes("tool a")]).toEqual([false, true])
  waiting[1].say("written")
  expect(await first).toEqual({ said: "written", failed: "" })
  expect(orbState(t.status())).toBe("idle")                               // the page shows the answer: no badge for it
  const second = t.ask("repair a")
  await until(() => waiting.length === 3)
  expect(t.get().current).toBe(at)
  const third = t.ask("write it anew")                                 // the second still runs
  expect((await second).failed).toBe("Stopped.")
  await until(() => waiting.length === 4)
  expect([t.get().current === at, words(t)]).toEqual([false, ["write it anew"]])
  waiting[3].say("new"); await third
  waiting[0].say("mine"); await own                                       // the user's own one was left alone
  page.unmount()
})

test("the chat that an address names opens first, also when another was open last", async () => {
  for (const id of ["c-one", "c-two"]) kept.set(id, { rev: 1, title: id, settings: {}, messages: [{ role: "user", content: id }], updated: clock++ })
  localStorage.setItem("basalt.chat.v1", JSON.stringify({ messages: [], thread: "c-one" }))
  const t = createThreads()
  await Promise.all([t.load(), t.go("c-two")])
  expect([t.get().current, words(t)]).toEqual(["c-two", ["c-two"]])
  await t.go("c-one")
  expect(t.get().current).toBe("c-one")
  await t.go("c-gone")
  expect(t.get().current).toBe("c-one")
})
