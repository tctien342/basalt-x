// Several conversations side by side, kept by the server.
import { afterEach, beforeEach, expect, test } from "bun:test"
import { createElement } from "react"
import { cleanup, fireEvent, render, renderHook } from "@testing-library/react"

import { Toaster } from "@/components/ui/toast"
import { TooltipProvider } from "@/components/ui/tooltip"
import { useOpenPage } from "@/features/script/open"
import { chatStatus, orbState } from "../status"
import { createThreads, families, forkTitle, titleOf } from "../threads"

const real = globalThis.fetch
const json = (o: unknown, status = 200) => new Response(JSON.stringify(o), { status })
type Doc = { fork?: { main: string; at: number }; rev: number; title: string; settings: any; messages: any[]; updated: number }
let kept: Map<string, Doc>, on: boolean, down: boolean, clock: number
/** A server from before the end of a chat came first. Its whole chats wait for `held`. What was sent to be saved. */
let old: boolean, held: Promise<unknown> | null, saves: any[]
const LAST = 4
/** Streams that wait: `say` ends the oldest with a text. */
let waiting: { ask: string; say(t: string): void }[]
const until = async (f: () => unknown, ms = 1500) => { for (let i = 0; i < ms / 5 && !f(); i++) await new Promise((r) => setTimeout(r, 5)); expect(!!f()).toBe(true) }
const line = (o: object) => new TextEncoder().encode(`data: ${JSON.stringify(o)}\n\n`)

beforeEach(() => {
  kept = new Map(); on = true; down = false; clock = 100; waiting = []; old = false; held = null; saves = []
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
    if (url === "/v1/chats") return down ? json({}, 502) : json({ available: on, chats: [...kept].map(([id, d]) => ({ id, title: d.title, rev: d.rev, updated: d.updated, messages: d.messages.length, ...(d.fork && kept.has(d.fork.main) ? { main: d.fork.main } : {}) })) })
    const m = (old ? /^\/v1\/chats\/([^/]+)(\/delete)?$/ : /^\/v1\/chats\/([^/]+)(\/delete|\/last)?$/).exec(url)
    if (!m) return url === "/v1/models" ? json({ data: [] }) : json({}, 404)
    if (down) return json({}, 502)
    const d = kept.get(m[1])
    if (m[2] === "/last") {
      if (!d) return json({}, 404)
      const before = Math.max(0, d.messages.length - LAST)
      return json({ id: m[1], ...d, before, messages: d.messages.slice(before).map((x) => (x.files ? { ...x, files: x.files.map((f: any) => (f.url.length > 50 ? { ...f, url: "", later: true } : f)) } : x)) })
    }
    if (m[2]) {
      const forks = [...kept].filter(([, x]) => x.fork?.main === m[1]).map(([id]) => id)
      if (forks.length > (body.forks ?? 0)) return json({ forks: forks.length }, 409)
      for (const id of forks) kept.delete(id)
      return kept.delete(m[1]) ? json({}) : json({}, 404)
    }
    if (!body) { await held; return down ? json({}, 502) : kept.has(m[1]) ? json({ id: m[1], ...kept.get(m[1]) }) : json({}, 404) }
    saves.push(body)
    if (old && ("keep" in body || "fork" in body)) return json({ errors: { body: "rev, title, settings, messages" } }, 400)
    if ((d?.rev ?? 0) !== body.rev) return json({ error: { message: "changed" }, rev: d?.rev ?? 0 }, 409)
    const { keep = 0, ...doc } = body, [of, at] = doc.fork?.from ?? [m[1], body.rev]
    if (keep && kept.get(of)?.rev !== at) return json({ errors: { keep: "another revision" } }, 400)
    if (doc.fork) delete doc.fork.from
    kept.set(m[1], { ...(d?.fork ? { fork: d.fork } : {}), ...doc, messages: [...(keep ? kept.get(of)!.messages.slice(0, keep) : []), ...doc.messages], rev: body.rev + 1, updated: clock++ })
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

const ID = "c-00000001", long = (n: number, more: object = {}) => ({ rev: 7, title: "long", settings: { effort: "low" }, messages: Array.from({ length: n }, (_, i) => ({ role: i % 2 ? "assistant" : "user", content: `m${i}`, ...(i === n - 2 ? more : {}) })), updated: 5 })
/** Opened with its end; `come` lets the rest arrive. */
async function opened(doc: Doc) {
  kept.set(ID, doc)
  let come = () => {}
  held = new Promise<void>((r) => { come = r })
  const t = createThreads()
  await t.load()
  await t.open(ID)
  return { t, come: async () => { come(); await t.chat().whole } }
}

test("the end of a long chat first; the rest comes behind it, and what is shown stays the same", async () => {
  const url = `data:image/png;base64,${"A".repeat(100)}`, { t, come } = await opened(long(10, { files: [{ name: "a.png", type: "image/png", size: 75, url }] }))
  const shown = t.chat().get().messages
  expect([words(t), t.chat().get().before, shown[2].files, t.get().rows[0].title]).toEqual([["m6", "m7", "m8", "m9"], 6, [{ name: "a.png", type: "image/png", size: 75, url: "", later: true }], "long"])
  await come()
  const all = t.chat().get()
  expect([words(t), all.before, all.messages[8].files![0].url === url]).toEqual([kept.get(ID)!.messages.map((m) => m.content), null, true])
  expect(all.messages.slice(6).every((m, i) => m === shown[i])).toBe(true)
})

test("while a part is missing nothing is asked, changed or saved; then the question goes out with all before it", async () => {
  const { t, come } = await opened(long(10)), asked: any[] = [], to = globalThis.fetch
  globalThis.fetch = ((url: string, init: RequestInit) => { if (url === "/v1/chat/completions") asked.push(JSON.parse(init.body as string)); return to(url, init) }) as typeof fetch
  void t.chat().retry()
  t.chat().setEffort("high")
  const turn = t.chat().send("new")
  await new Promise((r) => setTimeout(r, 500))
  expect([asked.length, saves.length, words(t).length, JSON.parse(localStorage.getItem("basalt.chat.v1")!).messages]).toEqual([0, 0, 4, []])
  await come()
  await until(() => waiting.length)
  waiting[0].say("ok")
  await turn
  await until(() => kept.get(ID)!.messages.length === 12)
  expect(asked[0].messages.slice(1).map((m: any) => m.content)).toEqual([...long(10).messages.map((m) => m.content), "new"])
  expect([kept.get(ID)!.settings.effort, words(t)]).toEqual(["high", kept.get(ID)!.messages.map((m) => m.content)])
})

test("only what changed is sent, also when a reply is asked for again", async () => {
  const { t, come } = await opened(long(10))
  await come()
  const turn = t.chat().send("new")
  await until(() => waiting.length)
  waiting[0].say("ok")
  await turn
  await until(() => kept.get(ID)!.messages.length === 12)
  expect(saves.reduce((n, s) => n + s.messages.length, 0) <= 3 && saves.every((s) => s.keep >= 10)).toBe(true)
  const edit = t.chat().retry()
  await until(() => waiting.length === 2)
  waiting[1].say("yes")
  await edit
  await until(() => kept.get(ID)!.messages.at(-1).content === "yes")
  expect([saves.at(-1).keep >= 10, kept.get(ID)!.messages.map((m) => m.content)]).toEqual([true, words(t)])
  expect(words(t).slice(9)).toEqual(["m9", "new", "yes"])
})

test("an older server gets the whole chat, and gives it whole", async () => {
  old = true
  kept.set(ID, long(10))
  const t = createThreads()
  await t.load()
  await t.open(ID)
  expect([words(t).length, t.chat().get().before]).toEqual([10, null])
  const turn = t.chat().send("new")
  await until(() => waiting.length)
  waiting[0].say("ok")
  await turn
  await until(() => kept.get(ID)!.messages.length === 12)
  expect([saves.filter((s) => "keep" in s).length, t.get().unsaved]).toEqual([1, false])
})

test("another page saved it while the rest was on its way: the newer one is taken, whole", async () => {
  const { t, come } = await opened(long(10))
  kept.set(ID, { ...long(10), rev: 8, messages: [...long(9).messages, { role: "assistant", content: "theirs" }] })
  await come()
  expect([words(t).length, words(t).at(-1)]).toEqual([10, "theirs"])
  const turn = t.chat().send("mine")
  await until(() => waiting.length)
  waiting[0].say("ok")
  await turn
  await until(() => kept.get(ID)!.messages.length === 12)
  expect(kept.size).toBe(1)
})

test("saved elsewhere after it was all here: the copy of this page is whole", async () => {
  const { t, come } = await opened(long(10))
  await come()
  kept.set(ID, { ...long(10), rev: 8 })
  const turn = t.chat().send("mine")
  await until(() => waiting.length)
  waiting[0].say("ok")
  await turn
  await until(() => [...kept.values()].some((d) => d.messages.length === 12))
  expect([kept.size, kept.get(ID)!.messages.length, kept.get(t.get().current)!.messages[0].content]).toEqual([2, 10, "m0"])
})

test("a page closed while the rest is on its way leaves the chat as it was; deleted then, Undo brings all of it", async () => {
  const { t, come } = await opened(long(10))
  t.chat().setTemp(1)
  const again = createThreads()                     // the page anew
  await again.load()
  expect([again.get().current, saves.length, kept.get(ID)!.messages.length]).toEqual([ID, 0, 10])
  void come()
  await t.remove(ID)
  expect(kept.size).toBe(0)
  const { getAllByText } = render(createElement(TooltipProvider, null, createElement(Toaster)))
  fireEvent.click(getAllByText("Undo").at(-1)!)
  cleanup()
  await until(() => kept.get(ID)?.messages.length === 10)
})

/** The questions the engine was asked so far, whole. */
function asking() {
  const all: any[] = [], to = globalThis.fetch
  globalThis.fetch = ((url: string, init: RequestInit) => { if (url === "/v1/chat/completions") all.push(init.body); return to(url, init) }) as typeof fetch
  return all as string[]
}
const settled = (id: string, n: number) => until(() => kept.get(id)?.messages.length === n)

test("an edit of a question in the middle is a fork from there; the chat stays as it is, with a reply that runs in it", async () => {
  const { t, come } = await opened(long(10, { files: [{ name: "a.txt", type: "text/plain", size: 75, url: `data:text/plain;base64,${"A".repeat(100)}` }] })), asked = asking()
  const own = t.chat().send("goes on")                            // it waits for the rest, as the edit does
  const fork = t.fork(8, "m8", "m8 anew")
  await new Promise((r) => setTimeout(r, 30))
  expect([t.get().current, asked.length]).toEqual([ID, 0])
  await come()
  await until(() => waiting.length === 2)
  const at = t.get().current
  expect([at === ID, words(t).slice(-2), t.chat().get().messages.at(-1)!.files!.length, t.get().fork, t.get().rows.find((r) => r.id === at)]).toMatchObject([false, ["m7", "m8 anew"], 1, { main: ID, at: 8 }, { main: ID, title: "m8 anew" }])
  waiting.find((w) => w.ask === "goes on")!.say("main")
  await own
  waiting.find((w) => w.ask !== "goes on")!.say("fork")
  await fork
  await settled(ID, 12)
  await settled(at, 10)
  expect(kept.get(ID)!.messages.slice(0, 10)).toEqual(long(10, { files: kept.get(ID)!.messages[8].files }).messages)
  expect([kept.get(ID)!.fork, kept.get(at)!.fork, kept.get(at)!.settings.effort, kept.get(at)!.messages.map((m) => m.content)]).toEqual([undefined, { main: ID, at: 8 }, "low", [...long(8).messages.map((m) => m.content), "m8 anew", "fork"]])
  // the engine's cache serves the start: the same bytes up to the question
  const [a, b] = asked, same = a.indexOf('"m8"') < 0 ? a.length : a.indexOf('{"role":"user","content":[')
  expect(same > 100 && a.slice(0, same) === b.slice(0, same) && a.slice(0, same).includes('"m7"')).toBe(true)
  expect(saves.every((s) => s.messages.length <= 3)).toBe(true)          // its start is not sent
  const again = createThreads()                                         // a reload
  await again.load()
  await again.go(at)
  await again.chat().whole
  expect([again.get().fork, words(again).at(-1)]).toEqual([{ main: ID, at: 8 }, "fork"])
})

test("nothing changed makes nothing; a fork of a fork belongs to the main chat", async () => {
  const { t, come } = await opened(long(10))
  await come()
  await t.fork(8, "m8", "m8")
  await t.fork(8, "m8", " ")
  await t.fork(9, "m9", "a reply is no question")
  await t.fork(8, "other words", "it was changed elsewhere")
  expect([kept.size, t.get().current]).toEqual([1, ID])
  const one = t.fork(4, "m4", "one")
  await until(() => waiting.length === 1); waiting[0].say("1"); await one
  const first = t.get().current
  const two = t.fork(4, "one", "two")
  await until(() => waiting.length === 2); waiting[1].say("2"); await two
  const three = t.fork(2, "m2", "three")
  await until(() => waiting.length === 3); waiting[2].say("3"); await three
  await until(() => kept.size === 4 && [...kept.values()].every((d) => d.messages.length % 2 === 0))
  expect([...kept.values()].map((d) => d.fork)).toEqual([undefined, { main: ID, at: 4 }, { main: ID, at: 4 }, { main: ID, at: 2 }])
  await t.open(first)
  expect(words(t)).toEqual(["m0", "m1", "m2", "m3", "one", "1"])
})

test("a reload during the first reply of a fork, and another page that goes on with it", async () => {
  const { t, come } = await opened(long(10))
  await come()
  void t.fork(8, "m8", "new")
  const at = t.get().current
  await until(() => waiting.length)
  await settled(t.get().current, 9)
  const id = t.get().current, page = createThreads()
  await page.load()
  await page.go(id)
  await page.chat().whole
  expect([at, page.get().current, words(page).at(-1), page.get().fork]).toEqual([ID, id, "new", { main: ID, at: 8 }])
  const reply = page.chat().retry()
  await until(() => waiting.length === 2)
  waiting[1].say("here"); await reply
  await settled(id, 10)
  waiting[0].say("there")
  await until(() => kept.size === 3 && [...kept.values()].every((d) => d.messages.length === 10))
  expect([kept.get(id)!.messages.at(-1).content, kept.get(t.get().current)!.messages.at(-1).content, kept.get(t.get().current)!.fork]).toEqual(["here", "there", { main: ID, at: 8 }])
})

test("a main chat takes its forks with it, a fork nothing else", async () => {
  const { t, come } = await opened(long(4))
  await come()
  const add = (id: string) => kept.set(id, { ...long(4), fork: { main: ID, at: 2 }, title: id })
  add("c-fork-one"); add("c-fork-two")
  const page = createThreads()
  await page.load()
  await page.remove("c-fork-one")
  expect([...kept.keys()]).toEqual([ID, "c-fork-two"])
  await t.remove(ID)                                       // this page has not heard of the fork
  expect(kept.size).toBe(2)
  await until(() => t.get().rows.some((r) => r.main === ID))
  await t.remove(ID)
  expect([kept.size, t.get().rows.length, words(t)]).toEqual([0, 0, []])
})

test("an older server keeps a fork as a chat of its own, whole", async () => {
  old = true
  kept.set(ID, long(10))
  const t = createThreads()
  await t.load()
  await t.open(ID)
  const turn = t.fork(4, "m4", "new")
  await until(() => waiting.length); waiting[0].say("ok"); await turn
  await settled(t.get().current, 6)
  expect(kept.get(t.get().current)!.messages.map((m) => m.content)).toEqual(["m0", "m1", "m2", "m3", "new", "ok"])
})

test("a fork is called by what was changed", () => {
  const long = "word ".repeat(20)
  expect([forkTitle("a", "b"), forkTitle(`${long}in English`, `${long}in French, please`), forkTitle(`${long}and more`, long.trim())]).toEqual(["b", "…French, please", "…word"])
})

test("a chat stands as high in the list as its last used fork", () => {
  const row = (id: string, updated: number, main?: string) => ({ id, title: id, updated, state: "idle" as const, main })
  expect(families([row("a", 5), row("b", 3), row("b1", 4, "b"), row("b2", 9, "b"), row("lost", 1, "gone")]).map((f) => [f.row.id, f.row.updated, f.forks.map((r) => r.id)]))
    .toEqual([["b", 9, ["b2", "b1"]], ["a", 5, []], ["lost", 1, []]])
})
