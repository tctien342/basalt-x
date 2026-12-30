// The conversation and its tools against a fake engine (the behaviour serve/tests/test_web_chat*.cjs and test_web_orb.cjs pin
// for the earlier console).
import { afterEach, beforeEach, expect, test } from "bun:test"

import { renderHook } from "@testing-library/react"

import { useOpenPage } from "@/features/script/open"
import { chatStatus, orbState } from "../status"
import { HEAD, skillText } from "../skills"
import { createChat as plain, tidy, type Message } from "../store"
import { changedSomething, toolLine } from "../words"
import { createChat } from "./ready"

type Sent = { url: string; method: string; body: any; auth?: string }
type Net = (r: Sent, signal?: AbortSignal) => Response | Promise<Response>

const real = globalThis.fetch
let seen: Sent[] = []
function serve(net: Net) {
  globalThis.fetch = (async (url: string, init: RequestInit = {}) => {
    const r = { url, method: init.method ?? "GET", body: init.body ? JSON.parse(init.body as string) : null, auth: (init.headers as Record<string, string>)?.Authorization }
    seen.push(r)
    return net(r, init.signal ?? undefined)
  }) as typeof fetch
}
beforeEach(() => { seen = []; localStorage.clear(); sessionStorage.setItem("basalt.key", "sekret"); chatStatus.set({ working: false, approval: false, failed: false }) })
afterEach(() => { globalThis.fetch = real })

const json = (o: unknown, status = 200) => new Response(JSON.stringify(o), { status })
const d = (delta: object, finish: string | null = null, more: object = {}) => ({ choices: [{ delta, finish_reason: finish }], ...more })
const sse = (...chunks: object[]) => new Response(chunks.map((c) => `data: ${JSON.stringify(c)}\n\n`).join("") + "data: [DONE]\n\n")
const text = (t: string) => sse(d({ content: t }), d({}, "stop"))
const tool = (name: string, args: unknown, id = "c1") =>
  sse(d({ tool_calls: [{ index: 0, id, function: { name, arguments: "" } }] }), d({ tool_calls: [{ index: 0, function: { arguments: typeof args === "string" ? args : JSON.stringify(args) } }] }), d({}, "tool_calls"))
/** Answers the completions in order; everything else goes to `net`. */
const engine = (replies: (() => Response)[], net: Net = () => json({}, 404)) => {
  let n = 0
  serve((r, signal) => (r.url === "/v1/chat/completions" && r.body.stream ? replies[Math.min(n++, replies.length - 1)]() : net(r, signal)))
}
const llm = () => seen.filter((r) => r.url === "/v1/chat/completions" && r.body.stream)
const posts = (url: string) => seen.filter((r) => r.method === "POST" && r.url === url)
const answered = (i = 1) => JSON.parse(llm()[i].body.messages.at(-1).content)
const until = async (f: () => unknown) => { for (let i = 0; i < 200 && !f(); i++) await new Promise((r) => setTimeout(r, 2)); expect(!!f()).toBe(true) }

test("a tool turn: request shape, the served model, the result back to the engine, stats on the answer", async () => {
  localStorage.setItem("basalt.chat.v1", JSON.stringify({ model: "gone", messages: [] }))
  engine([() => tool("get_stats", { section: "health" }), () => sse(d({ reasoning_content: "hm" }), d({ content: "All good" }), d({}, "stop", { usage: { completion_tokens: 100 }, timings: { predicted_ms: 2000 } }))],
    (r) => (r.url === "/health" ? json({ status: "ok" }) : r.url === "/v1/models" ? json({ data: [{ id: "q-base" }, { id: "q-uncen" }] }) : json({}, 404)))
  const chat = plain()
  await chat.send("how is it?")
  const first = llm()[0].body
  expect([first.model, first.reasoning_effort, first.temperature, first.tool_choice, llm()[0].auth]).toEqual(["q-base", "max", 0.7, "auto", "Bearer sekret"])
  expect(first.tools.map((t: any) => t.function.name)).toEqual(HEAD.map((t) => t.function.name))
  expect(llm()[1].body.messages.map((m: any) => m.role)).toEqual(["system", "user", "assistant", "tool"])
  expect(llm()[1].body.messages.some((m: any) => "meta" in m)).toBe(false)
  expect(answered().status).toBe("ok")
  const stored = JSON.parse(localStorage.getItem("basalt.chat.v1")!)
  expect(stored.model).toBe("q-base")
  expect(stored.messages.at(-1)).toMatchObject({ role: "assistant", content: "All good", reasoning_content: "hm", meta: { tokens: 100, speed: 50 } })
  expect(plain().get().messages.length).toBe(4)
})

test("a setting is sent only after Approve, and the back-way posts the inverse", async () => {
  engine([() => tool("change_setting", { setting: "sleep" }), () => text("ok")], (r) => (r.url === "/sleep" || r.url === "/wake" ? json({ status: "ok" }) : json({}, 404)))
  const chat = createChat()
  const turn = chat.send("sleep")
  await until(() => chat.get().cards[0]?.change)
  expect(chat.get().cards[0]?.change).toMatchObject({ path: "/sleep", body: {} })
  expect([posts("/sleep").length, llm().length, orbState(chatStatus.get())]).toEqual([0, 1, "approval"])
  chat.decide(true)
  await turn
  expect(posts("/sleep").length).toBe(1)
  expect(answered().ok).toBe(true)
  await chat.undo(chat.get().messages.find((m) => m.role === "tool")!)
  expect(posts("/wake").length).toBe(1)
  expect(chat.get().messages.find((m) => m.role === "tool")!.meta!.undone).toBe("Undone. Woke the engine.")
})

test("what is open on the page goes with the question, and stays with it", async () => {
  const { unmount } = renderHook(() => useOpenPage({ place: { for: "lora", job: "t-1" }, name: "the data step of the training job t-1" }))
  engine([() => text("ok")])
  const chat = plain()
  await chat.send("fix the script")
  unmount()
  await chat.send("and now?")
  const said = llm().map((r) => r.body.messages.filter((m: any) => m.role === "user").map((m: any) => m.content)), first = "fix the script\n\n[Open on the user's page: the data step of the training job t-1. script_read without a place reads it.]\n\n" + skillText(["scripts"])
  expect(said).toEqual([[first], [first, "and now?"]])
  expect(chat.get().messages[0].content).toBe("fix the script")
})

test("training settings go back to what they were", async () => {
  let rank = 16
  engine([() => tool("set_training_config", { id: "t-1", config: { rank: 8 } }), () => text("ok")],
    (r) => { if (r.url === "/v1/train/jobs/t-1/edit") rank = r.body.config.rank; return r.url.startsWith("/v1/train/jobs/t-1") ? json({ id: "t-1", name: "Tone", config: { rank } }) : json({}, 404) })
  const chat = createChat()
  await chat.send("smaller")
  expect([rank, answered().old]).toEqual([8, { rank: 16 }])
  await chat.undo(chat.get().messages.find((m) => m.role === "tool")!)
  expect([rank, chat.get().messages.find((m) => m.role === "tool")!.meta!.undone]).toEqual([16, "Undone. The training settings are as before."])
})

test("Decline, and values that never reach a card", async () => {
  engine([() => tool("change_setting", { setting: "vram_reserve", value: 2048 }), () => text("ok")])
  let chat = createChat()
  const turn = chat.send("reserve")
  await until(() => chat.get().cards[0]?.change)
  expect(chat.get().cards[0].change.body).toEqual({ reserve_mib: 2048 })
  chat.decide(false)
  await turn
  expect([posts("/v1/vram").length, answered()]).toEqual([0, { rejected: true }])
  for (const args of ['{"setting":"rm_rf"}', '{"setting":"vram_reserve","value":-3}', '{"setting":"pricing","value":{"evil":1}}', '{"setting":"constructor"}', "[1]", "{bad"]) {
    localStorage.clear(); seen = []
    engine([() => tool("change_setting", args), () => text("ok")])
    chat = createChat()
    await chat.send("x")
    expect(answered().error).toBeString()
    expect(seen.filter((r) => r.method === "POST" && r.url !== "/v1/chat/completions")).toEqual([])
  }
})

test("note writes carry kind and tags; Undo reverts the batch", async () => {
  const note = { category: "general", text: "t", kind: "pref", tags: ["git"] }
  engine([() => tool("note_create", { ...note, extra: 1 }), () => text("saved")],
    (r) => (r.url === "/notes/create" ? json({ batch: "ui-1", result: { id: "general#3" } }) : r.url === "/notes/undo" ? json({ reverted: 1 }) : json({}, 404)))
  const chat = createChat()
  await chat.send("remember")
  expect(posts("/notes/create")[0].body).toEqual(note)
  const result = chat.get().messages.find((m) => m.role === "tool")!
  expect(changedSomething("note_create", result.content)).toBe(true)
  await chat.undo(result)
  expect(posts("/notes/undo")[0].body).toEqual({ batch: "ui-1" })
  expect(chat.get().messages.find((m) => m.role === "tool")!.meta!.undone).toBe("Undone, 1 reverted.")
})

test("aliases: create validates first, delete waits for the user, test_alias is bounded", async () => {
  engine([() => tool("create_alias", { name: "bad", adapters: ["a"] }), () => text("no")], (r) => (r.url === "/v1/lora/aliases/validate" ? json({ ok: false, errors: ["over the cap"] }) : json({}, 404)))
  let chat = createChat()
  await chat.send("make")
  expect(posts("/v1/lora/aliases").length).toBe(0)
  expect(toolLine("create_alias", '{"name":"bad"}', answered())).toEqual({ text: "Could not create alias bad: over the cap", tone: "failed" })

  localStorage.clear(); seen = []
  engine([() => tool("delete_alias", { name: "pol" }), () => text("ok")])
  chat = createChat()
  const turn = chat.send("delete")
  await until(() => chat.get().cards[0]?.change)
  chat.decide(false)
  await turn
  expect([posts("/v1/lora/aliases/pol/delete").length, answered()]).toEqual([0, { declined: true, message: "declined by user" }])

  localStorage.clear(); seen = []
  engine([() => tool("test_alias", { name: "pol", prompt: "hi", max_tokens: 9999 }), () => text("ok")], () => json({ choices: [{ message: { content: "yo" }, finish_reason: "stop" }] }))
  chat = createChat()
  await chat.send("test")
  const probe = seen.find((r) => r.url === "/v1/chat/completions" && !r.body.stream)!.body
  expect([probe.max_tokens, probe.temperature, probe.reasoning_effort]).toEqual([2048, 0, "none"])
  expect(answered()).toEqual({ alias: "pol", text: "yo", finish_reason: "stop" })
})

test("twelve rounds at most, every call answered", async () => {
  let n = 0
  engine([() => tool("list_adapters", {}, `c${n++}`)])
  const chat = createChat()
  await chat.send("loop")
  expect([llm().length, chat.get().messages.filter((m) => m.role === "tool").length]).toEqual([12, 12])
  expect(chat.get().notice!.text).toContain("Stopped after 12 rounds")
})

test("streaming leaves the finished messages alone; Stop keeps what arrived and is not a failure", async () => {
  let out!: ReadableStreamDefaultController<Uint8Array>
  const push = (c: object) => out.enqueue(new TextEncoder().encode(`data: ${JSON.stringify(c)}\n\n`))
  serve((r, signal) => (r.url !== "/v1/chat/completions" ? json({}, 404) : new Response(new ReadableStream<Uint8Array>({
    start(c) { out = c; signal?.addEventListener("abort", () => c.error(new DOMException("aborted", "AbortError"))) },
  }))))
  const chat = createChat()
  const turn = chat.send("long")
  await until(() => llm().length)
  const finished = chat.get().messages
  push(d({ content: "part" }))
  await until(() => chat.get().live?.content === "part")
  expect(chat.get().messages).toBe(finished)
  expect(orbState(chatStatus.get())).toBe("writing")
  chat.stop()
  await turn
  expect(chat.get().messages.at(-1)).toMatchObject({ content: "part", meta: { partial: true } })
  expect([chat.get().notice, orbState(chatStatus.get())]).toEqual([{ text: "Stopped.", failed: false }, "idle"])
})

test("a failure shows on the button until the conversation is seen; Retry does not run finished tools again", async () => {
  let fail = true
  engine([() => tool("note_create", { category: "general", text: "t" }), () => (fail ? json({ error: { message: "boom" } }, 500) : text("done"))],
    (r) => (r.url === "/notes/create" ? json({ batch: "b", result: {} }) : json({}, 404)))
  const chat = createChat()
  await chat.send("x")
  expect([chat.get().notice, orbState(chatStatus.get())]).toEqual([{ text: "boom", failed: true }, "failed"])
  const leave = chatStatus.watch()
  expect(orbState(chatStatus.get())).toBe("idle")
  leave()
  fail = false
  await chat.resume()
  expect(posts("/notes/create").length).toBe(1)
  expect(chat.get().messages.at(-1)!.content).toBe("done")
  await chat.editLast("y")
  expect(chat.get().messages.map((m) => [m.role, m.content]).slice(0, 2)).toEqual([["user", "hello"], ["user", "y"]])
})

test("a locked engine says so, and New chat during a turn leaves nothing behind and can be undone", async () => {
  engine([() => json({ error: { message: "unauthorized" } }, 401), () => tool("change_setting", { setting: "wake" })])
  const chat = createChat()
  await chat.send("hi")
  expect(chat.get().notice!.text).toContain("API key")
  const turn = chat.send("wake")
  await until(() => chat.get().cards[0]?.change)
  const before = chat.newChat()
  await turn
  expect([chat.get().messages, chat.get().cards.length, chat.get().busy, posts("/wake").length]).toEqual([[], 0, false, 0])
  chat.restore(before)
  expect(chat.get().messages.map((m) => m.role)).toEqual(["user", "user", "user", "assistant", "tool"])
})

test("a stored transcript is repaired and capped at a user turn", async () => {
  const orphan: Message[] = [{ role: "assistant", content: "cut" }, { role: "user", content: "q" }, { role: "assistant", content: "", tool_calls: [{ id: "z", type: "function", function: { name: "get_stats", arguments: "{}" } }] }]
  expect(tidy(orphan).map((m) => m.role)).toEqual(["user", "assistant", "tool"])
  localStorage.setItem("basalt.chat.v1", JSON.stringify({ effort: "low", temp: 0.2, messages: Array.from({ length: 199 }, (_, i) => ({ role: i % 2 ? "assistant" : "user", content: `m${i}` })) }))
  engine([() => text("r")])
  const chat = createChat()
  await chat.send("one")
  await chat.send("two")
  const kept = chat.get().messages
  expect(kept.length <= 200 && kept[0].role === "user").toBe(true)
  expect(llm()[0].body.reasoning_effort).toBe("low")
  expect("model" in llm()[0].body).toBe(false)
})

test("only a chat of an alias with context size Infinity keeps all its messages, also before the list of models is here", async () => {
  const long = Array.from({ length: 998 }, (_, i) => ({ role: i % 2 ? "assistant" : "user", content: `m${i}` }))
  let list = true
  const net: Net = (r) => (r.url === "/v1/models" && list ? json({ data: [{ id: "q", context_length: 524288 }, { id: "endless", context_length: 10_000_000 }] }) : json({}, 404))
  const open = async (model: string) => {
    localStorage.setItem("basalt.chat.v1", JSON.stringify({ model, messages: long }))
    engine([() => text("r")], net)
    const chat = plain()
    await chat.loadModels()
    await chat.send("one")
    return chat
  }
  const chat = await open("endless")
  expect([chat.get().messages.length, chat.get().messages[0].content, llm().at(-1)!.body.messages.length]).toEqual([1000, "m0", 1000])      // and the system text, without the reply
  chat.setModel("q")
  expect(chat.get().messages.length).toBe(1000)              // choosing another takes nothing away; its next message does
  await chat.send("two")
  expect(chat.get().messages.length <= 200).toBe(true)
  expect((await open("q")).get().messages.length <= 200).toBe(true)
  list = false
  expect((await open("endless")).get().messages.length).toBe(1000)
})

test("engine settings: read, approve with old and new values, Undo puts back what was", async () => {
  const settings = [
    { key: "spec", group: "draft", label: "Drafted tokens", help: "h", type: "int", value: 3, default: 3, min: 0, max: 8, hot: true, changed: false },
    { key: "ctx", group: "cache", label: "Context", help: "h", type: "int", value: 512, default: 512, hot: false, changed: false },
  ]
  const net: Net = (r) => (r.url !== "/v1/engine/settings" ? json({}, 404) : r.method === "GET" ? json({ settings })
    : r.body.set.spec === 5 ? json({ errors: { spec: "not now" } }, 400) : json({ applied: [{ key: "spec", from: 3, to: 2 }], settings }))
  const sent = () => posts("/v1/engine/settings")
  engine([() => tool("get_engine_settings", {}), () => text("ok")], net)
  let chat = createChat()
  await chat.send("settings?")
  expect([answered().settings.map((s: any) => s.key), answered().needs_restart]).toEqual([["spec"], { ctx: 512 }])

  for (const set of [{ spec: 99 }, { ctx: 1 }, { nope: 1 }]) {
    localStorage.clear(); seen = []
    engine([() => tool("set_engine_settings", { set }), () => text("ok")], net)
    chat = createChat()
    await chat.send("x")
    expect([answered().ok, sent().length]).toEqual([false, 0])
  }

  localStorage.clear(); seen = []
  engine([() => tool("set_engine_settings", { set: { spec: 2 } }), () => text("ok")], net)
  chat = createChat()
  const turn = chat.send("draft less")
  await until(() => chat.get().cards[0]?.change)
  expect([chat.get().cards[0].change.what, sent().length]).toEqual(["Change engine settings while it runs. Drafted tokens: 3 → 2.", 0])
  chat.decide(true)
  await turn
  expect(sent()[0].body).toEqual({ set: { spec: 2 } })
  expect(answered()).toEqual({ ok: true, applied: [{ key: "spec", from: 3, to: 2 }], undo: { spec: null } })
  const result = chat.get().messages.find((m) => m.role === "tool")!
  expect([toolLine("set_engine_settings", "{}", answered()).text, changedSomething("set_engine_settings", result.content)]).toEqual(["Changed spec from 3 to 2", true])
  await chat.undo(result)
  expect(sent()[1].body).toEqual({ set: { spec: null } })
  expect(chat.get().messages.find((m) => m.role === "tool")!.meta!.undone).toBe("Undone. The engine settings are as before.")

  localStorage.clear(); seen = []
  engine([() => tool("set_engine_settings", { set: { spec: 5 } }), () => text("ok")], net)
  chat = createChat()
  const refused = chat.send("more")
  await until(() => chat.get().cards[0]?.change)
  chat.decide(true)
  await refused
  expect(answered()).toEqual({ ok: false, http: 400, errors: ["spec: not now"] })
})
