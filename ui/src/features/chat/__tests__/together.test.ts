// Several changes approved at once, questions of the agent, and what the advisor is asked.
import { afterEach, beforeEach, expect, test } from "bun:test"

import { answersOf, questionsOf } from "../ask"
import { caseText } from "../permit"
import { chatStatus } from "../status"
import type { Message } from "../store"
import { createChat } from "./ready"

type Sent = { url: string; method: string; body: any }
const real = globalThis.fetch
let seen: Sent[] = []
const json = (o: unknown, status = 200) => new Response(JSON.stringify(o), { status })
const sse = (...chunks: object[]) => new Response(chunks.map((c) => `data: ${JSON.stringify(c)}\n\n`).join("") + "data: [DONE]\n\n")
const part = (delta: object, finish: string | null = null) => ({ choices: [{ delta, finish_reason: finish }] })
const text = () => sse(part({ content: "ok" }), part({}, "stop"))
const tools = (...calls: [string, unknown][]) => sse(part({ tool_calls: calls.map(([name, args], index) => ({ index, id: `c${index}`, function: { name, arguments: JSON.stringify(args) } })) }), part({}, "tool_calls"))
function engine(first: Response, on: (r: Sent) => Response | Promise<Response> | undefined = () => undefined) {
  const replies = [first, text()]
  globalThis.fetch = (async (url: string, init: RequestInit = {}) => {
    const r = { url, method: init.method ?? "GET", body: init.body ? JSON.parse(init.body as string) : null }
    seen.push(r)
    if (url === "/v1/chat/completions") return replies.shift()!
    return (await on(r)) ?? (url === "/v1/models" ? json({ data: [] }) : r.method === "POST" ? json({ ok: true }) : json({}, 404))
  }) as typeof fetch
}
const posted = () => seen.filter((r) => r.method === "POST" && !["/v1/chat/completions", "/v1/systemone"].includes(r.url)).map((r) => r.url)
const until = async (f: () => unknown) => { for (let i = 0; i < 200 && !f(); i++) await new Promise((r) => setTimeout(r, 2)); expect(!!f()).toBe(true) }
const results = (chat: ReturnType<typeof createChat>) => chat.get().messages.filter((m) => m.role === "tool").map((m) => [m.tool_call_id, JSON.parse(m.content)] as const)
const three: [string, unknown][] = [["change_setting", { setting: "sleep" }], ["delete_alias", { name: "coder" }], ["change_setting", { setting: "wake" }]]
const PATHS = ["/sleep", "/v1/lora/aliases/coder/delete", "/wake"]

beforeEach(() => { seen = []; localStorage.clear(); chatStatus.set({ working: false, approval: false, failed: false }) })
afterEach(() => { globalThis.fetch = real })

test("the changes of a round are shown together, and run in their order", async () => {
  engine(tools(...three))
  const chat = createChat(), turn = chat.send("all three")
  await until(() => chat.get().cards.length)
  expect([chat.get().cards.map((c) => [c.id, !!c.change.always]), posted()]).toEqual([[["c0", false], ["c1", true], ["c2", false]], []])
  chat.decide(true)
  await turn
  expect([posted(), results(chat).map(([id]) => id), chat.get().cards]).toEqual([PATHS, ["c0", "c1", "c2"], []])
})

test("only the ticked ones run; the others are told as declined", async () => {
  engine(tools(...three))
  const chat = createChat(), turn = chat.send("all three")
  await until(() => chat.get().cards.length)
  chat.decide(new Set(["c0", "c2"]))
  await turn
  expect([posted(), results(chat).map(([, r]) => !!r.declined)]).toEqual([["/sleep", "/wake"], [false, true, false]])
})

test("stopped before an answer: none runs, and every call has a result", async () => {
  engine(tools(...three))
  const chat = createChat(), turn = chat.send("all three")
  await until(() => chat.get().cards.length)
  chat.stop()
  await turn
  expect([posted(), chat.get().cards.length, chat.get().busy]).toEqual([[], 0, false])
  const calls = chat.get().messages.flatMap((m) => m.tool_calls ?? []).length
  expect(results(chat).length).toBe(calls)
})

test("Auto shows only those it is not sure of; Full shows none", async () => {
  const sure = (r: Sent) => (r.url === "/v1/systemone" ? json({ answers: { asked: { noul: r.body.state.includes("Wake") ? 0.2 : 0.99 }, more: { noul: 0 } } }) : undefined)
  engine(tools(...three), sure)
  const chat = createChat()
  chat.setPermit("auto")
  const turn = chat.send("sleep")
  await until(() => chat.get().cards.length)
  expect([chat.get().cards.map((c) => c.id), posted()]).toEqual([["c1", "c2"], []])
  chat.decide(false)
  await turn
  expect(posted()).toEqual(["/sleep"])
  seen = []
  engine(tools(...three))
  const full = createChat()
  full.setPermit("full")
  await full.send("all")
  expect(posted()).toEqual(PATHS)
})

test("questions: asked together in every mode, and the answers go back", async () => {
  const questions = [{ question: "Which?", options: [{ label: "A" }, { label: "B" }] }, { question: "Name?" }]
  engine(tools(["ask_user", { questions }]))
  const chat = createChat()
  chat.setPermit("full")
  const turn = chat.send("make one")
  await until(() => chat.get().questions)
  expect([chat.get().questions!.length, chatStatus.get().approval]).toEqual([2, true])
  chat.answerQuestions([{ chosen: ["B"], text: "" }, { chosen: [], text: "" }])
  await turn
  expect(results(chat)[0][1]).toEqual({ answers: [{ question: "Which?", chosen: ["B"] }, { question: "Name?", left_open: true }] })
  expect([chat.get().questions, chatStatus.get().approval]).toEqual([null, false])
})

test("questions skipped or stopped", async () => {
  for (const end of ["answerQuestions", "stop"] as const) {
    engine(tools(["ask_user", { questions: [{ question: "Which?" }] }]))
    const chat = createChat(), turn = chat.send("x")
    await until(() => chat.get().questions)
    if (end === "stop") chat.stop()
    else chat.answerQuestions(null)
    await turn
    expect([chat.get().questions, chat.get().busy]).toEqual([null, false])
    if (end !== "stop") expect(results(chat)[0][1].skipped).toBe(true)
  }
})

test("what is no question is told to the model", () => {
  for (const bad of [{}, { questions: [] }, { questions: Array(6).fill({ question: "a" }) }, { questions: [{ question: " " }] }, { questions: [{ question: "a", options: ["one"] }] }, { questions: [{ question: "a", options: ["x", "x"] }] }]) expect(typeof questionsOf(bad as any)).toBe("string")
  expect(questionsOf({ questions: [{ question: "a", options: ["x", { label: "y", description: "z" }], multiple: true }] })).toEqual([{ question: "a", multiple: true, options: [{ label: "x" }, { label: "y", description: "z" }] }])
  expect(answersOf([{ question: "a", options: [], multiple: false }], [{ chosen: [], text: "  " }]).skipped).toBe(true)
})

test("an answer counts as the user's own words", () => {
  const messages: Message[] = [{ role: "user", content: "train it" }, { role: "assistant", content: "", tool_calls: [{ id: "q", type: "function", function: { name: "ask_user", arguments: "{}" } }] },
    { role: "tool", tool_call_id: "q", content: JSON.stringify({ answers: [{ question: "Tonight?", chosen: ["Now"] }, { question: "Else?", left_open: true }] }) }]
  expect(caseText({ what: "Start it." }, messages)).toContain("- train it\n- (asked: Tonight?) Now\n")
})

test("the advisor is asked about a job or a source", async () => {
  engine(tools(["ask_advisor", { job: "t-1", question: "lr?" }], ["ask_advisor", { source: "next" }], ["ask_advisor", {}]), (r) => (r.url.endsWith("/advise") ? json({ verdict: "go", points: [] }) : undefined))
  const chat = createChat()
  await chat.send("check")
  expect(seen.filter((r) => r.url.endsWith("/advise")).map((r) => [r.url, r.body])).toEqual([["/v1/train/jobs/t-1/advise", { question: "lr?" }], ["/v1/knowledge/sources/next/advise", {}]])
  expect(results(chat).map(([, r]) => r.verdict ?? "error")).toEqual(["go", "go", "error"])
})

test("one that needs what an earlier one makes is tried again in its turn", async () => {
  let made = false
  engine(tools(["change_setting", { setting: "sleep" }], ["control_training", { id: "t-1", action: "pause" }]), (r) => {
    if (r.url === "/sleep") made = true
    return r.url === "/v1/train/jobs/t-1" ? (made ? json({ id: "t-1", name: "One" }) : json({}, 404)) : undefined
  })
  const chat = createChat(), turn = chat.send("both")
  await until(() => chat.get().cards.length)
  expect(chat.get().cards.map((c) => c.id)).toEqual(["c0"])
  chat.decide(true)
  await until(() => chat.get().cards[0]?.id === "c1")
  chat.decide(true)
  await turn
  expect(posted()).toEqual(["/sleep", "/v1/train/jobs/t-1/pause"])
})
