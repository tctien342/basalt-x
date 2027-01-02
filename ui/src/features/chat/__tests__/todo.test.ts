// The to-do list and what the page says about it: the reminder after eight rounds, what happens when a reply ends with open steps, the limit of calls and the call that repeats itself.
import { afterEach, beforeEach, expect, test } from "bun:test"

import { chatStatus } from "../status"
import { answerOf, type Message, type State } from "../store"
import { progress, readTodos, REMIND, REPEAT, todosOf, TODO_TOOL, writeTodos } from "../todo"
import { endOf } from "../unfinished"
import { createChat } from "./ready"

const real = globalThis.fetch
let bodies: any[] = [], asked: any[] = []
const json = (o: unknown, status = 200) => new Response(JSON.stringify(o), { status })
const sse = (...chunks: object[]) => new Response(chunks.map((c) => `data: ${JSON.stringify(c)}\n\n`).join("") + "data: [DONE]\n\n")
const part = (delta: object, finish: string | null = null, more: object = {}) => ({ choices: [{ delta, finish_reason: finish }], ...more })
let ids = 0
const calls = (...all: [string, unknown][]) => () => sse(part({ tool_calls: all.map(([name, a], index) => ({ index, id: `c${ids++}`, function: { name, arguments: JSON.stringify(a) } })) }), part({}, "tool_calls"))
const text = (t: string, finish = "stop") => () => sse(part({ content: t }), part({}, finish))
const list = (...states: string[]) => ({ items: states.map((state, i) => ({ text: `step ${i + 1}`, state })) })
const todo = (...states: string[]): [string, unknown] => [TODO_TOOL, list(...states)]
/** A call that runs at once, each with another result. */
let n = 0
const work = (): [string, unknown] => ["list_adapters", { n: n++ }]
type Verdict = [number, number, number] | (() => Response | Promise<Response>)
/** `verdict`: what the decision model gives for waits, forgot, unfinished. */
function engine(replies: (() => Response)[], verdict: Verdict = [0, 0, 1], models: object[] = [{ id: "q" }]) {
  let at = 0
  globalThis.fetch = (async (url: string, init: RequestInit = {}) => {
    const body = init.body ? JSON.parse(init.body as string) : null
    if (url === "/v1/chat/completions") { bodies.push(body); return replies[Math.min(at++, replies.length - 1)]() }
    if (url === "/v1/models") return json({ data: models })
    if (url === "/v1/systemone") {
      asked.push(body)
      if (typeof verdict !== "function") return json({ answers: { end: { probabilities: { waits: verdict[0], forgot: verdict[1], unfinished: verdict[2] } } } })
      return Promise.race([verdict(), new Promise<never>((_, no) => init.signal?.addEventListener("abort", () => no(new DOMException("stopped", "AbortError"))))])
    }
    return json({}, 404)
  }) as typeof fetch
}
beforeEach(() => { bodies = []; asked = []; localStorage.clear(); chatStatus.set({ working: false, approval: false, failed: false }) })
afterEach(() => { globalThis.fetch = real })
const until = async (f: () => unknown) => { for (let i = 0; i < 200 && !f(); i++) await new Promise((r) => setTimeout(r, 2)); expect(!!f()).toBe(true) }
const systems = (b: any): string[] => b.messages.slice(1).filter((m: any) => m.role === "system").map((m: any) => m.content)
/** A new chat, and not what the one before left in the browser. */
const on = (model = "q") => { localStorage.clear(); const c = createChat(); c.setModel(model); c.setGoOn(true); return c }
const last = (s: State) => s.messages.at(-1)!

test("a broken list is refused with what is wrong; a good one gives a line", () => {
  expect(writeTodos(JSON.stringify(list("done", "in_progress", "pending", "dropped")))).toEqual({ list: "1 of 3 done, 1 dropped" })
  expect(writeTodos(JSON.stringify(list("in_progress", "pending", "in_progress")))).toEqual({ error: "items 1 and 3 are all in_progress: keep the one you work on, set the others to pending. Nothing was changed: send the whole list again" })
  for (const bad of [{}, { items: [{ text: "", state: "done" }] }, { items: [{ text: "a", state: "later" }] }, { items: Array(51).fill({ text: "a", state: "done" }) }]) expect(typeof readTodos(bad)).toBe("string")
  expect(writeTodos("{")).toHaveProperty("error")
  expect(readTodos({ items: JSON.stringify(list("done").items) })).toEqual([{ text: "step 1", state: "done" }])
  expect(progress([])).toBe("0 of 0 done")
})

test("the list is the last one that was taken; a reload and a fork have it", async () => {
  engine([calls(todo("in_progress", "pending")), calls(todo("in_progress", "in_progress")), text("ok"), calls(todo("done", "done")), text("ok")])
  const chat = on()
  chat.setGoOn(false)
  await chat.send("go")
  expect(todosOf(chat.get().messages)).toEqual([{ text: "step 1", state: "in_progress" }, { text: "step 2", state: "pending" }])
  const at = chat.get().messages.length
  await chat.send("more")
  expect(todosOf(chat.get().messages)!.every((t) => t.state === "done")).toBe(true)
  expect(todosOf(createChat().get().messages)!.length).toBe(2)          // read from the browser again
  expect(todosOf(chat.get().messages.slice(0, at))![0].state).toBe("in_progress")
  expect(todosOf([])).toBeNull()
})

test("every model has the tool, with Engine work off too, and there it runs", async () => {
  engine([calls(todo("pending"), work()), text("ok")])
  const chat = on()
  chat.setWork(false)
  chat.setGoOn(false)
  await chat.send("go")
  expect([bodies[0].tools.map((t: any) => t.function.name), "tool_choice" in bodies[0]]).toEqual([[TODO_TOOL], false])
  expect(bodies[1].messages.filter((m: any) => m.role === "tool").map((m: any) => m.content.slice(0, 20))).toEqual(['{"list":"0 of 1 done', '{"error":"Engine wor'])
})

test("the reminder comes after eight rounds and not before, and a word on the list starts the count anew", async () => {
  const rounds = (k: number) => Array.from({ length: k }, () => calls(work()))
  engine([calls(todo("in_progress", "pending")), ...rounds(REMIND - 1), calls(todo("done", "in_progress")), ...rounds(2 * REMIND), text("ok")])
  const chat = on()
  chat.setGoOn(false)
  await chat.send("go")
  const told = bodies.map((b) => systems(b).length)
  expect(told.slice(0, 1 + REMIND + REMIND)).toEqual(Array(1 + REMIND + REMIND).fill(0))
  expect(told.slice(1 + REMIND + REMIND)).toEqual([...Array(REMIND).fill(1), 2])
  const words = systems(bodies.at(-1))[0]
  expect(words).toContain("- step 2 (in_progress)")
  expect(words).not.toContain("step 1")
  // at the end of what was sent, and no message of anybody
  expect(bodies[1 + 2 * REMIND].messages.at(-1).role).toBe("system")
  expect(chat.get().messages.some((m) => (m.role as string) === "system")).toBe(false)
  // the same bytes before it: nothing is read again
  const a = JSON.stringify(bodies.at(-2).messages), b = JSON.stringify(bodies.at(-1).messages)
  expect(b.startsWith(a.slice(0, -1))).toBe(true)
})

test("rounds of the engine's own tools count, and it is told when to remind", async () => {
  const own = (k: number) => () => sse(...Array.from({ length: k }, (_, index) => part({}, null, { private_step: { index, at_s: index, ms: 5, calls: [{ tool: "internal_bash", args: "{}", result: "ok", ok: true }] } })), part({ content: "x" }), part({}, "stop"))
  engine([calls(todo("in_progress")), own(3), text("ok"), own(9), own(10)])
  const chat = on()
  chat.setGoOn(false)
  await chat.send("go")
  expect("remind" in bodies[0]).toBe(false)           // there was no list yet
  expect(bodies[1].remind).toMatchObject({ after: REMIND, every: REMIND })
  await chat.send("more")
  expect(bodies[2].remind.after).toBe(REMIND)         // a question starts anew
  await chat.send("more")
  expect(last(chat.get()).meta!.steps!.map((s) => !!s.reminded)).toEqual([false, false, false, false, false, false, false, true, false])
})

test("with no open step nothing is said and nothing asked", async () => {
  engine([calls(todo("done")), ...Array.from({ length: 10 }, () => calls(work())), text("ok")])
  await on().send("go")
  expect([bodies.flatMap(systems).length, asked.length]).toEqual([0, 0])
})

test("a reply that stops too early goes on, twice at most, and the page says so", async () => {
  engine([calls(todo("in_progress", "pending")), text("First part."), calls(work()), text("Second."), calls(work()), text("Third.")])
  const chat = on()
  await chat.send("go")
  expect([bodies.length, asked.length]).toEqual([6, 2])
  const told = chat.get().messages.filter((m) => m.meta?.told).map((m) => [m.content, m.meta!.told!.why, m.meta!.told!.n])
  expect(told).toEqual([["First part.", "open", 2], ["Second.", "open", 2]])
  expect(bodies[2].messages.slice(-2).map((m: any) => m.role)).toEqual(["assistant", "system"])
  expect(asked[0]).toMatchObject({ decider: "built-in", questions: { end: { type: "choice" } } })
  expect(asked[0].state).toContain("First part.")
  expect([last(chat.get()).content, chat.get().notice]).toEqual(["Third.", null])
})

test("no second nudge when the first brought neither a call nor a change", async () => {
  engine([calls(todo("in_progress")), text("One."), text("Two.")])
  await on().send("go")
  expect([bodies.length, asked.length]).toEqual([3, 1])
})

test("only the list was behind: it is written, and no second answer comes", async () => {
  for (const after of [calls(todo("done")), text("All is done, as I said.")]) {
    bodies = []
    engine([calls(todo("in_progress")), text("All done."), after, text("never")], [0, 1, 0])
    const chat = on()
    await chat.send("go")
    expect(bodies.length).toBe(3)
    expect(chat.get().messages.filter((m) => m.role === "assistant" && m.content).map((m) => m.content)).toEqual(["All done."])
    expect([answerOf(chat.get().messages)!.content, chat.get().notice]).toEqual(["All done.", null])
  }
})

test("waiting, unsure, busy, broken or switched off: the chat is left alone", async () => {
  const cases: Verdict[] = [[1, 0, 0], [0.3, 0.4, 0.3], [0.25, 0, 0.75], () => json({ error: "busy" }, 503), () => json({}), () => Promise.reject(new TypeError("network"))]
  for (const v of cases) {
    bodies = []
    engine([calls(todo("in_progress")), text("Which one do you want?"), text("never")], v)
    const chat = on()
    await chat.send("go")
    expect([bodies.length, chat.get().notice, last(chat.get()).meta?.told]).toEqual([2, null, undefined])
  }
  asked = []
  engine([calls(todo("in_progress")), text("x")])
  localStorage.clear()
  const off = createChat()
  off.setGoOn(false)
  await off.send("go")
  expect(asked.length).toBe(0)
  expect(endOf({ answers: { end: { probabilities: { waits: 0.05, forgot: 0.1, unfinished: 0.85 } } } }, { sure: 0.8, waits: 0.1 })).toBe("unfinished")
  expect([endOf(null), endOf({ answers: {} })]).toEqual([null, null])
})

test("a decision that takes longer than two seconds counts as none", async () => {
  engine([calls(todo("in_progress")), text("x"), text("never")], () => new Promise<Response>(() => {}))
  const t = Date.now()
  await on().send("go")
  expect([bodies.length, Date.now() - t < 3500]).toEqual([2, true])
})

test("cut at the length limit, ended by the loop guard: not asked", async () => {
  engine([calls(todo("in_progress")), text("x", "length")])
  await on().send("go")
  engine([calls(todo("in_progress")), () => sse(part({ content: "x" }), part({}, null, { loop_guard: "answer" }), part({}, "stop"))])
  await on().send("go")
  expect(asked.length).toBe(0)
})

test("Stop during the decision ends it; a message that waits goes instead of the nudge", async () => {
  let free = (_: Response) => {}
  engine([calls(todo("in_progress")), text("x"), text("answer to the next")], () => new Promise<Response>((r) => { free = r }))
  const chat = on(), turn = chat.send("go")
  await until(() => asked.length)
  expect(chat.get().live!.note).toBe("Checking the open steps")
  chat.stop()
  await turn
  expect([bodies.length, chat.get().busy, last(chat.get()).content]).toEqual([2, false, "x"])
  bodies = []; asked = []
  engine([calls(todo("in_progress")), text("x"), text("answer to the next")], () => new Promise<Response>((r) => { free = r }))
  const other = on(), again = other.send("go")
  await until(() => asked.length)
  void other.say("something else")
  asked = []
  free(json({ answers: { end: { probabilities: { waits: 0, forgot: 0, unfinished: 1 } } } }))
  await until(() => bodies.length === 3)
  expect([bodies[2].messages.at(-1).content, systems(bodies[2]).length]).toEqual(["something else", 0])
  other.stop()
  await again
})

const some = (k: number) => Array.from({ length: k }, () => calls(work()))
test("no limit by itself; the chat's own number, else the alias's, holds, and the next message counts anew", async () => {
  engine([...some(20), text("ok")])
  const chat = on()
  await chat.send("go")
  expect([bodies.length, bodies[0].max_tool_calls]).toEqual([21, "none"])

  bodies = []
  engine([...some(3), text("ok")], [0, 0, 1], [{ id: "q" }, { id: "few", max_tool_calls: 3 }])
  const few = on("few")
  await few.send("go")
  expect(bodies.map((b) => b.max_tool_calls)).toEqual([3, 2, 1])
  expect(few.get().notice).toEqual({ text: "Stopped at the limit of 3 tool calls. Send a message to go on.", failed: false, more: true })
  await few.send("Go on.")
  expect([bodies.length, bodies[3].max_tool_calls, few.get().notice]).toEqual([4, 3, null])

  bodies = []
  few.setCalls(0)
  await few.send("go")
  expect(bodies[0].max_tool_calls).toBe("none")
  few.setCalls(50)
  await few.send("go")
  expect(bodies.at(-1).max_tool_calls).toBe(50)
  expect(createChat().get().calls).toBe(50)           // kept with the chat
  few.setCalls(undefined)
  await few.send("go")
  expect(bodies.at(-1).max_tool_calls).toBe(3)
})

test("the same call with the same result: told at five, ended at eight", async () => {
  engine([calls(["list_adapters", {}]), text("never")].slice(0, 1))
  const chat = on()
  await chat.send("go")
  expect(bodies.length).toBe(REPEAT.end)
  expect(bodies.map((b) => systems(b).length)).toEqual([0, 0, 0, 0, 0, 1, 1, 1])
  expect(chat.get().notice).toMatchObject({ failed: false, more: true })
  bodies = []
  engine([...Array.from({ length: 4 }, () => calls(["list_adapters", {}])), calls(work()), ...Array.from({ length: 4 }, () => calls(["list_adapters", {}])), text("ok")])
  await on().send("go")
  expect([bodies.length, bodies.flatMap(systems).length]).toEqual([10, 0])
})

test("two hundred rounds in one reply: all of it stays, and quickly", async () => {
  engine([...some(200), text("ok")])
  const chat = on(), t = Date.now()
  await chat.send("go")
  const m: Message[] = chat.get().messages
  expect([m.length, m[0].content, Date.now() - t < 5000]).toEqual([403, "hello", true])
  await chat.send("next")                              // the long turn before it is still there
  expect(chat.get().messages[0].content).toBe("go")      // the greeting of the test went
})

test("files that were put into the folder are named once, with the next question", async () => {
  engine([text("ok")], [0, 0, 1], [{ id: "q", working_folder_on_request: true }])
  const chat = on()
  chat.place("/tmp/a.csv")
  chat.place("/tmp/b.csv")
  await chat.send("look")
  await chat.send("more")
  const said = bodies[1].messages.filter((m: any) => m.role === "user").map((m: any) => m.content)
  expect(said[1]).toStartWith("look\n\n[The user has put files into your working folder: /tmp/a.csv, /tmp/b.csv.")
  expect([said[2], bodies[1].working_folder, chat.get().messages[1].content]).toEqual(["more", true, "look"])
})
