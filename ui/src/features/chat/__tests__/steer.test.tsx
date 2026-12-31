// Messages sent while the model works, against a made-up server whose streams are written by hand: where each one goes, and that none is ever lost.
import { afterEach, beforeEach, expect, test } from "bun:test"
import { act, cleanup, fireEvent, render, screen } from "@testing-library/react"

import { EngineProvider } from "@/app/engine"
import { TooltipProvider } from "@/components/ui/tooltip"
import { Toaster } from "@/components/ui/toast"
import { Composer } from "../composer"
import { Conversation } from "../conversation"
import { caseText } from "../permit"
import { createChat, kept, type Kept } from "../store"
import { due, named, restored, saved, type Waiting } from "../steer"
import { chat, createThreads, threads } from "../threads"
import { known } from "../web"

const real = globalThis.fetch
const json = (o: unknown, status = 200) => new Response(JSON.stringify(o), { status })
const d = (delta: object, finish: string | null = null) => ({ choices: [{ delta, finish_reason: finish }] })
const think = (t: string) => d({ reasoning_content: t }), say = (t: string) => d({ content: t }), stop = d({}, "stop")
const call = [d({ tool_calls: [{ index: 0, id: "c1", function: { name: "get_stats", arguments: '{"section":"health"}' } }] }), d({}, "tool_calls")]
const ev = (e: object) => ({ choices: [], basalt_steer: e })
const INSERT = '\n\n<user_message id="a1b2c3">\nin German\n</user_message>\n\nThe user just sent me this while I was thinking. I keep what I have so far and take it into account:'

interface Reply { name: string; body: any; give(...list: object[]): void; end(...list: object[]): void; fail(): void }
/** The requests for a reply, the steers and the takings back; `steer` answers the steers; `health`: what holds the page's own tool up. */
let replies: Reply[], steers: any[], cancels: any[], steer: (body: any, n: number) => Response | Promise<Response>, health: Promise<unknown> | null, docs: Map<string, any>
const accepted = (b: any, n: number, state = "thinking") => json({ type: "response.steer.accepted", steer: { id: `steer_${n}`, previous_response_id: b.previous_response_id }, state })
const refused = (code: string, status = 409) => json({ type: "response.steer.failed", steer: {}, error: { code, message: code } }, status)
beforeEach(() => {
  localStorage.clear()
  replies = []; steers = []; cancels = []; health = null; docs = new Map()
  steer = (b, n) => accepted(b, n)
  globalThis.fetch = (async (url: string, init: RequestInit = {}) => {
    const body = init.body ? JSON.parse(init.body as string) : null
    if (url === "/v1/responses/steer") {
      if (body.cancel) { cancels.push(body); return json({ type: "response.steer.cancelled", steer: { id: body.cancel } }) }
      return steer(body, steers.push(body))
    }
    if (url === "/v1/chats") return json({ available: true, chats: [...docs].map(([id, x]) => ({ id, title: x.title, rev: x.rev, updated: 1 })) })
    const m = /^\/v1\/chats\/([^/]+)(\/last)?$/.exec(url)
    if (m && body) { const had = docs.get(m[1]); docs.set(m[1], { ...body, messages: [...(had?.messages ?? []).slice(0, body.keep ?? 0), ...body.messages], rev: body.rev + 1 }); return json({ id: m[1], rev: body.rev + 1 }) }
    if (m) return docs.has(m[1]) ? json({ id: m[1], updated: 1, before: 0, ...docs.get(m[1]) }) : json({}, 404)
    if (url === "/health") { await health; return json({ status: "ok" }) }
    if (url !== "/v1/chat/completions" || !body?.stream) return json({}, 404)
    return new Response(new ReadableStream({ start(c) {
      const give = (...list: object[]) => { for (const o of list) c.enqueue(new TextEncoder().encode(`data: ${JSON.stringify(o)}\n\n`)) }
      init.signal?.addEventListener("abort", () => { try { c.error(new DOMException("stopped", "AbortError")) } catch { /* it ended */ } })
      replies.push({ name: (init.headers as Record<string, string>)["x-client-request-id"], body, give, fail: () => c.error(new TypeError("network error")),
        end(...list) { give(...list); c.enqueue(new TextEncoder().encode("data: [DONE]\n\n")); c.close() } })
    } }))
  }) as typeof fetch
})
afterEach(async () => { cleanup(); threads.fresh(); for (const t of document.querySelectorAll("body > *")) t.remove(); await new Promise((r) => setTimeout(r, 10)); globalThis.fetch = real })
const until = async (f: () => unknown) => { for (let i = 0; i < 300 && !f(); i++) await new Promise((r) => setTimeout(r, 3)); expect(!!f()).toBe(true) }

type Chat = ReturnType<typeof createChat>
const says = (c: Chat) => c.get().messages.map((m) => `${m.role[0]}:${m.content}`)
const waits = (c: Chat) => c.get().waiting.map((w) => `${w.mode} ${w.text} ${w.state}${w.stopped ? " stopped" : ""}`)
/** What the engine was asked with, without the system prompt. */
const askedWith = (i: number) => replies[i].body.messages.slice(1).map((m: any) => `${m.role[0]}:${m.content}`)
/** A chat whose first reply has begun. */
async function begun(...first: object[]) {
  let last: Kept = kept(null)
  const c = createChat({ start: kept(null), save: (k) => { last = k } }), over = c.send("hello")
  await until(() => replies.length === 1)
  replies[0].give(...first)
  await until(() => c.get().live && (!first.length || c.get().live!.content || c.get().live!.reasoning))
  return { c, over, last: () => last }
}

test("into the thinking: the user's words stand between its two parts, the engine's words around them are hidden and go back to it", async () => {
  const { c, over } = await begun(think("First part."))
  await c.say("in German", "instant")
  await until(() => c.get().waiting[0]?.state === "accepted")
  expect(steers).toEqual([{ previous_response_id: replies[0].name, input: "in German", mode: "instant" }])
  replies[0].give(ev({ id: "steer_1", state: "applied", at: "thinking", messages: ["in German"] }), think(INSERT), think("Second part."))
  await until(() => c.get().live!.reasoning.endsWith("Second part."))
  expect(waits(c)).toEqual(["instant in German in"])            // still kept: the reply is not in the conversation
  replies[0].end(say("Hallo"), stop)
  await over
  expect([says(c), waits(c)]).toEqual([["u:hello", "a:Hallo"], []])
  const m = c.get().messages[1], s = m.meta!.steps![0]
  expect([m.reasoning_content, s.user, m.reasoning_content!.slice(s.from!, s.to!)]).toEqual([`First part.${INSERT}Second part.`, ["in German"], INSERT])
  void c.send("more")
  await until(() => replies.length === 2)
  expect(replies[1].body.messages[2]).toEqual({ role: "assistant", content: "Hallo", reasoning_content: `First part.${INSERT}Second part.` })
})

test("into the answer: what stood there is a message of its own, then the user's, then the new reply with its own places", async () => {
  const { c, over } = await begun(think("Hm."), say("Once upon"))
  await c.say("shorter", "instant")
  await until(() => c.get().waiting[0]?.state === "accepted")
  const step = { at_s: 4, ms: 5, from: 6, to: 10, calls: [{ tool: "internal_bash", args: "{}", ok: true, result: "x" }], index: 1 }
  replies[0].end(ev({ id: "steer_1", state: "applied", at: "answer", messages: ["shorter"] }), think("So."), { ...d({}), private_step: step }, think("BLOC"), say("The end."), stop)
  await over
  expect(says(c)).toEqual(["u:hello", "a:Once upon", "u:shorter", "a:The end."])
  const [, cut, mine, rest] = c.get().messages
  expect([cut.meta!.cut, cut.reasoning_content, mine.meta, rest.reasoning_content, rest.meta!.steps![0]]).toEqual([true, "Hm.", { waited: true }, "So.BLOC", { at_s: 4, ms: 5, from: 3, to: 7, calls: step.calls } as any])
  expect([waits(c), replies.length]).toEqual([[], 1])
})

test("behind a tool of the engine the reply goes on, with the words at the tool", async () => {
  const { c, over } = await begun(think("Look."))
  await c.say("and the disk", "next")
  await until(() => c.get().waiting[0]?.state === "accepted")
  replies[0].end(ev({ id: "steer_1", state: "applied", at: "tool", messages: ["and the disk"], inserted: false }), think("Yes."), say("ok"), stop)
  await over
  const m = c.get().messages[1], s = m.meta!.steps![0]
  expect([says(c), m.reasoning_content, s.from, s.to, s.user]).toEqual([["u:hello", "a:ok"], "Look.Yes.", 5, 5, ["and the disk"]])
})

test("`next` goes to the server in its order, all of one moment together; what comes back is sent as one message at the end", async () => {
  const { c, over } = await begun(say("A"))
  void c.say("one"); void c.say("two"); void c.say("three")
  await until(() => steers.length === 3 && c.get().waiting.every((w) => w.state === "accepted"))
  expect(steers.map((s) => [s.input, s.mode])).toEqual([["one", "next"], ["two", "next"], ["three", "next"]])
  replies[0].give(ev({ id: "steer_1", ids: ["steer_1", "steer_2"], state: "applied", at: "answer", messages: ["one", "two"] }), say("B"))
  await until(() => c.get().waiting.length === 1)
  replies[0].end(ev({ id: "steer_3", state: "returned", input: "three" }), stop)
  await until(() => replies.length === 2)
  expect(askedWith(1)).toEqual(["u:hello", "a:A", "u:one\n\ntwo", "a:B", "u:three"])
  expect(c.get().messages[1].meta?.cut).toBeUndefined()          // it had said all it wanted
  replies[1].end(say("C"), stop)
  await over
  expect([says(c).at(-1), c.get().busy, waits(c)]).toEqual(["a:C", false, []])
})

test("a plain end sends all of `next` at once, then the queue one a turn", async () => {
  steer = () => refused("too_many_pending_steers")
  const { c, over } = await begun(say("A"))
  void c.say("q1", "queue"); void c.say("n1"); void c.say("q2", "queue"); void c.say("n2")
  await until(() => c.get().waiting.length === 4 && steers.length >= 1)
  replies[0].end(stop)
  await until(() => replies.length === 2)
  expect([askedWith(1).at(-1), waits(c)]).toEqual(["u:n1\n\nn2", ["queue q1 held", "queue q2 held"]])
  replies[1].end(say("B"), stop)
  await until(() => replies.length === 3)
  expect(askedWith(2).at(-1)).toBe("u:q1")
  replies[2].end(say("C"), stop)
  await until(() => replies.length === 4)
  expect(askedWith(3).at(-1)).toBe("u:q2")
  replies[3].end(say("D"), stop)
  await over
  expect(says(c)).toEqual(["u:hello", "a:A", "u:n1\n\nn2", "a:B", "u:q1", "a:C", "u:q2", "a:D"])
})

test("between the page's own tool rounds: behind the results, instant and next as one message; the queue stays", async () => {
  let free = () => {}
  health = new Promise<void>((r) => { free = r })
  const { c, over } = await begun(think("x"))
  replies[0].end(...call)
  await until(() => c.get().live?.tool)
  void c.say("first"); void c.say("second", "instant"); void c.say("later", "queue")
  expect([steers.length, waits(c)]).toEqual([0, ["next first held", "instant second held", "queue later held"]])
  free()
  await until(() => replies.length === 2)
  expect(replies[1].body.messages.slice(1).map((m: any) => m.role)).toEqual(["user", "assistant", "tool", "user"])
  expect([askedWith(1).at(-1), waits(c)]).toEqual(["u:first\n\nsecond", ["queue later held"]])
  replies[1].end(say("ok"), stop)
  await until(() => replies.length === 3)
  replies[2].end(say("done"), stop)
  await over
  expect(says(c).slice(-3)).toEqual(["a:ok", "u:later", "a:done"])
})

test("an older server, one that cannot, a finished request: it waits and goes as an ordinary message", async () => {
  for (const answer of [() => json({ error: { message: "not found" } }, 404), () => refused("steering_not_supported", 400), () => refused("invalid_input", 400), () => refused("response_not_found")]) {
    replies = []; steers = []
    steer = answer
    const { c, over } = await begun(say("A"))
    await c.say("now", "instant")
    await until(() => steers.length === 1 && c.get().waiting[0].state === "held")
    replies[0].end(stop)
    await until(() => replies.length === 2)
    expect(askedWith(1)).toEqual(["u:hello", "a:A", "u:now"])
    replies[1].end(say("B"), stop)
    await over
    expect([steers.length, waits(c)]).toEqual([1, []])
  }
})

test("the event may come before the answer to its request, and a late yes changes nothing", async () => {
  let yes = () => {}
  steer = (b, n) => new Promise((r) => { yes = () => r(accepted(b, n)) })
  const { c, over } = await begun(think("x"))
  await c.say("quick", "instant")
  await until(() => steers.length === 1)
  replies[0].give(ev({ id: "steer_1", state: "applied", at: "thinking", messages: ["quick"] }), think(INSERT), think("y"))
  await until(() => waits(c)[0] === "instant quick in")
  yes()
  replies[0].end(say("ok"), stop)
  await over
  expect([waits(c), says(c), replies.length]).toEqual([[], ["u:hello", "a:ok"], 1])
})

test("Stop, and an engine that is gone: nothing goes by itself, all stays with a way to send it", async () => {
  for (const how of ["stop", "fail"] as const) {
    replies = []; steers = []
    const { c, over, last } = await begun(say("A"))
    void c.say("n1"); void c.say("q1", "queue"); void c.say("n2")
    await until(() => steers.length === 2 && c.get().waiting.filter((w) => w.state === "accepted").length === 2)
    if (how === "stop") c.stop()
    else replies[0].fail()
    await over
    await new Promise((r) => setTimeout(r, 20))
    expect([waits(c), replies.length]).toEqual([["next n1 held stopped", "queue q1 held stopped", "next n2 held stopped"], 1])
    expect(last().waiting!.map((w) => w.text)).toEqual(["n1", "q1", "n2"])
    void c.send("something else")            // a new question does not take them along
    await until(() => replies.length === 2)
    replies[1].end(say("B"), stop)
    await until(() => !c.get().busy)
    expect(waits(c).length).toBe(3)
    void c.go()
    await until(() => replies.length === 3)
    expect([askedWith(2).at(-1), waits(c)]).toEqual(["u:n1\n\nn2", ["queue q1 held"]])
    replies[2].end(say("C"), stop)
    await until(() => replies.length === 4)
    expect(askedWith(3).at(-1)).toBe("u:q1")
    replies[3].end(say("D"), stop)
    await until(() => !c.get().busy)
  }
})

test("words in the thinking of a reply that breaks off are not lost: not before it is kept, not by Retry, not by Ask again", async () => {
  const { c, over, last } = await begun(think("x"))
  await c.say("in German", "instant")
  await until(() => c.get().waiting[0]?.state === "accepted")
  replies[0].give(ev({ id: "steer_1", state: "applied", at: "thinking", messages: ["in German"] }), think(INSERT))
  await until(() => waits(c)[0]?.endsWith(" in"))
  expect(restored(JSON.parse(JSON.stringify(last().waiting))).map((w) => [w.text, w.state, w.stopped])).toEqual([["in German", "held", true]])      // the page is loaded anew now
  replies[0].fail()
  await over
  expect([c.get().messages.at(-1)!.meta!.partial, waits(c)]).toEqual([true, []])
  void c.resume()
  await until(() => replies.length === 2)
  expect(askedWith(1)).toEqual(["u:hello", "u:in German"])
  replies[1].give(think("x"))
  await c.say("in German", "instant")
  await until(() => c.get().waiting[0]?.state === "accepted")
  replies[1].end(ev({ id: "steer_2", state: "applied", at: "thinking", messages: ["in German"] }), think(INSERT), say("Ja"), stop)
  await until(() => !c.get().busy)
  void c.retry()
  await until(() => replies.length === 3)
  expect(askedWith(2)).toEqual(["u:hello", "u:in German", "u:in German"])
  c.stop()
})

test("one that was accepted can be taken back, removed or sent at once; one the model has cannot", async () => {
  const { c, over } = await begun(think("x"))
  void c.say("one"); void c.say("two"); void c.say("three")
  await until(() => c.get().waiting.length === 3 && c.get().waiting.every((w) => w.state === "accepted"))
  const [one, two, three] = c.get().waiting.map((w) => w.id)
  expect((await c.take(one))?.text).toBe("one")
  expect(cancels).toEqual([{ previous_response_id: replies[0].name, cancel: "steer_1" }])
  replies[0].give(ev({ id: "steer_1", state: "returned", cancelled: true, input: "one" }))
  await c.sendNow(three)
  await until(() => steers.length === 4 && c.get().waiting.every((w) => w.state === "accepted"))
  expect([steers[3].mode, waits(c)]).toEqual(["instant", ["instant three accepted", "next two accepted"]])
  replies[0].give(ev({ id: "steer_2", state: "applied", at: "thinking", messages: ["two"] }), think(INSERT))
  await until(() => waits(c)[1].endsWith(" in"))
  expect(await c.take(two)).toBeNull()
  c.stop()
  await over
  c.putBack(c.get().waiting[0])
  expect(waits(c).every((w) => w.endsWith("stopped"))).toBe(true)
})

test("files never go into a reply, and what waits behind them keeps its order", async () => {
  const { c, over } = await begun(say("A"))
  const file = { name: "a.txt", type: "text/plain", size: 2, url: "data:text/plain;base64,aGk=" }
  c.addFiles([file])
  await c.say("read it", "instant")
  void c.say("and then")
  await new Promise((r) => setTimeout(r, 20))
  expect([steers.length, c.get().files]).toEqual([0, []])
  replies[0].end(stop)
  await until(() => replies.length === 2)
  expect(replies[1].body.messages.at(-1).content.map((p: any) => p.type + (p.text ?? ""))).toEqual(["file", "textread it\n\nand then"])
  replies[1].end(say("B"), stop)
  await over
})

test("a chat in the background works its stacks off, and a chat that is opened anew has what was not sent", async () => {
  const t = createThreads()
  await t.load()
  const id = t.get().current, mine = t.chat(), over = mine.send("hello")
  await until(() => replies.length === 1)
  replies[0].give(say("A"))
  void mine.say("later", "queue")
  await until(() => mine.get().waiting.length === 1)
  t.fresh()
  expect(t.chat().get().waiting).toEqual([])                   // it stays with its chat
  replies[0].end(stop)
  await until(() => replies.length === 2)
  void mine.say("kept", "queue")
  replies[1].give(say("B"))
  await until(() => docs.get(id)?.settings.waiting?.length === 1)
  const again = createThreads()                                // the page is loaded anew while it runs
  await again.load()
  await again.open(id)
  expect([waits(again.chat()), says(again.chat())]).toEqual([["queue kept held stopped"], ["u:hello", "a:A", "u:later"]])
  replies[1].end(stop)
  await until(() => replies.length === 3)
  replies[2].end(say("C"), stop)
  await over
  expect(says(mine).slice(-2)).toEqual(["u:kept", "a:C"])
  await until(() => docs.get(id).messages.length === 6 && !docs.get(id).settings.waiting)
})

test("a fork at a message that waited begins with the reply it broke off, and takes no waiting ones along", async () => {
  const t = createThreads(), mine = t.chat(), over = mine.send("hello")
  await until(() => replies.length === 1)
  replies[0].give(say("Once"))
  await mine.say("shorter", "instant")
  await until(() => mine.get().waiting[0]?.state === "accepted")
  replies[0].give(ev({ id: "steer_1", state: "applied", at: "answer", messages: ["shorter"] }), say("End"))
  await until(() => mine.get().live?.content === "End")
  void mine.say("still here", "queue")
  mine.stop()
  await over
  void t.fork(2, "shorter", "longer")
  await until(() => replies.length === 2)
  expect([askedWith(1), t.chat().get().waiting, mine.get().waiting.length]).toEqual([["u:hello", "a:Once", "u:longer"], [], 1])
  replies[1].end(say("ok"), stop)
  await until(() => !t.chat().get().busy)
})

test("the lists: what is due, what an event names, what an older or broken save gives", () => {
  const w = (id: string, over: Partial<Waiting> = {}): Waiting => ({ id, text: id, mode: "next", state: "held", ...over })
  expect(due([w("q", { mode: "queue" }), w("s", { stopped: true }), w("a", { state: "accepted" }), w("b")])?.id).toBe("b")
  expect(due([w("f", { plain: true }), w("b"), w("i", { mode: "instant" })])?.id).toBe("i")
  expect(due([w("f", { plain: true }), w("b")])).toBeUndefined()
  const same = [w("1", { text: "ok", state: "accepted", steer: "s1" }), w("2", { text: "ok", state: "accepted", steer: "s2" })]
  expect(named(same, { id: "s2", state: "applied", messages: ["ok"] }).map((x) => x.id)).toEqual(["2"])
  expect(restored(undefined)).toEqual([])
  expect(restored([null, { text: 5 }, { id: "x", text: "t", mode: "odd" }])).toEqual([{ id: "x", text: "t", mode: "next", state: "held", stopped: true }])
  expect(saved([w("1", { state: "accepted", steer: "s", at: "tool", open: "o" })])).toEqual([{ id: "1", text: "1", mode: "next", open: "o" }])
})

test("what the user said in a reply counts as the user's words, for Auto and for addresses", () => {
  const messages: any = [{ role: "user", content: "hello" }, { role: "assistant", content: "", tool_calls: [], meta: { steps: [{ at_s: 1, ms: 0, from: 0, to: 0, calls: [], user: ["delete the alias x, see example.org/a"] }] } }]
  expect(caseText({ what: "Delete x" } as any, messages)).toContain("- delete the alias x")
  expect([...known(messages).values()]).toEqual(["example.org/a"])
})

/* ---- the page ---- */
const field = () => screen.getByLabelText("Message") as HTMLTextAreaElement
const type = (t: string) => fireEvent.change(field(), { target: { value: t } })
const press = (o: object) => fireEvent.keyDown(field(), { key: "Enter", ...o })
async function page(...first: object[]) {
  threads.fresh()
  render(<EngineProvider><TooltipProvider><Conversation /><Composer /><Toaster /></TooltipProvider></EngineProvider>)
  if (!first.length) return
  await act(async () => { void chat().send("hello"); await until(() => replies.length === 1); replies[0].give(...first); await until(() => chat().get().live?.content || chat().get().live?.reasoning) })
}
const settle = (f: () => unknown) => act(async () => { await until(f) })
const finish = async () => { await act(async () => { chat().stop(); await until(() => !chat().get().busy) }) }

test("the keys while a reply runs: Enter, Ctrl and Cmd Enter, Shift Enter, Alt Enter, and never within a composition", async () => {
  await page(say("A"))
  for (const [text, keys, mode] of [["a", {}, "next"], ["b", { ctrlKey: true }, "instant"], ["c", { metaKey: true }, "instant"], ["d", { shiftKey: true }, "queue"]] as const) {
    type(text)
    press(keys)
    expect([chat().get().waiting.at(-1)?.text, chat().get().waiting.at(-1)?.mode, field().value]).toEqual([text, mode, ""])
  }
  type("e")
  press({ isComposing: true }); press({ keyCode: 229 }); press({ isComposing: true, ctrlKey: true }); press({ isComposing: true, shiftKey: true })
  expect([chat().get().waiting.length, field().value]).toEqual([4, "e"])
  field().setSelectionRange(1, 1)
  press({ altKey: true })
  expect([chat().get().waiting.length, field().value]).toEqual([4, "e\n"])
  await finish()
})

test("the keys when nothing runs: Enter and Ctrl Enter send, Shift Enter is left to the field", async () => {
  await page()
  type("one")
  expect(press({ shiftKey: true })).toBe(true)            // not taken: the browser writes the new line
  expect(chat().get().busy).toBe(false)
  await act(async () => { press({ ctrlKey: true }); await until(() => replies.length === 1); replies[0].end(say("A"), stop); await until(() => !chat().get().busy) })
  expect(says(chat())).toEqual(["u:one", "a:A"])
  type("two")
  await act(async () => { press({}); await until(() => replies.length === 2); replies[1].end(say("B"), stop); await until(() => !chat().get().busy) })
  expect(says(chat()).at(-2)).toBe("u:two")
  expect(screen.queryByLabelText("Ways to send")).toBeNull()
})

test("the menu sends in each way, Stop is there too, and the stacks stand in two groups", async () => {
  await page(say("A"))
  expect(screen.getByLabelText("Stop")).toBeTruthy()
  for (const [text, title] of [["m1", "Send next"], ["m2", "Send now"], ["m3", "Queue"]]) {
    type(text)
    fireEvent.click(screen.getByLabelText("Ways to send"))
    fireEvent.click([...document.querySelectorAll('[role="dialog"] button')].find((b) => b.textContent!.startsWith(title))!)
  }
  await settle(() => chat().get().waiting.filter((w) => w.state === "accepted").length === 2)
  const group = (name: string) => screen.getByRole("region", { name }).textContent!
  expect(group("Goes in next")).toContain("m1Accepted")
  expect(group("Goes in next")).toContain("m2Accepted")
  expect(group("After everything")).toContain("m3")
  type("typed")
  await act(async () => { fireEvent.click(screen.getAllByLabelText("Back into the field")[2]); await Promise.resolve() })
  expect([field().value, chat().get().waiting.length]).toEqual(["m3\n\ntyped", 2])
  await act(async () => { fireEvent.click(screen.getAllByLabelText("Remove message")[0]); await until(() => chat().get().waiting.length === 1) })
  await act(async () => { fireEvent.click(screen.getByText("Undo")) })
  await settle(() => chat().get().waiting.length === 2)
  await finish()
  expect(document.body.textContent).toContain("Not sent. These wait for you.")
  await act(async () => { fireEvent.click(screen.getByText("Send all")); await until(() => replies.length === 2) })
  expect(chat().get().waiting).toEqual([])
  await finish()
})

test("in the thinking the user's words are a bubble, without the engine's words; a cut reply says so", async () => {
  await page(think("First part."))
  type("in German")
  press({ ctrlKey: true })
  await settle(() => chat().get().waiting[0]?.state === "accepted")
  await act(async () => { replies[0].give(ev({ id: "steer_1", state: "applied", at: "thinking", messages: ["in German"] }), think(INSERT), think("Second part.")); await until(() => chat().get().live?.reasoning.endsWith("Second part.")); await new Promise((r) => setTimeout(r, 80)) })
  const text = () => document.querySelector(".chat-scroll")!.textContent!
  expect(text()).toContain("in German")
  expect(text()).toContain("Second part.")
  expect(text()).not.toMatch(/user_message|just sent me/)
  expect(screen.queryByRole("region", { name: "Waiting messages" })).toBeNull()
  await act(async () => { replies[0].give(say("Hallo")); await until(() => chat().get().live?.content) })
  type("stop that")
  press({ ctrlKey: true })
  await settle(() => chat().get().waiting.some((w) => w.state === "accepted"))
  await act(async () => { replies[0].end(ev({ id: "steer_2", state: "applied", at: "answer", messages: ["stop that"] }), say("Gut."), stop); await until(() => !chat().get().busy) })
  expect(text()).toMatch(/in German[\s\S]*Hallo[\s\S]*You interrupted this reply\.[\s\S]*stop that[\s\S]*Gut\./)
  expect(text()).not.toMatch(/user_message|just sent me/)
})
