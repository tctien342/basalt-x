// A reply whose text goes on after more thinking and tools: noted while it comes, kept with the message, drawn in its order.
import { afterEach, beforeEach, expect, test } from "bun:test"
import { act, cleanup, render } from "@testing-library/react"

import type { PrivateStep } from "@/api/types"
import { TooltipProvider } from "@/components/ui/tooltip"
import { Conversation } from "../conversation"
import { createChat } from "../store"
import { noted, partsOf, type Stretch } from "../stretches"
import { chat, threads } from "../threads"

const real = globalThis.fetch
beforeEach(() => localStorage.clear())
afterEach(() => { cleanup(); threads.fresh(); globalThis.fetch = real })

const step = (from: number | null, to: number | null, at_s = 1): PrivateStep => ({ at_s, ms: to === null ? null : 1000, from, to, calls: [{ tool: "internal_bash", args: '{"command":"ls"}', ...(to === null ? {} : { ok: true, result: "x" }) }] }) as PrivateStep
const at = (text: number, reasoning: number, steps: number, from = 0, to?: number): Stretch => ({ text, reasoning, steps, from, ...(to === undefined ? {} : { to }) })

test("a reply is cut where work began behind its text, and nowhere else", () => {
  let now = 0
  const n = noted(() => now)
  n.work("", "", 0); now = 2; n.said()
  expect(n.all()).toBeUndefined()                       // one stretch: the message stays as it always was
  n.work("\n\n", "hm", 0)
  expect(n.all()).toBeUndefined()                       // no text yet
  now = 3; n.work("Now I build it.", "hm", 0); now = 9; n.said(); now = 11; n.said()
  expect(n.all()).toEqual([at(0, 0, 0, 0, 2), at(15, 2, 0, 3, 9)])
})

test("each part has its thinking and its tools, with places that hold in it", () => {
  const got = partsOf("Now.\n\nDone.", "firstAAAAmoreBBBB", [step(5, 9), step(13, 17)], [at(0, 0, 0, 0, 2), at(4, 9, 1, 3, 9)])
  expect(got.map((p) => [p.reasoning, p.content, p.from, p.to])).toEqual([["firstAAAA", "Now.", 0, 2], ["moreBBBB", "\n\nDone.", 3, 9]])
  expect(got.map((p) => p.steps.map((s) => p.reasoning.slice(s.from!, s.to!)))).toEqual([["AAAA"], ["BBBB"]])
})

test("an older reply, a block of code and a line are not cut", () => {
  expect(partsOf("a", "b", [], undefined)).toEqual([{ reasoning: "b", steps: [], content: "a" }])
  const code = "```py\nprint(1)\n", two = (text: string, cut: number) => partsOf(text, "xy", [], [at(0, 0, 0, 0, 1), at(cut, 1, 0, 2, 3)])
  expect(two(`${code}print(2)\n\`\`\`\n`, code.length).length).toBe(1)
  expect(two(`- a\n  ${code}`, 6 + code.length).length).toBe(1)
  expect(two("[Bao-cao.pdf](https://x", 9).length).toBe(1)
  expect(two("Look.", 5).map((p) => p.content)).toEqual(["Look.", ""])          // the text that follows has not come
  expect(two(`${code}\`\`\`\nNext`, code.length + 4).length).toBe(2)
})

test("the record of a job that ran while text came stays with the job", () => {
  const got = partsOf("[job is running... done]\n\nSo.", "thinkRECORDrest", [step(5, 11)], [at(0, 0, 0, 0, 1), at(26, 5, 1, 4, 5)])
  expect(got.map((p) => p.reasoning)).toEqual(["thinkRECORD", "rest"])
  expect(got[0].steps.map((s) => got[0].reasoning.slice(s.from!, s.to!))).toEqual(["RECORD"])
})

const d = (delta: object, finish: string | null = null) => ({ choices: [{ delta, finish_reason: finish }] })
const own = (s: PrivateStep, index: number) => ({ ...d({}), private_step: { ...s, index } })
/** Thinking, a tool, a sentence, thinking, a tool, the answer. */
const FIRST = [d({ reasoning_content: "I look." }), own(step(null, null), 0), d({ reasoning_content: "AAAA" }), own(step(7, 11), 0), d({ content: "Now I build it." })]
const MORE = [own(step(null, null, 5), 1), d({ reasoning_content: "BBBB" }), own(step(11, 15, 5), 1), d({ reasoning_content: "Nearly there." })]
const END = [d({ content: "\n\nHere it is." }), d({}, "stop")]

function engine() {
  let give!: (list: object[]) => void, end!: () => void
  const asked: any[] = []
  globalThis.fetch = (async (url: string, init: RequestInit = {}) => {
    if (url !== "/v1/chat/completions") return new Response("{}", { status: 404 })
    asked.push(JSON.parse(init.body as string))
    return new Response(new ReadableStream({ start(c) { give = (list) => { for (const x of list) c.enqueue(new TextEncoder().encode(`data: ${JSON.stringify(x)}\n\n`)) }; end = () => c.close() } }))
  }) as typeof fetch
  return { asked, give: (l: object[]) => give(l), end: () => end() }
}
const rest = (ms = 160) => act(async () => { await new Promise((r) => setTimeout(r, ms)) })
const drawn = (box: Element) => box.textContent!.replace(/\s+/g, " ")

test("the page draws it in its order, says where it works, and keeps it", async () => {
  const net = engine(), c = chat()
  let sent!: Promise<void>
  await act(async () => { sent = c.send("build it"); await new Promise((r) => setTimeout(r, 30)) })
  net.give(FIRST)
  await rest()
  const { container } = render(<TooltipProvider><Conversation /></TooltipProvider>)
  expect(c.get().way?.at).toBe("writing")
  net.give(MORE)
  await rest()
  const text = drawn(container), order = (t: string) => ["Thought", "ls", "Now I build it.", "Nearly there."].map((x) => t.indexOf(x))
  expect(order(text)).toEqual([...order(text)].sort((a, b) => a - b))
  expect(text.lastIndexOf("ls")).toBeGreaterThan(text.indexOf("Now I build it."))
  expect(text.lastIndexOf("Thinking")).toBeGreaterThan(text.indexOf("Now I build it."))       // the running state stands at the work
  expect(c.get().way?.at).toBe("thinking")
  net.give(END)
  net.end()
  await act(async () => { await sent })
  const kept = c.get().messages.at(-1)!
  expect([kept.content, kept.reasoning_content]).toEqual(["Now I build it.\n\nHere it is.", "I look.AAAABBBBNearly there."])
  expect(kept.meta!.order!.map((s) => [s.text, s.reasoning, s.steps])).toEqual([[0, 0, 0], [15, 11, 1]])
  const done = drawn(container)
  expect(done.indexOf("Here it is.")).toBeGreaterThan(done.lastIndexOf("ls"))
  expect(done.lastIndexOf("ls")).toBeGreaterThan(done.indexOf("Now I build it."))
  // what goes back to the engine is what it always was
  cleanup()
  const next = c.send("more")
  await rest(30)
  expect(net.asked[1].messages[2]).toEqual({ role: "assistant", content: kept.content, reasoning_content: kept.reasoning_content })
  net.give(END)
  net.end()
  await act(async () => { await next })
})

test("the time of a tool and the reading of its result are no thinking", async () => {
  const net = engine(), c = createChat(), sent = c.send("look"), phases: unknown[] = []
  const gives = async (...list: object[]) => { net.give(list); await new Promise((r) => setTimeout(r, 60)); phases.push(c.get().way?.at) }
  await new Promise((r) => setTimeout(r, 30))
  await gives(d({ reasoning_content: "I look." }))
  await gives(own(step(null, null), 0))
  await gives(d({ reasoning_content: "AAAA" }))             // the record of the tool, which comes as thinking
  await gives(own(step(7, 11), 0))
  await gives(d({ reasoning_content: "I see." }))
  await gives(d({ content: "Done." }))
  expect(phases).toEqual(["thinking", "tool", "tool", "reading", "thinking", "writing"])
  net.give([d({}, "stop")])
  net.end()
  await sent
  const { spent } = c.get().way!
  expect([spent.thinking! < 0.17, spent.tool! > 0.1, spent.reading! > 0.05]).toEqual([true, true, true])
})

test("a reply of one stretch keeps no order", async () => {
  const net = engine(), c = createChat()
  const sent = c.send("hello")
  await new Promise((r) => setTimeout(r, 30))
  net.give([...FIRST, d({}, "stop")])
  net.end()
  await sent
  expect("order" in c.get().messages.at(-1)!.meta!).toBe(false)
})
