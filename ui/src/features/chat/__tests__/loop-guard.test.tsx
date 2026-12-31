/** Where the loop guard closed the thinking or ended a reply, one line says so; it stays with the saved chat and does not go back to the engine. */
import { act, cleanup, render } from "@testing-library/react"
import { afterEach, expect, test } from "bun:test"

import { TooltipProvider } from "@/components/ui/tooltip"
import { Conversation } from "../conversation"
import { createChat, kept, type Message } from "../store"
import { closedIn, partsOf } from "../stretches"
import { chat, threads } from "../threads"

const realFetch = globalThis.fetch
afterEach(() => { cleanup(); threads.fresh(); globalThis.fetch = realFetch })
const json = (data: unknown, status = 200) => new Response(JSON.stringify(data), { status, headers: { "Content-Type": "application/json" } })
const think = (t: string) => ({ choices: [{ delta: { reasoning_content: t } }] }), say = (t: string) => ({ choices: [{ delta: { content: t } }] }), END = { choices: [{ delta: {}, finish_reason: "stop" }] }

async function asked(lines: object[]) {
  const sent: any[] = [], saved: Message[][] = []
  globalThis.fetch = (async (path: string, init: RequestInit = {}) => {
    if (path !== "/v1/chat/completions") return json({}, 404)
    sent.push(JSON.parse(String(init.body)))
    return new Response(lines.map((l) => `data: ${JSON.stringify(l)}\n\n`).join("") + "data: [DONE]\n\n", { headers: { "Content-Type": "text/event-stream" } })
  }) as typeof fetch
  const chat = createChat({ start: { ...kept(null), work: false, messages: [] }, save: (s) => { saved.push(s.messages) }, status: { set() {} } })
  await act(async () => { await chat.send("Go", []) })
  await act(async () => { await chat.send("On", []) })
  return { first: chat.get().messages[1], sent, saved }
}

test("a reply keeps where the guard stepped in, with the chat and not for the engine", async () => {
  const { first, sent, saved } = await asked([think("Again again. "), { choices: [{ delta: {} }], loop_guard: "thinking" }, say("17 17 17"), { choices: [{ delta: {} }], loop_guard: "answer" }, END])
  expect(first).toMatchObject({ content: "17 17 17", meta: { guard: [{ did: "thinking", text: 0 }, { did: "answer", text: 8 }] } })
  expect(saved.at(-1)![1].meta?.guard).toHaveLength(2)
  expect(JSON.stringify(sent.at(-1))).not.toContain("guard")
  expect((await asked([say("17"), END])).first.meta?.guard).toBeUndefined()
})

test("a call that is taken back is not run, the one written again is", async () => {
  const call = (index: number, id: string, args: string) => ({ choices: [{ delta: { tool_calls: [{ index, id, function: { name: "no_such_tool", arguments: args } }] } }] })
  const lines = [call(0, "a", '{"text": "xyxyxy'), { choices: [{ delta: {} }], loop_guard: "call" }, think("Shorter."), call(1, "b", "{}"), { choices: [{ delta: {}, finish_reason: "tool_calls" }] }]
  let n = 0
  const sent: any[] = []
  globalThis.fetch = (async (path: string, init: RequestInit = {}) => {
    if (path !== "/v1/chat/completions") return json({}, 404)
    sent.push(JSON.parse(String(init.body)))
    return new Response((n++ ? [say("Done."), END] : lines).map((l) => `data: ${JSON.stringify(l)}\n\n`).join("") + "data: [DONE]\n\n", { headers: { "Content-Type": "text/event-stream" } })
  }) as typeof fetch
  const chat = createChat({ start: { ...kept(null), work: false, messages: [] }, save: () => {}, status: { set() {} } })
  await act(async () => { await chat.send("Go", []) })
  const reply = chat.get().messages[1]
  expect(reply.tool_calls?.map((c) => c.id)).toEqual(["b"])
  expect(reply.meta?.guard).toBeUndefined()
  expect(JSON.stringify(sent[1])).not.toContain("xyxyxy")
})

test("the mark belongs to the thinking before the text that follows it", () => {
  const parts = partsOf("One.\nTwo.\n", "aabb", [], [{ text: 0, reasoning: 0, steps: 0, from: 0, to: 1 }, { text: 5, reasoning: 2, steps: 0, from: 2, to: 3 }])
  expect(parts.map((p) => p.content)).toEqual(["One.\n", "Two.\n"])
  const at = (...text: number[]) => [...closedIn(parts, text.map((t) => ({ did: "thinking", text: t })))]
  expect([at(0), at(5), at(0, 5, 5), at()]).toEqual([[0], [1], [0, 1], []])
  expect([...closedIn(parts, [{ did: "answer", text: 10 }])]).toEqual([])
  expect([...closedIn(parts, undefined)]).toEqual([])
})

test("the lines stand at their places", async () => {
  localStorage.clear()
  const lines = [think("Again again. "), { choices: [{ delta: {} }], loop_guard: "thinking" }, say("Seventeen"), { choices: [{ delta: {} }], loop_guard: "answer" }, END]
  globalThis.fetch = (async (path: string) => (path !== "/v1/chat/completions" ? json({}, 404) : new Response(lines.map((l) => `data: ${JSON.stringify(l)}\n\n`).join(""), { headers: { "Content-Type": "text/event-stream" } }))) as typeof fetch
  await act(async () => { await chat().send("Go", []) })
  const { container } = render(<TooltipProvider><Conversation /></TooltipProvider>)
  const text = container.textContent!, order = ["Thought", "The loop guard closed the thinking here", "Seventeen", "The loop guard ended this reply here"].map((x) => text.indexOf(x))
  expect(order.every((at, i) => at >= 0 && (!i || at > order[i - 1]))).toBe(true)
})
