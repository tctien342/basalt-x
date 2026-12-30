/** The line over a reply whose conversation was folded, and the view behind it. */
import { act, cleanup, fireEvent, render, screen } from "@testing-library/react"
import { afterEach, expect, test } from "bun:test"

import type { ContextView } from "@/api/types"
import { TooltipProvider } from "@/components/ui/tooltip"
import { FoldLine, foldWords } from "../context-fold"
import { createChat, kept } from "../store"
import { threads } from "../threads"

const realFetch = globalThis.fetch
afterEach(() => { cleanup(); globalThis.fetch = realFetch })
const json = (data: unknown, status = 200) => new Response(JSON.stringify(data), { status, headers: { "Content-Type": "application/json" } })
const FOLD = { state: "swapped", before: 214_000, after: 98_000, nodes: 9, levels: 2 } as const
const VIEW: ContextView = {
  budget: { pins: 8000, facts: 12_000, flow: 28_600, tail: 50_000, out: 15_700, total: 262_144 }, used: { pins: 9100, facts: 3000, flow: 17_000, tail: 47_000, out: 0, total: 98_000 }, archived: 3,
  nodes: [{ id: "n8", level: 1, status: "claimed", title: "Logger moved to pino", tokens: 90, lo: 141, hi: 190 }, { id: "n7", level: 2, status: "verified", title: "Login timeout fixed", tokens: 96, lo: 12, hi: 140 }],
}

test("the words for each state", () => {
  expect(foldWords(FOLD)).toBe("Context folded, 214K to 98K")
  expect(foldWords({ ...FOLD, state: "sync" })).toBe("Context folded before this reply, 214K to 98K")
  expect(foldWords({ ...FOLD, state: "ready" })).toBe("Folded context ready for the next message, 214K to 98K")
  expect(foldWords({ state: "plan" })).toBe("Older messages are being folded")
})

test("a reply keeps what the server said about its context; the messages before it stay as they are", async () => {
  const sent: any[] = [], lines = [{ context_fold: FOLD }, { choices: [{ delta: { content: "Done." } }] }, { choices: [{ delta: {}, finish_reason: "stop" }] }]
  globalThis.fetch = (async (path: string, init: RequestInit = {}) => {
    if (path !== "/v1/chat/completions") return json({}, 404)
    sent.push(JSON.parse(String(init.body)))
    return new Response(lines.map((l) => `data: ${JSON.stringify(l)}\n\n`).join("") + "data: [DONE]\n\n", { headers: { "Content-Type": "text/event-stream" } })
  }) as typeof fetch
  const before = [{ role: "user", content: "First" }, { role: "assistant", content: "Yes" }] as const
  const chat = createChat({ start: { ...kept(null), work: false, messages: [...before] }, save() {}, status: { set() {} } })
  await act(async () => { await chat.send("Second", []) })
  const all = chat.get().messages
  expect(all.slice(0, 2)).toEqual([...before])
  expect(all.at(-1)).toMatchObject({ content: "Done.", meta: { fold: FOLD } })
  await act(async () => { await chat.send("Third", []) })
  expect(JSON.stringify(sent.at(-1))).not.toContain("fold")
})

test("the line opens the lanes and the older work, asked for by the chat's own id", async () => {
  const asked: string[] = []
  globalThis.fetch = (async (path: string) => { asked.push(path); return json(VIEW) }) as typeof fetch
  render(<TooltipProvider><FoldLine fold={FOLD} /></TooltipProvider>)
  expect(asked).toEqual([])
  await act(async () => { fireEvent.click(screen.getByRole("button", { name: /Context folded/ })) })
  expect(await screen.findByText("98K of 262K tokens in use")).toBeTruthy()
  expect(asked[0]).toBe(`/v1/context/${threads.get().current}`)
  expect(screen.getByRole("img", { name: "Newest messages: 47K of 50K tokens" })).toBeTruthy()
  expect(screen.getAllByText(/More than its share/).length).toBe(1)
  expect(screen.getByText(/3 older labels are in the archive/)).toBeTruthy()
  expect([...document.querySelectorAll("ol li p:first-child")].map((p) => p.textContent)).toEqual(["Login timeout fixed", "Logger moved to pino"])
})

test("a chat whose folded state is gone says so", async () => {
  globalThis.fetch = (async () => json({ error: { message: "no such context" } }, 404)) as unknown as typeof fetch
  threads.fresh()
  render(<TooltipProvider><FoldLine fold={{ state: "sync" }} /></TooltipProvider>)
  await act(async () => { fireEvent.click(screen.getByRole("button", { name: /Context folded/ })) })
  expect(await screen.findByText("Nothing is folded in this chat now")).toBeTruthy()
})
