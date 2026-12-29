/** The Profile view against a made-up engine (dev/profile.ts), over a fake fetch. */
import { act, cleanup, fireEvent, render, screen } from "@testing-library/react"
import { afterEach, beforeEach, expect, test } from "bun:test"
import { MemoryRouter } from "react-router"

import type { ProfileResponse } from "@/api/types"
import { TooltipProvider } from "@/components/ui/tooltip"
import { pickOption } from "@/test-select"
import { resultOf } from "../../../../dev/profile"
import ProfileView from "../profile"

const realFetch = globalThis.fetch
let answer: ProfileResponse | [number, string], refuse: string | null, posts: { path: string; body: Record<string, unknown> }[], onChat: (signal: AbortSignal) => Response | Promise<Response>
const error = (status: number, text: string) => Response.json({ error: { message: text } }, { status })
beforeEach(() => {
  localStorage.clear(); posts = []; refuse = null
  globalThis.fetch = (async (path: string, init?: RequestInit) => {
    if (init?.method === "POST") posts.push({ path, body: JSON.parse(String(init.body)) })
    if (path === "/v1/lora/aliases") return Response.json({ base: "m", aliases: [{ name: "m-code", served: true, status: "live" }] })
    if (path === "/v1/chat/completions") return onChat(init!.signal!)
    if (path !== "/v1/engine/profile") return error(404, "not found")
    if (init?.method === "POST") return refuse ? error(409, refuse) : Response.json(answer)
    return Array.isArray(answer) ? error(...answer) : Response.json(answer)
  }) as unknown as typeof fetch
})
afterEach(() => { cleanup(); globalThis.fetch = realFetch })
const tick = (ms = 10) => act(() => new Promise((r) => setTimeout(r, ms)))
const show = async () => { const v = render(<MemoryRouter><TooltipProvider><ProfileView /></TooltipProvider></MemoryRouter>); await tick(); return v }
const press = (name: string | RegExp) => act(async () => { fireEvent.click(screen.getByRole("button", { name })) })
const off = (more: Partial<ProfileResponse> = {}): ProfileResponse => ({ available: true, state: "off", want: 64, done: 0, result: null, ...more })

test("an old server, an engine that cannot, one that is away, and nothing measured yet each say so", async () => {
  for (const [a, words] of [[[404, "not found"], "This server cannot measure this"], [[503, "the engine is asleep"], "could not be read: the engine is asleep"], [{ available: false, why: "Built without it." }, "Built without it."], [off(), "Nothing is measured yet"]] as const) {
    answer = a as typeof answer
    const { container } = await show()
    await tick()
    expect(container.textContent).toContain(words)
    cleanup()
  }
})

test("a result: the time of a token first, a switch to the window, and a layer opens in the time line", async () => {
  const result = resultOf(1, { ms: 36.8, tokens: 4.6, at: 5000 })
  answer = off({ result })
  const { container } = await show()
  expect(container.textContent).toContain("8.0ms a token")
  expect(container.textContent).toContain("add up to 8.00 ms: this is what a token waits for")
  await press("A window")
  expect(container.textContent).toContain("add up to 36.80 ms: this is what a window waits for")
  expect(container.textContent).toContain("6 rows in, 5 tokens out")
  await press(/^Layer 20, GDN/)
  expect(container.textContent).toContain("Layer 20, GDN")
  expect(screen.getByRole("button", { name: "8 layers" }).getAttribute("aria-pressed")).toBe("true")
  expect(screen.getByRole("button", { name: "Play" })).toBeTruthy()   // it stands still there
  const line = screen.getByRole("application")
  await act(async () => { fireEvent.keyDown(line, { key: "ArrowDown" }) })
  expect([...container.querySelectorAll("[role=status]")].some((e) => e.textContent!.startsWith("Mixer, layer 20 (GDN), "))).toBe(true)
  expect(JSON.parse(localStorage.getItem("basalt.profile")!)).toHaveLength(1)
})

test("measuring the next reply: it is switched on, waits, counts, and can be stopped; a refusal is said", async () => {
  answer = off()
  const { container } = await show()
  refuse = "two replies are being written"
  await press("Measure")
  expect(container.textContent).toContain("Cannot measure now: two replies are being written")
  refuse = null
  answer = off({ state: "waiting" })
  await press("32"); await press("Measure"); await tick()
  expect(posts.at(-1)).toEqual({ path: "/v1/engine/profile", body: { windows: 32 } })
  expect(container.textContent).toContain("it begins when the next reply is written")
  answer = off({ state: "running", want: 32, done: 12 })
  await tick(560)
  expect(container.textContent).toContain("Window 12 of at most 32")
  answer = off()
  await press("Stop"); await tick()
  expect(posts.at(-1)!.body).toEqual({ windows: 0 })
  expect(screen.getByRole("button", { name: "Measure" })).toBeTruthy()
})

test("a test prompt: one plain request with room for all windows, let go of when they are measured; a reply that is too short stops it", async () => {
  answer = off()
  const { container } = await show()
  await pickOption(screen.getByRole("combobox", { name: "What to measure" }), "m-code")
  let gone = false
  onChat = (signal) => new Response(new ReadableStream({ start(c) { c.enqueue(new TextEncoder().encode('data: {"choices":[{"delta":{"content":"a"}}]}\n\n')); signal.addEventListener("abort", () => { gone = true; c.error(new DOMException("aborted", "AbortError")) }) } }), { headers: { "Content-Type": "text/event-stream" } })
  answer = off({ state: "running", done: 20 })
  await press("Measure"); await tick()
  expect(posts.map((p) => p.path)).toEqual(["/v1/engine/profile", "/v1/chat/completions"])
  expect(posts[1].body).toMatchObject({ model: "m-code", temperature: 0, tool_choice: "none", reasoning_effort: "none", max_tokens: 512 })
  answer = off({ result: resultOf(1) })
  await tick(560)
  expect(gone).toBe(true)
  expect(posts).toHaveLength(2)   // it ended by itself
  expect(container.querySelector("[role=alert]")).toBeNull()

  onChat = () => new Response('data: {"choices":[{"delta":{"content":"a"}}]}\n\ndata: [DONE]\n\n', { headers: { "Content-Type": "text/event-stream" } })
  answer = off({ result: resultOf(2, { at: 9000, windows: 40 }) })          // ended early: the server gives what was measured
  await press("Measure"); await tick(30)
  expect(container.querySelector("[role=alert]")).toBeNull()
  await press("Measure"); await tick(30)         // nothing new came of it
  expect(container.textContent).toContain("too short to measure even one window")
  expect(posts.at(-1)!.body).toEqual({ windows: 0 })
})
