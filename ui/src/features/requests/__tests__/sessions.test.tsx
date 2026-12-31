import { act, cleanup, fireEvent, render, screen } from "@testing-library/react"
import { afterAll, afterEach, expect, it } from "bun:test"
import { createMemoryRouter, RouterProvider } from "react-router"

import { EngineProvider } from "@/app/engine"
import { TooltipProvider } from "@/components/ui/tooltip"
import SessionsPage from "../Sessions"

const at = Date.now() / 1000 - 100
const row = (id: string, more: object = {}) => ({ id, title: `question ${id}`, models: ["m"], first: at, last: at + 9, requests: 1, failed: 0, busy_s: 9, out: 20, own: 1, client: 0, running: 0, ...more })
const turn = (id: string, more: object = {}) => ({ id, model: "m", path: "/v1/chat/completions", state: "completed", started_at: at, finished_at: at + 9, wallclock_s: 9, first_token_s: 1, wrote_s: 8, usage: { prompt_tokens: 100, completion_tokens: 20 }, timings: {}, before: 0,
  fresh: [{ role: "user", text: `question ${id}` }], reasoning: "I look.[X]Fine.", steps: [{ at_s: 2, ms: 1500, from: 7, to: 10, calls: [{ tool: "internal_bash", args: '{"command":"ls /tmp"}', ok: true, result: "chart.png" }] }], output: `answer ${id}`, tool_calls: [], ...more })
let sessions = [row("s1"), row("s2")], kept = true
const calls: string[] = [], real = globalThis.fetch
const json = (body: unknown, status = 200) => Promise.resolve(new Response(JSON.stringify(body), { status, headers: { "Content-Type": "application/json" } }))
globalThis.fetch = ((input: string) => {
  const url = String(input), q = new URL(url, "http://x").searchParams
  if (url.includes("/api/state/stream")) return new Promise<Response>(() => {})
  calls.push(url)
  if (q.has("sessions")) return json({ sessions: sessions.filter((s) => s.title.includes(q.get("find") ?? "")), kept, days: 7, more: false })
  const s = sessions.find((x) => x.id === q.get("session"))
  return s ? json({ session: s, turns: q.has("after") ? [] : [turn(s.id)], more: false }) : json({ error: { message: "session not found" } }, 404)
}) as typeof fetch
afterAll(() => { cleanup(); globalThis.fetch = real })
afterEach(cleanup)
const settle = () => act(async () => { await new Promise((r) => setTimeout(r, 30)) })
const open = async (path: string) => {
  const router = createMemoryRouter([{ path: "/requests/sessions/:session?", element: <SessionsPage /> }, { path: "/requests/:id?", element: <p>one request</p> }], { initialEntries: [path] })
  render(<TooltipProvider><EngineProvider><RouterProvider router={router} /></EngineProvider></TooltipProvider>)
  await settle(); await settle()
  return () => router.state.location.pathname
}

it("opens the latest conversation with its steps, and a call shows what it was given and gave", async () => {
  const where = await open("/requests/sessions")
  expect(where()).toBe("/requests/sessions/s1")
  expect(screen.getByText("answer s1")).toBeTruthy()
  expect(screen.queryByText("chart.png")).toBeNull()
  fireEvent.click(screen.getByRole("button", { name: /^bash/ }))
  expect(screen.getByText("chart.png")).toBeTruthy()
  expect(screen.queryByText(/\[X\]/)).toBeNull()                 // the client's text of the call is not shown twice
  fireEvent.click(screen.getByRole("button", { name: "Messages" }))
  expect(screen.queryByRole("button", { name: /^bash/ })).toBeNull()
  fireEvent.click(screen.getByRole("button", { name: "On the engine: bash ls /tmp" }))          // its square brings the hidden step back
  expect(screen.getByRole("button", { name: /^bash/ })).toBeTruthy()
  fireEvent.keyDown(document.body, { key: "j" }); await settle()
  expect(where()).toBe("/requests/sessions/s2")
  expect(screen.getByRole("link", { name: /question s2/ }).getAttribute("aria-current")).toBe("true")
})

it("asks for the conversations of one client, alias or state as the address says", async () => {
  const where = await open("/requests/sessions/s1?who=codex&model=m&show=failed&find=question")
  expect(calls.filter((u) => u.includes("sessions=")).at(-1)).toMatch(/find=question.*who=codex|who=codex.*find=question/)
  expect(calls.filter((u) => u.includes("sessions=")).at(-1)).toMatch(/model=m.*state=failed|state=failed.*model=m/)
  fireEvent.click(screen.getByRole("button", { name: /^All/ })); await settle()
  expect(calls.filter((u) => u.includes("sessions=")).at(-1)).not.toContain("state=")
  expect(where()).toBe("/requests/sessions/s1")
})

it("says when a conversation is gone, and why there are none", async () => {
  await open("/requests/sessions/old")
  expect(screen.getByText("This conversation is no longer kept")).toBeTruthy()
  cleanup(); sessions = []; kept = false
  await open("/requests/sessions")
  expect(screen.getByText(/keeps no requests on its disk/)).toBeTruthy()
})
