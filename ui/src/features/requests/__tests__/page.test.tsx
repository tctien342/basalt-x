import { act, cleanup, fireEvent, render, screen } from "@testing-library/react"
import { afterAll, expect, it } from "bun:test"
import { createMemoryRouter, RouterProvider } from "react-router"

import { EngineProvider } from "@/app/engine"
import { TooltipProvider } from "@/components/ui/tooltip"
import RequestsPage from ".."

const rec = (id: string, extra: object = {}) => ({
  id, path: "/v1/chat/completions", model: `model-${id}`, state: "completed", started_at: Date.now() / 1000 - 60, wallclock_s: 1.25, http_status: 200,
  input: JSON.stringify({ messages: [{ role: "user", content: `question ${id}` }] }), output: `answer ${id}`, tools: [], usage: { prompt_tokens: 10, completion_tokens: 20 }, ...extra,
})

let records = [rec("r1"), rec("r2"), rec("run", { state: "generating", wallclock_s: null, output: "so far" })]
let frame: object | null = null
const calls: string[] = []
const real = globalThis.fetch
const json = (body: unknown, status = 200) => Promise.resolve(new Response(JSON.stringify(body), { status, headers: { "Content-Type": "application/json" } }))
globalThis.fetch = ((input: string, init?: RequestInit) => {
  const url = String(input)
  if (url.includes("/api/state/stream")) return frame ? Promise.resolve(new Response(`event: state\ndata: ${JSON.stringify(frame)}\n\n`)) : new Promise<Response>(() => {})
  calls.push(`${init?.method ?? "GET"} ${url}`)
  if (url === "/api/monitor/clear") { records = records.filter((r) => r.state === "generating"); return json({ remaining: 1 }) }
  if (url === "/api/monitor") return json({ requests: records, in_flight: 1, capacity: 100 })
  const found = records.find((r) => url === `/api/monitor?id=${r.id}`)
  return found ? json(found) : json({ error: { message: "request not found" } }, 404)
}) as typeof fetch
afterAll(() => { cleanup(); globalThis.fetch = real })

const settle = () => act(async () => { await new Promise((r) => setTimeout(r, 20)) })
const key = async (k: string, target: Element = document.body) => { fireEvent.keyDown(target, { key: k }); await settle() }

it.each([[0, true], [2970, false], [undefined, false]])("with %p requests ever, shows how to send the first one: %p", async (ever, shown) => {
  const kept = records
  records = []; frame = { engine: { model: "base" }, live: {}, requests: [], totals: { requests: ever } }
  const router = createMemoryRouter([{ path: "/requests/:id?", element: <RequestsPage /> }], { initialEntries: ["/requests"] })
  render(<TooltipProvider><EngineProvider><RouterProvider router={router} /></EngineProvider></TooltipProvider>)
  await settle(); await settle()
  expect(!!screen.queryByText("Send the first request")).toBe(shown)
  expect(!!screen.queryByText(/"model":"base"/)).toBe(shown)
  expect(!!screen.queryByText("No request selected")).toBe(!shown)
  cleanup(); records = kept; frame = null
})

it("opens the newest request, steps with j/k but not from a field, says when one is gone and clears the finished ones", async () => {
  const router = createMemoryRouter([{ path: "/requests/:id?", element: <RequestsPage /> }], { initialEntries: ["/requests"] })
  render(<TooltipProvider><EngineProvider><RouterProvider router={router} /></EngineProvider></TooltipProvider>)
  await settle(); await settle()
  const at = () => router.state.location.pathname
  expect(at()).toBe("/requests/r1")
  expect(screen.getByText("answer r1")).toBeTruthy()

  await key("j")
  expect(at()).toBe("/requests/r2")
  expect(screen.getByText("answer r2")).toBeTruthy()
  await key("j", screen.getByLabelText("Filter by question, model or id"))
  expect(at()).toBe("/requests/r2")
  await key("3")
  expect(screen.getByRole("button", { name: "Raw request" }).getAttribute("aria-pressed")).toBe("true")
  await key("1")

  await act(async () => { await router.navigate("/requests/gone") })
  await settle()
  expect(screen.getByText("This request is no longer kept")).toBeTruthy()
  expect(screen.queryByText("answer r2")).toBeNull()

  fireEvent.click(screen.getByRole("button", { name: "Clear list" }))
  await settle()
  expect(screen.getByRole("dialog").textContent).toContain("the 2 finished requests")
  expect(calls.some((c) => c.startsWith("POST"))).toBe(false)
  fireEvent.click(screen.getAllByRole("button", { name: "Clear list" }).at(-1)!)
  await settle(); await settle()
  expect(calls).toContain("POST /api/monitor/clear")
  expect(at()).toBe("/requests/run")
  expect(screen.queryByText("model-r1", { ignore: "[data-ghost] *" })).toBeNull()   // a row that leaves fades out as a copy
  expect(screen.getByText("so far")).toBeTruthy()
})
