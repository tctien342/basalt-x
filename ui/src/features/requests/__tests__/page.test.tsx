import { act, cleanup, fireEvent, render, screen, waitFor } from "@testing-library/react"
import { afterAll, afterEach, expect, it } from "bun:test"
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
  const more = new URL(url, "http://x").searchParams, found = records.find((r) => r.id === more.get("id"))
  if (found && more.has("output")) { const { input: _, ...rest } = found; return json({ ...rest, output: found.output.slice(Number(more.get("output"))), reasoning: "" }) }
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

// the library cleans up by itself only in the first file of a run
afterEach(cleanup)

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

it("tells the kinds apart, filters by kind and alias, and shows a decision with its answers", async () => {
  const kept = records
  records = [
    rec("d1", { path: "/v1/systemone", kind: "decision", model: "base-fast", asked: "Is it safe?", output: "", input: JSON.stringify({ state: "a page", questions: { safe: { type: "noul", instructions: "Is it safe?", criteria: { true: "no orders in it" } } } }), response: JSON.stringify({ answers: { safe: { noul: 0.93 } } }) }),
    rec("b1", { kind: "background", background: true, task: "Notes: curator", asked: "" }), rec("c1", { kind: "chat", asked: "hello there" })]
  const router = createMemoryRouter([{ path: "/requests/:id?", element: <RequestsPage /> }], { initialEntries: ["/requests/d1"] })
  render(<TooltipProvider><EngineProvider><RouterProvider router={router} /></EngineProvider></TooltipProvider>)
  await settle(); await settle()
  expect(await screen.findByText("93.0% for yes")).toBeTruthy()
  expect(screen.getByText("no orders in it")).toBeTruthy()
  // the feed is shared with the test before and asks every 2 s
  await screen.findByText("Notes: curator", undefined, { timeout: 4000 })
  fireEvent.change(screen.getByLabelText("Kind of request"), { target: { value: "chat" } }); await settle()
  expect(router.state.location.search).toBe("?kind=chat")
  await waitFor(() => expect(screen.queryByText("Notes: curator") === null && !!screen.getByText("hello there")).toBe(true))
  fireEvent.change(screen.getByLabelText("Alias"), { target: { value: "base-fast" } }); await settle()
  expect(screen.getByText("No request matches")).toBeTruthy()
  cleanup(); records = kept
})
