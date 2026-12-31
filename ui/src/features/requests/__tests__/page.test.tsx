import { act, cleanup, fireEvent, render, screen, waitFor, within } from "@testing-library/react"
import { afterAll, afterEach, expect, it } from "bun:test"
import { createMemoryRouter, RouterProvider } from "react-router"

import { EngineProvider } from "@/app/engine"
import { TooltipProvider } from "@/components/ui/tooltip"
import RequestsPage from ".."
import { optionsOf, pickOption } from "../../../test-select"

const rec = (id: string, extra: object = {}) => ({
  id, path: "/v1/chat/completions", model: `model-${id}`, state: "completed", started_at: Date.now() / 1000 - 60, wallclock_s: 1.25, http_status: 200,
  input: JSON.stringify({ messages: [{ role: "user", content: `question ${id}` }] }), output: `answer ${id}`, tools: [], usage: { prompt_tokens: 10, completion_tokens: 20 }, ...extra,
})

let records = [rec("r1"), rec("r2"), rec("run", { state: "generating", wallclock_s: null, output: "so far" })]
let frame: object | null = null, log: object = {}, hold: ((url: string) => Promise<void>) | null = null
const calls: string[] = [], named: unknown[] = []
const real = globalThis.fetch
const json = (body: unknown, status = 200) => Promise.resolve(new Response(JSON.stringify(body), { status, headers: { "Content-Type": "application/json" } }))
globalThis.fetch = ((input: string, init?: RequestInit) => {
  const url = String(input)
  if (url.includes("/api/state/stream")) return frame ? Promise.resolve(new Response(`event: state\ndata: ${JSON.stringify(frame)}\n\n`)) : new Promise<Response>(() => {})
  calls.push(`${init?.method ?? "GET"} ${url}`)
  if (url === "/api/monitor/clear") { records = records.filter((r) => r.state === "generating"); return json({ remaining: 1 }) }
  if (url === "/api/monitor/clients") { if (init?.method === "POST") named.push(JSON.parse(String(init.body))); return json({ clients: [{ id: "open-webui", name: "Open WebUI", kind: "web" }] }) }
  if (url.startsWith("/api/monitor?limit=")) {
    const q = new URL(url, "http://x").searchParams, got = { requests: records.filter((r) => (!q.get("who") || (r as { who?: { id: string } }).who?.id === q.get("who")) && r.started_at < Number(q.get("before") ?? Infinity)), in_flight: 1, capacity: 100, ...log }
    return (hold?.(url) ?? Promise.resolve()).then(() => json(got))
  }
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
  await pickOption(screen.getByLabelText("Kind of request"), "chat"); await settle()
  expect(router.state.location.search).toBe("?kind=chat")
  await waitFor(() => expect(screen.queryByText("Notes: curator") === null && !!screen.getByText("hello there")).toBe(true))
  await pickOption(screen.getByLabelText("Alias"), "base-fast"); await settle()
  expect(screen.getByText("No request matches")).toBeTruthy()
  fireEvent.click(screen.getByText("Show all requests")); await settle()
  expect(router.state.location.search).toBe("")
  cleanup(); records = kept
})

it("with a log on the server: its counts, its filters, older ones on demand, and a request as it was when it ended", async () => {
  const kept = records
  records = [rec("k1", { kind: "chat", asked: "last week", first_token_s: 0.5, wrote_s: 0.75, reasoning: "hm", timings: { prompt_ms: 400 },
    engine: { finish: "length", slot: 2, reasoning_effort: "high", quality_mode: "performance", left_out: ["adaptive_k"], experts: { kept: 512, of: 512, k: { least: 1, most: 10, mean: 5.42 } }, drafts_offered: 10, drafts_accepted: 6, hit_rate: 0.84 } })]
  log = { days: 7, more: true, groups: [{ kind: "chat", model: "model-k1", state: "completed", count: 230 }, { kind: "decision", model: "base", state: "error", count: 4 }] }
  const router = createMemoryRouter([{ path: "/requests/:id?", element: <RequestsPage /> }], { initialEntries: ["/requests/k1"] })
  render(<TooltipProvider><EngineProvider><RouterProvider router={router} /></EngineProvider></TooltipProvider>)
  await screen.findByText("Show older", undefined, { timeout: 4000 })
  expect((await optionsOf(screen.getByLabelText("Kind of request"))).map((o) => o.text)).toContain("Chats (230)")
  expect(screen.getByText("234 kept, for 7 days")).toBeTruthy()
  for (const text of ["high effort", "slot 3", "60% of the drafts accepted", "84% of the experts found on the cards", "5.4 experts for each word", "performance mode"]) expect(screen.getAllByText(text).length).toBeGreaterThan(0)
  expect(screen.getAllByText(/Not applied: experts for each word/).length).toBeGreaterThan(0)
  expect(screen.getAllByText("Hit the limit").length).toBeGreaterThan(0)
  expect(screen.getByText(/^20 tokens, 0\.50 s$/)).toBeTruthy()
  fireEvent.click(screen.getByText("Show older")); await settle()
  expect(calls).toContain(`GET /api/monitor?limit=100&before=${records[0].started_at}`)
  await pickOption(screen.getByRole("combobox", { name: "Kind of request" }), "decision"); await settle()
  expect(calls.at(-1)).toBe("GET /api/monitor?limit=100&kind=decision")
  await pickOption(screen.getByRole("combobox", { name: "Kind of request" }), ""); await settle()
  expect(router.state.location.search).toBe("")                   // or the next list would begin with it
  cleanup(); records = kept; log = {}
})

it("filters by client in the address; the old rows stay dimmed until the answer, and a late one replaces nothing", async () => {
  const kept = records, who = (id: string, name: string) => ({ id, name, kind: "harness" })
  records = [rec("w1", { kind: "chat", asked: "from codex", who: who("codex", "Codex") }), rec("w2", { kind: "chat", asked: "from pi", who: who("pi", "Pi") })]
  log = { days: 7, more: false, whos: [who("codex", "Codex"), who("pi", "Pi")], groups: [{ kind: "chat", model: "m", state: "completed", who: "codex", count: 7 }, { kind: "chat", model: "m", state: "completed", who: "pi", count: 3 }] }
  const router = createMemoryRouter([{ path: "/requests/:id?", element: <RequestsPage /> }], { initialEntries: ["/requests/w1"] })
  render(<TooltipProvider><EngineProvider><RouterProvider router={router} /></EngineProvider></TooltipProvider>)
  const list = () => screen.getByRole("list", { name: "Requests, newest first" }), press = async (name: RegExp) => { fireEvent.click(screen.getByRole("button", { name })); await settle() }
  await waitFor(() => expect(list().textContent).toContain("from pi"), { timeout: 4000 })
  const go = new Map<string, () => void>()
  hold = (url) => new Promise((done) => go.set(new URL(url, "http://x").searchParams.get("who") ?? "", done))
  await press(/^Codex/)
  expect(router.state.location.search).toBe("?who=codex")
  expect(list().textContent).toContain("from pi")
  expect(list().closest("[aria-busy]")).toBeTruthy()
  await press(/^Pi/)
  await act(async () => { go.get("codex")!() }); await settle()   // too late: the other one is asked now (lib/usePoll.ts: one at a time)
  expect([list().textContent!.includes("from pi"), !!list().closest("[aria-busy]")]).toEqual([true, true])
  await act(async () => { go.get("pi")!() }); await settle()
  expect([list().textContent!.includes("from pi"), list().textContent!.includes("from codex"), !!list().closest("[aria-busy]")]).toEqual([true, false, false])
  expect(screen.getAllByRole("img", { name: "Pi" }).length).toBeGreaterThan(0)
  hold = null
  await press(/^Pi/)
  expect(router.state.location.search).toBe("")
  cleanup(); records = kept; log = {}
})

it("names each client whose sign is not its own, and has those that are not known as one at the end", async () => {
  const kept = records, many = [["codex", "Codex", "harness"], ["crush", "Crush", "harness"], ["curl", "curl", "sdk"], ["console", "Basalt-X", "console"], ["python", "Python", "sdk"], ["name:Kitchen", "Kitchen", "named"]].map(([id, name, kind]) => ({ id, name, kind, ...(kind === "sdk" ? { other: true } : {}) }))
  records = [rec("m1", { kind: "chat", who: many[2] })]
  log = { days: 7, more: false, whos: many, groups: many.map((w, i) => ({ kind: "chat", model: "m", state: "completed", who: w.id, count: 70 - i })) }
  const router = createMemoryRouter([{ path: "/requests/:id?", element: <RequestsPage /> }], { initialEntries: ["/requests/m1"] })
  render(<TooltipProvider><EngineProvider><RouterProvider router={router} /></EngineProvider></TooltipProvider>)
  const group = await screen.findByRole("group", { name: "Client" }, { timeout: 4000 }), seen = () => [...group.querySelectorAll("button")].map((b) => [...b.children].filter((c) => !c.className.includes("sr-only")).map((c) => c.textContent).join(" ").trim())
  await waitFor(() => expect(seen()).toEqual(["70", "Crush 69", "Basalt-X 67", "Kitchen 65", "Other 134"]), { timeout: 4000 })
  expect(within(screen.getByRole("list", { name: "Requests, newest first" })).getByRole("img", { name: "curl" })).toBeTruthy()      // the row says what is known
  fireEvent.click(screen.getByRole("button", { name: /^Other/ })); await settle()
  expect(router.state.location.search).toBe("?who=other")
  expect(calls.some((c) => c.includes("who=other"))).toBe(true)
  expect(screen.getByRole("button", { name: /^All/ }).textContent).toContain("134")
  await act(async () => { await router.navigate("/requests/m1?who=python") }); await settle()      // an older link: by itself, as asked
  await waitFor(() => expect(seen()).toContain("Python 66"), { timeout: 4000 })
  expect(seen().at(-1)).toBe("Other 68")
  cleanup(); records = kept; log = {}
})

it("names a client that says only its library, and takes the name back", async () => {
  const kept = records, python = { id: "python", name: "Python", kind: "sdk", version: "3.11" }, from = { key: "0".repeat(24), place: "an address that ends in .57" }
  records = [rec("n1", { kind: "chat", who: python, from }), rec("n2", { kind: "chat", who: { id: "pi", name: "Pi", kind: "harness" } })]
  const router = createMemoryRouter([{ path: "/requests/:id?", element: <RequestsPage /> }], { initialEntries: ["/requests/n1"] })
  render(<TooltipProvider><EngineProvider><RouterProvider router={router} /></EngineProvider></TooltipProvider>)
  expect((await screen.findByText(/^Python 3.11, from an address that ends in .57/, undefined, { timeout: 4000 })).textContent).toContain("Name this client")
  fireEvent.click(screen.getByRole("button", { name: "Name this client" })); await settle()
  await pickOption(screen.getByRole("combobox", { name: "Client" }), "open-webui"); await settle()
  fireEvent.click(screen.getByRole("button", { name: "Save" })); await settle()
  expect(named).toEqual([{ key: from.key, client: "open-webui" }])
  records = [{ ...records[0], who: { id: "name:Kitchen", name: "Kitchen", kind: "named", how: "hand" } } as never, records[1]]
  await act(async () => { await router.navigate("/requests/n2") }); await settle()
  expect(screen.queryByRole("button", { name: /this client|the name/ })).toBeNull()      // it said who it is
  await act(async () => { await router.navigate("/requests/n1") })
  fireEvent.click(await screen.findByRole("button", { name: "Change the name" }, { timeout: 4000 })); await settle()
  expect((screen.getByRole("textbox", { name: "Name" }) as HTMLInputElement).value).toBe("Kitchen")
  fireEvent.click(screen.getByRole("button", { name: "Take the name back" })); await settle()
  expect(named.at(-1)).toEqual({ key: from.key, client: null })
  expect(screen.queryByRole("dialog")).toBeNull()
  cleanup(); records = kept
})

it("is as it was left when one comes back: its filter and the opened request, but the newest again if that had opened by itself", async () => {
  const kept = records
  records = [rec("b1"), rec("b2"), rec("b3")]
  const router = createMemoryRouter([{ path: "/requests/:id?", element: <RequestsPage /> }, { path: "/else", element: <p>elsewhere</p> }], { initialEntries: ["/else"] })
  render(<TooltipProvider><EngineProvider><RouterProvider router={router} /></EngineProvider></TooltipProvider>)
  const go = async (to: string) => { await act(async () => { await router.navigate(to) }); await settle() }, at = () => router.state.location.pathname + router.state.location.search
  await go("/requests/b2?show=failed"); await go("/else"); await go("/requests")
  expect(at()).toBe("/requests/b2?show=failed")
  fireEvent.click(await screen.findByText("Show all requests", undefined, { timeout: 4000 })); await settle()
  await waitFor(() => expect(screen.getByRole("list", { name: "Requests, newest first" }).textContent).toContain("model-b1"), { timeout: 4000 })
  await go("/else"); await go("/requests")
  expect(at()).toBe("/requests/b2")
  await go("/requests"); await go("/else")                         // the bare address, once there: the newest opens
  records = [rec("b0"), ...records]
  await go("/requests")
  await waitFor(() => expect(screen.getByRole("list", { name: "Requests, newest first" }).textContent).toContain("model-b0"), { timeout: 4000 })
  expect(at()).toMatch(/^\/requests\/b[01]$/)
  cleanup(); records = kept
})

it("says which template led the thinking, with the tokens of each phase", async () => {
  const kept = records, led = { name: "fix-bug", phases: [{ text: "Symptom:", budget: 70, tokens: 83 }, { text: "The fix:", budget: 300, tokens: 210 }], inserts: 1, defers: 2, self: 0, capped: false, thinking_tokens: 293, answer_tokens: 40 }
  records = [rec("t1", { reasoning: "so it is", engine: { thinking_template: led } })]
  const router = createMemoryRouter([{ path: "/requests/:id?", element: <RequestsPage /> }], { initialEntries: ["/requests/t1"] })
  render(<TooltipProvider><EngineProvider><RouterProvider router={router} /></EngineProvider></TooltipProvider>)
  await settle(); await settle()
  // in the list, in the summary and over the thinking
  await waitFor(() => expect(screen.getAllByText("fix-bug")).toHaveLength(3), { timeout: 4000 })
  expect(screen.getAllByRole("link", { name: "fix-bug" }).map((a) => a.getAttribute("href"))).toEqual(["/thinking/fix-bug", "/thinking/fix-bug"])
  expect(screen.getByText("1 heading put in, put off twice")).toBeTruthy()
  expect(screen.getByText("83").parentElement!.textContent).toBe("83 of 70")
  records = kept
})

it("says which template was picked by itself and how sure that was, or why none was", async () => {
  const kept = records, led = { phases: [{ text: "Symptom:", budget: 70, tokens: 83 }], inserts: 0, defers: 0, self: 0, capped: false, thinking_tokens: 83, answer_tokens: 40 }
  const picked = { from: ["fix-bug", "chat"], name: "fix-bug", p: 0.873, probabilities: { "fix-bug": 0.873, chat: 0.1, free: 0.027 }, ms: 481.4, model: "base", why: null }
  records = [rec("p1", { reasoning: "so it is", engine: { thinking_template: { ...led, name: "fix-bug", picked } } }),
    rec("p2", { reasoning: "so it is", engine: { thinking_template: { ...led, name: null, phases: [], picked: { ...picked, name: null, p: 0.5, why: "unsure" } } } })]
  const at = async (id: string) => {
    const router = createMemoryRouter([{ path: "/requests/:id?", element: <RequestsPage /> }], { initialEntries: [`/requests/${id}`] })
    render(<TooltipProvider><EngineProvider><RouterProvider router={router} /></EngineProvider></TooltipProvider>)
    await settle(); await settle()
  }
  await at("p1")
  expect(await screen.findByText("picked by itself, 87% sure", undefined, { timeout: 4000 })).toBeTruthy()
  expect(screen.getByText("no template picked")).toBeTruthy()
  expect(screen.getAllByRole("link", { name: "fix-bug" })[1]!.parentElement!.textContent).toBe("Picked by itself: the template fix-bug")
  expect(screen.getByText("the decision took 481 ms, by base")).toBeTruthy()
  cleanup()
  await at("p2")
  expect(await screen.findByText("Picked none: not sure enough, the likeliest had 0.50", undefined, { timeout: 4000 })).toBeTruthy()
  expect(screen.getByText("No template").parentElement!.textContent).toBe("No template0.03")
  cleanup(); records = kept
})

it("says which thinking mode ran when it was chosen here", async () => {
  const kept = records
  records = [rec("m1", { engine: { thinking_mode: { mode: "xhigh", asked: null, auto: "model", why: null, steps: [{ mode: "medium", at: 0 }, { mode: "xhigh", at: 148 }] } } }), rec("m2", { engine: { thinking_mode: { mode: "xhigh", asked: null, auto: "decision", why: null, p: 0.82 } } })]
  render(<TooltipProvider><EngineProvider><RouterProvider router={createMemoryRouter([{ path: "/requests/:id?", element: <RequestsPage /> }], { initialEntries: ["/requests/m1"] })} /></EngineProvider></TooltipProvider>)
  await waitFor(() => expect(screen.getAllByText("auto: medium, then xhigh")).toHaveLength(2), { timeout: 4000 })
  expect(screen.getByText("the model changed it after 148 tokens")).toBeTruthy()
  expect(screen.getByText("auto: xhigh")).toBeTruthy()
  cleanup(); records = kept
})

it("says of a running request which template leads it and the phase it is in, from its slot", async () => {
  const kept = records, started = Date.now() / 1000 - 5
  const led = { name: "dev-build", phases: [{ text: "Goal:", budget: 70, tokens: 83 }, { text: "Plan:", budget: 300, tokens: 21 }], inserts: 1, defers: 0, self: 0, capped: false, thinking_tokens: 104, answer_tokens: 0, pending: false, phase: 1 }
  const run = (id: string) => rec(id, { state: "generating", wallclock_s: null, started_at: started, output: "", reasoning: "so it is" })
  const slot = (id: string, thinking_template: unknown) => ({ id: 0, state: "decoding", is_processing: true, model: `model-${id}`, path: "/v1/chat/completions", started, generated: 104, thinking_template })
  records = [run("a"), run("b"), run("c")]
  frame = { engine: { model: "base" }, live: {}, requests: [], totals: { requests: 3 }, slots: [slot("a", led), slot("b", { ...led, name: null, phases: [], pending: true, phase: null }), slot("c", null)] }
  const router = createMemoryRouter([{ path: "/requests/:id?", element: <RequestsPage /> }], { initialEntries: ["/requests/a"] })
  render(<TooltipProvider><EngineProvider><RouterProvider router={router} /></EngineProvider></TooltipProvider>)
  expect(await screen.findByText("dev-build, 2 of 2", undefined, { timeout: 4000 })).toBeTruthy()
  expect(screen.getByText("picking a template")).toBeTruthy()
  // rows of the list before may still be on their way out
  await waitFor(() => expect(screen.getAllByText("Thinking template:", { exact: false })).toHaveLength(2))
  expect(await screen.findByText("phase 2 of 2, Plan")).toBeTruthy()
  expect(screen.getAllByRole("link", { name: "dev-build" })).toHaveLength(2)
  cleanup(); records = kept; frame = null
})

it("shows what the model looked up in its knowledge as questions and passages, not as text of its thinking", async () => {
  const kept = records
  records = [rec("k1", { reasoning: "I should look.\n\n**📚 Knowledge** · 1 passage · 24 ms\nSearched “stop on a change” in GDB manual\n1. [Set Watchpoints](https://doc.example/w) · GDB manual · 2026-12-24\n   > You can use a watchpoint…\n\nNow I know." })]
  render(<TooltipProvider><EngineProvider><RouterProvider router={createMemoryRouter([{ path: "/requests/:id?", element: <RequestsPage /> }], { initialEntries: ["/requests/k1"] })} /></EngineProvider></TooltipProvider>)
  expect(await screen.findByText("Looked up “stop on a change” in GDB manual: 1 passage", undefined, { timeout: 4000 })).toBeTruthy()
  expect(screen.getByRole("link", { name: "Set Watchpoints" }).getAttribute("href")).toBe("https://doc.example/w")
  expect(screen.queryByText(/📚/)).toBeNull()
  cleanup(); records = kept
})
