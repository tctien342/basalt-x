import { act, cleanup, fireEvent, render, screen, waitFor, within } from "@testing-library/react"
import { createMemoryRouter, RouterProvider } from "react-router"
import { afterEach, beforeEach, expect, test } from "bun:test"

import { EngineProvider } from "@/app/engine"
import { TooltipProvider } from "@/components/ui/tooltip"
import ModelsPage from "@/features/models"
import { reply, thinkServer } from "../../../../dev/think-server"
import { optionsOf, pickOption, togglePicks } from "../../../test-select"
import { keepDraft, unsavedOf } from "../drafts"
import { clearRuns } from "../runs"
import ThinkingPage from ".."

const real = globalThis.fetch
let server: ReturnType<typeof thinkServer>, sent: { method: string; path: string; body: any }[], older: boolean, aliases: any[], hang: boolean
const alias = (name: string, defaults: object = {}, over: object = {}) => ({ name, adapters: [], weights: {}, display: "", purpose: "", about: "", instructions: "", skills: [], status: "live", looped: false, routing_mode: "explicit", served: true, protected: null, defaults, ...over })
beforeEach(() => {
  server = thinkServer(); sent = []; older = false; hang = false; aliases = [alias("m-base", {}, { protected: "a base alias" }), alias("m-coder", { thinking_template: "fix-bug", temperature: 0.6 }), alias("m-writer")]
  globalThis.fetch = (async (path: string, init: RequestInit = {}) => {
    const body = init.body ? JSON.parse(String(init.body)) : {}, method = init.method ?? "GET", json = (o: unknown, status = 200) => new Response(JSON.stringify(o), { status })
    if (path === "/api/state/stream") return new Promise(() => {})
    if (method !== "GET" && path !== "/v1/lora/aliases/validate") sent.push({ method, path, body })
    if (path.startsWith("/v1/thinking")) { if (older) return json({}, 404); const got = server.answer(method, path, body); return json(got.body, got.status) }
    if (path === "/v1/models") return json({ data: [{ id: "m-base", reasoning: { supported_efforts: ["max", "low", "none"], default_effort: "max" } }, { id: "m-coder" }] })
    if (path === "/v1/lora/aliases") return json({ base: "m-base", aliases })
    if (path === "/v1/lora/aliases/validate") return json({ errors: [], warnings: [] })
    if (path === "/v1/lora") return json({ adapters: [], operation: null, engine_up: true, checked_at: null })
    if (path === "/v1/skills") return json({ skills: [] })
    if (method === "POST" && path.startsWith("/v1/lora/aliases/")) { const a = aliases.find((x) => path.endsWith(x.name)); Object.assign(a, body); server.use(a.name, a.defaults.thinking_template); return json({ alias: a }) }
    if (path === "/v1/chat/completions") return new Response(new ReadableStream({ start(c) {
      const all = reply(body.thinking_template === "free" ? null : body.thinking_template), some = hang ? all.slice(0, 30) : all
      init.signal?.addEventListener("abort", () => { try { c.error(new DOMException("x", "AbortError")) } catch { /* over */ } })
      c.enqueue(new TextEncoder().encode(some.map((x) => `data: ${JSON.stringify(x)}\n\n`).join("")))
      if (!hang) c.close()
    } }) as never)
    return json({}, 404)
  }) as typeof fetch
})
afterEach(async () => { await act(async () => clearRuns()); cleanup(); for (const n of ["new", "fix-bug", "chat"]) keepDraft(n, null); globalThis.fetch = real })

function open(at: string) {
  const router = createMemoryRouter([{ path: "/thinking/:name?", element: <ThinkingPage /> }, { path: "/models/:section?/:name?", element: <ModelsPage /> }], { initialEntries: [at] })
  render(<TooltipProvider><EngineProvider><RouterProvider router={router} /></EngineProvider></TooltipProvider>)
  return router
}
const click = async (el: Element) => { await act(async () => { fireEvent.click(el) }) }
const type = async (el: Element, value: string) => { await act(async () => { fireEvent.change(el, { target: { value } }) }) }
const button = (name: string | RegExp) => screen.getByRole("button", { name }) as HTMLButtonElement
const writes = () => sent.filter((s) => s.path !== "/v1/chat/completions")

test("a server without the feature: the page says so", async () => {
  older = true
  open("/thinking")
  expect(await screen.findByText("This server has no thinking templates")).toBeTruthy()
})

test("a change is kept when one leaves, a border moves by keyboard, and a save sends the whole template", async () => {
  const router = open("/thinking/fix-bug")
  fireEvent.keyDown(await screen.findByRole("slider", { name: /^Border between Symptom/ }), { key: "PageUp" })
  await type(await screen.findByRole("textbox", { name: "Heading 3" }), "Now the least change:")
  await act(async () => { await router.navigate("/thinking") })
  expect(await screen.findByText("Unsaved changes")).toBeTruthy()
  await act(async () => { await router.navigate("/thinking/fix-bug") })
  await click(await screen.findByRole("button", { name: "Save template" }))
  await waitFor(() => expect(writes()).toHaveLength(1))
  expect(writes()[0]).toMatchObject({ method: "PUT", path: "/v1/thinking/templates/fix-bug", body: { target_tokens: 700, max_defers: 3 } })
  expect(writes()[0].body.phases.map((p: any) => [p.text, p.share])).toEqual([["Symptom:", 0.15], ["Now the likely cause and the evidence for it:", 0.4], ["Now the least change:", 0.3], ["How to verify it:", 0.15]])
  await waitFor(() => expect(unsavedOf("fix-bug")).toBeUndefined())
})

test("what the server refuses is said at its place, and the draft stays", async () => {
  open("/thinking/chat")
  const field = await screen.findByRole("textbox", { name: "Heading 2" })
  await type(field, "wrong one")
  await click(button("Save template"))
  await waitFor(() => expect(field.getAttribute("aria-invalid")).toBe("true"))
  expect(unsavedOf("chat")?.draft.phases[1].text).toBe("wrong one")
})

test("a new template is named after its title, saved, and offered to the aliases", async () => {
  const router = open("/thinking/new")
  await click(await screen.findByRole("button", { name: "Create template" }))
  expect(await screen.findByText("Give it a title: the lists show it.")).toBeTruthy()
  expect(writes()).toHaveLength(0)
  await type(screen.getByRole("textbox", { name: "Title" }), "Chat")
  expect((screen.getByRole("textbox", { name: "Name" }) as HTMLInputElement).value).toBe("chat-2")
  await click(button("Create template"))
  await waitFor(() => expect(router.state.location.pathname).toBe("/thinking/chat-2"))
  await click(await screen.findByRole("switch", { name: "Chat for m-coder" }))
  await waitFor(() => expect(writes()).toHaveLength(2))
  expect(writes()[1]).toMatchObject({ path: "/v1/lora/aliases/m-coder", body: { defaults: { temperature: 0.6, thinking_template: "chat-2" } } })
  expect(screen.queryByRole("switch", { name: "Chat for m-base" })).toBeNull()
})

test("one in use is taken from its aliases before it is deleted, one that is not goes at once and can come back", async () => {
  const router = open("/thinking/fix-bug")
  await click(await screen.findByRole("button", { name: "Delete template" }))
  const dialog = await screen.findByRole("dialog")
  expect(dialog.textContent).toContain("m-coder")
  await click(within(dialog).getByRole("button", { name: "Take it from it and delete" }))
  await waitFor(() => expect(writes().map((s) => s.method)).toEqual(["POST", "DELETE"]))
  expect(writes()[0].body).toEqual({ defaults: { temperature: 0.6 } })
  await waitFor(() => expect(router.state.location.pathname).toBe("/thinking"))
  expect(server.rows.map((r) => r.name)).toEqual(["agent-step", "chat"])
})

test("a run asks without a template and with the unsaved draft, compares, and keeps the run", async () => {
  open("/thinking/fix-bug")
  await type(await screen.findByRole("textbox", { name: "Heading 1" }), "What is seen:")
  await waitFor(() => expect(button("Run both").disabled).toBe(false))
  await click(button("Run both"))
  await waitFor(() => expect(sent).toHaveLength(2))
  expect(sent.map((s) => s.body.thinking_template?.phases?.[0].text ?? s.body.thinking_template)).toEqual(["free", "What is seen:"])
  expect(sent[1].body).toMatchObject({ model: "m-coder", stream: true })
  await screen.findByText("One run, so take it as a hint")
  await waitFor(() => expect(screen.getByRole("row", { name: /^Thinking/ }).textContent).toContain("−"))
  expect(screen.getByText("Runs of this session")).toBeTruthy()
  // another draft since: the run's own can come back
  await type(screen.getByRole("textbox", { name: "Heading 1" }), "Other:")
  await click(await screen.findByRole("button", { name: "Put its template back" }))
  expect((screen.getByRole("textbox", { name: "Heading 1" }) as HTMLInputElement).value).toBe("What is seen:")
})

test("several runs go one after another and take turns, and Stop ends them", async () => {
  open("/thinking/fix-bug")
  await waitFor(() => expect(button("Run both").disabled).toBe(false))
  await click(within(screen.getByRole("group", { name: "Runs a side" })).getByRole("button", { name: "2" }))
  await click(button("Run both"))
  await screen.findByText("Medians of 2 of 2 runs a side")
  await waitFor(() => expect(sent.map((s) => (s.body.thinking_template === "free" ? "plain" : "led"))).toEqual(["plain", "led", "led", "plain"]))
  hang = true
  await waitFor(() => expect(button("Run both").disabled).toBe(false))
  await click(button("Run both"))
  await waitFor(() => expect(sent).toHaveLength(5))
  await click(button("Stop"))
  await screen.findByRole("button", { name: "Run both" })
  expect(sent).toHaveLength(5)
})

test("the first phase is said to be only named, and a reply without text for 2 s says that it still writes", async () => {
  hang = true
  open("/thinking/fix-bug")
  await waitFor(() => expect(button("Run both").disabled).toBe(false))
  expect(screen.getAllByText(/Only a name: the model begins in its own words/)).toHaveLength(1)          // the preview
  await click(within(screen.getByRole("group", { name: "Runs a side" })).getByRole("button", { name: "1" }))
  await click(button("Run both"))
  await waitFor(() => expect(screen.getAllByText(/Only a name: the model begins in its own words/)).toHaveLength(2))
  expect(screen.queryByText(/^Still writing/)).toBeNull()
  await waitFor(() => expect(screen.getAllByText(/^Still writing, most likely a tool call: no text for \d+ s$/).length).toBeGreaterThan(0), { timeout: 4000 })
  await click(button("Stop"))
  await waitFor(() => expect(screen.queryByText(/^Still writing/)).toBeNull())
})

test("the alias form has the template, None by default, and keeps the other defaults", async () => {
  open("/models/aliases/m-writer")
  await click(await screen.findByRole("tab", { name: /^Model/ }))
  const select = await screen.findByRole("combobox", { name: "Thinking template" })
  expect(select.textContent).toBe("None")
  expect((await optionsOf(select)).map((o) => o.value)).toEqual(["", "fix-bug", "agent-step", "chat"])
  await togglePicks(select, ["agent-step"])
  await waitFor(() => expect(button("Save alias").disabled).toBe(false))
  await click(button("Save alias"))
  await waitFor(() => expect(writes()[0]?.body.defaults).toEqual({ thinking_template: "agent-step" }))
})

test("the alias form takes several templates, and says that the engine picks one", async () => {
  aliases.push(alias("m-all", { thinking_template: ["fix-bug", "gone"], temperature: 0.6 }))
  open("/models/aliases/m-all")
  await click(await screen.findByRole("tab", { name: /^Model/ }))
  const select = await screen.findByRole("combobox", { name: "Thinking template" })
  expect(select.textContent).toBe("2: Fix a bug, gone")
  expect(screen.getByText(/^“gone” is not there any more/)).toBeTruthy()
  expect(screen.getByText(/^The engine picks one for each message, or none\./)).toBeTruthy()
  await togglePicks(select, ["gone", "chat"])
  expect(select.textContent).toBe("2: Fix a bug, Chat")
  await click(button("Save alias"))
  await waitFor(() => expect(writes()[0]?.body.defaults).toEqual({ thinking_template: ["fix-bug", "chat"], temperature: 0.6 }))
})

test("an alias with a list gets a template added or taken away, one with a single one gets it replaced", async () => {
  aliases.push(alias("m-all", { thinking_template: ["fix-bug", "agent-step"] }))
  server.use("m-all", ["fix-bug", "agent-step"])
  open("/thinking/chat")
  expect(await screen.findByText("picks one for each message from Fix a bug, One step of an agent")).toBeTruthy()
  await click(screen.getByRole("switch", { name: "Chat for m-all" }))
  await waitFor(() => expect(writes()).toHaveLength(1))
  await waitFor(() => expect(screen.getByText("picks one for each message, also from Fix a bug, One step of an agent")).toBeTruthy())
  await click(screen.getByRole("switch", { name: "Chat for m-coder" }))
  await waitFor(() => expect(writes()).toHaveLength(2))
  await waitFor(() => expect((screen.getByRole("switch", { name: "Chat for m-all" }) as HTMLButtonElement).disabled).toBe(false))
  await click(screen.getByRole("switch", { name: "Chat for m-all" }))
  await waitFor(() => expect(writes()).toHaveLength(3))
  expect(writes().map((w) => w.body.defaults.thinking_template)).toEqual([["fix-bug", "agent-step", "chat"], "chat", ["fix-bug", "agent-step"]])
})

test("deleting one that a list has leaves the others in the list", async () => {
  aliases.push(alias("m-all", { thinking_template: ["chat", "agent-step"] }))
  server.use("m-all", ["chat", "agent-step"])
  open("/thinking/chat")
  await click(await screen.findByRole("button", { name: "Delete template" }))
  await click(within(await screen.findByRole("dialog")).getByRole("button", { name: "Take it from it and delete" }))
  await waitFor(() => expect(writes().map((s) => s.method)).toEqual(["POST", "DELETE"]))
  expect(writes()[0].body).toEqual({ defaults: { thinking_template: "agent-step" } })
})

test("which one would be picked: from chosen templates or an alias's list, with the odds, or none and why", async () => {
  aliases.push(alias("m-all", { thinking_template: ["fix-bug", "chat"] }))
  server.use("m-all", ["fix-bug", "chat"])
  open("/thinking")
  await type(await screen.findByRole("textbox", { name: "A message" }), " There is a bug ")
  const from = await screen.findByRole("combobox", { name: "Templates" })
  await togglePicks(from, ["agent-step", "chat"])
  expect(button("Ask").disabled).toBe(true)
  await togglePicks(from, ["agent-step"])
  await click(button("Ask"))
  expect((await screen.findByText(/would lead the thinking/)).textContent).toBe("Fix a bug would lead the thinking.")
  expect(screen.getByText(/One is taken from 0\.60 on, the decision took 480 ms/)).toBeTruthy()
  await pickOption(screen.getByRole("combobox", { name: "Pick from" }), "m-all")
  await type(screen.getByRole("textbox", { name: "A message" }), "Hm")
  await click(button("Ask"))
  expect((await screen.findByText(/^: not sure enough/)).textContent).toBe("No template: not sure enough, the likeliest had 0.41.")
  expect(writes().map((s) => s.body)).toEqual([{ message: "There is a bug", templates: ["fix-bug", "agent-step"] }, { message: "Hm", alias: "m-all" }])
})
