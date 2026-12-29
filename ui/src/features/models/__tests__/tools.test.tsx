/** The Tools section of the alias form: only differences from the default are sent, and an older server gets none. */
import { act, cleanup, fireEvent, render, screen, waitFor } from "@testing-library/react"
import { createMemoryRouter, RouterProvider } from "react-router"
import { afterEach, beforeEach, expect, test } from "bun:test"

import { EngineProvider } from "@/app/engine"
import { TooltipProvider } from "@/components/ui/tooltip"
import { toolsServer } from "../../../../dev/tools-server"
import { pickOption } from "@/test-select"
import ModelsPage from "../index"

const real = globalThis.fetch
let sent: any[], older: boolean, notes: boolean
const row = (name: string, over: object = {}) => ({ name, adapters: [], weights: {}, display: "", purpose: "", about: "", instructions: "", skills: [], status: "live", looped: false, routing_mode: "explicit", served: true, protected: null, ...(older ? {} : { tools: {} }), ...over })
beforeEach(() => {
  sent = []; older = false; notes = false
  const server = toolsServer()
  globalThis.fetch = (async (path: string, init: RequestInit = {}) => {
    const body = init.body ? JSON.parse(String(init.body)) : {}, json = (o: unknown, status = 200) => new Response(JSON.stringify(o), { status })
    if (path === "/v1/lora/aliases/validate") return json({ errors: [], warnings: [] })
    if (init.method === "POST" && path.startsWith("/v1/lora/aliases/")) { sent.push(body); return json({ alias: row("m-trader", body) }) }
    if (path === "/v1/lora/aliases") return json({ base: "m-base", r_cap: 64, arena: [], aliases: [row("m-base", { protected: "a base alias", ...(older ? {} : { tools: { internal_python: false } }) }), row("m-trader", older ? {} : { tools: { internal_price: true } })] })
    if (path === "/v1/lora") return json({ adapters: [], operation: null, engine_up: true, checked_at: null })
    if (path.startsWith("/v1/tools") && !older) { const got = server.answer("GET", path).body as any; if (notes) for (const t of got.tools) if (t.name === "notes") t.available = true; return json(got) }
    return path === "/v1/skills" ? json({ skills: [] }) : json({}, 404)
  }) as typeof fetch
})
afterEach(() => { cleanup(); globalThis.fetch = real })

const open = (name: string) => render(<TooltipProvider><EngineProvider><RouterProvider router={createMemoryRouter([{ path: "/models/:section?/:name?", element: <ModelsPage /> }], { initialEntries: [`/models/aliases/${name}`] })} /></EngineProvider></TooltipProvider>)
const click = async (el: Element) => { await act(async () => { fireEvent.click(el) }) }
/** Opens a part of the form. */
const part = async (name: string) => click(await screen.findByRole("tab", { name: new RegExp(`^${name}`) }))
const on = (name: string) => screen.getByRole("switch", { name }).getAttribute("aria-checked")
const save = () => screen.getByRole("button", { name: "Save alias" }) as HTMLButtonElement

test("shows the default and what this alias changed, and sends only the differences", async () => {
  open("m-trader")
  await part("Tools")
  await screen.findByRole("switch", { name: "Price history" })
  expect([on("Price history"), on("Python"), on("Ask the advisor"), on("Slug")]).toEqual(["true", "true", "false", "false"])
  expect(screen.getAllByText("Changed here")).toHaveLength(1)
  expect(screen.getAllByText(/outside your network/)).toHaveLength(3)
  await click(screen.getByRole("switch", { name: "Python" }))
  await click(screen.getByRole("button", { name: "Price history: back to default, off" }))
  expect([on("Price history"), on("Python")]).toEqual(["false", "false"])
  await click(save())
  await waitFor(() => expect(sent).toHaveLength(1))
  expect(sent[0].tools).toEqual({ internal_python: false })
})

test("a switch turned there and back is no change; all go back with one button", async () => {
  open("m-trader")
  await part("Tools")
  const python = await screen.findByRole("switch", { name: "Python" })
  await click(python); expect(save().disabled).toBe(false)
  await click(python); expect(save().disabled).toBe(true)
  await click(screen.getByRole("button", { name: "All back to default" }))
  await click(save())
  await waitFor(() => expect(sent[0]?.tools).toEqual({}))
})

test("how many calls one reply may make: 16 unless the alias says otherwise, and only another number is sent", async () => {
  open("m-trader")
  await part("Tools")
  const most = await screen.findByLabelText("Most tool calls in one reply")
  expect(most.textContent).toContain("16")
  await pickOption(most, "64")
  await click(save())
  await waitFor(() => expect(sent[0]?.defaults).toEqual({ max_tool_calls: 64 }))
  await pickOption(screen.getByLabelText("Most tool calls in one reply"), "16")
  await click(save())
  await waitFor(() => expect(sent[1]?.defaults).toEqual({}))
})

test("a tool that is not available cannot be switched, and says why", async () => {
  open("m-trader")
  await part("Tools")
  const notes = await screen.findByRole("switch", { name: "Notes" }) as HTMLButtonElement
  expect([notes.disabled, on("Notes")]).toEqual([true, "false"])
  expect(screen.getByText("Not available: Notes are off on this server.")).toBeTruthy()
})

test("the notes have one switch, shown in two places", async () => {
  notes = true
  open("m-trader")
  await part("Tools")
  const tool = await screen.findByRole("switch", { name: "Notes" })
  await waitFor(() => expect((tool as HTMLButtonElement).disabled).toBe(false))
  await click(tool)
  expect(on("Notes")).toBe("false")
  await part("Notes")
  expect(on("Uses the notes")).toBe("false")
  await click(screen.getByRole("switch", { name: "Uses the notes" }))
  expect([on("Uses the notes"), save().disabled]).toEqual(["true", true])
  await part("Tools")
  expect(on("Notes")).toBe("true")
  await part("Notes")
  await click(screen.getByRole("switch", { name: "Uses the notes" }))
  await click(save())
  await waitFor(() => expect(sent).toHaveLength(1))
  expect([sent[0].notes, sent[0].tools]).toEqual([false, { internal_price: true, notes: false }])
})

test("a tab says what changed in it, and arrow keys go through them", async () => {
  open("m-trader")
  fireEvent.change(await screen.findByLabelText("Purpose"), { target: { value: "New" } })
  expect(screen.getByRole("tab", { name: "General changed" }).getAttribute("aria-selected")).toBe("true")
  await act(async () => { fireEvent.keyDown(screen.getByRole("tablist"), { key: "End" }) })
  expect(screen.getByRole("tab", { name: /^Tools/ }).getAttribute("aria-selected")).toBe("true")
  await act(async () => { fireEvent.keyDown(screen.getByRole("tablist"), { key: "ArrowRight" }) })
  expect((screen.getByLabelText("Purpose") as HTMLTextAreaElement).value).toBe("New")
})

test("a protected alias shows its differences", async () => {
  open("m-base")
  await screen.findByText("Python off")
})

test("a server without tools shows no section and gets no field", async () => {
  older = true
  open("m-trader")
  fireEvent.change(await screen.findByLabelText("Purpose"), { target: { value: "New" } })
  await waitFor(() => expect(screen.queryByRole("tab", { name: /^Tools/ })).toBeNull())
  await click(save())
  await waitFor(() => expect(sent).toHaveLength(1))
  expect(sent[0]).not.toHaveProperty("tools")
})

test("an alias gets notes of its own by a name, and an older server is not asked for it", async () => {
  const served = globalThis.fetch
  globalThis.fetch = (async (path: string, init: RequestInit = {}) => {
    const r = await served(path, init)
    if (path !== "/v1/lora/aliases") return r
    const d = await r.json() as any
    return new Response(JSON.stringify({ ...d, aliases: d.aliases.map((a: any) => ({ ...a, note_space: a.name === "m-base" ? "law" : "" })) }))
  }) as typeof fetch
  open("m-trader")
  await part("Notes")
  const field = await screen.findByLabelText("Notes of its own") as HTMLInputElement
  expect(field.value).toBe("")
  await act(async () => { fireEvent.change(field, { target: { value: "Trading " } }) })
  await click(save())
  await waitFor(() => expect(sent[0]?.note_space).toBe("trading"))
  cleanup(); globalThis.fetch = served
  open("m-trader")
  await part("Notes")
  await screen.findByRole("switch", { name: "Uses the notes" })
  expect(screen.queryByLabelText("Notes of its own")).toBeNull()
})
