/** The Knowledge tab of an alias: two uses a set, saved together, though the packs are kept by the engine. */
import { act, cleanup, fireEvent, render, screen, waitFor } from "@testing-library/react"
import { createMemoryRouter, RouterProvider } from "react-router"
import { afterEach, beforeEach, expect, test } from "bun:test"

import { EngineProvider } from "@/app/engine"
import { TooltipProvider } from "@/components/ui/tooltip"
import ModelsPage from "../index"

const real = globalThis.fetch
let sent: { path: string; body: any }[], older: boolean, refuse: boolean, placed: object[]
const row = (name: string, over: object = {}) => ({ name, adapters: [], weights: {}, display: "", purpose: "", about: "", instructions: "", skills: [], status: "live", looped: false, routing_mode: "explicit", served: true, protected: null, ...(older ? {} : { knowledge: ["gdb"] }), ...over })
const source = (id: string, over: object = {}) => ({ id, name: id.toUpperCase(), kind: "link", state: "idle", pages: 3, index: { state: "ready", passages: 9, vectors: 9, at: 1, error: null }, trainable: true, looked_up_by: [], ...over })
beforeEach(() => {
  sent = []; older = false; refuse = false; placed = [{ id: "gdb-pack", on: false }, { id: "yara-pack", on: true }]
  globalThis.fetch = (async (path: string, init: RequestInit = {}) => {
    const body = init.body ? JSON.parse(String(init.body)) : {}, json = (o: unknown, status = 200) => new Response(JSON.stringify(o), { status })
    if (path === "/v1/lora/aliases/validate") return json({ errors: [], warnings: [] })
    if (init.method === "POST") {
      sent.push({ path, body })
      if (path.startsWith("/v1/ple")) return refuse ? json({ error: { message: "the engine is busy" } }, 503) : json({})
      return json({ alias: row("m-coder", body) })
    }
    if (path === "/v1/lora/aliases") return json({ base: "m-base", r_cap: 64, arena: [], aliases: [row("m-coder")] })
    if (path === "/v1/lora") return json({ adapters: [], operation: null, engine_up: true, checked_at: null })
    if (path === "/v1/knowledge") return json({ available: true, sources: [source("gdb"), source("yara"), source("ours", { trainable: false })] })
    if (path === "/v1/ple/packs") return json({ aliases: { "m-coder": placed }, packs: {
      "gdb-pack": { name: "GDB pack", status: "live", version: 1, digest: "a", rows: 5, bytes: 9, origin: { type: "trained", source: "gdb" } },
      "yara-pack": { name: "YARA pack", status: "live", version: 1, digest: "b", rows: 5, bytes: 9, origin: { type: "trained", source: "yara" } },
      far: { name: "From far", status: "live", version: 1, digest: "c", rows: 5, bytes: 9, origin: { type: "hf" } } } })
    return path === "/v1/skills" ? json({ skills: [] }) : json({}, 404)
  }) as typeof fetch
})
afterEach(() => { cleanup(); globalThis.fetch = real })

const open = (at = "m-coder?part=knowledge") => render(<TooltipProvider><EngineProvider><RouterProvider router={createMemoryRouter([{ path: "/models/:section?/:name?", element: <ModelsPage /> }], { initialEntries: [`/models/aliases/${at}`] })} /></EngineProvider></TooltipProvider>)
const click = async (el: Element) => { await act(async () => { fireEvent.click(el) }) }
const turn = (name: string) => screen.getByRole("switch", { name })
const save = () => screen.getByRole("button", { name: "Save alias" }) as HTMLButtonElement

test("each set has its two switches, and says when there is no pack", async () => {
  open()
  await screen.findByRole("switch", { name: "Pack of GDB" })
  expect(["Look up in GDB", "Pack of GDB", "Look up in YARA", "Pack of YARA", "Look up in OURS", "Pack of From far"].map((n) => turn(n).getAttribute("aria-checked"))).toEqual(["true", "false", "false", "true", "false", "false"])
  expect(screen.getByText("Not for a pack")).toBeTruthy()
  expect(screen.queryByRole("switch", { name: "Look up in From far" })).toBeNull()
  expect(screen.getAllByRole("slider")).toHaveLength(1)
})

test("both uses are saved with the alias, the packs to the engine as they are at that moment", async () => {
  open()
  await screen.findByRole("switch", { name: "Pack of GDB" })
  await click(turn("Look up in YARA")); await click(turn("Look up in GDB")); await click(turn("Pack of GDB"))
  fireEvent.change(screen.getByRole("slider", { name: "Strength of the pack of GDB" }), { target: { value: "1.5" } })
  expect(sent).toEqual([])
  placed = [...placed, { id: "far", on: true }]                       // somebody else switched one on meanwhile
  await click(save())
  await waitFor(() => expect(sent).toHaveLength(2))
  expect(sent[0].body.knowledge).toEqual(["yara"])
  expect(sent[1].body).toEqual({ alias: "m-coder", packs: [{ id: "gdb-pack", on: true, strength: 1.5 }, { id: "yara-pack", on: true }, { id: "far", on: true }] })
})

test("a pack alone does not send the alias, and turned back it is no change", async () => {
  open()
  await screen.findByRole("switch", { name: "Pack of YARA" })
  await click(turn("Pack of YARA")); expect(save().disabled).toBe(false)
  await click(turn("Pack of YARA")); expect(save().disabled).toBe(true)
  await click(turn("Pack of YARA"))
  await click(save())
  await waitFor(() => expect(sent).toHaveLength(1))
  expect(sent[0].body.packs).toEqual([{ id: "gdb-pack", on: false }, { id: "yara-pack", on: false }])
})

test("packs that could not be saved stay to be saved", async () => {
  refuse = true
  open()
  await screen.findByRole("switch", { name: "Pack of GDB" })
  await click(turn("Pack of GDB"))
  await click(save())
  await waitFor(() => expect(sent).toHaveLength(1))
  expect(turn("Pack of GDB").getAttribute("aria-checked")).toBe("true")
  expect(save().disabled).toBe(false)
  expect(screen.queryByText("Saved.")).toBeNull()
})

test("an older server has no such tab and gets no field", async () => {
  older = true
  open()
  await screen.findByRole("tab", { name: /^General/ })
  expect(screen.queryByRole("tab", { name: /^Knowledge/ })).toBeNull()
  fireEvent.change(screen.getByLabelText("Display name"), { target: { value: "X" } })
  await waitFor(() => expect(save().disabled).toBe(false))
  await click(save())
  await waitFor(() => expect(sent).toHaveLength(1))
  expect("knowledge" in sent[0].body).toBe(false)
})
