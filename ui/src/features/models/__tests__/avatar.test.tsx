/** The avatars of the alias list and the form (`lib/avatar.ts`): what is shown, picked and sent. */
import { act, cleanup, fireEvent, render, screen, waitFor } from "@testing-library/react"
import { createMemoryRouter, RouterProvider } from "react-router"
import { afterEach, beforeEach, expect, test } from "bun:test"

import { EngineProvider } from "@/app/engine"
import { TooltipProvider } from "@/components/ui/tooltip"
import ModelsPage from "../index"

const real = globalThis.fetch
let sent: any[], older: boolean
const row = (name: string, over: object = {}) => ({ name, adapters: [], weights: {}, display: "", purpose: "", about: "", instructions: "", skills: [], status: "live", looped: false, routing_mode: "explicit", served: true, protected: null, ...(older ? {} : { avatar: "" }), ...over })
beforeEach(() => {
  sent = []; older = false
  globalThis.fetch = (async (path: string, init: RequestInit = {}) => {
    const body = init.body ? JSON.parse(String(init.body)) : {}, json = (o: unknown, status = 200) => new Response(JSON.stringify(o), { status })
    if (path === "/v1/lora/aliases/validate") return json({ errors: [], warnings: [] })
    if (init.method === "POST" && path.startsWith("/v1/lora/aliases/")) { sent.push(body); return json({ alias: row("m-trader", body) }) }
    if (path === "/v1/lora/aliases") return json({ base: "m-base", r_cap: 64, arena: [], aliases: [row("m-base", { protected: "a base alias" }), row("m-trader"), row("m-writer", older ? {} : { avatar: "mug/teal" })] })
    if (path === "/v1/lora") return json({ adapters: [], operation: null, engine_up: true, checked_at: null })
    return path === "/v1/skills" ? json({ skills: [] }) : json({}, 404)
  }) as typeof fetch
})
afterEach(() => { cleanup(); globalThis.fetch = real })

const open = (at: string) => render(<TooltipProvider><EngineProvider><RouterProvider router={createMemoryRouter([{ path: "/models/:section?/:name?", element: <ModelsPage /> }], { initialEntries: [at] })} /></EngineProvider></TooltipProvider>)
const looks = () => [...document.querySelectorAll("[data-look]")].map((e) => e.getAttribute("data-look"))

test("every alias of the list has its own, as stills", async () => {
  open("/models")
  await screen.findByText("writer")
  expect([looks().length, new Set(looks()).size, looks().includes("mug/teal")]).toEqual([3, 3, true])
  await waitFor(() => expect(document.querySelectorAll('[data-look] > img[alt=""]')).toHaveLength(3))
  expect(document.querySelectorAll("[data-look] canvas")).toHaveLength(0)
  expect([...document.querySelectorAll("[data-look]")].every((e) => e.getAttribute("aria-hidden") === "true")).toBe(true)
})

test("Another one shows a new one in the head and the form, and saves it", async () => {
  open("/models/aliases/m-trader")
  const button = await screen.findByRole("button", { name: "Another one" }), before = looks()
  expect([before.length, new Set(before).size]).toEqual([2, 1])
  await act(async () => { fireEvent.click(button) })
  const now = looks()
  expect([new Set(now).size, now[0] === before[0], now[0] === "mug/teal"]).toEqual([1, false, false])
  await act(async () => { fireEvent.click(screen.getByRole("button", { name: "Save alias" })) })
  await waitFor(() => expect(sent).toHaveLength(1))
  expect(sent[0].avatar).toBe(now[0])
})

test("a copy gets one of its own; a server that does not know the field gets none and offers no button", async () => {
  open("/models/aliases/new?from=m-writer")
  await screen.findByRole("button", { name: "Another one" })
  expect(looks()).not.toContain("mug/teal")
  cleanup()
  older = true
  open("/models/aliases/m-trader")
  fireEvent.change(await screen.findByLabelText("Display name"), { target: { value: "T" } })
  expect([looks().length, screen.queryByRole("button", { name: "Another one" })]).toEqual([1, null])
  await act(async () => { fireEvent.click(screen.getByRole("button", { name: "Save alias" })) })
  await waitFor(() => expect(sent).toHaveLength(1))
  expect(sent[0]).not.toHaveProperty("avatar")
})
