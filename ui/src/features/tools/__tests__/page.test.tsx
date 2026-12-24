/** The Tools page against a server made up from the contract: what is sent, what asks first, and that no text is lost. */
import { act, cleanup, fireEvent, render, screen, waitFor, within } from "@testing-library/react"
import { createMemoryRouter, RouterProvider } from "react-router"
import { afterEach, beforeEach, expect, test } from "bun:test"

import { EngineProvider } from "@/app/engine"
import { TooltipProvider } from "@/components/ui/tooltip"
import { toolsServer } from "../../../../dev/tools-server"
import ToolsPage from "../index"
import type { Tried } from "../domain"

const real = globalThis.fetch
let asked: string[]
let server: ReturnType<typeof toolsServer>, sent: { method: string; path: string; body: any }[], attempt: Tried | undefined
beforeEach(() => {
  sent = []; asked = []; attempt = undefined
  server = toolsServer(undefined, () => attempt ?? { ok: true, result: { close: 188.4 }, stdout: "asked\n", error: null, line: null, ms: 12 })
  globalThis.fetch = (async (path: string, init: RequestInit = {}) => {
    const method = init.method ?? "GET", body = init.body ? JSON.parse(String(init.body)) : {}
    if (method !== "GET") sent.push({ method, path, body })
    else asked.push(path)
    const got = path.startsWith("/v1/tools") ? server.answer(method, path, body) : { status: 404, body: {} }
    return new Response(JSON.stringify(got.body), { status: got.status })
  }) as typeof fetch
})
afterEach(() => { cleanup(); globalThis.fetch = real })

function open(path: string) {
  const router = createMemoryRouter([{ path: "/tools/:name?", element: <ToolsPage /> }, { path: "*", element: <p>elsewhere</p> }], { initialEntries: [path] })
  render(<TooltipProvider><EngineProvider><RouterProvider router={router} /></EngineProvider></TooltipProvider>)
  return router
}
const button = (name: string | RegExp) => screen.getByRole("button", { name }) as HTMLButtonElement
const click = async (el: Element) => { await act(async () => { fireEvent.click(el) }) }
const type = (el: Element, value: string) => fireEvent.change(el, { target: { value } })
const description = () => screen.findByLabelText("Description for the model") as Promise<HTMLTextAreaElement>
const tries = () => screen.getAllByRole("button", { name: "Try it" }).find((b) => (b as HTMLButtonElement).type === "submit")!

test("the list shows both kinds, says what leaves the network, and finds a tool by its text", async () => {
  open("/tools")
  await screen.findByText("Price history")
  expect(screen.getByText("Calculator")).toBeTruthy()
  expect(screen.getAllByText(/outside your network/)).toHaveLength(1)
  expect(screen.getByText(/Notes are off on this server/)).toBeTruthy()
  type(screen.getByLabelText("Search tools"), "share cost")
  await waitFor(() => expect(screen.queryByText("Calculator")).toBeNull())
  expect(screen.getByText("Price history")).toBeTruthy()
})

test("a switch is saved at once", async () => {
  open("/tools")
  await click(await screen.findByRole("switch", { name: "Calculator: on by default for aliases" }))
  expect(sent).toEqual([{ method: "PUT", path: "/v1/tools/internal_calculate", body: { enabled: true, default: false } }])
  await waitFor(() => expect(screen.getByRole("switch", { name: "Calculator: on by default for aliases" }).getAttribute("aria-checked")).toBe("false"))
})

test("a save that comes too late keeps the text, and is sent only when the user says so", async () => {
  open("/tools/internal_price")
  type(await description(), "Mine")
  server.answer("PUT", "/v1/tools/internal_price", { rev: 3, timeout_s: 40 })
  await click(button("Save tool"))
  await screen.findByText("Saved somewhere else in the meantime")
  expect((await description()).value).toBe("Mine")
  expect(button("Save tool").disabled).toBe(true)
  await click(button("Save mine as the next version"))
  await waitFor(() => expect(sent.map((s) => s.body.rev)).toEqual([3, 4]))
  expect(sent[1].body).toMatchObject({ description: "Mine", timeout_s: 15 })
  await waitFor(() => expect(screen.queryByText("Saved somewhere else in the meantime")).toBeNull())
})

test("a try sends what is in the editor, with typed arguments, and shows what came out", async () => {
  open("/tools/internal_price")
  await description()
  const form = within(document.getElementById("try")!)
  await click(tries())
  expect(sent).toEqual([])                                            // a required one is empty
  expect(form.getByText("Needed")).toBeTruthy()
  type(form.getByRole("textbox"), "NVDA"); type(form.getByRole("combobox"), "30")
  await click(tries())
  expect(sent[0]).toMatchObject({ method: "POST", path: "/v1/tools/try", body: { kind: "system", args: { symbol: "NVDA", days: 30 }, timeout_s: 15 } })
  await form.findByText(/188\.4/)
  attempt = { ok: false, result: null, stdout: "", error: "RuntimeError: no host", line: 7, ms: 3 }
  await click(tries())
  await form.findByText("Error in line 7")
  expect(form.getByText(/raise RuntimeError\(out\.err\)/)).toBeTruthy()
})

test("a new tool says what is missing and is sent without a rev", async () => {
  const router = open("/tools/new")
  await description()
  await click(button("Create tool"))
  expect(sent).toEqual([])
  type(screen.getByLabelText("Name"), "hello"); type(await description(), "Says hello.")
  await click(button("Create tool"))
  expect(sent[0]).toMatchObject({ method: "PUT", path: "/v1/tools/internal_hello", body: { kind: "sandbox", default: false } })
  expect(sent[0].body).not.toHaveProperty("rev")
  await waitFor(() => expect(router.state.location.pathname).toBe("/tools/internal_hello"))
})

test("the system kind says what anyone who can open the page can do", async () => {
  open("/tools/new")
  await description()
  await click(screen.getByRole("radio", { name: /System command line/ }))
  expect(screen.getByText(/Anyone who can open this page can run commands on this machine as the low-privilege user basalt-tools/)).toBeTruthy()
})

test("an older version comes back as a new one, and asks when that replaces unsaved text", async () => {
  open("/tools/internal_price")
  type(await description(), "Half written")
  await click(button("Versions"))
  await click(await screen.findByRole("button", { name: "Restore version 2" }))
  expect(sent).toEqual([])
  const asked = await screen.findByRole("dialog", { name: "Restore version 2?" })
  await click(within(asked).getByRole("button", { name: "Restore version 2" }))
  expect(sent).toEqual([{ method: "POST", path: "/v1/tools/internal_price/restore", body: { rev: 2 } }])
  await waitFor(async () => expect((await description()).value).toContain("closing prices"))
})

test("a delete asks first, and names the aliases that lose the tool", async () => {
  open("/tools/internal_price")
  await description()
  await click(button("Delete tool"))
  const asked = await screen.findByRole("dialog")
  expect(asked.textContent).toContain("m-trader")
  expect(sent).toEqual([])
  await click(within(asked).getByRole("button", { name: "Delete tool" }))
  expect(sent.map((s) => [s.method, s.path])).toEqual([["DELETE", "/v1/tools/internal_price"]])
})

test("the last runs, of all tools or of one", async () => {
  open("/tools/runs")
  expect((await screen.findAllByText(/requested URL returned error/)).length).toBeGreaterThan(0)
  const sums = () => screen.queryAllByText("expr: 188.4 / 171.9 - 1").length      // in the row and in what it opens
  expect(sums()).toBeGreaterThan(0)
  await act(async () => { await new Promise((r) => setTimeout(r, 200)) })
  expect(asked.filter((p) => p.startsWith("/v1/tools/runs")).length).toBeLessThan(3)      // no answer starts the next question at once
  type(screen.getByLabelText("Which tool"), "internal_price")
  await waitFor(() => expect(sums()).toBe(0))
  expect(screen.getAllByText("symbol: NVDAA").length).toBeGreaterThan(0)
})

test("leaving with unsaved text asks", async () => {
  const router = open("/tools/internal_price")
  type(await description(), "Half written")
  await click(screen.getByRole("link", { name: /All tools/ }))
  await screen.findByText("What you changed here is not saved yet.")
  expect(router.state.location.pathname).toBe("/tools/internal_price")
})
