/** The dialog of the environment variables against a server made up from the contract. */
import { act, cleanup, fireEvent, render, screen, waitFor } from "@testing-library/react"
import { afterEach, beforeEach, expect, test } from "bun:test"

import { TooltipProvider } from "@/components/ui/tooltip"
import { EnvironmentButton } from "../Environment"

const real = globalThis.fetch
let all: Record<string, any>, sent: { method: string; body: any }[]
beforeEach(() => {
  all = { IMAGE_KEY: { value: "sk-123456789", hidden: true, about: "pictures", updated: 1 } }; sent = []
  globalThis.fetch = (async (path: string, init: RequestInit = {}) => {
    const method = init.method ?? "GET", body = init.body ? JSON.parse(String(init.body)) : {}, one = new URLSearchParams(path.split("?")[1]).get("name")
    const say = (b: unknown, status = 200) => new Response(JSON.stringify(b), { status })
    if (method !== "GET") sent.push({ method, body })
    if (one) return say({ name: one, ...all[one] })
    if (method === "PUT") {
      if (body.value === "short") return say({ error: { message: "bad" }, errors: { value: "too short to hide" } }, 400)
      all[body.name] = { ...all[body.name], ...body, updated: 2 }
    }
    if (method === "DELETE") delete all[body.name]
    return say({ entries: Object.entries(all).map(([name, { value, ...e }]) => ({ ...e, name, ...(e.hidden ? {} : { value }) })), limits: { entries: 64, value: 16384, about: 200, hidden_min: 8 } })
  }) as typeof fetch
})
afterEach(() => { cleanup(); globalThis.fetch = real })
const click = async (name: string) => { const el = await screen.findByRole("button", { name }); await act(async () => { fireEvent.click(el) }) }
const type = (label: string, value: string) => fireEvent.change(screen.getByLabelText(label), { target: { value } })
const open = async () => { render(<TooltipProvider><EnvironmentButton /></TooltipProvider>); await click("Environment"); await screen.findByText("IMAGE_KEY") }

test("a hidden value is shown only when asked for", async () => {
  await open()
  expect(screen.queryByText("sk-123456789")).toBeNull()
  await click("Show IMAGE_KEY")
  await screen.findByText("sk-123456789")
  await click("Hide IMAGE_KEY")
  expect(screen.queryByText("sk-123456789")).toBeNull()
})

test("a new one is sent whole, and what the server refuses stands at its field", async () => {
  await open()
  await click("Add variable")
  type("Name", "IMAGE_KEY"); type("Value", "abcdefghij"); await click("Save variable")
  await screen.findByText(/already/)
  type("Name", "REGION"); type("Value", "short"); await click("Save variable")
  await screen.findByText("too short to hide")
  await act(async () => { fireEvent.click(screen.getByRole("switch")) })
  type("Value", "eu"); await click("Save variable")
  await screen.findByText("REGION")
  expect(sent.at(-1)).toEqual({ method: "PUT", body: { name: "REGION", value: "eu", hidden: false, about: "" } })
})

test("a change without a new value does not send one, and a deletion asks first", async () => {
  await open()
  await click("Change IMAGE_KEY")
  type("What it is for", "for pictures"); await click("Save variable")
  await screen.findByText("for pictures")
  expect(sent).toEqual([{ method: "PUT", body: { name: "IMAGE_KEY", hidden: true, about: "for pictures" } }])
  await click("Delete IMAGE_KEY")
  expect(sent).toHaveLength(1)
  await click("Delete variable")
  await waitFor(() => expect(screen.queryByText("IMAGE_KEY")).toBeNull())
})

test("closing asks when something was typed", async () => {
  await open()
  await click("Add variable")
  await click("Close")
  await screen.findByText("Close without saving?")
})
