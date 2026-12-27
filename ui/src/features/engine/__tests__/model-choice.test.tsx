/** The choice of a model: asks first, sends once, says what goes on, and is not there on a server with one model. */
import { act, cleanup, fireEvent, render, screen, within } from "@testing-library/react"
import { afterEach, beforeEach, expect, test } from "bun:test"

import { TooltipProvider } from "@/components/ui/tooltip"
import { ModelChoicePanel } from "../model-choice"
import { progress, readChoice } from "../model-choice-data"

const realFetch = globalThis.fetch
let sent: unknown[] = [], state: Record<string, unknown> = {}
const two = { available: true, model: "Flash", trial: false, failed: null, switching: null, models: [
  { name: "Flash", file: "f.basalt", bytes: 2 ** 30, lacks: [] }, { name: "Glimmer", file: "g.basalt", bytes: 18 * 2 ** 30, lacks: ["Training"] }] }
beforeEach(() => {
  sent = []; state = two
  globalThis.fetch = (async (_: string, init?: RequestInit) => {
    if (init?.method === "POST") sent.push(JSON.parse(String(init.body)))
    return Response.json(state)
  }) as unknown as typeof fetch
})
afterEach(() => { cleanup(); globalThis.fetch = realFetch })
const show = async (loading = false) => { await act(async () => { render(<TooltipProvider><ModelChoicePanel live loading={loading} /></TooltipProvider>) }) }
const click = async (el: HTMLElement) => { await act(async () => { fireEvent.click(el) }) }

test("a change asks first, says what is lost, then sends the model", async () => {
  await show()
  await click(screen.getByRole("button", { name: "Use this model" }))
  expect(sent).toEqual([])
  const dialog = within(screen.getByRole("dialog"))
  expect(dialog.getByText(/Not available with Glimmer: Training/)).toBeTruthy()
  await click(dialog.getByRole("button", { name: "Change model" }))
  expect(sent).toEqual([{ model: "Glimmer" }])
})
test("a change that waits can be taken back", async () => {
  state = { ...two, switching: { model: "Glimmer", phase: "waiting", requests: 2 } }
  await show()
  expect(screen.getByRole("status").textContent).toContain("Waiting for 2 running requests, then Glimmer starts.")
  await click(screen.getByRole("button", { name: "Keep Flash" }))
  expect(sent).toEqual([{ model: "Flash" }])
})
test("a model that did not start is named with the reason", async () => {
  state = { ...two, failed: { model: "Glimmer", why: "no memory", at: 1 } }
  await show()
  expect(screen.getByRole("alert").textContent).toContain("Glimmer did not start, so Flash is back: no memory")
})
test("nothing can be chosen while the model loads, and nothing is shown without a choice", async () => {
  await show(true)
  expect((screen.getByRole("button", { name: "Use this model" }) as HTMLButtonElement).disabled).toBe(true)
  expect(readChoice({ available: false })).toBeNull()
  expect(progress(readChoice({ ...two, trial: true })!)).toContain("comes back by itself")
})
