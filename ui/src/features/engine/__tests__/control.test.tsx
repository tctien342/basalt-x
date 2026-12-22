/** The writes: each control asks first where it should, then sends exactly its own request. */
import { act, cleanup, fireEvent, render, screen, within } from "@testing-library/react"
import { afterEach, beforeEach, expect, test } from "bun:test"

import type { Frame } from "@/app/engine"
import { TooltipProvider } from "@/components/ui/tooltip"
import { ModelPanel } from "../model-panel"
import { Memory } from "../now"
import { Totals } from "../totals"

const realFetch = globalThis.fetch
let sent: [string, string | undefined, unknown][] = [], status = 200
beforeEach(() => {
  sent = []; status = 200
  globalThis.fetch = (async (url: string, init?: RequestInit) => {
    sent.push([url, init?.method, init?.body ? JSON.parse(String(init.body)) : undefined])
    return Response.json(status === 200 ? { status: "ok" } : { error: { message: "a request is running or queued" } }, { status })
  }) as unknown as typeof fetch
})
afterEach(() => { cleanup(); globalThis.fetch = realFetch })

const frame = { engine: { model: "m" }, live: { state: "idle", queued: 0, slots: { active: 0, total: 4 } }, requests: [], conversation: { parked: 3 }, models: [{ id: "m", status: { value: "loaded" } }] } as unknown as Frame
const click = async (el: HTMLElement) => { await act(async () => { fireEvent.click(el) }) }
const confirm = async (name: string) => click(within(screen.getByRole("dialog")).getByRole("button", { name }))

test("unload asks first, then names its model", async () => {
  render(<TooltipProvider><ModelPanel frame={frame} live /></TooltipProvider>)
  await click(screen.getByRole("button", { name: "Unload" }))
  expect(sent).toEqual([])
  await confirm("Unload model")
  expect(sent).toEqual([["/v1/unload", "POST", { model: "m" }]])
})
test("a refused sleep is shown", async () => {
  status = 409
  render(<TooltipProvider><ModelPanel frame={frame} live /></TooltipProvider>)
  await click(screen.getByRole("button", { name: "Sleep" }))
  await confirm("Sleep model")
  expect(sent).toEqual([["/sleep", "POST", { model: "m" }]])
  expect(screen.getByRole("alert").textContent).toContain("Sleep failed for m: a request is running or queued")
})
test("clearing the cache and resetting totals ask first", async () => {
  render(<TooltipProvider><Memory frame={frame} live /><Totals totals={{ requests: 2 }} live /></TooltipProvider>)
  await click(screen.getByRole("button", { name: "Clear conversation cache" }))
  await click(screen.getByRole("button", { name: "Cancel" }))
  expect(sent).toEqual([])
  await click(screen.getByRole("button", { name: "Clear conversation cache" }))
  await confirm("Clear conversation cache")
  await click(screen.getByRole("button", { name: "Reset totals" }))
  await confirm("Reset totals")
  expect(sent.map((s) => s[0])).toEqual(["/v1/cache/clear", "/api/totals-reset"])
})
test("prices are sent as numbers, empty cache prices as null", async () => {
  render(<TooltipProvider><Totals totals={{ requests: 2 }} live /></TooltipProvider>)
  await click(screen.getByRole("button", { name: "Set prices" }))
  fireEvent.change(screen.getByLabelText("Written tokens"), { target: { value: "4" } })
  await click(screen.getByRole("button", { name: "Save prices" }))
  expect(sent).toEqual([["/api/pricing", "POST", { cost_input_per_million: 0, cost_output_per_million: 4, cost_cache_write_per_million: null, cost_cache_hit_per_million: null }]])
})
