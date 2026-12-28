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
test("another pack of the model says that requests wait, and names a time only once it was measured", async () => {
  const pack = { name: "Flash NVFP4", alias: "Flash", about: "Closer to the original", file: "d.basalt", bytes: 63 * 2 ** 30, lacks: [], waits: true, took: null }
  state = { ...two, models: [two.models[0], pack] }
  await show()
  expect(screen.getByText("Closer to the original")).toBeTruthy()
  await click(screen.getByRole("button", { name: "Use this model" }))
  const said = () => screen.getByRole("dialog").textContent ?? ""
  expect(said()).toContain("New requests wait and are answered by Flash NVFP4: nothing is answered while the engine stops and loads the other file from the disk.")
  cleanup(); state = { ...two, models: [two.models[0], { ...pack, took: 95 }] }
  await show()
  await click(screen.getByRole("button", { name: "Use this model" }))
  expect(said()).toContain("from the disk (1 min 35 s the last time)")
})
test("a change between packs can be taken back until the engine stops", async () => {
  state = { ...two, switching: { model: "Glimmer", phase: "checking", requests: 1 } }
  await show()
  expect(screen.getByRole("status").textContent).toContain("Checking Glimmer. Flash still answers.")
  expect(screen.getByRole("button", { name: "Keep Flash" })).toBeTruthy()
  cleanup(); state = { ...two, switching: { model: "Glimmer", phase: "changing", requests: 0 } }
  await show()
  expect(screen.getByRole("status").textContent).toContain("Glimmer is loading. New requests wait for it.")
  expect(screen.queryByRole("button", { name: "Keep Flash" })).toBeNull()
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

const gone = { name: "Nano", alias: "nano", file: "n.basalt", bytes: null, lacks: ["Training"], source: { repo: "o/nano", bytes: 55 * 2 ** 30, missing: 55 * 2 ** 30, free: 170 * 2 ** 30 } }
test("a model that is not on the disk is fetched only after a yes that names size and room", async () => {
  state = { ...two, models: [...two.models, gone, { ...gone, name: "Lost", source: null }] }
  await show()
  expect(screen.getByText("not on the disk, 55.0 GiB to fetch")).toBeTruthy()
  expect(screen.getByText("the file is not there")).toBeTruthy()
  expect((screen.getAllByRole("button", { name: "Use this model" })[1] as HTMLButtonElement).disabled).toBe(true)
  await click(screen.getByRole("button", { name: "Fetch and use" }))
  expect(sent).toEqual([])
  const dialog = within(screen.getByRole("dialog"))
  expect(dialog.getByText(/55.0 GiB are fetched from Hugging Face \(o\/nano\); 170.0 GiB of the disk can be used/)).toBeTruthy()
  expect(dialog.getByText(/Not available with Nano: Training/)).toBeTruthy()
  await click(dialog.getByRole("button", { name: "Fetch and change" }))
  expect(sent).toEqual([{ model: "Nano", fetch: true }])
})
test("a fetch says how far it is and can be cancelled", async () => {
  state = { ...two, models: [...two.models, gone], fetch: { model: "Nano", phase: "fetching", have: 11 * 2 ** 30, bytes: 55 * 2 ** 30, per_s: 100 * 2 ** 20, why: "" } }
  await show()
  expect(screen.getByText("Fetching Nano, 11.0 GiB of 55.0 GiB, 100 MiB/s, 7 min 31 s left. The change follows by itself.")).toBeTruthy()
  expect(screen.getByRole("progressbar").getAttribute("aria-valuenow")).toBe("20")
  expect((screen.getByRole("button", { name: "Use this model" }) as HTMLButtonElement).disabled).toBe(true)
  await click(screen.getByRole("button", { name: "Cancel download" }))
  expect(sent).toEqual([{ discard: true }])
})
test("a fetch that failed says why and what is still on the disk", async () => {
  state = { ...two, models: [...two.models, gone], fetch: { model: "Nano", phase: "failed", have: 2 ** 30, bytes: 55 * 2 ** 30, per_s: null, why: "no network" } }
  await show()
  expect(screen.getByRole("alert").textContent).toContain("Nano was not fetched: no network. 1.0 GiB of it are still on the disk.")
  await click(screen.getByRole("button", { name: "Go on" }))
  await click(screen.getByRole("button", { name: "Delete what is there" }))
  expect(sent).toEqual([{ model: "Nano", fetch: true }, { discard: true }])
})
test("two packs of one model are told apart by name, with the name that requests use", async () => {
  state = { ...two, models: [...two.models, { name: "Flash NVFP4", alias: "Flash", file: "d.basalt", bytes: 2 ** 30, lacks: [] }] }
  await show()
  expect(screen.getByText("Flash NVFP4")).toBeTruthy()
  expect(screen.getAllByText("Requests call it Flash").length).toBe(1)
})
