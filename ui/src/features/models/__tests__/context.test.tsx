/** The context size of an alias: its rules, the form against a fake fetch, and the picture standing still. */
import { act, cleanup, fireEvent, render, screen, waitFor, within } from "@testing-library/react"
import { createMemoryRouter, RouterProvider } from "react-router"
import { afterEach, beforeEach, expect, test } from "bun:test"

import { EngineProvider } from "@/app/engine"
import { TooltipProvider } from "@/components/ui/tooltip"
import { budgetsOf, contextOf, contextWords, stretchOf, whyNot, withContext, type Context, type ContextChoices } from "../context"
import { ContextPicture } from "../ContextPicture"
import { changedSections, draftOf, sectionOf } from "../domain"
import ModelsPage from "../index"

const ALL: ContextChoices = { max: 1048576, rope: [0, 2, 4], infinity: true }, TODAY: ContextChoices = { max: 524288, rope: [0], infinity: false }

test("what is stored: nothing for the usual size, no base but for Infinity, no stretch a size cannot have", () => {
  const put = (c: Context) => withContext({ temperature: 0.6, context: { size: 65536 } }, c)
  expect(put({ size: 524288 })).toEqual({ temperature: 0.6 })
  expect(put({ size: 524288, rope: 2 })).toEqual({ temperature: 0.6, context: { size: 524288, rope: 2 } })
  expect(put({ size: 131072, base: 262144, rope: 2 })).toEqual({ temperature: 0.6, context: { size: 131072 } })
  expect(put({ size: 1048576, rope: 2 })).toEqual({ temperature: 0.6, context: { size: 1048576 } })
  expect(put({ size: 1048576, rope: 4 })).toEqual({ temperature: 0.6, context: { size: 1048576, rope: 4 } })
  expect(put({ size: "infinity" })).toEqual({ temperature: 0.6, context: { size: "infinity", base: 262144 } })
  expect(put({ size: "infinity", base: 262144, rope: 2 })).toEqual({ temperature: 0.6, context: { size: "infinity", base: 262144 } })
  expect(put({ size: "infinity", base: 524288, rope: 2 })).toEqual({ temperature: 0.6, context: { size: "infinity", base: 524288, rope: 2 } })
  expect(contextOf({})).toEqual({ size: 524288 })
  expect(contextOf({ context: { size: 7 } as unknown as Context })).toEqual({ size: 524288 })
})

test("the stretch belongs to the size, and an engine that cannot do a setting says why", () => {
  expect(([65536, 131072, 262144, 524288, 1048576] as const).map((size) => stretchOf({ size }))).toEqual([0, 0, 0, 2, 4])
  expect([stretchOf({ size: "infinity", base: 262144 }), stretchOf({ size: "infinity", base: 524288 })]).toEqual([0, 2])
  expect(whyNot({ size: "infinity", base: 524288, rope: 2 }, ALL)).toBe("")
  expect(whyNot({ size: 1048576 }, TODAY)).toContain("512K at most")
  expect(whyNot({ size: 524288, rope: 2 }, TODAY)).toContain("without RoPE stretched ×2")
  expect(whyNot({ size: "infinity", base: 262144 }, TODAY)).toContain("does not fold")
  expect(whyNot({ size: "infinity", base: 524288 }, { ...ALL, max: 262144 })).toContain("256K at most")
  expect(contextWords({ size: "infinity", base: 524288, rope: 2 })).toBe("Infinity, 512K at a time, RoPE ×2")
})

test("the budgets are those of the design, with twice the limits at 512K", () => {
  const small = budgetsOf(262144), large = budgetsOf(524288)
  expect([small.pins, small.facts, small.tail]).toEqual([8000, 12_000, 50_000])
  expect(Math.round(small.flow / 100)).toBe(286)
  expect([large.pins, large.facts, large.tail]).toEqual([16_000, 24_000, 100_000])
})

test("a message about the context, and a change of it, belong to its own tab", () => {
  expect(sectionOf("context: rope 4 needs size 1048576")).toBe("context")
  expect(sectionOf("defaults.context.size: not allowed")).toBe("context")
  expect(sectionOf("defaults: unknown field")).toBe("model")
  const a = draftOf(), b = { ...a, defaults: withContext(a.defaults, { size: 131072 }) }
  expect([...changedSections(a, b)]).toEqual(["context"])
})

test("the picture stands right without moving", () => {
  const { container, rerender } = render(<ContextPicture c={{ size: 131072 }} />)
  const marks = () => [...container.querySelectorAll<HTMLElement>("[data-part=mark]")], seen = () => marks().filter((m) => !m.className.includes("opacity-0")).length
  const bar = () => container.querySelector<HTMLElement>("[data-part=window]")!.style.transform
  expect([bar(), seen()]).toEqual(["scaleX(0.125)", 5])
  rerender(<ContextPicture c={{ size: 1048576 }} />)
  expect([bar(), seen(), marks().at(-1)!.style.transform]).toEqual(["scaleX(1)", 9, "translateX(25%)"])
  rerender(<ContextPicture c={{ size: 1048576, rope: 4 }} />)
  expect([seen(), marks().at(-1)!.style.transform]).toEqual([9, "translateX(100%)"])
  expect(container.querySelector("[data-lane]")).toBeNull()
  rerender(<ContextPicture c={{ size: "infinity", base: 524288 }} />)
  const lanes = [...container.querySelectorAll<HTMLElement>("[data-lane]")].map((l) => [l.dataset.lane, l.style.transform])
  expect(lanes).toEqual([["tail", "scaleX(1)"], ["flow", expect.stringMatching(/^scaleX\(0\.58/)], ["facts", "scaleX(0.24)"], ["pins", "scaleX(0.16)"]])
  // every lane is told in words too
  for (const name of ["Newest messages", "Older work", "Facts", "Pinned rules"]) expect(screen.getByText(name)).toBeTruthy()
})

/* ---- the form ---- */

const row = (name: string, over: object = {}) => ({ name, adapters: [], weights: {}, display: "", purpose: "", about: "", instructions: "", skills: [], status: "live", looped: false, routing_mode: "explicit", served: true, protected: null, defaults: {}, ...over })
let choices: ContextChoices | undefined, mine: object = {}, writes: { path: string; body: any }[] = []
const realFetch = globalThis.fetch, json = (data: unknown) => new Response(JSON.stringify(data), { headers: { "Content-Type": "application/json" } })
beforeEach(() => {
  choices = ALL; mine = {}; writes = []
  globalThis.fetch = (async (path: string, init: RequestInit = {}) => {
    const body = init.body ? JSON.parse(String(init.body)) : undefined
    if (path === "/v1/lora/aliases/validate") return json({ ok: true, errors: [], warnings: [] })
    if (init.method === "POST") { writes.push({ path, body }); return json({ alias: row("m-mix", body) }) }
    return json(path === "/v1/lora/aliases" ? { base: "m-base", aliases: [row("m-base", { protected: "the model's base alias" }), row("m-mix", { defaults: mine })], context_choices: choices } : path === "/v1/lora" ? { adapters: [], operation: null, engine_up: true } : path === "/v1/models" ? { data: [] } : { skills: [] })
  }) as typeof fetch
})
afterEach(() => { cleanup(); globalThis.fetch = realFetch })
function open(path: string) {
  const router = createMemoryRouter([{ path: "/models/:section?/:name?", element: <ModelsPage /> }], { initialEntries: [path] })
  render(<TooltipProvider><EngineProvider><RouterProvider router={router} /></EngineProvider></TooltipProvider>)
}
const click = async (el: Element) => { await act(async () => { fireEvent.click(el) }) }
const size = (name: string) => screen.getByRole("radio", { name }) as HTMLInputElement
const openTab = async () => click(await screen.findByRole("tab", { name: /^Context/ }))
const save = async () => {
  const b = () => screen.getByRole("button", { name: "Save alias" }) as HTMLButtonElement
  await waitFor(() => expect(b().disabled).toBe(false))
  await click(b())
  await waitFor(() => expect(writes.length).toBeGreaterThan(0))
  return writes.at(-1)!.body.defaults
}

test("a size, its stretch and Infinity are chosen and saved with the other defaults", async () => {
  mine = { temperature: 0.6 }
  open("/models/aliases/m-mix"); await openTab()
  expect(size("512K").checked).toBe(true)
  await click(size("1M"))
  await click(screen.getByRole("switch", { name: "Stretched RoPE ×4" }))
  expect(await save()).toEqual({ temperature: 0.6, context: { size: 1048576, rope: 4 } })
})

test("another size begins without a stretch; Infinity asks for its base and says what a client needs", async () => {
  mine = { context: { size: 524288, rope: 2 } }
  open("/models/aliases/m-mix"); await openTab()
  expect(screen.getByRole("switch", { name: "Stretched RoPE ×2" }).getAttribute("aria-checked")).toBe("true")
  await click(size("256K"))
  expect(screen.queryByRole("switch", { name: /RoPE/ })).toBeNull()
  await click(size("Infinity"))
  expect(screen.queryByRole("switch", { name: /RoPE/ })).toBeNull()
  expect(screen.getByText(/DISABLE_AUTO_COMPACT=1 claude --model m-mix$/)).toBeTruthy()
  await click(within(screen.getByRole("group", { name: "Read at a time" })).getByRole("button", { name: "512K" }))
  expect(screen.getByRole("switch", { name: "Stretched RoPE ×2" }).getAttribute("aria-checked")).toBe("false")
  expect(await save()).toEqual({ context: { size: "infinity", base: 524288 } })
})

test("what the engine cannot do is shut and says why; an alias that has it already says so", async () => {
  choices = TODAY; mine = { context: { size: 1048576 } }
  open("/models/aliases/m-mix"); await openTab()
  expect([size("512K"), size("1M"), size("Infinity")].map((r) => r.disabled)).toEqual([false, false, true])
  expect(screen.getByText(/This alias is set to 1M, which cannot be used now/)).toBeTruthy()
  await click(size("512K"))
  expect(size("1M").disabled).toBe(true)
  expect((screen.getByRole("switch", { name: "Stretched RoPE ×2" }) as HTMLButtonElement).disabled).toBe(true)
  expect(screen.getByText(/runs without RoPE stretched ×2/)).toBeTruthy()
  expect(await save()).toEqual({})
})

test("a server that does not know the setting shows no tab", async () => {
  choices = undefined
  open("/models/aliases/m-mix")
  await screen.findByRole("tab", { name: /^Model/ })
  expect(screen.queryByRole("tab", { name: /^Context/ })).toBeNull()
})

test("the list says the context of an alias that has one of its own", async () => {
  mine = { context: { size: "infinity", base: 262144 } }
  open("/models")
  expect(await screen.findByText("Infinity, 256K at a time")).toBeTruthy()
})
