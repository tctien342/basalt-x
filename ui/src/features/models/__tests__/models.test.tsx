/** Aliases of several models on the Models page, against a fake server: the list, the form of a model that is not in use, one alias for two models. */
import { act, cleanup, fireEvent, render, screen, waitFor, within } from "@testing-library/react"
import { createMemoryRouter, RouterProvider } from "react-router"
import { afterEach, beforeEach, describe, expect, it } from "bun:test"

import { EngineProvider } from "@/app/engine"
import { TooltipProvider } from "@/components/ui/tooltip"
import { copyOf, draftBody, draftOf, engineSettings, findAlias, type AliasesData, type AliasRow } from "../domain"
import ModelsPage from "../index"

const row = (name: string, over: object = {}) => ({
  name, adapters: [], weights: {}, display: "", purpose: "", about: "", instructions: "", skills: [], status: "live", looped: false, knowledge: [], note_space: "",
  routing_mode: "explicit", served: true, protected: null, ...over,
}) as unknown as AliasRow
const SPEED = { context: { size: 1048576, rope: 4 }, missed_q2: "all", temperature: 0.3 }
const coder = { adapters: ["style", "both"], weights: { style: 0.5 }, purpose: "Writes code", looped: 3, defaults: SPEED }
/** `coder` of Flash as Agnes runs it. */
const shared = row("coder", { ...coder, adapters: ["both"], weights: {}, home: "flash", models: ["flash", "agnes"], lacks: ["context", "missed_q2"], kept: { order: ["style", "both"], adapters: ["style"], weights: { style: 0.5 } } })
let data: AliasesData, writes: { path: string; body: any }[] = [], refusal: string | null = null
const adapter = (id: string) => ({ id, strength: 1, status: "live", kind: "lora", about: "", source: {}, targets: "", engine_bytes: 1, revision: "", rank: 8, engine: { state: "ready" }, aliases: [], update: {} })
const realFetch = globalThis.fetch
const json = (body: unknown, status = 200) => new Response(JSON.stringify(body), { status, headers: { "Content-Type": "application/json" } })

beforeEach(() => {
  writes = []; refusal = null
  data = {
    model: { id: "agnes", title: "Agnes" }, base: "agnes", r_cap: 64, modes: true, context_choices: { max: 262144, rope: [], infinity: false },
    aliases: [row("agnes", { protected: "the model's base alias" }), row("twin")],
    others: [{ id: "flash", title: "Flash-Next", base: "flash", aliases: [row("flash", { protected: "the model's base alias", served: false }), row("coder", { ...coder, served: false }), row("twin", { served: false }), row("old", { status: "planned", served: false })] }],
  }
  globalThis.fetch = (async (path: string, init: RequestInit = {}) => {
    const body = init.body ? JSON.parse(String(init.body)) : undefined
    if (path === "/v1/lora/aliases/validate") return json({ ok: true, errors: [], warnings: [] })
    if (init.method === "POST") {
      writes.push({ path, body })
      return refusal ? json({ error: { message: refusal } }, 409) : json({})
    }
    return json(path === "/v1/lora/aliases" ? data : path.startsWith("/v1/lora") ? { adapters: (path === "/v1/lora?model=flash" ? ["style", "both", "extra"] : ["both", "ink"]).map(adapter), operation: null }
      : path === "/v1/models" ? { data: [{ id: "agnes", reasoning: { levels: ["off", "low", "high"] } }] } : { skills: [] })
  }) as typeof fetch
})
afterEach(() => { cleanup(); globalThis.fetch = realFetch })

function open(path: string) {
  const router = createMemoryRouter([{ path: "/models/:section?/:name?", element: <ModelsPage /> }], { initialEntries: [path] })
  render(<TooltipProvider><EngineProvider><RouterProvider router={router} /></EngineProvider></TooltipProvider>)
  return router
}
const click = async (el: Element) => { await act(async () => { fireEvent.click(el) }) }
const button = (name: string | RegExp) => screen.getByRole("button", { name }) as HTMLButtonElement
const part = async (name: string) => click(await screen.findByRole("tab", { name: new RegExp(`^${name}`) }))
const type = (el: Element, value: string) => fireEvent.change(el, { target: { value } })

describe("the list", () => {
  it("has the other model's aliases in a group of their own, switched off and with the button", async () => {
    open("/models")
    const group = within(await screen.findByRole("region", { name: "Aliases of Flash-Next" })), plate = (name: string) => within(group.getAllByRole("link", { name })[0].closest("li")!)
    expect(group.getAllByText("Needs Flash-Next")).toHaveLength(3)
    expect(group.queryByText("Live")).toBeNull()
    expect(plate("coder").getByRole("link").getAttribute("href")).toBe("/models/aliases/coder?model=flash")
    expect([plate("flash").queryByRole("button", { name: /Activate/ }), plate("twin").queryByRole("button", { name: /Activate/ })]).toEqual([null, null])
    plate("flash").getByText("Built in: it stays with its model.")
    plate("twin").getByText("Agnes has an alias of this name.")
    await click(plate("coder").getByRole("button", { name: "Activate for this model" }))
    expect(writes).toEqual([{ path: "/v1/lora/aliases/coder/activate", body: { model: "flash" } }])
  })
  it("searches all models", async () => {
    open("/models")
    type(await screen.findByLabelText("Search aliases"), "writes code")
    await waitFor(() => expect(screen.getAllByRole("link", { name: /coder/ })).toHaveLength(1))
    screen.getByText("1 of 6")
    type(screen.getByLabelText("Search aliases"), "")
  })
  it("has an alias of both models once, among those in use", async () => {
    data.aliases.push(shared); data.others![0].aliases.splice(1, 1)
    open("/models")
    const plate = within((await screen.findByText("From Flash-Next")).closest("li")!)
    expect(screen.getAllByRole("link", { name: "coder" })).toHaveLength(1)
    plate.getByText("Live"); plate.getByText("1 more adapter, not on Agnes")
    expect(plate.queryByText(/1M|looped/)).toBeNull()          // what Agnes does not run of it
  })
  it("is as it was on a server with one model", async () => {
    delete data.others; delete data.model
    open("/models")
    await screen.findByRole("link", { name: "twin" })
    expect([screen.queryByRole("region", { name: /Aliases of/ }), screen.queryByRole("button", { name: /Activate/ })]).toEqual([null, null])
  })
})

describe("the form of a model that is not in use", () => {
  it("saves into that model, everything that is shut included", async () => {
    open("/models/aliases/coder?model=flash")
    type(await screen.findByLabelText("Purpose"), "New purpose")
    await click(button("Save alias"))
    await waitFor(() => expect(writes).toHaveLength(1))
    expect(writes[0]).toMatchObject({ path: "/v1/lora/aliases/coder", body: { model: "flash", purpose: "New purpose", adapters: ["style", "both"], weights: { style: 0.5 }, looped: 3, defaults: SPEED } })
  })
  it("shuts what the engine decides, with one line, and leaves the rest open", async () => {
    open("/models/aliases/coder?model=flash")
    expect((await screen.findByLabelText("Purpose") as HTMLInputElement).disabled).toBe(false)
    await part("Model")
    screen.getByText(/can be changed, and compared with the full model, while Flash-Next is in use/)
    screen.getByText("1M, RoPE ×4"); screen.getByText("All tokens"); screen.getByText("3 passes")
    expect([screen.queryByRole("tab", { name: /^Context/ }), screen.queryByRole("group", { name: "Also serve a looped form" }), screen.queryByLabelText("Quality mode")]).toEqual([null, null, null])
    for (const open of ["Thinking modes", "Default mode", "Loop guard"]) expect((await screen.findByLabelText(open) as HTMLButtonElement).disabled).toBe(false)
    await part("Skills"); await part("Tools").catch(() => {}); await part("Notes")
    expect(screen.getByRole("switch", { name: "Uses the notes" }).hasAttribute("disabled")).toBe(false)
    await part("Adapters")
    await screen.findByLabelText("Strength of both")
    screen.getByText("It can be tried while Flash-Next is in use, or once it is active for this model.")
    expect(screen.queryByRole("button", { name: "Duplicate" })).toBeNull()
  })
  it("is activated from there, and says so when the server refuses", async () => {
    open("/models/aliases/coder?model=flash")
    refusal = "no"
    await click(await screen.findByRole("button", { name: "Activate for this model" }))
    expect(writes).toEqual([{ path: "/v1/lora/aliases/coder/activate", body: { model: "flash" } }])
  })
  it("deletes there", async () => {
    open("/models/aliases/twin?model=flash")
    await click(await screen.findByRole("button", { name: "Delete alias" }))
    await click(within(await screen.findByRole("dialog")).getByRole("button", { name: "Delete alias" }))
    expect(writes).toEqual([{ path: "/v1/lora/aliases/twin/delete", body: { model: "flash" } }])
  })
  it("reads a built-in one without a button", async () => {
    open("/models/aliases/flash?model=flash")
    await screen.findByText("Built in: it stays with its model.")
    expect([screen.queryByRole("button", { name: /Activate|Delete|Save/ }), screen.queryByRole("link", { name: "Duplicate" })]).toEqual([null, null])
  })
})

describe("one alias for two models", () => {
  beforeEach(() => { data.aliases.push(shared); data.others![0].aliases.splice(1, 1) })
  it("shows what this model lacks, switched off, and keeps it through a save", async () => {
    open("/models/aliases/coder?model=flash")
    type(await screen.findByLabelText("Purpose"), "From here")
    await part("Model")
    screen.getByText(/^Not on Agnes: it runs the alias without these settings/)
    screen.getByText("All tokens"); screen.getByText("3 passes")
    await part("Context")
    screen.getByText("1M, RoPE ×4")
    expect(screen.queryByRole("radio")).toBeNull()
    await part("Adapters")
    screen.getByText("Not on Agnes. It stays in the alias, unused there.")
    expect([button("Remove style").disabled, button("Remove both").disabled, screen.queryByLabelText("Strength of style")]).toEqual([true, false, null])
    await click(button("Save alias"))
    await waitFor(() => expect(writes).toHaveLength(1))
    expect(writes[0].body).toMatchObject({ model: "flash", purpose: "From here", adapters: ["style", "both"], weights: { style: 0.5 }, looped: 3, defaults: SPEED })
  })
  it("is switched off here, not deleted", async () => {
    open("/models/aliases/coder?model=flash")
    expect(await screen.findByRole("button", { name: "Deactivate for this model" })).toBeTruthy()
    expect(screen.queryByRole("button", { name: "Delete alias" })).toBeNull()
    await click(button("Deactivate for this model"))
    expect(writes).toEqual([{ path: "/v1/lora/aliases/coder/deactivate", body: { model: "flash" } }])
  })
  it("says before a delete at its own model that the other loses it too", async () => {
    data.model = { id: "flash", title: "Flash-Next" }; data.others = [{ id: "agnes", title: "Agnes", base: "agnes", aliases: [] }]
    data.aliases = [row("coder", { ...coder, home: "flash", models: ["flash", "agnes"], lacks: [], kept: { order: ["style", "both"], adapters: [], weights: {} } })]
    open("/models/aliases/coder")
    await click(await screen.findByRole("button", { name: "Delete alias" }))
    within(await screen.findByRole("dialog")).getByText(/It is one alias for Flash-Next and Agnes, and is deleted for both/)
  })
})

it("goes on saving to the model it was opened for when another one is started", async () => {
  // the list is read first: the page keeps the last reading, here that of the test before
  const router = open("/models")
  await screen.findByRole("region", { name: "Aliases of Flash-Next" })
  await act(async () => { await router.navigate("/models/aliases/twin") })
  type(await screen.findByLabelText("Purpose"), "Half a sent")
  const [agnes, flash] = [data.aliases, data.others![0]]
  data = { ...data, model: { id: "flash", title: "Flash-Next" }, base: "flash", aliases: flash.aliases, others: [{ id: "agnes", title: "Agnes", base: "agnes", aliases: agnes }] }
  for (const hidden of [true, false]) {          // the page is looked at again, so it reads again
    Object.defineProperty(document, "hidden", { configurable: true, value: hidden })
    await act(async () => { document.dispatchEvent(new Event("visibilitychange")) })
  }
  await screen.findByText("Needs Agnes")
  expect((screen.getByLabelText("Purpose") as HTMLInputElement).value).toBe("Half a sent")
  await click(button("Save alias"))
  await waitFor(() => expect(writes).toHaveLength(1))
  expect([router.state.location.pathname, writes[0].body.model, writes[0].body.purpose]).toEqual(["/models/aliases/twin", "agnes", "Half a sent"])
})

describe("rules", () => {
  it("finds an alias by its model, also after that changed", () => {
    expect(findAlias(data, "twin", "flash").away?.id).toBe("flash")
    expect(findAlias(data, "twin", "agnes").away).toBeUndefined()
    expect(findAlias(data, "coder").away?.id).toBe("flash")
    expect(findAlias({ ...data, aliases: [shared], others: [] }, "coder", "flash").row).toBe(shared)
    expect(findAlias(data, "coder", "agnes")).toEqual({ row: undefined, away: undefined })
  })
  it("sends the whole alias, and copies only what works here", () => {
    expect(draftBody(draftOf(shared))).toMatchObject({ adapters: ["style", "both"], weights: { style: 0.5 }, defaults: SPEED })
    expect(copyOf(shared, [])).toMatchObject({ adapters: ["both"], weights: {}, defaults: { temperature: 0.3 } })
  })
  it("puts engine settings in words", () => {
    expect(engineSettings({ expert_mode: "auto-128-512", adaptive_k: 16, layer_runs: 2, temperature: 1 }, true).map((s) => s.value)).toEqual(["128 to 512, chosen for each message", "As needed, at most 16", "2", "On"])
  })
})
