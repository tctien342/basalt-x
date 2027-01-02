/** The writes of the Models page against a fake fetch: what is sent, and what asks first. */
import { act, cleanup, fireEvent, render, screen, waitFor, within } from "@testing-library/react"
import { createMemoryRouter, RouterProvider } from "react-router"
import { afterEach, beforeEach, describe, expect, it } from "bun:test"

import { EngineProvider } from "@/app/engine"
import { TooltipProvider } from "@/components/ui/tooltip"
import { pickOption } from "@/test-select"
import ModelsPage from "../index"
import SourcesPage from "@/features/knowledge"
import SkillsPage from "../SkillsPage"
import { streamReply } from "../stream"

const row = (name: string, over: object = {}) => ({
  name, adapters: ["stem"], weights: {}, display: "", purpose: "Old purpose", about: "", instructions: "", skills: [], status: "live", looped: false,
  routing_mode: "explicit", served: true, protected: null, ...over,
})
const ALIASES = { base: "m-base", r_cap: 64, arena: [], aliases: [row("m-base", { adapters: [], protected: "a protected base alias" }), row("m-mix")] }
const ADAPTERS = {
  operation: null, engine_up: true, checked_at: null, seats: { total: 29, used: 3 },
  adapters: [{ id: "stem", strength: 0.5, seated: false, status: "live", kind: "lora", about: "", source: { repo: "o/stem" }, targets: "q_proj×1", engine_bytes: 1024, revision: "a".repeat(40), rank: 8, bits: 16, bits_choice: true, table_bytes_other: 512,
    engine: { state: "no seat", vram_bytes: 0, table_bytes: 1024, pinned: false, last_used: null }, aliases: ["m-mix"], update: { available: true, latest: "b".repeat(40), error: null } }],
}

const MODELS = { data: [{ id: "m-base", reasoning: { supported_efforts: ["xhigh", "medium", "low", "none"], default_effort: "xhigh", levels: ["off", "low", "medium", "xhigh", "max"] } }] }
let writes: { path: string; body: any }[] = [], skills: object[] = [], refusal: object | null = null
const realFetch = globalThis.fetch
const json = (data: unknown) => new Response(JSON.stringify(data), { headers: { "Content-Type": "application/json" } })

beforeEach(() => {
  writes = []; skills = []; refusal = null
  globalThis.fetch = (async (path: string, init: RequestInit = {}) => {
    const body = init.body ? JSON.parse(String(init.body)) : undefined
    if (path === "/v1/lora/aliases/validate") return json({ ok: true, errors: [], warnings: [] })
    if (init.method === "POST") {
      writes.push({ path, body })
      if (refusal) return new Response(JSON.stringify(refusal), { status: 502 })
      if (path === "/v1/skills") return json(body.pick ? { added: body.pick.map((id: string) => ({ id })) } : { choices: [{ name: "one", path: "one" }, { name: "two", path: "two" }] })
      return json({ alias: row(body?.name ?? "m-mix", body), operation: null })
    }
    return json(path === "/v1/models" ? MODELS : path === "/v1/lora/aliases" ? ALIASES : path === "/v1/lora" ? ADAPTERS : { skills })
  }) as typeof fetch
})
afterEach(() => { cleanup(); globalThis.fetch = realFetch })

function open(path: string) {
  const router = createMemoryRouter([{ path: "/models/:section?/:name?", element: <ModelsPage /> }, { path: "/knowledge/:id?", element: <SourcesPage /> }, { path: "/skills/:id?", element: <SkillsPage /> }], { initialEntries: [path] })
  render(<TooltipProvider><EngineProvider><RouterProvider router={router} /></EngineProvider></TooltipProvider>)
  return router
}
const button = (name: string | RegExp) => screen.getByRole("button", { name }) as HTMLButtonElement
const click = async (el: Element) => { await act(async () => { fireEvent.click(el) }) }
/** Opens a part of the alias form. */
const part = async (name: string) => click(await screen.findByRole("tab", { name: new RegExp(`^${name}`) }))
const type = (el: Element, value: string) => fireEvent.change(el, { target: { value } })

it("a question to both sides of the comparison saves nothing of the alias", async () => {
  const rest = globalThis.fetch
  globalThis.fetch = (async (path: string, init?: RequestInit) => (path === "/v1/alias-check" ? json({ available: true, running: null, failed: null, results: {} }) : rest(path, init))) as typeof fetch
  open("/models/aliases/m-mix")
  await type(await screen.findByLabelText("Purpose"), "Half a sent")
  await part("Model")
  const ask = await screen.findByLabelText("Prompt for both")
  type(ask, "Say hello")
  await act(async () => { fireEvent.submit(ask.closest("form")!) })
  expect(writes.filter((w) => w.path.startsWith("/v1/lora/aliases"))).toEqual([])
})

describe("the looped form of an alias", () => {
  const row0 = ALIASES.aliases[1], data = ALIASES as { loop?: object }
  afterEach(() => { ALIASES.aliases[1] = row0; delete data.loop })
  const openWith = async (looped: boolean | number, loop = { min: 2, most: 3, runs: 2, default: 2 }) => {
    data.loop = loop
    ALIASES.aliases[1] = row("m-mix", { looped })
    open("/models/aliases/m-mix"); await part("Model")
  }
  const on = () => screen.getByRole("group", { name: "Also serve a looped form" }).querySelector("[aria-pressed=true]")!.textContent

  it("shows true as the setting's passes and keeps it through another change", async () => {
    await openWith(true)
    expect(on()).toBe("2 passes")
    await click(button("3 passes"))
    await click(button("2 passes"))      // back to what stands for true: no change
    expect(button("Save alias").disabled).toBe(true)
    await part("General")
    type(screen.getByLabelText("Purpose"), "New purpose")
    await click(button("Save alias"))
    expect(writes[0].body.looped).toBe(true)
  })
  it("saves a number, or off", async () => {
    await openWith(true)
    await click(button("3 passes"))
    await click(button("Save alias"))
    expect(writes[0].body.looped).toBe(3)
    await click(button("Off"))
    await click(button("Save alias"))
    expect(writes[1].body.looped).toBe(false)
  })
  it("offers no third pass when the loop file has none", async () => {
    await openWith(2, { min: 2, most: 2, runs: 2, default: 2 })
    expect(on()).toBe("2 passes")
    expect(screen.queryByRole("button", { name: "3 passes" })).toBeNull()
  })
  it("is the model's own loop where it has one: shows its passes and saves another number", async () => {
    const own = ALIASES as { layer_runs?: number }
    own.layer_runs = 3
    try {
      open("/models/aliases/m-mix"); await part("Model")
      const set = () => screen.getByRole("group", { name: "Passes of the model's loop" }).querySelector("[aria-pressed=true]")!.textContent
      expect(set()).toBe("3 passes")
      expect(screen.queryByText("Also serve a looped form")).toBeNull()
      await click(button("2 passes"))
      await click(button("Save alias"))
      expect(writes[0].body.defaults).toEqual({ layer_runs: 2 })
      await click(button("3 passes"))
      expect(set()).toBe("3 passes")
    } finally { delete own.layer_runs }
  })
})

describe("the loop guard of an alias", () => {
  const row0 = ALIASES.aliases[1], data = ALIASES as { loop_guard?: string }
  afterEach(() => { ALIASES.aliases[1] = row0; delete data.loop_guard })
  const openWith = async (engine: string | undefined, defaults: object) => {
    if (engine) data.loop_guard = engine
    ALIASES.aliases[1] = row("m-mix", { defaults })
    open("/models/aliases/m-mix"); await part("Model")
  }

  it("is saved as a default, and left out as the engine has it", async () => {
    await openWith("full", { top_k: 5 })
    const pick = screen.getByLabelText("Loop guard")
    expect(pick.textContent).toBe("As the engine is set")
    await pickOption(pick, "observe")
    await click(button("Save alias"))
    expect(writes[0].body.defaults).toEqual({ top_k: 5, loop_guard: "observe" })
    await pickOption(screen.getByLabelText("Loop guard"), "")
    await click(button("Save alias"))
    expect(writes[1]?.body.defaults ?? { top_k: 5 }).toEqual({ top_k: 5 })
  })
  it("says so when the engine is lower", async () => {
    await openWith("off", { loop_guard: "observe" })
    expect(screen.getByText("The engine's loop guard is set to Off, which is lower, so that counts for this alias too.")).toBeTruthy()
    cleanup()
    await openWith("observe", { loop_guard: "observe" })
    expect(screen.queryByText(/which is lower/)).toBeNull()
  })
  it("is not there on a server that does not know it", async () => {
    await openWith(undefined, {})
    expect(screen.queryByLabelText("Loop guard")).toBeNull()
  })
})

describe("thinking modes", () => {
  const row0 = ALIASES.aliases[1]
  afterEach(() => { ALIASES.aliases[1] = row0; delete (ALIASES as { thinking_switch?: boolean }).thinking_switch })
  const openWith = async (defaults: object) => {
    Object.assign(ALIASES, { thinking_switch: true }); ALIASES.aliases[1] = row("m-mix", { defaults })
    open("/models/aliases/m-mix"); await part("Model"); await screen.findByLabelText("Auto")
  }

  it("turns on the switch that auto needs only after a yes", async () => {
    await openWith({ thinking_switch: "off", top_k: 5 })
    await pickOption(screen.getByLabelText("Auto"), "model")
    expect(screen.getByText("Turn on “Change thinking without reading again” too?")).toBeTruthy()
    await click(button("Cancel"))
    expect(button("Save alias").disabled).toBe(true)
    await pickOption(screen.getByLabelText("Auto"), "model")
    await click(button("Turn both on"))
    await click(button("Save alias"))
    expect(writes[0].body.defaults).toEqual({ top_k: 5, thinking_modes: ["off", "low", "medium", "xhigh"], auto_thinking: { by: "model", start: "xhigh" }, reasoning_effort: "auto" })
  })
  it("turning that switch off asks to turn auto off too", async () => {
    await openWith({ thinking_modes: ["off", "low"], auto_thinking: { by: "decision", start: "low" }, reasoning_effort: "auto" })
    await click(screen.getByRole("switch", { name: "Change thinking without reading again" }))
    await click(button("Turn both off"))
    await click(button("Save alias"))
    expect(writes[0].body.defaults).toEqual({ thinking_modes: ["off", "low"], reasoning_effort: "low", thinking_switch: "off" })
  })
})

describe("alias page", () => {
  it("saves the changed fields, with a weight only where it differs from the adapter's default", async () => {
    open("/models/aliases/m-mix")
    const purpose = await screen.findByLabelText("Purpose")
    expect(button("Save alias").disabled).toBe(true)
    type(purpose, "New purpose")
    await part("Adapters")
    const strength = await screen.findByLabelText("Strength of stem, number") as HTMLInputElement
    await waitFor(() => expect(strength.value).toBe("0.5"))
    type(strength, "1")
    await click(button("Save alias"))
    await waitFor(() => expect(writes).toHaveLength(1))
    expect(writes[0].path).toBe("/v1/lora/aliases/m-mix")
    expect(writes[0].body).toMatchObject({ name: "m-mix", purpose: "New purpose", weights: { stem: 1 }, adapters: ["stem"] })
  })
  it("asks before leaving with changes, and stays on Cancel", async () => {
    const router = open("/models/aliases/m-mix")
    type(await screen.findByLabelText("Purpose"), "Half written")
    await click(screen.getByRole("link", { name: /All aliases/ }))
    const dialog = await screen.findByRole("dialog")
    await click(within(dialog).getByRole("button", { name: "Cancel" }))
    expect(router.state.location.pathname).toBe("/models/aliases/m-mix")
    await click(screen.getByRole("link", { name: /All aliases/ }))
    await click(within(await screen.findByRole("dialog")).getByRole("button", { name: "Discard changes" }))
    await waitFor(() => expect(router.state.location.pathname).toBe("/models"))
    expect(writes).toHaveLength(0)
  })
  it("creates a copy and lands on it", async () => {
    const router = open("/models/aliases/new?from=m-mix")
    expect((await screen.findByLabelText("Model id") as HTMLInputElement).value).toBe("m-mix-copy")
    await click(button("Create alias"))
    await waitFor(() => expect(router.state.location.pathname).toBe("/models/aliases/m-mix-copy"))
    expect(writes[0]).toMatchObject({ path: "/v1/lora/aliases", body: { name: "m-mix-copy", adapters: ["stem"] } })
  })
  it("starts an alias with the adapter the link names", async () => {
    const router = open("/models/aliases/new?adapter=stem")
    const name = (await screen.findByLabelText("Model id") as HTMLInputElement).value
    expect(name.endsWith("stem")).toBe(true)
    await click(button("Create alias"))
    await waitFor(() => expect(router.state.location.pathname).toBe(`/models/aliases/${name}`))
    expect(writes[0]).toMatchObject({ path: "/v1/lora/aliases", body: { name, adapters: ["stem"] } })
  })
  it("deletes only after the dialog", async () => {
    const router = open("/models/aliases/m-mix")
    await click(await screen.findByRole("button", { name: "Delete alias" }))
    expect(writes).toHaveLength(0)
    await click(within(await screen.findByRole("dialog")).getByRole("button", { name: "Delete alias" }))
    await waitFor(() => expect(router.state.location.pathname).toBe("/models"))
    expect(writes.map((w) => w.path)).toEqual(["/v1/lora/aliases/m-mix/delete"])
  })
  it("adds a skill from the sheet without saving the alias, and attaches it", async () => {
    open("/models/aliases/m-mix")
    type(await screen.findByLabelText("Purpose"), "Half written")
    await part("Skills")
    await click(button("Add from skills.sh"))
    type(await screen.findByLabelText("Source"), "o/repo")
    await click(button("Add skill"))
    await click(await screen.findByRole("button", { name: "Add 2 skills" }))
    await screen.findByRole("switch", { name: "Always load two" })
    expect(writes.map((w) => w.path)).toEqual(["/v1/skills", "/v1/skills"])
  })
  it("shows a protected alias with the reason and no form", async () => {
    open("/models/aliases/m-base")
    await screen.findByText(/This is a protected base alias, so it cannot be changed or deleted/)
    expect(screen.queryByRole("button", { name: "Save alias" })).toBeNull()
  })
})

describe("libraries", () => {
  it("updates an adapter only after the dialog", async () => {
    open("/models/adapters")
    await click(await screen.findByRole("button", { name: "Update to bbbbbbbb" }))
    expect(writes).toHaveLength(0)
    await click(within(await screen.findByRole("dialog")).getByRole("button", { name: "Update adapter" }))
    await waitFor(() => expect(writes.map((w) => w.path)).toEqual(["/v1/lora/stem/update"]))
  })
  it("says how full the seats are, and saves a default strength", async () => {
    open("/models/adapters")
    await screen.findByText(/3 of 29 seats used/)
    expect(screen.getByText("Takes a seat when used")).toBeTruthy()
    fireEvent.keyDown(button("Actions for stem"), { key: "Enter" })
    await click(await screen.findByRole("menuitem", { name: "Default strength…" }))
    const dialog = await screen.findByRole("dialog")
    expect((within(dialog).getByRole("button", { name: "Save strength" }) as HTMLButtonElement).disabled).toBe(true)
    type(within(dialog).getByLabelText("Strength of stem, number"), "0.8")
    await click(within(dialog).getByRole("button", { name: "Save strength" }))
    await waitFor(() => expect(writes).toEqual([{ path: "/v1/lora/stem/set", body: { strength: 0.8 } }]))
  })
  it("switches an adapter to 8 bits and follows the conversion", async () => {
    const usual = globalThis.fetch
    let op = null as Record<string, unknown> | null, bits = 16
    globalThis.fetch = (async (path: string, init: RequestInit = {}) => {
      if (path === "/v1/lora") return json({ ...ADAPTERS, operation: op, adapters: [{ ...ADAPTERS.adapters[0], bits }] })
      if (path !== "/v1/lora/stem/set") return usual(path, init)
      writes.push({ path, body: JSON.parse(String(init.body)) })
      op = { id: 4, kind: "convert", adapter: "stem", state: "running", step: "converting for the engine", steps: ["converting for the engine"], error: null, finished: null }
      return json({ operation: op })
    }) as typeof fetch
    open("/models/adapters")
    fireEvent.keyDown(await screen.findByRole("button", { name: "Actions for stem" }), { key: "Enter" })
    await click(await screen.findByRole("menuitem", { name: "16-bit or 8-bit…" }))
    const dialog = await screen.findByRole("dialog")
    expect((within(dialog).getByRole("button", { name: "Switch to 8-bit" }) as HTMLButtonElement).disabled).toBe(true)
    await click(within(dialog).getByRole("button", { name: "8-bit" }))
    expect(dialog.textContent).toContain("about 1 KiB on card 0")
    await click(within(dialog).getByRole("button", { name: "Switch to 8-bit" }))
    await within(dialog).findByText("Running: converting for the engine")
    expect(writes).toEqual([{ path: "/v1/lora/stem/set", body: { bits: 8 } }])
    op = { ...op, state: "failed", error: "canary failed: empty" }
    await waitFor(() => expect(dialog.textContent).toContain("Could not switch, so it stays 16-bit. canary failed: empty"), { timeout: 3000 })
    op = { ...op, state: "done", error: null }
    bits = 8
    await waitFor(() => expect(dialog.textContent).toContain("Now 8-bit"), { timeout: 8000 })
  }, 15_000)
  it("adds an adapter at 8 bits", async () => {
    open("/models/adapters")
    await click(await screen.findByRole("button", { name: "Add adapter" }))
    const sheet = await screen.findByRole("dialog")
    type(within(sheet).getByLabelText("Repository"), "o/new")
    type(within(sheet).getByLabelText("Adapter id"), "new")
    await click(within(sheet).getByRole("button", { name: "8-bit" }))
    await click(within(sheet).getByRole("button", { name: "Add adapter" }))
    await waitFor(() => expect(writes).toEqual([{ path: "/v1/lora/add", body: { repo: "o/new", id: "new", bits: 8 } }]))
  })
  it("removes an adapter naming its aliases, and asks again when the server names others", async () => {
    const usual = globalThis.fetch
    globalThis.fetch = (async (path: string, init: RequestInit = {}) => {
      const body = init.body ? JSON.parse(String(init.body)) : undefined
      if (path !== "/v1/lora/stem/remove" || body.aliases.length === 2) return usual(path, init)
      writes.push({ path, body })
      return new Response(JSON.stringify({ error: { message: "in use" }, aliases: ["m-mix", "m-late"] }), { status: 409 })
    }) as typeof fetch
    open("/models/adapters")
    fireEvent.keyDown(await screen.findByRole("button", { name: "Actions for stem" }), { key: "Enter" })
    await click(await screen.findByRole("menuitem", { name: "Remove adapter" }))
    const dialog = await screen.findByRole("dialog")
    expect(writes).toHaveLength(0)
    await click(within(dialog).getByRole("button", { name: "Remove adapter" }))
    await within(dialog).findByText("m-mix, m-late")
    await click(within(dialog).getByRole("button", { name: "Remove adapter" }))
    await waitFor(() => expect(writes.map((w) => w.body)).toEqual([{ aliases: ["m-mix"] }, { aliases: ["m-mix", "m-late"] }]))
    await waitFor(() => expect(screen.queryByRole("dialog")).toBeNull())
  })
  it("says when GitHub's limit is over, in the reader's time, with the way to the token", async () => {
    const until = 1_800_000_000, update = { error: "check failed: GitHub's limit is reached until 08:00 UTC", limit: { until, named: false } }, at = new Date((until + 59) * 1000).toTimeString().slice(0, 5)
    skills = [{ id: "s", name: "Shown", update }]
    refusal = { error: { message: "raw", limit: { until, named: true } } }
    open("/skills")
    const line = await screen.findByText(/reached until/)
    expect([line.textContent, line.querySelector("a")!.getAttribute("href")]).toEqual([`GitHub’s limit is reached until ${at}; a token raises it`, "/engine/settings?open=access"])
    expect(screen.getByText("Update check waits")).toBeDefined()
    await click(screen.getAllByRole("button", { name: "Add from skills.sh" })[0])
    type(screen.getByLabelText("Source"), "o/pack")
    await click(button("Add skill"))
    expect((await screen.findByRole("alert")).textContent).toBe(`GitHub’s limit is reached until ${at}`)
  })
  it("asks which skills of a repository to add", async () => {
    open("/skills")
    await click((await screen.findAllByRole("button", { name: "Add from skills.sh" }))[0])
    type(await screen.findByLabelText("Source"), "o/repo")
    await click(button("Add skill"))
    await click(await screen.findByRole("checkbox", { name: /^two/ }))
    await click(button("Add 1 skill"))
    await waitFor(() => expect(writes).toHaveLength(2))
    expect(writes[1].body).toEqual({ source: "o/repo", pick: ["one"] })
  })
})

describe("status and auto generate", () => {
  it("switches an adapter between live and testing", async () => {
    open("/models/adapters")
    const group = await screen.findByRole("group", { name: "Status of stem" })
    expect(within(group).getByRole("button", { name: "Live" }).getAttribute("aria-pressed")).toBe("true")
    await click(within(group).getByRole("button", { name: "Testing" }))
    await waitFor(() => expect(writes).toEqual([{ path: "/v1/lora/stem/set", body: { status: "testing" } }]))
  })
  it("offers the adapter's own testing alias in the same step as going live", async () => {
    const usual = globalThis.fetch
    globalThis.fetch = (async (path: string, init: RequestInit = {}) => {
      if (init.method !== "POST" && path === "/v1/lora") return json({ ...ADAPTERS, adapters: [{ ...ADAPTERS.adapters[0], status: "testing" }] })
      if (init.method !== "POST" && path === "/v1/lora/aliases") return json({ ...ALIASES, aliases: [row("m-stem", { status: "testing" })] })
      return usual(path, init)
    }) as typeof fetch
    open("/models/adapters")
    const group = await screen.findByRole("group", { name: "Status of stem" })
    await click(within(group).getByRole("button", { name: "Live" }))
    const dialog = await screen.findByRole("dialog")
    expect((within(dialog).getByRole("checkbox", { name: /Also make alias m-stem live/ }) as HTMLInputElement).checked).toBe(true)
    expect(writes).toHaveLength(0)
    await click(within(dialog).getByRole("button", { name: "Mark live" }))
    await waitFor(() => expect(writes).toEqual([{ path: "/v1/lora/stem/set", body: { status: "live" } }, { path: "/v1/lora/aliases/m-stem", body: { status: "live" } }]))
  })
  it("starts a job from the new-alias form, follows it and makes the alias live", async () => {
    const usual = globalThis.fetch, made = row("m-sea", { status: "testing", adapters: ["stem"], generated: { at: "", why: "Because.", request: "the sea" } })
    let job = null as Record<string, unknown> | null
    globalThis.fetch = (async (path: string, init: RequestInit = {}) => {
      if (path === "/v1/lora/aliases" && init.method !== "POST") return json({ ...ALIASES, aliases: [...ALIASES.aliases, ...(job ? [made] : [])] })
      if (path !== "/v1/lora/auto") return usual(path, init)
      if (init.method === "POST") {
        writes.push({ path, body: JSON.parse(String(init.body)) })
        job = { id: "j1", state: "done", step: "trying test prompt 3 of 3", steps: [], error: null, description: "the sea", alias: "m-sea", why: "Because.", warnings: [], tests: [{ prompt: "Tide?", reply: "Water." }] }
      }
      return json({ job })
    }) as typeof fetch
    const router = open("/models/aliases/new")
    await click(await screen.findByRole("button", { name: "Auto generate" }))
    type(await screen.findByLabelText("What the alias is for"), "the sea")
    await click(button("Confirm"))
    await waitFor(() => expect(router.state.location.pathname).toBe("/models"))
    expect(writes[0]).toEqual({ path: "/v1/lora/auto", body: { description: "the sea" } })
    const strip = await screen.findByRole("region", { name: "Auto generate" })
    await within(strip).findByText("Because.")
    await click(await within(strip).findByRole("button", { name: "Make live" }))
    await waitFor(() => expect(writes[1]).toEqual({ path: "/v1/lora/aliases/m-sea", body: { status: "live" } }))
  })
})

describe("try it", () => {
  it("joins the streamed pieces and reports a stream error", async () => {
    const sse = (...chunks: object[]) => new Response(chunks.map((c) => `data: ${JSON.stringify(c)}\n\n`).join("") + "data: [DONE]\n\n")
    const delta = (d: object) => ({ choices: [{ delta: d }] })
    let sent: any
    globalThis.fetch = (async (_: string, init: RequestInit) => { sent = JSON.parse(String(init.body)); return sse(delta({ reasoning_content: "hm" }), delta({ content: "Hi " }), delta({ content: "there" })) }) as typeof fetch
    const reply = await streamReply("m-mix", [{ role: "user", content: "x" }], 0.7, new AbortController().signal, () => {})
    expect(reply).toEqual({ text: "Hi there", thinking: "hm" })
    expect(sent).toMatchObject({ model: "m-mix", stream: true, reasoning_effort: "none", max_tokens: 1024 })
    globalThis.fetch = (async () => sse({ error: { message: "no slot" } })) as unknown as typeof fetch
    expect(streamReply("m-mix", [], 0.7, new AbortController().signal, () => {})).rejects.toThrow("no slot")
  })
})
