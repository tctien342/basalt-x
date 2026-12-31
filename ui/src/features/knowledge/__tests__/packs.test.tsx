/** Packs on an alias against a fake fetch that answers as ple-pack-format.md says. */
import { act, cleanup, fireEvent, render, screen, waitFor, within } from "@testing-library/react"
import { createMemoryRouter, RouterProvider } from "react-router"
import { afterEach, beforeEach, describe, expect, it } from "bun:test"

import { TooltipProvider } from "@/components/ui/tooltip"
import { runTool } from "@/features/chat/tools"
import ModelsPage from "@/features/models"
import SourcesPage from "@/features/knowledge"
import SkillsPage from "@/features/models/SkillsPage"
import { MEMORISED } from "@/features/train/domain"
import { changed, rowsOf, sharedText, testLines, type Pack, type PacksData } from "../packData"
import { pickOption } from "../../../test-select"

const pack = (over: Partial<Pack> = {}): Pack => ({ name: "React", status: "live", version: 2, digest: "d1", rows: 14032, bytes: 2_500_000, state: "ready", hit: 0.031, used_by: [{ alias: "m", on: true }, { alias: "other", on: false }], origin: { type: "trained", source: "react", version: 5 },
  tests: { free_questions: "35 of 98" }, versions: [{ version: 2, digest: "d1", rows: 14032 }, { version: 1, digest: "d0", rows: 13000 }], ...over })
const DATA: PacksData = { packs: { nextjs: pack({ name: "Next.js", hit: null, strength: 0.8, used_by: [], digest: "d2" }), react: pack() }, aliases: { m: [{ id: "react", on: true, strength: 1.2 }] } }
const SHARED = { rows: 20000, shared: 1204, pairs: [{ a: "nextjs", b: "react", rows: 1204, stronger: "react" }] }

let writes: { path: string; body: any }[] = [], reads: Record<string, unknown> = {}, refusal: unknown = null
const realFetch = globalThis.fetch
const json = (data: unknown, status = 200) => new Response(JSON.stringify(data), { status, headers: { "Content-Type": "application/json" } })
beforeEach(() => {
  writes = []; refusal = null
  reads = { "/v1/knowledge": { available: true, reason: null, sources: [] }, "/v1/ple/packs": structuredClone(DATA), "/v1/ple/shared?alias=m": SHARED, "/v1/lora/aliases": { aliases: [{ name: "m" }, { name: "other" }] } }
  globalThis.fetch = (async (path: string, init: RequestInit = {}) => {
    if (init.method !== "POST") return path in reads ? json(reads[path]) : json({ error: { message: "not found" } }, 404)
    const body = JSON.parse(String(init.body))
    writes.push({ path, body })
    if (refusal) return json(refusal, 409)
    if (path === "/v1/ple/aliases/set") (reads["/v1/ple/packs"] as PacksData).aliases[body.alias] = body.packs
    return json({})
  }) as typeof fetch
})
afterEach(() => { cleanup(); globalThis.fetch = realFetch })
const open = (path: string) => {
  const router = createMemoryRouter([{ path: "/models/:section?/:name?", element: <ModelsPage /> }, { path: "/knowledge/:id?", element: <SourcesPage /> }, { path: "/skills/:id?", element: <SkillsPage /> }], { initialEntries: [path] })
  render(<TooltipProvider><RouterProvider router={router} /></TooltipProvider>)
  return router
}
const click = async (el: Element) => { await act(async () => { fireEvent.click(el) }) }

const BESIDE = [
  { key: "on_request", type: "choice", label: "When a chat arrives", help: "Pause or keep.", default: "pause", choices: [{ value: "pause", label: "Pause the training" }, { value: "keep", label: "Keep training" }] },
  { key: "resume_after_s", type: "int", min: 10, max: 3600, label: "Go on after, in seconds", help: "How long.", default: 60 },
  { key: "prepare", type: "choice", label: "Prepare data by itself", help: "When.", default: "idle", choices: [{ value: "idle", label: "When idle, day and night" }, { value: "night", label: "At night only" }, { value: "ask", label: "Only when I start it" }] },
]
const WINDOW = { start: "23:00", end: "07:00", tz: "UTC", enabled: true, idle_min: 10, on_request: "pause", resume_after_s: 60, prepare: "idle" }
const training = (settings?: unknown) => {
  reads["/v1/train"] = { available: true, runner: { state: "training", job: "p", why: null, card: "lent" }, window: WINDOW, jobs: [], queue: [] }
  reads["/v1/train/defaults"] = { config: {}, settings: [], ...(settings ? { server_settings: settings } : {}) }
}

describe("packs in words", () => {
  it("lists every pack for an alias, and sends only what belongs to it", () => {
    expect(rowsOf(DATA, "m")).toEqual([{ id: "react", on: true, strength: 1.2 }, { id: "nextjs", on: false, strength: 0.8 }])
    expect(changed(DATA, "m", "react", { on: false })).toEqual([{ id: "react", on: false, strength: 1.2 }])
    expect(changed(DATA, "m", "nextjs", { on: true })).toEqual([{ id: "react", on: true, strength: 1.2 }, { id: "nextjs", on: true }])
    expect(changed(DATA, "m", "react", { strength: 1 })).toEqual([{ id: "react", on: true }])
    expect(sharedText(SHARED.pairs[0], DATA.packs)).toBe("Next.js and React change 1,204 rows in common; React is stronger there")
    expect(sharedText({ ...SHARED.pairs[0], stronger: null }, DATA.packs)).toBe("Next.js and React change 1,204 rows in common, both as strongly")
  })
})

describe("packs on the page", () => {
  it("says which names a pack did not memorise, and marks them among those that wake it", async () => {
    const tests = { all: 3, learnt: 2, missed: ["cache life"], weak: ["cache life"] }
    expect(testLines(tests)).toEqual(["2 of 3 names memorised", MEMORISED, "Not memorised: cache life", "Short names, found less reliably: cache life"])
    expect([testLines({ all: 1, learnt: 1, missed: [], weak: [] }), testLines({ free_questions: "35 of 98" }), testLines(null)]).toEqual([["1 of 1 name memorised", MEMORISED], ["free questions: 35 of 98"], []])
    reads["/v1/ple/packs"] = { packs: { react: pack({ tests, versions: [{ version: 2, digest: "d1", rows: 14032, tests }] }) }, aliases: {} }
    reads["/v1/knowledge/sources/react"] = { learnt: { v: 5 }, names: ["cache life", "request proxy", "route handler"] }
    open("/knowledge?pack=react")
    expect(await screen.findByText("Not memorised: cache life")).toBeDefined()
    expect(await screen.findByText("cache life (not memorised), request proxy, route handler")).toBeDefined()
    expect(screen.getByText(/14,032 rows, 2 of 3 names memorised/)).toBeDefined()
  })
  it("shows nothing for an engine without packs", async () => {
    delete reads["/v1/ple/packs"]
    open("/knowledge")
    await screen.findByText("No sources yet")
    expect(screen.queryByText("Packs")).toBeNull()
  })
  it("switches a pack on, says what it shares, and saves a strength when the slider is let go", async () => {
    open("/knowledge")
    const onM = await screen.findByRole("list", { name: "Packs on m" })
    expect(onM.textContent).toContain("Stock table")
    expect([onM.textContent!.includes("hit 3%"), onM.textContent!.includes("hit –")]).toEqual([true, true])
    await click(screen.getByRole("switch", { name: "Next.js on this alias" }))
    expect(writes).toEqual([{ path: "/v1/ple/aliases/set", body: { alias: "m", packs: [{ id: "react", on: true, strength: 1.2 }, { id: "nextjs", on: true }] } }])
    expect(await screen.findByText("Next.js and React change 1,204 rows in common; React is stronger there.")).toBeDefined()
    const slider = screen.getByLabelText("Strength of React") as HTMLInputElement
    await act(async () => { fireEvent.change(slider, { target: { value: "0.5" } }) })
    await act(async () => { fireEvent.change(slider, { target: { value: "0.4" } }) })
    expect(writes.length).toBe(1)
    await act(async () => { fireEvent.pointerUp(slider) })
    expect(writes[1].body.packs[0]).toEqual({ id: "react", on: true, strength: 0.4 })
    refusal = { error: { message: "the engine is busy" } }
    await waitFor(() => expect((screen.getByLabelText("Strength of React") as HTMLInputElement).value).toBe("0.4"))
    await act(async () => { fireEvent.change(slider, { target: { value: "2" } }) })
    await act(async () => { fireEvent.keyUp(slider) })
    await waitFor(() => expect((screen.getByLabelText("Strength of React") as HTMLInputElement).value).toBe("0.4"))
  })
  it("goes back to an older version in one click, and does not remove a pack in use", async () => {
    const router = open("/knowledge?pack=react")
    const sheet = within(await screen.findByRole("dialog"))
    expect(sheet.getByText("free questions: 35 of 98")).toBeDefined()
    expect((sheet.getByRole("button", { name: "Remove pack" }) as HTMLButtonElement).disabled).toBe(true)
    await click(sheet.getByRole("button", { name: "Use version 1" }))
    expect(writes).toEqual([{ path: "/v1/ple/packs/version", body: { id: "react", version: 1 } }])
    expect(sheet.getByText("m")).toBeDefined()                       // not the alias that has it switched off
    await click(sheet.getByRole("button", { name: "Mark testing" }))
    expect(writes[1]).toEqual({ path: "/v1/ple/packs/edit", body: { id: "react", status: "testing" } })
    await click(sheet.getByRole("button", { name: "Close" }))
    expect(router.state.location.search).toBe("")
  })
  it("shows the names that wake a pack, while its source still has the text it was taught", async () => {
    reads["/v1/knowledge/sources/react"] = { id: "react", learnt: { v: 5 }, names: ["Activity", "useOptimistic"] }
    open("/knowledge?pack=react")
    const sheet = within(await screen.findByRole("dialog"))
    expect(await sheet.findByText("Names that wake it (2)")).toBeDefined()
    expect(sheet.getByText("Activity, useOptimistic")).toBeDefined()
    cleanup()
    reads["/v1/knowledge/sources/react"] = { id: "react", learnt: { v: 6 }, names: ["Fragment"] }
    open("/knowledge?pack=react")
    expect((await screen.findByRole("dialog")).textContent).toContain("Name the thing in the question")
    await act(async () => { await new Promise((r) => setTimeout(r, 20)) })
    expect(screen.queryByText(/Names that wake it/)).toBeNull()
  })
  it("imports from a link", async () => {
    open("/knowledge")
    await click(await screen.findByRole("button", { name: "Import pack" }))
    fireEvent.change(screen.getByLabelText("Link"), { target: { value: "https://huggingface.co/a/b" } })
    await click(within(screen.getByRole("dialog")).getByRole("button", { name: "Import pack" }))
    expect(writes).toEqual([{ path: "/v1/ple/packs/import", body: { link: "https://huggingface.co/a/b" } }])
  })
  it("shows no training settings on a server that sends none", async () => {
    training()
    open("/knowledge")
    await screen.findByText("Stock table")
    expect(screen.queryByText("While a pack is trained")).toBeNull()
  })
  it("sets what training does while somebody chats", async () => {
    training(BESIDE)
    open("/knowledge")
    const choice = await screen.findByLabelText("When a chat arrives"), wait = screen.getByLabelText("Go on after, in seconds")
    expect(screen.getByText(/being trained on card 1/)).toBeDefined()
    await pickOption(choice, "keep")
    fireEvent.change(wait, { target: { value: "5" } })
    await act(async () => { fireEvent.blur(wait) })
    expect(screen.getByText("A whole number from 10 to 3600")).toBeDefined()
    fireEvent.change(wait, { target: { value: "120" } })
    await act(async () => { fireEvent.blur(wait) })
    expect(writes).toEqual([{ path: "/v1/train/queue", body: { window: { on_request: "keep" } } }, { path: "/v1/train/queue", body: { window: { resume_after_s: 120 } } }])
  })
  it("sets when data are prepared, at the night queue", async () => {
    training(BESIDE)
    open("/models/training")
    const when = await screen.findByLabelText("Prepare data by itself")
    await pickOption(when, "ask")
    expect(writes).toEqual([{ path: "/v1/train/queue", body: { window: { prepare: "ask" } } }])
  })
  it("sets it from the chat only after approval", async () => {
    let card: string[] = []
    const run = (a: unknown, yes = true) => runTool("set_training_beside_chats", JSON.stringify(a), { approve: async (c) => { card = c.details ?? []; return yes } }) as Promise<any>
    training()
    expect((await run({ on_request: "keep" })).error).toContain("no such settings")
    training(BESIDE)
    await run({ on_request: "keep", resume_after_s: 90 }, false)
    expect([card, writes.length]).toEqual([["When a chat arrives: Keep training", "Go on after, in seconds: 90"], 0])
    expect(await run({ on_request: "keep" })).toMatchObject({ ok: true })
    expect(writes).toEqual([{ path: "/v1/train/queue", body: { window: { on_request: "keep" } } }])
  })
  it("changes the packs of an alias from the chat only after approval", async () => {
    let card: string[] = []
    const run = (packs: unknown, yes = true) => runTool("set_alias_packs", JSON.stringify({ alias: "m", packs }), { approve: async (c) => { card = c.details ?? []; return yes } }) as Promise<any>
    expect((await run([{ id: "nothing", on: true }])).error).toContain("the ids are nextjs, react")
    expect((await run([{ id: "react", on: true, strength: 3 }])).error).toContain("strength 0 to 2")
    await run([{ id: "nextjs", on: true }], false)
    expect([card, writes.length]).toEqual([["Next.js on, strength 0.8", "React taken off"], 0])
    expect(await run([{ id: "nextjs", on: true }, { id: "react", on: false }])).toMatchObject({ ok: true, shared: ["Next.js and React change 1,204 rows in common; React is stronger there"] })
    expect(writes[0].body).toEqual({ alias: "m", packs: [{ id: "nextjs", on: true }, { id: "react", on: false }] })
  })
})
