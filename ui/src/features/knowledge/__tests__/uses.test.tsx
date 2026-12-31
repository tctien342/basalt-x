/** The two uses of a source on its page, in the list, when it is added, and the search, against a fake fetch. */
import { act, cleanup, fireEvent, render, screen, waitFor, within } from "@testing-library/react"
import { createMemoryRouter, RouterProvider } from "react-router"
import { afterEach, beforeEach, expect, it } from "bun:test"

import { TooltipProvider } from "@/components/ui/tooltip"
import ModelsPage from "@/features/models"
import SourcesPage from "@/features/knowledge"
import SkillsPage from "@/features/models/SkillsPage"
import type { SourceDetail } from "../domain"

const NOW = Date.now() / 1000
const source = (over: Partial<SourceDetail> = {}): SourceDetail => ({
  id: "gdb", name: "GDB manual", kind: "link", link: "https://gdb.example/doc", how: "its links", licence: null, commit: null, every_h: 24, pages: 2, chars: 4000, version: 2, changed: NOW - 7200, note: "", created: NOW - 9000,
  state: "idle", progress: null, last: { at: NOW - 3600, ok: true }, next: NOW + 82_800, checks: [], versions: [], subject: "GDB", learn: null, learnt: null, writing: null, page_list: [], pack: { seconds: null, job: null, why: null },
  index: { state: "ready", passages: 40, vectors: 40, at: NOW, error: null }, about: "", trainable: true, why_not: null, origin_note: null, looked_up_by: ["m-coder"], ...over,
})
const passage = (n: number, over: object = {}) => ({ id: `gdb:${n}`, source: "gdb", source_name: "GDB manual", title: "Set Watchpoints", heading: `Watchpoints › Part ${n}`, text: `Part ${n} tells how a watchpoint stops.`, link: "https://gdb.example/doc/w", at: 1798100702, score: 1, ...over })
let writes: { path: string; body: any }[], reads: Record<string, unknown>, answers: Record<string, [unknown, number?]>
const real = globalThis.fetch
beforeEach(() => {
  writes = []; reads = {}; answers = {}
  globalThis.fetch = (async (path: string, init: RequestInit = {}) => {
    const json = (data: unknown, status = 200) => new Response(JSON.stringify(data), { status })
    if (init.method === "POST") { writes.push({ path, body: JSON.parse(String(init.body)) }); return json(...((answers[path] ?? [{}]) as [unknown, number?])) }
    return path in reads ? json(reads[path]) : json({ error: { message: "not found" } }, 404)
  }) as typeof fetch
})
afterEach(() => { cleanup(); globalThis.fetch = real })
function open(path: string, sources: SourceDetail[]) {
  reads["/v1/knowledge"] = { available: true, reason: null, sources, files: [".md"], languages: { en: "English" }, trained: ["en"], who: {} }
  for (const s of sources) reads[`/v1/knowledge/sources/${s.id}`] = s
  const router = createMemoryRouter([{ path: "/models/:section?/:name?", element: <ModelsPage /> }, { path: "/knowledge/:id?", element: <SourcesPage /> }, { path: "/skills/:id?", element: <SkillsPage /> }], { initialEntries: [path] })
  render(<TooltipProvider><RouterProvider router={router} /></TooltipProvider>)
  return router
}
const click = async (el: Element) => { await act(async () => { fireEvent.click(el) }) }
const type = (el: Element, value: string) => fireEvent.change(el, { target: { value } })
const panel = async (name: string) => within((await screen.findByRole("heading", { name })).closest("section")!)

it("shows both uses, and training is an offer beside looking up", async () => {
  open("/knowledge/gdb", [source()])
  const look = await panel("Look up"), pack = await panel("Pack")
  expect(look.getByText("Ready")).toBeTruthy()
  expect(look.getByText("40 passages, found by their words and their meaning.")).toBeTruthy()
  expect(look.getByRole("link", { name: "m-coder" }).getAttribute("href")).toBe("/models/aliases/m-coder?part=knowledge")
  expect(pack.getByText("None yet")).toBeTruthy()
  expect(pack.getByRole("navigation", { name: "The way to a pack" })).toBeTruthy()
  expect(screen.queryByRole("navigation", { name: "From the source to its use" })).toBeNull()
  expect(screen.getByRole("button", { name: "Write learning text" })).toBeTruthy()
})

it("offers no training step for a source that is only looked up, and says why", async () => {
  const learnt = { v: 2, at: NOW, facts: 40, rows: 5, error: null }
  open("/knowledge/gdb", [source({ trainable: false, why_not: "text by Claude is in it, and that must not become training text", origin_note: "claude", learnt })])
  expect(await screen.findByText("Text by Claude is in it, and that must not become training text.")).toBeTruthy()
  expect(await screen.findByRole("heading", { name: "Try a search" })).toBeTruthy()
  for (const name of [/learning text/i, /train/i, /write again/i, /tonight/i, /advisor/i]) expect(screen.queryByRole("button", { name })).toBeNull()
  expect(screen.queryByRole("navigation", { name: /way/ })).toBeNull()
})

it("marks text by Claude at once, and takes the mark away only after a question", async () => {
  open("/knowledge/gdb", [source()])
  await click(await screen.findByRole("switch", { name: "Text by Claude is in it" }))
  expect(writes).toEqual([{ path: "/v1/knowledge/sources/gdb/edit", body: { origin_note: "claude" } }])
  cleanup(); writes = []
  open("/knowledge/gdb", [source({ origin_note: "claude", trainable: false, why_not: "x" })])
  await click(await screen.findByRole("switch", { name: "Text by Claude is in it" }))
  expect(writes).toEqual([])
  await click(screen.getByRole("button", { name: "There is none" }))
  expect(writes).toEqual([{ path: "/v1/knowledge/sources/gdb/edit", body: { origin_note: null, sure: true } }])
})

it("saves what the set is good for", async () => {
  open("/knowledge/gdb", [source()])
  await click(await screen.findByRole("button", { name: "Say it" }))
  type(screen.getByLabelText("Good for"), "How to use\nGDB ")
  await click(screen.getByRole("button", { name: "Save line" }))
  expect(writes).toEqual([{ path: "/v1/knowledge/sources/gdb/edit", body: { about: "How to use GDB" } }])
})

it("searches one source, marks the words, and opens a passage with what is around it", async () => {
  answers["/v1/knowledge/search"] = [{ passages: [passage(2)], ms: 24, how: "words+meaning" }]
  const beside = (n: number) => { const { id, heading, text } = passage(n); return { id, heading, text } }
  reads["/v1/knowledge/passage?id=gdb%3A2&around=2"] = { ...passage(2), before: "gdb:1", after: null, around: { before: [beside(0), beside(1)], after: [] } }
  reads["/v1/knowledge/passage?id=gdb%3A1&around=2"] = { ...passage(1), before: "gdb:0", after: "gdb:2", around: { before: [beside(0)], after: [beside(2)] } }
  const router = open("/knowledge/gdb", [source()])
  type(await screen.findByLabelText("Ask as the model would"), " watchpoints ")
  await click(screen.getByRole("button", { name: "Search" }))
  expect(writes).toEqual([{ path: "/v1/knowledge/search", body: { query: "watchpoints", sources: ["gdb"] } }])
  expect(await screen.findByText("1 passage in 24 ms, by words and meaning")).toBeTruthy()
  expect(router.state.location.search).toBe("?ask=watchpoints")
  const list = within(screen.getByRole("list", { name: "Passages found" }))
  expect([...list.getByRole("listitem").querySelectorAll("mark")].map((m) => m.textContent)).toEqual(["Watchpoints", "watchpoint"])
  expect(list.getByRole("link").getAttribute("href")).toBe("https://gdb.example/doc/w")
  await click(list.getByRole("button"))
  const sheet = within(await screen.findByRole("dialog"))
  expect(await sheet.findByText("Part 1 tells how a watchpoint stops.")).toBeTruthy()
  expect(sheet.getByRole("region", { name: "The passage" }).querySelector("mark")!.textContent).toBe("watchpoint")
  expect(sheet.queryByRole("button", { name: "Show more after it" })).toBeNull()
  await click(sheet.getByRole("button", { name: "Show more before it" }))
  expect(await sheet.findByText("Part 0 tells how a watchpoint stops.")).toBeTruthy()
  expect(sheet.getAllByRole("region")).toHaveLength(3)
  expect(sheet.queryByRole("button", { name: "Show more before it" })).toBeNull()
})

it("says whether and how long the model put the passages in order, with the way to the settings", async () => {
  answers["/v1/knowledge/search"] = [{ passages: [passage(1), passage(2)], ms: 3040, how: "words", reranked: true, rerank_ms: 2510 }]
  open("/knowledge/gdb?ask=stop", [source()])
  expect((await screen.findByRole("status")).textContent).toBe("2 passages in 3.0 s, by words, then put in order by the model (2.5 s of it). Change how many")
  expect(screen.getByRole("link", { name: "Change how many" }).getAttribute("href")).toContain("/engine/settings?open=knowledge")
  answers["/v1/knowledge/search"] = [{ passages: [passage(1)], ms: 12, how: "words+meaning", reranked: false, rerank_ms: null }]
  await click(screen.getByRole("button", { name: "Search" }))
  expect(await screen.findByText(/^1 passage in 12 ms, by words and meaning, not put in order by the model/)).toBeTruthy()
})

it("searches all sources from the list, and says why a search failed or found nothing", async () => {
  answers["/v1/knowledge/search"] = [{ passages: [], ms: 2, how: "words" }]
  open("/knowledge?ask=frob", [source(), source({ id: "own", name: "Ours", trainable: false, index: { state: "building", passages: 0, vectors: 0, at: null, error: null } })])
  expect(await screen.findByText("No passage fits")).toBeTruthy()                                 // a link brings its question
  expect(writes).toEqual([{ path: "/v1/knowledge/search", body: { query: "frob" } }])
  const rows = screen.getByRole("list", { name: "Knowledge sources" })
  expect(within(rows).getByText("Used by m-coder")).toBeTruthy()
  expect([within(rows).getByText("Being prepared"), within(rows).getByText("Not for a pack")]).toHaveLength(2)
  answers["/v1/knowledge/search"] = [{ error: { message: "the index is locked" } }, 503]
  await click(screen.getByRole("button", { name: "Search" }))
  expect(await screen.findByText(/The search failed: the index is locked/)).toBeTruthy()
})

it("asks when adding what it is good for and whether text by Claude is in it", async () => {
  reads["/v1/lora/aliases"] = { aliases: [{ name: "m", knowledge: [], adapters: [] }], base: "m" }       // told by the aliases: there is no source yet
  open("/knowledge", [])
  await waitFor(() => expect((screen.getByRole("button", { name: "Add source" }) as HTMLButtonElement).disabled).toBe(false))
  await click(screen.getByRole("button", { name: "Add source" }))
  answers["/v1/knowledge/look"] = [{ link: "https://d.example/", kind: "site", how: "its links", name: "D", licence: null, pages: 3, limit: 2000, links: null, sample: [], same: null }]
  answers["/v1/knowledge/sources"] = [{ id: "d" }]
  const box = within(screen.getByRole("dialog"))
  type(box.getByLabelText("Link or library name"), "https://d.example/")
  await click(box.getByRole("button", { name: "Look at the link" }))
  type(await box.findByLabelText("What it is good for (optional)"), "All about D")
  const teach = box.getByRole("checkbox", { name: /Also teach it to the model/ }) as HTMLInputElement
  expect([teach.checked, (box.getByRole("checkbox", { name: /^Look up/ }) as HTMLInputElement).checked]).toEqual([false, true])
  await click(teach); expect(teach.checked).toBe(true)
  await click(box.getByRole("checkbox", { name: /Text by Claude is in it/ }))
  expect([teach.checked, teach.disabled]).toEqual([false, true])                                  // the one rules the other out
  await click(box.getByRole("button", { name: "Add source" }))
  expect(writes.at(-1)).toEqual({ path: "/v1/knowledge/sources", body: { link: "https://d.example/", every_h: 24, about: "All about D", origin_note: "claude" } })
})

it("sends the wish for a pack only when it was ticked", async () => {
  answers["/v1/knowledge/look"] = [{ link: "https://d.example/", kind: "site", how: "its links", name: "D", licence: null, pages: 3, limit: 2000, links: null, sample: [], same: null }]
  answers["/v1/knowledge/sources"] = [{ id: "d" }]
  for (const [tick, body] of [[false, {}], [true, { wants_pack: true }]] as const) {
    open("/knowledge", [source()])
    await waitFor(() => expect((screen.getByRole("button", { name: "Add source" }) as HTMLButtonElement).disabled).toBe(false))
    await click(screen.getByRole("button", { name: "Add source" }))
    const box = within(screen.getByRole("dialog"))
    type(box.getByLabelText("Link or library name"), "https://d.example/")
    await click(box.getByRole("button", { name: "Look at the link" }))
    if (tick) await click(await box.findByRole("checkbox", { name: /Also teach it/ }))
    await click(box.getByRole("button", { name: "Add source" }))
    expect(writes.at(-1)).toEqual({ path: "/v1/knowledge/sources", body: { link: "https://d.example/", every_h: 24, ...body } })
    cleanup()
  }
})

it("has one button towards a pack while nobody asked for one, and the steps after it", async () => {
  open("/knowledge/gdb", [source({ wants_pack: false, pack: null })])
  const pack = await panel("Pack")
  expect(pack.getByText("None")).toBeTruthy()
  expect(pack.getByText(/when the setting “Prepare data by itself” allows it.*waits until you start it/)).toBeTruthy()
  expect(pack.getAllByRole("button").map((b) => b.textContent)).toEqual(["Make a pack"])
  expect(await screen.findByRole("heading", { name: "Try a search" })).toBeTruthy()
  for (const name of [/learning text/i, /train/i, /write/i, /advisor/i]) expect(screen.queryByRole("button", { name })).toBeNull()
  expect(screen.queryByRole("navigation", { name: /way/ })).toBeNull()
  reads["/v1/knowledge/sources/gdb"] = source({ wants_pack: true })
  await click(pack.getByRole("button", { name: "Make a pack" }))
  expect(writes).toEqual([{ path: "/v1/knowledge/sources/gdb/edit", body: { wants_pack: true } }])
  expect(await screen.findByRole("button", { name: "Write learning text" })).toBeTruthy()
  expect(screen.queryByRole("button", { name: "Make a pack" })).toBeNull()
})

it("takes the wish for a pack back at once, and asks first when that ends work", async () => {
  const back = [{ path: "/v1/knowledge/sources/gdb/edit", body: { wants_pack: false } }], stop = () => screen.findByRole("button", { name: "Stop making a pack" })
  open("/knowledge/gdb", [source({ wants_pack: true })])
  await click(await stop())
  expect(writes).toEqual(back)
  const plan = { seconds: null, why: null, job: { id: "j", state: "paused" } }
  for (const [over, says] of [[{ pack: plan }, /The training of its pack is stopped and does not go on later/], [{ writing: { step: "facts", done: 1, total: 9, facts: 0 } }, /The writing of its learning text is stopped/]] as const) {
    cleanup(); writes = []
    open("/knowledge/gdb", [source({ wants_pack: true, ...over } as never)])
    await waitFor(() => expect(screen.getAllByText(/On its way|Its text is being written/).length).toBeGreaterThan(0))
    await click(await stop())
    expect(writes).toEqual([])
    expect(screen.getByText(says)).toBeTruthy()
    await click(screen.getByRole("button", { name: "Stop it" }))
    expect(writes).toEqual(back)
  }
  cleanup()
  open("/knowledge/gdb", [source({ trainable: false, why_not: "x", wants_pack: false })])
  await panel("Pack")
  expect(screen.queryByRole("button", { name: /a pack/ })).toBeNull()
})

it("says how far the search vectors are, in the list and on the source, and what is read beside them", async () => {
  const index = { state: "ready" as const, passages: 4823, vectors: 2136, at: NOW, error: null, making: { left: 2687, per_s: 12, waits: null, next: false } }
  const all = [source({ id: "next", name: "nextjs.org", index }), source({ id: "gpui", name: "gpui.rs", state: "checking", progress: { done: 16, total: 64 }, index: { ...index, passages: 280, vectors: 0, making: { left: 280, per_s: 12, waits: null, next: true } } })]
  open("/knowledge", all)
  expect(await screen.findByText("By meaning too: 2,136 of 4,823")).toBeTruthy()
  expect(screen.getByText("12 a second, about 4 min left")).toBeTruthy()
  expect([screen.getByText("Reading, 16 of 64"), screen.getByText("Next to be indexed"), ...screen.getAllByText(/^Used by/)].length).toBeGreaterThan(3)   // used as before, though not all have theirs
  cleanup()
  open("/knowledge/next", all)
  const look = await panel("Look up")
  expect([look.getByText("Indexing"), look.getByText("4,823 passages, found by their words from the first moment."), look.getByText("12 a second, about 4 min left")]).toHaveLength(3)
  expect(look.getByRole("img", { name: /2,136 of 4,823 passages found by their meaning too/ })).toBeTruthy()
})
it("keeps the line when all have their vectors, so that nothing moves then", async () => {
  open("/knowledge/gdb", [source()])
  expect((await panel("Look up")).getByText("40 of 40")).toBeTruthy()
})
