/** The Knowledge view against a fake fetch: what it says of a source, and what it sends. */
import { act, cleanup, fireEvent, render, screen, waitFor, within } from "@testing-library/react"
import { createMemoryRouter, RouterProvider } from "react-router"
import { afterEach, beforeEach, describe, expect, it } from "bun:test"

import { TooltipProvider } from "@/components/ui/tooltip"
import { FOLLOW, runTool } from "@/features/chat/tools"
import { toolLine } from "@/features/chat/words"
import ModelsPage from "@/features/models"
import { chosenText, foundText, intervals, learntText, lookText, nextText, stateText, type Author, type Look, type Source, type SourceDetail } from "../domain"

const NOW = Date.now() / 1000
const source = (over: Partial<SourceDetail> = {}): SourceDetail => ({
  id: "next", name: "Next.js", kind: "link", link: "https://nextjs.org/docs", how: "the page list the site keeps for programs (/docs/llms.txt)", licence: null, commit: null, every_h: 24,
  pages: 2, chars: 4000, version: 2, changed: NOW - 7200, note: "", created: NOW - 9000, state: "idle", progress: null, last: { at: NOW - 3600, ok: true, new: 0, changed: 1, removed: 0, seconds: 12 }, next: NOW + 82_800,
  checks: [{ at: NOW - 3600, ok: true, new: 0, changed: 1, removed: 0, seconds: 12 }], versions: [{ v: 2, at: NOW - 7200, pages: 2, commit: null, new: 0, changed: 1, removed: 0 }],
  subject: "Next.js", learn: null, learnt: null, writing: null,
  page_list: [{ key: "k/a", title: "Installation", sha: "a".repeat(64), chars: 3000, fetched: NOW - 7200, error: null, url: "https://nextjs.org/docs/a" },
    { key: "k/b", title: "Fonts", sha: "b".repeat(64), chars: 1000, fetched: NOW - 90_000, error: "the site answered 500", url: "https://nextjs.org/docs/b" }], ...over,
})
const LOOK: Look = { link: "https://nextjs.org/docs", kind: "llms", how: "the page list the site keeps for programs (/docs/llms.txt)", name: "Next.js", licence: null, pages: 375, limit: 2000, links: null, sample: ["Installation", "Fonts"], same: null }

let writes: { path: string; body: any }[] = [], reads: Record<string, unknown> = {}, answers: Record<string, [unknown, number?]> = {}
const realFetch = globalThis.fetch
const json = (data: unknown, status = 200) => new Response(JSON.stringify(data), { status, headers: { "Content-Type": "application/json" } })
beforeEach(() => {
  writes = []; reads = {}; answers = {}
  globalThis.fetch = (async (path: string, init: RequestInit = {}) => {
    if (init.method === "POST") {
      writes.push({ path, body: typeof init.body === "string" ? JSON.parse(init.body) : init.body })
      return json(...((answers[path] ?? [{}]) as [unknown, number?]))
    }
    return path in reads ? json(reads[path]) : json({ error: { message: "not found" } }, 404)
  }) as typeof fetch
})
afterEach(() => { cleanup(); globalThis.fetch = realFetch })
function open(path: string, sources: Source[] = [], models?: Record<"writer" | "checker", Author | null>) {
  reads["/v1/knowledge"] = { available: true, reason: null, sources, files: [".md", ".pdf"], upload_mib: 32, languages: { en: "English", vi: "Vietnamese" }, facts: { min: 10, max: 5000, default: 300 }, wordings: { min: 3, max: 10, default: 8 }, trained: ["en"], tested: ["vi"], models }
  for (const s of sources) reads[`/v1/knowledge/sources/${s.id}`] = s
  const router = createMemoryRouter([{ path: "/models/:section?/:name?", element: <ModelsPage /> }], { initialEntries: [path] })
  render(<TooltipProvider><RouterProvider router={router} /></TooltipProvider>)
  return router
}
const click = async (el: Element) => { await act(async () => { fireEvent.click(el) }) }
const button = (name: string | RegExp) => screen.getByRole("button", { name }) as HTMLButtonElement
const type = (el: Element, value: string) => fireEvent.change(el, { target: { value } })

describe("a source in words", () => {
  it("says its state, what changed and when it is read again", () => {
    expect(stateText(source(), NOW).text).toBe("Checked 1 h ago")
    expect(stateText(source({ state: "checking", progress: { done: 5, total: 375 } }))).toEqual({ text: "Reading, 5 of 375", tone: "read", live: true })
    expect([stateText(source({ last: { at: 1, ok: false } })).tone, stateText(source({ last: { at: 1, ok: false }, pages: 0 })).tone]).toEqual(["warn", "err"])
    expect([foundText({ new: 2, removed: 1 }), foundText({ new: 0 })]).toEqual(["2 new, 1 removed", "nothing new"])
    expect([nextText(source(), NOW), nextText(source({ next: null })), nextText(source({ state: "checking" }))]).toEqual(["read again in 23 h 0 min", "read again only when you ask", ""])
    expect([intervals(24).length, intervals(5).at(-1)!.label]).toEqual([4, "every 5 hours"])
  })
  it("says what a link holds", () => {
    expect(lookText(LOOK)).toBe("375 pages from the page list the site keeps for programs (/docs/llms.txt)")
    expect(lookText({ ...LOOK, pages: 5000 })).toContain("The first 2,000 are read")
    expect(lookText({ ...LOOK, pages: null, links: 12, how: "the links on its pages" })).toBe("At least 13 pages, found by the links on its pages")
    expect(lookText({ ...LOOK, pages: null, links: 0 })).toBe("One page")
  })
})

describe("knowledge view", () => {
  it("says so on a server without it, and gives a server's reason", async () => {
    const router = open("/models/knowledge")
    expect(await screen.findByText("No sources yet")).toBeDefined()
    cleanup()
    reads["/v1/knowledge"] = { available: false, reason: "training is not configured", sources: [] }
    render(<TooltipProvider><RouterProvider router={router} /></TooltipProvider>)
    expect(await screen.findByText("training is not configured")).toBeDefined()
    expect(button("Add source").disabled).toBe(true)
  })
  it("looks at a link before it is added", async () => {
    const router = open("/models/knowledge")
    await screen.findByText("No sources yet")
    await waitFor(() => expect(button("Add source").disabled).toBe(false))
    await click(button("Add source"))
    answers["/v1/knowledge/look"] = [{ errors: { link: "only https:// links are read" }, error: { message: "link: only https:// links are read" } }, 400]
    type(screen.getByLabelText("Link"), "http://x")
    await click(button("Look at the link"))
    expect(await screen.findByText("only https:// links are read")).toBeDefined()
    answers["/v1/knowledge/look"] = [LOOK]
    answers["/v1/knowledge/sources"] = [{ id: "next" }, 202]
    reads["/v1/knowledge/sources/next"] = source()
    type(screen.getByLabelText("Link"), "https://nextjs.org/docs")
    await click(button("Look at the link"))
    expect(await screen.findByText(/375 pages from/)).toBeDefined()
    expect(screen.getByText(/No licence is stated/)).toBeDefined()
    type(screen.getByLabelText("Read it again"), "168")
    await click(within(screen.getByRole("dialog")).getByRole("button", { name: "Add source" }))
    expect(writes.at(-1)).toEqual({ path: "/v1/knowledge/sources", body: { link: "https://nextjs.org/docs", every_h: 168 } })
    await waitFor(() => expect(router.state.location.pathname).toBe("/models/knowledge/next"))
  })
  it("does not add a link twice", async () => {
    open("/models/knowledge", [source()])
    await screen.findByText("Next.js")
    await click(button("Add source"))
    answers["/v1/knowledge/look"] = [{ ...LOOK, same: "next" }]
    type(screen.getByLabelText("Link"), "https://nextjs.org/docs")
    await click(button("Look at the link"))
    expect(await screen.findByText("a source already")).toBeDefined()
    expect((within(screen.getByRole("dialog")).getByRole("button", { name: "Add source" }) as HTMLButtonElement).disabled).toBe(true)
  })
  it("makes a source of files and sends each one", async () => {
    open("/models/knowledge")
    await screen.findByText("No sources yet")
    await waitFor(() => expect(button("Add source").disabled).toBe(false))
    await click(button("Add source"))
    await click(button("Files"))
    answers["/v1/knowledge/sources"] = [{ id: "mine" }, 202]
    type(screen.getByLabelText("Name"), "Mine")
    await act(async () => { fireEvent.change(screen.getByLabelText("Files"), { target: { files: [new File(["x"], "a.md"), new File(["y"], "b c.md")] } }) })
    await click(within(screen.getByRole("dialog")).getByRole("button", { name: "Add source" }))
    await waitFor(() => expect(writes.map((w) => w.path)).toEqual(["/v1/knowledge/sources", "/v1/knowledge/sources/mine/upload?name=a.md", "/v1/knowledge/sources/mine/upload?name=b+c.md"]))
  })
  it("checks now, changes the interval, shows what was read and why a page was not", async () => {
    reads[`/v1/knowledge/sources/next/page?sha=${"a".repeat(64)}`] = { text: "# Installation\n\nRun it. ![x](https://evil.example/x.png)" }
    const router = open("/models/knowledge/next", [source()])
    await click(await screen.findByRole("button", { name: "Check now" }))
    expect(writes).toEqual([{ path: "/v1/knowledge/sources/next/check", body: {} }])
    type(screen.getByLabelText("Read it again"), "0")
    await waitFor(() => expect(writes.at(-1)).toEqual({ path: "/v1/knowledge/sources/next/edit", body: { every_h: 0 } }))
    expect(screen.getByText("the site answered 500; its last text is kept")).toBeDefined()
    expect(screen.getByText("1 page could not be read last time")).toBeDefined()
    await click(button("Installation"))
    expect(router.state.location.search).toBe("?page=k%2Fa")
    const reader = await screen.findByRole("dialog")
    await waitFor(() => expect(reader.textContent).toContain("Run it."))
    expect(reader.querySelector("img")).toBeNull()
  })
  it("has the learning text written and shows the facts of a page", async () => {
    reads[`/v1/knowledge/sources/next/page?sha=${"a".repeat(64)}`] = { text: "x", dropped: [{ fact: "It is fast.", why: "it names no line of the page" }], model: "local", facts: [{ fact: "It takes 15 minutes.", quote: "takes 15 minutes", answer: "15 minutes", old: "5 minutes", version: "", forms: { en: { answer: "15 minutes", statements: ["S1", "S2"], questions: ["Q1", "Q2"], chat: null, free: ["F1"] }, vi: null } }] }
    open("/models/knowledge/next", [source()])
    await click(await screen.findByRole("button", { name: "Write learning text" }))
    const box = within(await screen.findByRole("dialog"))
    expect([...document.querySelectorAll<HTMLInputElement>("[role=dialog] input[type=checkbox]")].map((c) => c.checked)).toEqual([true, false, true, true])          // taught in English, tested in Vietnamese too, written again at night
    await click(box.getAllByLabelText("Vietnamese")[0])
    type(box.getByLabelText("Facts at most"), "100")
    type(box.getByLabelText("Name of the subject"), "docs/01-app")
    expect((box.getByRole("button", { name: "Start writing" }) as HTMLButtonElement).disabled).toBe(true)
    type(box.getByLabelText("Name of the subject"), "Next")
    await click(box.getByRole("button", { name: "Start writing" }))
    expect(writes.at(-1)).toEqual({ path: "/v1/knowledge/sources/next/write", body: { languages: ["en", "vi"], facts: 100, night: true, subject: "Next", wordings: 8, test_in: [] } })
    await waitFor(() => expect(screen.queryByRole("dialog")).toBeNull())
    await click(button("Installation"))
    await click(await screen.findByRole("button", { name: /Facts/ }))
    expect(screen.getByText("takes 15 minutes")).toBeDefined()
    expect(screen.getByText(/1 fact dropped/)).toBeDefined()
  })
  it("says how the writing goes", () => {
    const learnt = { v: 1, facts: 57, pages: 19, of: 19, error: null }
    expect([learntText(source()), learntText(source({ learnt })), learntText(source({ learnt: { ...learnt, v: 2 } }))]).toEqual(["", "57 facts from 19 of 19 pages, written for version 1", "57 facts from 19 of 19 pages"])
    expect(learntText(source({ writing: { step: "facts", done: 3, total: 19, facts: 9, why: "" } }))).toBe("Picking facts, 9 from 3 of 19 sections")
    expect(learntText(source({ writing: { step: "asking", done: 8, total: 90, facts: 45, why: "" } }))).toBe("Asking the model what it knows already, 8 of 90 questions")
    expect(chosenText({ ...learnt, found: 412, known: 120, left: 0, same: 9 })).toBe("412 facts found: 120 the model knows already, 9 said the same as another")
    expect(learntText(source({ writing: { step: "wordings", done: 4, total: 76, facts: 38, why: "" } }))).toBe("Writing the sentences, 4 of 76 done")
    expect(learntText(source({ writing: { step: "facts", done: 3, total: 19, facts: 9, why: "a request is running" } }))).toBe("a request is running")
  })
  it("keeps showing a failed source's pages and why, and deletes after asking", async () => {
    const router = open("/models/knowledge/next", [source({ last: { at: NOW, ok: false, error: "the site answered 503" }, checks: [{ at: NOW, ok: false, error: "the site answered 503" }] })])
    expect((await screen.findByRole("alert")).textContent).toBe("the site answered 503. What was read before is kept.")
    expect(screen.getByText("Installation")).toBeDefined()
    await click(button("Delete source"))
    await click(within(await screen.findByRole("alertdialog").catch(() => screen.getByRole("dialog"))).getByRole("button", { name: "Delete source" }))
    await waitFor(() => expect(router.state.location.pathname).toBe("/models/knowledge"))
    expect(writes.map((w) => w.path)).toEqual(["/v1/knowledge/sources/next/delete"])
  })
})

const GEMMA: Author = { url: "http://192.168.1.20:8080/v1", model: "gemma", calls: 6, key: false, public: false, thinking: true, temperature: 0 }
const LOOKED = { url: GEMMA.url, models: [{ id: "claude-x", owner: "anthropic", refused: true }, { id: "gemma", owner: "llamacpp", refused: false }], slots: 8, calls: 6, public: false, thinking: true, temperature: 0 }

describe("what goes into the pack", () => {
  it("shows what did not fit by its section, and sends how many questions a fact gets", async () => {
    open("/models/knowledge/next", [source({ learnt: { v: 2, at: NOW, facts: 100, pages: 2, of: 2, rows: 1200, test: {}, languages: ["en"], found: 130, left: 30, error: null, cut: { replies: 1, last: "gemma gave an empty reply" } }, left: [{ page: "Fonts", sha: "b", section: "Local fonts", n: 2, facts: 30 }] })])
    await screen.findByText("130 facts found: 30 did not fit.")
    screen.getByText("Fonts, Local fonts: 30 facts")
    screen.getByText(/1 reply could not be used/)
    await click(button("Write learning text"))
    const field = await screen.findByLabelText("Questions a fact") as HTMLInputElement
    expect(field.value).toBe("8")
    fireEvent.change(field, { target: { value: "11" } })
    expect((button("Start writing") as HTMLButtonElement).disabled).toBe(true)
    fireEvent.change(field, { target: { value: "10" } })
    await click(button("Start writing"))
    expect(writes[0].body).toMatchObject({ languages: ["en"], test_in: ["vi"], wordings: 10 })
  })
  it("lists the facts by what becomes of them, for the owner to settle", async () => {
    const fact = { ident: "i1", sha: "b".repeat(64), fact: "Next.js revalidates after 15 minutes.", quote: "The default is 15 minutes.", answer: "15 minutes", old: "", version: "", first: null, by: null, edited: null, pin: false, page: "Fonts", url: "https://nextjs.org/docs/b", why: "" }
    const counts = { in: 1, look: 1, left: 0, known: 3, same: 0, dropped: 0 }, at = "/v1/knowledge/sources/next/facts"
    reads[`${at}?state=in`] = { counts, facts: [fact] }
    reads[`${at}?state=look`] = { counts, facts: [{ ...fact, ident: "i2", why: "it is not true by itself: only with a profile" }] }
    open("/models/knowledge/next", [source({ learnt: { v: 2, at: NOW, facts: 1, pages: 2, of: 2, error: null } })])
    await screen.findByText("Next.js revalidates after 15 minutes.")
    await click(button("Pin"))
    await click(screen.getByRole("button", { name: /^To look at/ }))
    await screen.findByText("It is not true by itself: only with a profile.")
    await click(button("It holds"))
    await click(button("Edit"))
    answers["/v1/knowledge/sources/next/fact"] = [{ errors: { fact: "the sentence must contain the answer" } }, 400]
    fireEvent.change(screen.getByLabelText("Fact"), { target: { value: "With a profile, Next.js waits." } })
    await click(button("Save fact"))
    await screen.findByText("the sentence must contain the answer")
    const one = { sha: fact.sha, ident: "i2" }
    expect(writes.map((w) => w.body)).toEqual([{ ...one, ident: "i1", do: "pin" }, { ...one, do: "take" }, { ...one, do: "edit", fact: "With a profile, Next.js waits.", answer: "15 minutes" }])
  })
})

describe("who writes the learning text", () => {
  it("is not shown by an older server", async () => {
    open("/models/knowledge", [source()])
    await screen.findByText("Next.js")
    expect(screen.queryByText("Who writes the learning text")).toBeNull()
  })
  it("finds a server's models, tries one page and saves without a key that was not typed", async () => {
    open("/models/knowledge", [source()], { writer: null, checker: null })
    answers["/v1/knowledge/models/look"] = [LOOKED]
    answers["/v1/knowledge/models/try"] = [{ page: "Cache", seconds: 9.5, tok_s: 101, facts: 6, held: 5, problems: ["it names no line of the page"] }]
    await screen.findByText(/One model does both/)
    await click(button("Change the writer"))
    fireEvent.change(screen.getByLabelText("Model"), { target: { value: "other" } })
    expect((button("Save") as HTMLButtonElement).disabled).toBe(true)
    fireEvent.change(screen.getByLabelText("Address"), { target: { value: "http://192.168.1.20:8080" } })
    await click(button("Find its models"))
    const model = await screen.findByLabelText("Its model") as HTMLSelectElement
    expect([model.value, model.options[0].disabled, (screen.getByLabelText("Thinking") as HTMLSelectElement).value, (screen.getByLabelText("Calls side by side") as HTMLInputElement).value]).toEqual(["gemma", true, "true", "6"])
    screen.getByText(/pages and uploaded files is sent to this address/)
    await click(button("Test with one page"))
    await screen.findByText('"Cache" in 9.5 s, 101 tokens a second. 5 of 6 facts have their answer in the line they name. Not usable: it names no line of the page.')
    await click(button("Save"))
    const spec = { url: GEMMA.url, model: "gemma", calls: 6, thinking: true, temperature: 0 }
    expect(writes.map((w) => w.body)).toEqual([{ url: "http://192.168.1.20:8080" }, spec, { writer: spec }])
  })
  it("warns of a public address, shows the server's reason, and goes back to the engine", async () => {
    open("/models/knowledge", [source()], { writer: { ...GEMMA, public: true }, checker: null })
    await screen.findByText("gemma at 192.168.1.20:8080")
    await click(button("Change the writer"))
    screen.getByText(/This address is public/)
    answers["/v1/knowledge/models"] = [{ errors: { "writer.model": "the endpoint has no such model" } }, 400]
    await click(button("Save"))
    await screen.findByText("the endpoint has no such model")
    fireEvent.change(screen.getByLabelText("Model"), { target: { value: "here" } })
    answers["/v1/knowledge/models"] = [{ writer: null, checker: null }]
    await click(button("Save"))
    expect(writes.at(-1)!.body).toEqual({ writer: null })
  })
  it("is changed from the chat only after approval, and no key is taken there", async () => {
    const cards: string[] = [], ask = (args: object, yes = true) => runTool("set_text_author", JSON.stringify(args), { approve: async (c) => { cards.push(c.what, ...(c.details ?? [])); return yes } }) as Promise<any>
    expect(await ask({ role: "judge" })).toEqual({ error: "role: writer or checker" })
    expect((await ask({ role: "writer", url: "http://u:key@x" })).error).toContain("without a key")
    await ask({ role: "writer", url: "http://192.168.1.20:8080" }, false)
    expect([writes.length, cards]).toEqual([0, ["Let http://192.168.1.20:8080 write the learning text of all sources.", "The text of your pages and uploaded files is sent to this address", "While it is away the writing waits"]])
    answers["/v1/knowledge/models/look"] = [LOOKED]
    answers["/v1/knowledge/models"] = [{ writer: GEMMA, checker: null }]
    expect(await ask({ role: "writer", url: "http://192.168.1.20:8080" })).toMatchObject({ ok: true })
    expect(writes.at(-1)!.body).toEqual({ writer: { url: GEMMA.url, model: "gemma", calls: 6, thinking: true, temperature: 0 } })
    await ask({ role: "checker" })
    expect(writes.at(-1)!.body).toEqual({ checker: null })
  })
})

describe("knowledge in the chat", () => {
  const overview = (...sources: Source[]) => { reads["/v1/knowledge"] = { available: true, sources, languages: { en: "English", vi: "Vietnamese" }, facts: { min: 10, max: 5000, default: 300 } } }
  it("asks before a link is requested at all, and waits for the first reading", async () => {
    const cards: string[] = [], every = FOLLOW.everyMs, asked = (yes: boolean) => runTool("add_knowledge_source", '{"link": "https://nextjs.org/docs"}', { approve: async (c) => { cards.push(c.what, ...(c.details ?? [])); return yes } }) as Promise<any>
    FOLLOW.everyMs = 1
    try {
      expect((await asked(false)).declined ?? true).toBeTruthy()
      expect(writes).toEqual([])
      expect(cards).toEqual(["Read https://nextjs.org/docs and keep it as a knowledge source.", "Everything below the link is read", "Read again every 24 hours, only what changed"])
      answers["/v1/knowledge/sources"] = [{ id: "next" }, 202]
      reads["/v1/knowledge/sources/next"] = source()
      const got = await asked(true)
      expect([got.ok, got.id, got.pages, writes.length]).toEqual([true, "next", 2, 1])
      expect(toolLine("add_knowledge_source", '{"link": "https://nextjs.org/docs"}', got).text).toBe("Added Next.js with 2 pages")
      reads["/v1/knowledge/sources/next"] = source({ pages: 0, last: { at: NOW, ok: false, error: "no such page" } })
      expect(await asked(true)).toMatchObject({ ok: false, error: "no such page" })
    } finally { FOLLOW.everyMs = every }
    expect(await runTool("add_knowledge_source", '{"link": "http://x"}', { approve: async () => { throw new Error("asked") } })).toEqual({ error: "link: an https:// link" })
  })
  it("lists sources, checks one at once, and writes only after approval", async () => {
    expect(await runTool("list_knowledge", "", { approve: async () => true })).toEqual({ error: "this server cannot keep knowledge sources" })
    overview(source())
    const got = await runTool("list_knowledge", "", { approve: async () => true }) as any
    expect(got.sources[0]).toMatchObject({ id: "next", pages: 2, state: "Checked 1 h ago", last_check: { ok: true, changed: 1 }, learning_text: null })
    answers["/v1/knowledge/sources/next/check"] = [source({ state: "waiting" }), 202]
    expect(await runTool("check_knowledge_source", '{"id": "next"}', { approve: async () => { throw new Error("asked") } })).toMatchObject({ ok: true, state: "Waiting to be read" })
    const write = (languages: string[], yes = true) => runTool("write_learning_text", JSON.stringify({ id: "next", languages }), { approve: async (c) => { card = [c.what, ...(c.details ?? [])]; return yes } })
    let card: string[] = []
    expect(await write(["xx"])).toEqual({ error: "languages: some of en, vi" })
    await write(["en", "vi"], false)
    expect(writes.length).toBe(1)
    expect(card).toEqual(["Write the learning text of Next.js with the model on this server.", "At most 300 facts from 2 pages, in English and Vietnamese", "The sentences call it Next.js", "Your requests go first; nothing is trained", "Written again at night when the source changes"])
    answers["/v1/knowledge/sources/next/write"] = [source({ writing: { step: "facts", done: 0, total: 2, facts: 0, why: "" } }), 202]
    expect(await write(["en"])).toMatchObject({ ok: true, learning_text: "Picking facts, 0 from 0 of 2 sections" })
    expect(writes.at(-1)).toEqual({ path: "/v1/knowledge/sources/next/write", body: { languages: ["en"], facts: 300, night: true, subject: "Next.js" } })
  })
})
