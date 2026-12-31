/** The Knowledge view against a fake fetch: what it says of a source, and what it sends. */
import { toOwn } from "@/features/train/domain"
import { act, cleanup, fireEvent, render, screen, waitFor, within } from "@testing-library/react"
import { createMemoryRouter, RouterProvider } from "react-router"
import { afterEach, beforeEach, describe, expect, it } from "bun:test"

import { TooltipProvider } from "@/components/ui/tooltip"
import { FOLLOW, runTool } from "@/features/chat/tools"
import { toolLine } from "@/features/chat/words"
import ModelsPage from "@/features/models"
import { asked, chosenText, foundText, intervals, learntText, lookText, nextText, stateText, type Look, type Source, type SourceDetail } from "../domain"
import { stepOf } from "../due"
import type { Pack } from "../packData"
import { pickOption } from "../../../test-select"

const NOW = Date.now() / 1000
const source = (over: Partial<SourceDetail> = {}): SourceDetail => ({
  id: "next", name: "Next.js", kind: "link", link: "https://nextjs.org/docs", how: "the page list the site keeps for programs (/docs/llms.txt)", licence: null, commit: null, every_h: 24,
  pages: 2, chars: 4000, version: 2, changed: NOW - 7200, note: "", created: NOW - 9000, state: "idle", progress: null, last: { at: NOW - 3600, ok: true, new: 0, changed: 1, removed: 0, seconds: 12 }, next: NOW + 82_800,
  checks: [{ at: NOW - 3600, ok: true, new: 0, changed: 1, removed: 0, seconds: 12 }], versions: [{ v: 2, at: NOW - 7200, pages: 2, commit: null, new: 0, changed: 1, removed: 0 }],
  subject: "Next.js", learn: null, learnt: null, writing: null,
  page_list: [{ key: "k/a", title: "Installation", sha: "a".repeat(64), chars: 3000, fetched: NOW - 7200, error: null, url: "https://nextjs.org/docs/a" },
    { key: "k/b", title: "Fonts", sha: "b".repeat(64), chars: 1000, fetched: NOW - 90_000, error: "the site answered 500", url: "https://nextjs.org/docs/b" }], ...over,
})
const ORIGIN = { kind: "unknown" as const, models: [], quote: null, claude: null }
const ROWS: Look = {
  link: "https://huggingface.co/datasets/o/books", kind: "dataset", how: "the dataset o/books on Hugging Face", name: "books", licence: "mit", pages: 10, limit: 5000, links: null, sample: [], same: null,
  dataset: { repo: "o/books", config: "default", split: "train", configs: ["default"], splits: ["test", "train"], origin: ORIGIN, available: 10, names: ["question", "answer", "who"], columns: { question: "question", answer: "answer" }, shape: "facts", rows: 1000,
    samples: [{ name: "Valley of Glass", question: "Who wrote The Valley of Glass?", answer: "Mira Holt" }], tried: { read: 10, kept: 7, dropped: { "the same row again": 1, "its answer is a yes or no": 2 } }, why: null },
}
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
function open(path: string, sources: Source[] = []) {
  reads["/v1/knowledge"] = { available: true, reason: null, sources, files: [".md", ".pdf"], upload_mib: 32, languages: { en: "English", vi: "Vietnamese" }, facts: { min: 10, max: 5000, default: 300 }, wordings: { min: 3, max: 10, default: 8 }, trained: ["en"], who: { writer: { model: "gemma", at: "192.168.1.20:8080" }, checker: { model: "qwen", at: "this engine" } } }
  for (const s of sources) reads[`/v1/knowledge/sources/${s.id}`] = s
  const router = createMemoryRouter([{ path: "/models/:section?/:name?", element: <ModelsPage /> }], { initialEntries: [path] })
  render(<TooltipProvider><RouterProvider router={router} /></TooltipProvider>)
  return router
}
const click = async (el: Element) => { await act(async () => { fireEvent.click(el) }) }
const button = (name: string | RegExp) => screen.getByRole("button", { name }) as HTMLButtonElement
const type = (el: Element, value: string) => fireEvent.change(el, { target: { value } })

it("opens a source whose pages are not read yet", async () => {
  open("/models/knowledge/next", [source({ page_list: [], pages: 0, state: "checking" })])
  expect(await screen.findByRole("button", { name: "Delete source" })).toBeTruthy()
})

describe("training a pack", () => {
  const learnt = { v: 2, at: NOW, facts: 40, weak: 12, pages: 2, of: 2, rows: 500, test: {}, languages: ["en"], error: null }
  it("says how much, how long and that the engine is off, before it starts", async () => {
    open("/models/knowledge/next", [source({ learnt, pack: { seconds: null, job: null, why: null } })])
    const says = (await screen.findByRole("button", { name: "Start training" })).closest("section")!.textContent
    for (const part of ["40, each found by its own name", "12 more are left out", "has not been measured here", "The engine is off", "switched off everywhere"]) expect(says).toContain(part)
    expect(writes).toEqual([])
    await click(button("Start training"))
    expect(writes).toEqual([{ path: "/v1/knowledge/sources/next/train", body: { night: false } }])
  })
  it("says that the engine goes on answering when it lends a card", async () => {
    open("/models/knowledge/next", [source({ learnt, pack: { seconds: null, job: null, why: null, beside: true } })])
    expect((await screen.findByRole("button", { name: "Start training" })).closest("section")!.textContent).toContain("The engine goes on answering")
    expect(screen.queryByText(/The engine is off/)).toBeNull()
  })
  it("puts it into the night queue, and says when that is", async () => {
    const night = { start: "23:00", end: "07:00", tz: "Asia/Ho_Chi_Minh", enabled: false }
    open("/models/knowledge/next", [source({ learnt, pack: { seconds: null, job: null, why: null, night } })])
    expect((await screen.findByRole("button", { name: "Start training" })).closest("section")!.textContent).toContain(`Between ${toOwn("23:00", night.tz)} and ${toOwn("07:00", night.tz)} your time, before the adapters.`)
    expect(button("Start training").closest("section")!.textContent).toContain("The night queue is off at the moment")
    await click(button("Tonight"))
    expect(writes).toEqual([{ path: "/v1/knowledge/sources/next/train", body: { night: true } }])
    cleanup()
    open("/models/knowledge/next", [source({ learnt, pack: { seconds: null, job: { id: "t1", state: "queued", mode: "night" }, why: null, night } })])
    expect(await screen.findByText(/Its pack is in the night queue/)).toBeDefined()
  })
  it("trains it again by night only when the owner says so", async () => {
    const learn = { languages: ["en"], facts: 40, night: true, subject: "Next.js" }, pack = { seconds: null, job: null, why: null }
    open("/models/knowledge/next", [source({ learn, learnt, pack, retrain: false })])
    const turn = await screen.findByRole("switch", { name: "Train the pack again when its text changed" })
    expect(turn.getAttribute("aria-checked")).toBe("false")
    await click(turn)
    expect(writes).toEqual([{ path: "/v1/knowledge/sources/next/edit", body: { retrain: true } }])
    cleanup()
    open("/models/knowledge/next", [source({ learn: { ...learn, night: false }, learnt, pack, retrain: true })])
    expect(await screen.findByText(/nothing starts by itself/)).toBeDefined()
    cleanup()
    open("/models/knowledge/next", [source({ learn, learnt, pack })])                       // an older server
    await screen.findByRole("button", { name: "Start training" })
    expect(screen.queryByRole("switch")).toBeNull()
  })
  it("does not promise the number of a text written before weak names were left out", async () => {
    open("/models/knowledge/next", [source({ learnt: { ...learnt, weak: undefined }, pack: { seconds: null, job: null, why: null } })])
    expect((await screen.findByRole("button", { name: "Start training" })).closest("section")!.textContent).toContain("At most 40")
  })
  it("offers it once, and only where it can be done", async () => {
    open("/models/knowledge/next", [source({ learnt, pack: { seconds: 900, job: { id: "t1", state: "running" }, why: null } })])
    expect((await screen.findByRole("link", { name: "Show the training" })).getAttribute("href")).toBe("/models/training/t1")
    expect(screen.queryByRole("button", { name: "Start training" })).toBeNull()
    cleanup()
    open("/models/knowledge/next", [source({ learnt, pack: { seconds: null, job: { id: "t1", state: "failed", why: "the model knows every fact" }, why: null } })])
    expect(await screen.findByText(/the model knows every fact/)).toBeDefined()
    expect(button("Start training").disabled).toBe(false)
    cleanup()
    open("/models/knowledge/next", [source({ learnt, pack: null })])
    await screen.findByRole("button", { name: "Write again" })
    expect(screen.queryByRole("button", { name: "Start training" })).toBeNull()
  })
})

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
    type(screen.getByLabelText("Link or library name"), "http://x")
    await click(button("Look at the link"))
    expect(await screen.findByText("only https:// links are read")).toBeDefined()
    answers["/v1/knowledge/look"] = [LOOK]
    answers["/v1/knowledge/sources"] = [{ id: "next" }, 202]
    reads["/v1/knowledge/sources/next"] = source()
    type(screen.getByLabelText("Link or library name"), "https://nextjs.org/docs")
    await click(button("Look at the link"))
    expect(await screen.findByText(/375 pages from/)).toBeDefined()
    expect(screen.getByText(/No licence is stated/)).toBeDefined()
    await pickOption(screen.getByLabelText("Read it again"), "168")
    await click(within(screen.getByRole("dialog")).getByRole("button", { name: "Add source" }))
    expect(writes.at(-1)).toEqual({ path: "/v1/knowledge/sources", body: { link: "https://nextjs.org/docs", every_h: 168 } })
    await waitFor(() => expect(router.state.location.pathname).toBe("/models/knowledge/next"))
  })
  it("finds a library by its name: the user takes the library, then the part of its documentation", async () => {
    open("/models/knowledge")
    await screen.findByText("No sources yet")
    await waitFor(() => expect(button("Add source").disabled).toBe(false))
    await click(button("Add source"))
    const find = "/v1/knowledge/find", box = within(screen.getByRole("dialog"))
    type(box.getByLabelText("Link or library name"), "tailwind")
    answers[find] = [{ libraries: [] }]
    await click(button("Find the library"))
    expect(await box.findByText(/No library of this name/)).toBeDefined()
    answers[find] = [{ libraries: [{ id: "tw/site", name: "Tailwind CSS", about: "A CSS framework", stars: 3524, site: false }] }]
    await click(button("Find the library"))
    expect(writes.at(-1)).toEqual({ path: find, body: { name: "tailwind" } })
    answers[find] = [{ name: "Tailwind CSS", links: [{ link: "https://github.com/tw/site/tree/main/src/docs", label: "tw/site/src/docs", files: 197 }, { link: "https://github.com/tw/site/tree/main/src/blog", label: "tw/site/src/blog", files: 65 }] }]
    await click(await box.findByRole("button", { name: /Tailwind CSS.*tw\/site, 3,524 stars/ }))
    expect(writes.at(-1)).toEqual({ path: find, body: { library: "tw/site" } })
    answers["/v1/knowledge/look"] = [{ ...LOOK, link: "https://github.com/tw/site/tree/main/src/docs" }]
    await click(await box.findByRole("button", { name: /src\/docs.*197 documents/ }))
    expect(writes.at(-1)).toEqual({ path: "/v1/knowledge/look", body: { link: "https://github.com/tw/site/tree/main/src/docs" } })
    expect((await box.findByLabelText("Name") as HTMLInputElement).value).toBe("Tailwind CSS: docs")
    expect((box.getByLabelText("Link or library name") as HTMLInputElement).value).toBe("https://github.com/tw/site/tree/main/src/docs")
    expect(box.queryByText(/which part/)).toBeNull()
  })
  it("tells a link from a name", () => {
    expect(["https://nextjs.org/docs", "nextjs.org/docs", "next.js", "vercel/next.js", " tailwind css ", "context7.com/vercel/next.js", "https://context7.com/vercel/next.js/llms.txt", "http://x"].map(asked)).toEqual([
      { link: "https://nextjs.org/docs" }, { link: "https://nextjs.org/docs" }, { name: "next.js" }, { name: "vercel/next.js" }, { name: "tailwind css" },
      { library: "https://context7.com/vercel/next.js" }, { library: "https://context7.com/vercel/next.js/llms.txt" }, { link: "http://x" }])
  })
  it("shows a dataset's rows and columns before it is added", async () => {
    open("/models/knowledge")
    await screen.findByText("No sources yet")
    await waitFor(() => expect(button("Add source").disabled).toBe(false))
    await click(button("Add source"))
    const box = within(screen.getByRole("dialog")), add = () => box.getByRole("button", { name: "Add source" }) as HTMLButtonElement, at = "/v1/knowledge/look", d = ROWS.dataset!
    answers[at] = [ROWS]
    type(screen.getByLabelText("Link or library name"), "https://huggingface.co/datasets/o/books/viewer")
    await click(button("Look at the link"))
    expect(await screen.findByText("10 rows from the dataset o/books on Hugging Face.")).toBeDefined()
    for (const text of ["Who wrote The Valley of Glass?", "Answer: Mira Holt. Name: Valley of Glass", "origin unknown: its card does not say how it was made", "Of the first 10 rows 7 can be used. Left out: 2 because its answer is a yes or no; 1 because the same row again."]) expect(box.getByText(text)).toBeDefined()
    answers[at] = [{ ...ROWS, dataset: { ...d, columns: { question: "question", answer: "answer", subject: "who" }, why: "most of its answers are long" } }]
    await pickOption(box.getByLabelText("Subject"), "who")
    expect(writes.at(-1)).toEqual({ path: at, body: { link: "https://huggingface.co/datasets/o/books/viewer", dataset: { config: "default", split: "train", columns: { question: "question", answer: "answer", subject: "who" } } } })
    expect((await box.findByRole("alert")).textContent).toContain("Not for a pack as it is: most of its answers are long.")
    expect([add().disabled, box.getByRole("link", { name: "Training" }).getAttribute("href")]).toEqual([true, "/models/training"])
    answers[at] = [{ ...ROWS, dataset: { ...d, split: "test" } }]
    await pickOption(box.getByLabelText("Split"), "test")
    expect(writes.at(-1)!.body.dataset).toEqual({ config: "default", split: "test" })
    await waitFor(() => expect(add().disabled).toBe(false))
    type(box.getByLabelText("Rows at most"), "9000")
    expect(add().disabled).toBe(true)
    type(box.getByLabelText("Rows at most"), "500")
    answers["/v1/knowledge/sources"] = [{ id: "next" }, 202]
    await click(add())
    expect(writes.at(-1)).toEqual({ path: "/v1/knowledge/sources", body: { link: ROWS.link, every_h: 24, dataset: { config: "default", split: "test", columns: d.columns, rows: 500 } } })
  })
  it("tells of a dataset's source what was taken, from where and by whom", async () => {
    const { repo, config, split, columns, rows } = ROWS.dataset!
    open("/models/knowledge/next", [source({ kind: "dataset", link: ROWS.link, commit: "abcdef0123456789", pages: 7, licence: "mit", dataset: { repo, config, split, columns, rows, shape: "facts", origin: ORIGIN, read: 10, kept: 7, dropped: { "the same row again": 3 } } })])
    expect(await screen.findByText("7 of 10 rows read were taken. Left out: 3 because the same row again.")).toBeDefined()
    for (const text of ["abcdef01", "default, train, at most 1,000 rows", "question: question, answer: answer", "origin unknown: its card does not say how it was made"]) expect(screen.getByText(text)).toBeDefined()
    expect(screen.getByLabelText("Read it again")).toBeDefined()
    await click(button("Settings"))
    expect(within(await screen.findByRole("dialog")).queryByLabelText("Name of the subject")).toBeNull()                    // each row has a name of its own
  })
  it("adds a dataset with the owner's script instead of columns", async () => {
    const text = "def prepare(row): return row", place = "/v1/scripts?for=pack&repo=o%2Fbooks&config=default&split=train"
    const last = { sha: "s", at: 1, error: null, in: 1, out: 1, left_out: 0, failed: 0, errors: [], check: { kept: 1, dropped: {}, why: null }, rows: [] }
    reads[place] = { version: 3, blocks: [{ id: "b1", name: "", text, workers: 8 }], batch: { min: 0, max: 9, default: 0 }, sha: "s", by: "owner", at: 1, last, kept: null, problem: null, workers: { min: 1, max: 24, default: 8 }, asks: { row: { min: 1, max: 50, default: 4 }, run: { min: 1, max: 100000, default: 5000 } } }
    open("/models/knowledge")
    await screen.findByText("No sources yet")
    await waitFor(() => expect(button("Add source").disabled).toBe(false))
    await click(button("Add source"))
    answers["/v1/knowledge/look"] = [{ ...ROWS, dataset: { ...ROWS.dataset!, why: "most of its answers are long" } }]
    type(screen.getByLabelText("Link or library name"), ROWS.link)
    await click(button("Look at the link"))
    await click(await screen.findByRole("button", { name: "Prepare with blocks" }))
    await click(await screen.findByRole("button", { name: "Use these blocks" }))
    expect(await screen.findByText(/Your code blocks make the rows/)).toBeDefined()
    answers["/v1/knowledge/sources"] = [{ id: "next" }, 202]
    await click(within(screen.getByRole("dialog")).getByRole("button", { name: "Add source" }))
    expect(writes.at(-1)!.body).toEqual({ link: ROWS.link, every_h: 24, dataset: { config: "default", split: "train", rows: 1000 }, script: { blocks: [{ id: "b1", name: "", text, workers: 8 }] } })
  })
  it("shows what the chat changed in the dialog, and takes it back", async () => {
    open("/models/knowledge")
    await screen.findByText("No sources yet")
    await waitFor(() => expect(button("Add source").disabled).toBe(false))
    await click(button("Add source"))
    const at = "/v1/knowledge/look", d = ROWS.dataset!, tool = async (args: object) => { let r: any; await act(async () => { r = await runTool("script_write", JSON.stringify(args), { approve: async () => false }) }); return r }
    answers[at] = [ROWS]
    type(screen.getByLabelText("Link or library name"), ROWS.link)
    await click(button("Look at the link"))
    answers[at] = [{ ...ROWS, dataset: { ...d, split: "test" } }]
    expect((await tool({ fields: { split: "test", rows: 200 } })).changed).toEqual(["Split to test", "Rows at most to 200"])
    expect(writes.at(-1)!.body.dataset).toEqual({ config: "default", split: "test" })
    const value = (label: string) => (screen.getByLabelText(label) as HTMLInputElement).value
    expect([value("Split"), value("Rows at most")]).toEqual(["test", "200"])
    expect(screen.getByText("The assistant changed Split from train to test, Rows at most from 1,000 to 200.")).toBeDefined()
    answers[at] = [ROWS]
    await click(button("Undo"))
    expect([value("Split"), value("Rows at most"), screen.queryByText(/The assistant changed/)]).toEqual(["train", "1000", null])
    answers[at] = [{ ...ROWS, dataset: { ...d, columns: { ...d.columns, subject: "who" } } }]
    await tool({ fields: { "column.subject": "who" } })
    expect([value("Subject"), writes.at(-1)!.body.dataset.columns]).toEqual(["who", { question: "question", answer: "answer", subject: "who" }])
    await click(button("Accept"))
    expect([value("Subject"), screen.queryByText(/The assistant changed/)]).toEqual(["who", null])
  })
  it("tells what the script of a source did", async () => {
    const script = { blocks: [{ id: "b1", name: "", text: "x", workers: 8 }], sha: "s" }, prepared = { sha: "s", in: 2, out: 5, left_out: 0, failed: 1, errors: [{ row: 2, error: "KeyError: 'x' (line 2)" }], shape: "facts" as const, kept: 4, dropped: { "its answer is long": 1 } }
    open("/models/knowledge/next", [source({ script, prepared, pages: 4 })])
    expect(await screen.findByText("2 rows in, 5 out, 0 left out, 1 failed")).toBeDefined()
    for (const part of ["Row 2 failed: KeyError: 'x' (line 2)", "Left out: 1 because its answer is long."]) expect(screen.getByText(part)).toBeDefined()
    expect(button("Change the blocks")).toBeDefined()
    cleanup()
    open("/models/knowledge/next", [source({ script: { ...script, sha: "other" }, prepared })])
    expect(await screen.findByText("New, not run yet")).toBeDefined()
  })
  it("shows the whole way of a source, and opens its blocks from there", async () => {
    const script = { blocks: [{ id: "b1", name: "", text: "x", workers: 8 }, { id: "b2", name: "", text: "y", workers: 8, off: true }], sha: "s" }
    open("/models/knowledge/next", [source({ script, prepared: { sha: "s", in: 20, out: 18, left_out: 2, failed: 0, errors: [] }, pages: 20, learnt: { v: 1, at: 1, facts: 40, found: 90, rows: 500, error: null }, writing: { step: "wordings", done: 3, total: 40, facts: 40, why: "" } })])
    const way = await screen.findByRole("navigation", { name: "From the source to its use" })
    expect(within(way).getAllByRole("listitem").map((l) => l.textContent)).toEqual(["Pages20 pages", "Blocks1 block, 18 out", "Facts90 found", "Fact blocksnone, facts go on as they are", "Sieve40 worth learning", "Sentences3 of 40", "Trainingnot trained yet", "In useno pack yet"])
    reads["/v1/scripts?for=pack&source=next"] = { version: 0, blocks: [], sha: "", last: null, kept: null, problem: null, workers: { min: 1, max: 9, default: 8 }, batch: { min: 0, max: 9, default: 0 }, asks: { row: { min: 1, max: 50, default: 4 }, run: { min: 1, max: 9, default: 9 } } }
    await click(within(way).getByRole("button", { name: /^Blocks/ }))
    expect(await screen.findByRole("dialog", { name: "Prepare the rows" })).toBeDefined()
  })
  it("names the columns that are not learnt from, fills in what is known and says beside the button why it is nothing yet", async () => {
    open("/models/knowledge")
    await screen.findByText("No sources yet")
    await waitFor(() => expect(button("Add source").disabled).toBe(false))
    await click(button("Add source"))
    const d = ROWS.dataset!
    answers["/v1/knowledge/look"] = [{ ...ROWS, dataset: { ...d, names: ["riddle", "answer", "context"], columns: {}, known: { answer: "answer" }, shape: null, samples: [], tried: null, why: "say which columns hold the question and the answer" } }]
    type(screen.getByLabelText("Link or library name"), ROWS.link)
    await click(button("Look at the link"))
    const dialog = await screen.findByRole("dialog")
    expect((within(dialog).getByLabelText("Answer") as HTMLSelectElement).value).toBe("answer")
    expect(dialog.textContent).toContain("Not learnt from: riddle, context. context looks like the text a question is about")
    expect(within(within(dialog).getByRole("alert").closest("footer")!).getByText(/say which columns/)).toBeDefined()
  })
  it("does not add a link twice", async () => {
    open("/models/knowledge", [source()])
    await screen.findByText("Next.js")
    await click(button("Add source"))
    answers["/v1/knowledge/look"] = [{ ...LOOK, same: "next" }]
    type(screen.getByLabelText("Link or library name"), "https://nextjs.org/docs")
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
    await pickOption(screen.getByLabelText("Read it again"), "0")
    await waitFor(() => expect(writes.at(-1)).toEqual({ path: "/v1/knowledge/sources/next/edit", body: { every_h: 0 } }))
    expect(screen.getByText("the site answered 500; its last text is kept")).toBeDefined()
    expect(screen.getByText("1 page could not be read last time")).toBeDefined()
    await click(button("Installation"))
    expect(router.state.location.search).toBe("?page=k%2Fa")
    const reader = await screen.findByRole("dialog")
    await waitFor(() => expect(reader.textContent).toContain("Run it."))
    expect(reader.querySelector("img")).toBeNull()
  })
  it("puts the step that is due first, and starts it with one click", async () => {
    const learn = { languages: ["en"], facts: 20, night: true, subject: "Next.js", wordings: 8 }, learnt = { v: 1, at: 100, facts: 10, seconds: 60, found: 12, refused: 2, error: null }
    open("/models/knowledge/next", [source({ version: 1 }), source({ id: "other", learnt })])
    expect((await screen.findByText(/going by the 1 text written here before/)).textContent).toContain("30 min")     // 6 s a fact, 300 at most
    await click(button("Write learning text"))
    expect(writes).toEqual([{ path: "/v1/knowledge/sources/next/write", body: { languages: ["en"], facts: 300, night: true, subject: "Next.js", wordings: 8 } }])
    const pack = (at?: number, used_by: { alias: string; on: boolean }[] = []): Pack => ({ status: "live", version: 1, digest: "d", rows: 1, bytes: 1, origin: { type: "trained", source: "next", version: 1 }, versions: [{ version: 1, digest: "d", rows: 1, added_at: at }], used_by })
    const s = source({ version: 1, learn, learnt, pack: { seconds: null, job: null, why: null } })
    expect([stepOf(source({ version: 0, state: "checking" })), stepOf(source({ version: 0 })), stepOf(s), stepOf(s, pack(200)), stepOf(s, pack(50)), stepOf(s, pack(200, [{ alias: "a", on: true }])), stepOf({ ...s, version: 2 }, pack(200)), stepOf({ ...s, learnt: { ...learnt, facts: 0 } }), stepOf({ ...s, pack: { ...s.pack!, job: { id: "t", state: "running" } } })])
      .toEqual(["read", "empty", "train", "use", "train", "used", "write", "none", "training"])
  })
  it("has the text written again after its blocks changed, before a pack is trained", async () => {
    const learn = { languages: ["en"], facts: 300, night: true, subject: "Next.js", wordings: 8 }, learnt = { v: 2, at: 100, facts: 2, error: null }
    const s = source({ learn, learnt, pack: { seconds: null, job: null, why: null } })
    const queued = { ...s, pack: { ...s.pack!, job: { id: "j", state: "queued", mode: "night", why: "the blocks behind the facts changed" } } } as unknown as SourceDetail
    expect([stepOf(s), stepOf({ ...s, stale: true }), stepOf(queued), stepOf({ ...queued, stale: true })]).toEqual(["train", "write", "training", "write"])
    open("/models/knowledge/next", [{ ...queued, stale: true }])
    expect(await screen.findByText("Your blocks changed: write the learning text again")).toBeDefined()
    expect(button("Write again")).toBeDefined()
    expect(screen.getByText(/Its training waits: the blocks behind the facts changed/)).toBeDefined()
    expect(screen.queryByRole("button", { name: /^(Start training|Train again)$/ })).toBeNull()
  })
  it("says what is written by itself, why it waits, and leaves it", async () => {
    const learn = { languages: ["en"], facts: 300, night: true, subject: "Next.js", wordings: 8 }
    open("/models/knowledge/next", [source({ learn, waits: "waiting for the engine to be idle for 10 min" })])
    expect(await screen.findByText("Will be written by itself: waiting for the engine to be idle for 10 min.")).toBeDefined()
    expect(screen.getByText("At most 300 facts, 8 questions a fact, in English")).toBeDefined()
    expect(button("Write learning text")).toBeDefined()                          // with another choice, at once
    await click(button("Not now"))
    expect(writes).toEqual([{ path: "/v1/knowledge/sources/next/stop", body: {} }])
    cleanup()
    open("/models/knowledge/next", [source({ learn, writing: { step: "facts", done: 0, total: 2, facts: 0, why: "", auto: true } })])
    expect(await screen.findByRole("button", { name: "Stop writing" })).toBeDefined()
    await click(button("Change"))
    expect((within(await screen.findByRole("dialog")).getByLabelText("Facts at most") as HTMLInputElement).value).toBe("300")
  })
  it("has the learning text written and shows the facts of a page", async () => {
    reads[`/v1/knowledge/sources/next/page?sha=${"a".repeat(64)}`] = { text: "x", dropped: [{ fact: "It is fast.", why: "it names no line of the page" }], model: "local", facts: [{ fact: "It takes 15 minutes.", quote: "takes 15 minutes", answer: "15 minutes", old: "5 minutes", version: "", forms: { en: { answer: "15 minutes", statements: ["S1", "S2"], questions: ["Q1", "Q2"], chat: null, free: ["F1"] }, vi: null } }] }
    open("/models/knowledge/next", [source()])
    await click(await screen.findByRole("button", { name: "Settings" }))
    const box = within(await screen.findByRole("dialog"))
    expect([...document.querySelectorAll<HTMLInputElement>("[role=dialog] input[type=checkbox]")].map((c) => c.checked)).toEqual([true, false, true])          // taught in English, written again after a change
    await click(box.getByLabelText("Vietnamese"))
    type(box.getByLabelText("Facts at most"), "100")
    type(box.getByLabelText("Name of the subject"), "docs/01-app")
    expect((box.getByRole("button", { name: "Start writing" }) as HTMLButtonElement).disabled).toBe(true)
    type(box.getByLabelText("Name of the subject"), "Next")
    await click(box.getByRole("button", { name: "Start writing" }))
    expect(writes.at(-1)).toEqual({ path: "/v1/knowledge/sources/next/write", body: { languages: ["en", "vi"], facts: 100, night: true, subject: "Next", wordings: 8 } })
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
    expect(learntText(source({ writing: { step: "sorting", done: 40, total: 65, facts: 65, why: "" } }))).toBe("Sorting the facts: what the model knows and what is worth learning, 40 of 65")
    expect(chosenText({ ...learnt, found: 412, known: 120, left: 0, same: 9, refused: 90 })).toBe("412 facts found: 120 the model knows already, 9 said the same as another, 90 not worth learning")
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

describe("what goes into the pack", () => {
  it("shows what did not fit by its section, and sends how many questions a fact gets", async () => {
    open("/models/knowledge/next", [source({ learnt: { v: 2, at: NOW, facts: 100, pages: 2, of: 2, rows: 1200, test: {}, languages: ["en"], found: 130, left: 30, error: null, cut: { replies: 1, last: "gemma gave an empty reply" } }, left: [{ page: "Fonts", sha: "b", section: "Local fonts", n: 2, facts: 30 }] })])
    await screen.findByText("130 facts found: 30 did not fit.")
    screen.getByText("Fonts, Local fonts: 30 facts")
    screen.getByText(/1 reply could not be used/)
    await click(button("Write again"))
    const field = await screen.findByLabelText("Questions a fact") as HTMLInputElement
    expect(field.value).toBe("8")
    fireEvent.change(field, { target: { value: "11" } })
    expect((button("Start writing") as HTMLButtonElement).disabled).toBe(true)
    fireEvent.change(field, { target: { value: "10" } })
    await click(button("Start writing"))
    expect(writes[0].body).toMatchObject({ languages: ["en"], wordings: 10 })
  })
  it("lists the facts by what becomes of them, for the owner to settle", async () => {
    const fact = { ident: "i1", sha: "b".repeat(64), fact: "Next.js revalidates after 15 minutes.", quote: "The default is 15 minutes.", answer: "15 minutes", old: "", version: "", first: null, by: null, edited: null, pin: false, page: "Fonts", url: "https://nextjs.org/docs/b", why: "" }
    const counts = { in: 1, look: 1, refused: 1, left: 0, known: 3, same: 0, dropped: 0 }, at = "/v1/knowledge/sources/next/facts"
    reads[`${at}?state=in`] = { counts, facts: [fact] }
    reads[`${at}?state=look`] = { counts, facts: [{ ...fact, ident: "i2", why: "it is not true by itself: only with a profile" }] }
    reads[`${at}?state=refused`] = { counts, facts: [{ ...fact, ident: "i3", why: "its name fits too many things" }] }
    open("/models/knowledge/next", [source({ learnt: { v: 2, at: NOW, facts: 1, pages: 2, of: 2, error: null } })])
    await screen.findByText("Next.js revalidates after 15 minutes.")
    await click(button("Pin"))
    await click(screen.getByRole("button", { name: /^Refused/ }))
    await screen.findByText("Its name fits too many things.")
    await click(button("It holds"))
    await click(screen.getByRole("button", { name: /^To look at/ }))
    await screen.findByText("It is not true by itself: only with a profile.")
    await click(button("It holds"))
    await click(button("Edit"))
    answers["/v1/knowledge/sources/next/fact"] = [{ errors: { fact: "the sentence must contain the answer" } }, 400]
    fireEvent.change(screen.getByLabelText("Fact"), { target: { value: "With a profile, Next.js waits." } })
    await click(button("Save fact"))
    await screen.findByText("the sentence must contain the answer")
    const one = { sha: fact.sha, ident: "i2" }
    expect(writes.map((w) => w.body)).toEqual([{ ...one, ident: "i1", do: "pin" }, { ...one, ident: "i3", do: "take" }, { ...one, do: "take" }, { ...one, do: "edit", fact: "With a profile, Next.js waits.", answer: "15 minutes" }])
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
    const set = { link: ROWS.link, dataset: { split: "test", rows: 200, columns: { question: "q", answer: "a" } } }
    cards.length = 0
    await runTool("add_knowledge_source", JSON.stringify(set), { approve: async (c) => { cards.push(...(c.details ?? [])); return false } })
    expect(cards).toEqual(["At most 200 rows of the dataset are read, from test", "Columns: question = q, answer = a", "Read again every 24 hours, only what changed"])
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
    expect(card).toEqual(["Write the learning text of Next.js with the model on this server.", "At most 300 facts from 2 pages, in English and Vietnamese", "The sentences call it Next.js", "Your requests go first; nothing is trained", "Written again when the source changes"])
    answers["/v1/knowledge/sources/next/write"] = [source({ writing: { step: "facts", done: 0, total: 2, facts: 0, why: "" } }), 202]
    expect(await write(["en"])).toMatchObject({ ok: true, learning_text: "Picking facts, 0 from 0 of 2 sections" })
    expect(writes.at(-1)).toEqual({ path: "/v1/knowledge/sources/next/write", body: { languages: ["en"], facts: 300, night: true, subject: "Next.js" } })
  })
})
