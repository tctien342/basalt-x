/** The write flows against a fake engine: what is sent, and that unsaved text and refusals are handled. */
import { afterEach, beforeEach, expect, test } from "bun:test"
import { act, cleanup, fireEvent, render, screen, waitFor, within } from "@testing-library/react"
import { createMemoryRouter, RouterProvider } from "react-router"

import { Toaster } from "@/components/ui/toast"
import { TooltipProvider } from "@/components/ui/tooltip"
import NotesPage from "../index"
import { pickOption } from "../../../test-select"

const EVIL = "<img src=x onerror=alert(1)>"
const note = (n: number, category: string, over: object = {}) =>
  ({ id: `${category}#${n}`, note: n, category, title: `Note ${n}`, kind: "fact", tags: ["testing"], text: `text ${n}`, created: 1, updated: 2, hits: 1, deleted: null, revs: 1, history: [], ...over })
let notes = [note(2, "quizlm", { title: EVIL }), note(3, "quizlm")]
let asked: object[] = [], waiting: object[] = [], facts: object[] = []
let spaces: object[] | undefined
let reads: string[] = []
let posts: [string, Record<string, unknown>][] = []
let reply: Record<string, [number, object]> = {}
const realFetch = globalThis.fetch

beforeEach(() => {
  sessionStorage.clear(); spaces = undefined; reads = []; posts = []; reply = {}; asked = []; waiting = []; facts = []; notes = [note(2, "quizlm", { title: EVIL }), note(3, "quizlm")]
  globalThis.fetch = (async (input: string, init?: RequestInit) => {
    const url = new URL(input, "http://localhost"), path = url.pathname
    if (init?.method === "PUT") { posts.push([path, JSON.parse(String(init.body))]); return new Response(JSON.stringify({ tool: { name: "facts", enabled: false, default: false, aliases: [] } })) }
    if (init?.method === "POST") {
      posts.push([path, JSON.parse(String(init.body))])
      const [status, body] = reply[path] ?? [200, { batch: "ui-1", result: { id: "quizlm#2" }, results: [{}], reverted: 1 }]
      return new Response(JSON.stringify(body), { status })
    }
    reads.push(path + url.search)
    const one = notes.find((n) => n.note === Number(url.searchParams.get("id")))
    const data = path === "/notes/stamp" ? { stamp: 1, dream_active: false }
      : path === "/notes/overview" ? { stats: { live: 2, deleted: 0, categories: [{ slug: "quizlm", live: 2, about: "the app", aliases: ["mai-tools"] }], inbox: { processing: waiting.length } }, tags: [{ tag: "testing", notes: 2 }], kinds: {}, asked, spaces }
      : path === "/notes/list" ? { total: notes.length, notes }
      : path === "/notes/note" ? one
      : path === "/notes/inbox" ? { total: waiting.length, items: waiting }
      : path === "/v1/helper" ? null
      : path === "/notes/facts" ? { total: facts.length, clashes: 0, waiting: 0, reading: false, facts, relations: { value: "an amount", place: "where it is" } }
      : path === "/v1/tools" ? { available: true, tools: [{ name: "facts", label: "Facts", about: "", kind: "builtin", available: true, why: null, enabled: true, default: false, aliases: ["code"], leaves: false }], system: { ready: false, why: null, user: "" } }
      : { runs: [] }
    return new Response(JSON.stringify(data), { status: data ? 200 : 400 })
  }) as typeof fetch
})
afterEach(() => { cleanup(); globalThis.fetch = realFetch })

async function open(path: string) {
  const router = createMemoryRouter([{ path: "/notes/:category?/:note?", element: <NotesPage /> }], { initialEntries: [path] })
  const view = render(<TooltipProvider><RouterProvider router={router} /><Toaster /></TooltipProvider>)
  await screen.findByRole("heading", { level: 2, name: "Note 3" })
  return { router, view }
}
const click = async (name: string | RegExp, role: "button" | "link" = "button") => { await act(async () => { fireEvent.click(screen.getByRole(role, { name })) }) }
const type = (label: string | RegExp, value: string) => fireEvent.change(screen.getByLabelText(label), { target: { value } })
const key = async (el: Element, k: string, more: object = {}) => { await act(async () => { fireEvent.keyDown(el, { key: k, ...more }) }) }

test("note text stays text", async () => {
  const { view } = await open("/notes/quizlm/3")
  expect(screen.getAllByText(EVIL).length).toBeGreaterThan(0)
  expect(view.container.querySelector("img")).toBeNull()
})

test("e edits, Ctrl+Enter sends only the changed field", async () => {
  await open("/notes/quizlm/3")
  await key(document.body, "e")
  type("Title", "New title")
  await key(screen.getByLabelText("Title"), "Enter", { ctrlKey: true })
  await waitFor(() => expect(posts).toEqual([["/notes/edit", { id: "quizlm#3", title: "New title" }]]))
  await screen.findByText("Saved quizlm#3")
})

test("a refused save keeps the typed text and says why", async () => {
  await open("/notes/quizlm/3")
  reply["/notes/edit"] = [409, { batch: "ui-2", results: [{ error: "the global block is full" }], error: { message: "the global block is full" } }]
  await click("Edit")
  type(/^Text/, "kept")
  await click("Save")
  await screen.findByText("the global block is full")
  expect((screen.getByLabelText(/^Text/) as HTMLTextAreaElement).value).toBe("kept")
})

test("unsaved text is asked about on Esc and on leaving the note", async () => {
  const { router } = await open("/notes/quizlm/3")
  await click("Edit")
  type("Title", "half typed")
  await key(screen.getByLabelText("Title"), "Escape")
  await click("Keep editing")
  expect((screen.getByLabelText("Title") as HTMLInputElement).value).toBe("half typed")

  await click(EVIL, "link")
  expect(router.state.location.pathname).toBe("/notes/quizlm/3")
  await click("Discard changes")
  await waitFor(() => expect(router.state.location.pathname).toBe("/notes/quizlm/2"))
  expect(posts).toEqual([])
})

test("delete sends the reason and offers Undo for that batch", async () => {
  await open("/notes/quizlm/3")
  await click("Delete")
  type("Reason (optional)", "outdated")
  await click("Delete note")
  await waitFor(() => expect(posts[0]).toEqual(["/notes/delete", { id: "quizlm#3", why: "outdated" }]))
  // toasts outlive a test, so take the newest
  await act(async () => { fireEvent.click(screen.getAllByRole("button", { name: "Undo" }).at(-1)!) })
  await waitFor(() => expect(posts[1]).toEqual(["/notes/undo", { batch: "ui-1" }]))
})

test("a project conflict is shown in the sheet and the typed aliases stay", async () => {
  await open("/notes/quizlm/3")
  reply["/notes/project"] = [400, { error: { message: "basalt is a project with notes" } }]
  await click("Edit project")
  type("Aliases", "mai-tools, basalt")
  await click("Save project")
  await screen.findByText("basalt is a project with notes")
  expect(posts).toEqual([["/notes/project", { category: "quizlm", aliases: ["mai-tools", "basalt"] }]])
  expect((screen.getByLabelText("Aliases") as HTMLInputElement).value).toBe("mai-tools, basalt")
})

test("a new note starts in the open project and sends its tags", async () => {
  await open("/notes/quizlm/3")
  await key(document.body, "n")
  type(/^Text/, "new one")
  type("Tag 2", "#Git")
  await click("Save")
  await waitFor(() => expect(posts).toEqual([["/notes/create", { category: "quizlm", kind: "fact", text: "new one", tags: ["git"] }]]))
})

test("a link to an alias or a gone category moves to where the note lives", async () => {
  const { router } = await open("/notes/mai-tools/3")
  await waitFor(() => expect(router.state.location.pathname).toBe("/notes/quizlm/3"))
  await act(async () => { await router.navigate("/notes/mistakes/3") })
  await waitFor(() => expect(router.state.location.pathname).toBe("/notes/quizlm/3"))
})

test("a question finds notes, says how it was searched and opens one", async () => {
  const { router } = await open("/notes/quizlm/3")
  reply["/notes/search"] = [200, { notes: [note(2, "quizlm", { title: "Redis", text: EVIL })], searched: "", by: "helper", plain: null, seconds: 1.4, rounds: [
    { queries: ["how do I stop it"], category: "", kind: "", tag: "", found: [] }, { queries: ["redis", "close"], category: "quizlm", kind: "", tag: "", found: ["quizlm#2"] }] }]
  await click("Ask")
  expect((screen.getByRole("button", { name: "Find notes" }) as HTMLButtonElement).disabled).toBe(true)
  type("Question", " how do I stop it ")
  await key(screen.getByLabelText("Question"), "Enter")
  await screen.findByText("1 note, best first")
  expect(posts).toEqual([["/notes/search", { question: "how do I stop it" }]])
  screen.getByText("2 searches in 1.4 s")
  screen.getByText(/“redis”, “close” in quizlm/i)
  await click("Redis", "link")
  await waitFor(() => expect(router.state.location.pathname).toBe("/notes/quizlm/2"))
})

test("an answer without a searcher says that it is the ordinary search", async () => {
  await open("/notes/quizlm/3")
  reply["/notes/search"] = [200, { notes: [], searched: "", by: null, plain: "all places of the engine are taken", seconds: 0.1, rounds: [{ queries: ["x"], category: "", kind: "", tag: "", found: [] }] }]
  await click("Ask")
  type("Question", "x")
  await click("Find notes")
  await screen.findByText("No note answers this")
  screen.getByText(/ordinary search finds: all places of the engine are taken/)
})

test("a preference a model wrote is asked for, one at a time, and the text stays text", async () => {
  asked = [note(7, "global", { kind: "pref", text: EVIL, preference: "ask" }), note(8, "global", { kind: "pref", text: "Be brief.", preference: "ask" })]
  const { view } = await open("/notes/quizlm/3")
  expect(screen.getByText("1 of 2")).toBeTruthy()
  expect(view.container.querySelector("img")).toBeNull()
  await click("Yes, follow it")
  await waitFor(() => expect(posts).toEqual([["/notes/decide", { id: "global#7", follow: true }]]))
  await click("Keep as data")
  await waitFor(() => expect(posts[1]).toEqual(["/notes/decide", { id: "global#7", follow: false }]))
})

test("a followed preference can be taken back on the note", async () => {
  notes = [note(3, "global", { kind: "pref", preference: "follow" })]
  await open("/notes/global/3")
  await click("Keep as data")
  await waitFor(() => expect(posts).toEqual([["/notes/decide", { id: "global#3", follow: false }]]))
})

test("the notes nearest in meaning are links, and nothing stands there without them", async () => {
  notes = [note(2, "quizlm"), note(3, "quizlm", { around: [{ id: "general#9", category: "general", title: "A neighbour", kind: "mistake", score: 0.81 }] })]
  const { router } = await open("/notes/quizlm/3")
  expect(await screen.findByRole("region", { name: "Nearest in meaning" })).toBeTruthy()
  expect(screen.getByText("Mistake in General")).toBeTruthy()
  expect(document.body.textContent).not.toContain("81")
  await click(/A neighbour/, "link")
  expect(router.state.location.pathname).toBe("/notes/general/9")
  await act(async () => { await router.navigate("/notes/quizlm/2") })
  await screen.findByRole("heading", { level: 2, name: "Note 2" })
  expect(screen.queryByText("Nearest in meaning")).toBeNull()
})

test("a note's life opens at its last change, and a step can be reverted", async () => {
  notes = [note(3, "quizlm", { alias: "coder", history: [
    { rev: 8, op: "edit", source: "dream", at: 2, before: { text: "one old word" }, after: { text: "one new word" } },
    { rev: 7, op: "add", source: "model", at: 1, before: null, after: { text: "one old word" } }] })]
  await open("/notes/quizlm/3")
  const last = await screen.findByRole("button", { name: /Edited.*by the dream/ })
  expect(last.getAttribute("aria-expanded")).toBe("true")
  expect([document.querySelector("del")?.textContent, document.querySelector("ins")?.textContent]).toEqual(["Removed: old", "Added: new"])
  await click(/Added.*by coder/)
  expect(last.getAttribute("aria-expanded")).toBe("false")
  await click("Revert revision 7")
  expect(posts).toEqual([["/notes/revert", { rev: 7 }]])
})

test("what the curator is checking stands over the notes of its project alone", async () => {
  waiting = [{ id: "inbox#5", category: "quizlm", title: "Fresh", text: "t", status: "processing" }, { id: "inbox#6", category: "other", title: "Elsewhere", text: "t", status: "processing" }, { id: "inbox#4", category: "quizlm", title: "Refused", text: "t", status: "rejected" }]
  await open("/notes/quizlm/3")
  expect((await screen.findByRole("link", { name: "Fresh" })).getAttribute("href")).toBe("/notes/inbox/5")
  expect(screen.getByText("The curator is checking it")).toBeTruthy()
  expect([screen.queryByText("Elsewhere"), screen.queryByText("Refused")]).toEqual([null, null])
})

test("the notes of a namespace are read and written apart from the shared ones", async () => {
  spaces = [{ name: "", live: 2, aliases: [] }, { name: "trading", live: 2, aliases: ["trader", "trader-fast"] }]
  const { router } = await open("/notes/quizlm/3")
  await waitFor(() => expect(reads.some((r) => r.startsWith("/notes/facts"))).toBe(true))      // the last thing read of the open note
  expect(reads.some((r) => r.includes("space="))).toBe(false)
  reads = []
  await pickOption(screen.getByLabelText("Whose notes"), "trading")
  await screen.findByText("Only trader, trader-fast")
  await screen.findByRole("heading", { level: 2, name: EVIL })
  expect(router.state.location.pathname).not.toBe("/notes/quizlm/3")
  const of = reads.filter((r) => r.startsWith("/notes/"))
  expect(of.length > 0 && of.every((r) => r.includes("space=trading"))).toBe(true)
  await act(async () => { await router.navigate("/notes/quizlm/3") })
  await screen.findByRole("heading", { level: 2, name: "Note 3" })
  await key(document.body, "e")
  type("Title", "New title")
  await key(screen.getByLabelText("Title"), "Enter", { ctrlKey: true })
  await waitFor(() => expect(posts).toEqual([["/notes/edit", { id: "quizlm#3", title: "New title", space: "trading" }]]))
})

test("one store shows no choice", async () => {
  spaces = [{ name: "", live: 2, aliases: [] }]
  await open("/notes/quizlm/3")
  expect(screen.queryByLabelText("Whose notes")).toBeNull()
})

test("facts: a changed field is sent alone, a deleted one can come back, and the switch for all", async () => {
  facts = [{ id: 7, note: "quizlm#3", title: "Note 3", name: "Orion", names: [], relation: "value", words: ["port"], answer: "listens on 7081", by: "model", updated: 1, clash: [] }]
  await open("/notes/quizlm/3")
  await waitFor(() => expect(reads.some((r) => r.startsWith("/notes/facts?note=quizlm%233"))).toBe(true))
  await click("Facts")
  const sheet = within(await screen.findByRole("dialog"))
  await sheet.findByText("listens on 7081")
  await act(async () => { fireEvent.click(sheet.getByRole("button", { name: "Edit the fact about Orion" })) })
  fireEvent.change(sheet.getByLabelText("Answer"), { target: { value: "listens on 9000" } })
  await act(async () => { fireEvent.click(sheet.getByRole("button", { name: "Save fact" })) })
  expect(posts.at(-1)).toEqual(["/notes/facts/edit", { id: 7, answer: "listens on 9000" }])
  await act(async () => { fireEvent.click(sheet.getByRole("button", { name: "Delete the fact about Orion" })) })
  expect(posts.at(-1)).toEqual(["/notes/facts/delete", { id: 7 }])
  await screen.findByText("Deleted the fact about Orion")
  await act(async () => { fireEvent.click(screen.getAllByRole("button", { name: "Undo", hidden: true }).at(-1)!) })
  expect(posts.at(-1)).toEqual(["/notes/facts/restore", { id: 7 }])
  await act(async () => { fireEvent.click(sheet.getByRole("button", { name: "Nobody" })) })
  expect(posts.at(-1)).toEqual(["/v1/tools/facts", { enabled: false }])
})
