/** The write flows against a fake engine: what is sent, and that unsaved text and refusals are handled. */
import { afterEach, beforeEach, expect, test } from "bun:test"
import { act, cleanup, fireEvent, render, screen, waitFor } from "@testing-library/react"
import { createMemoryRouter, RouterProvider } from "react-router"

import { Toaster } from "@/components/ui/toast"
import { TooltipProvider } from "@/components/ui/tooltip"
import NotesPage from "../index"

const EVIL = "<img src=x onerror=alert(1)>"
const note = (n: number, category: string, over: object = {}) =>
  ({ id: `${category}#${n}`, note: n, category, title: `Note ${n}`, kind: "fact", tags: ["testing"], text: `text ${n}`, created: 1, updated: 2, hits: 1, deleted: null, revs: 1, history: [], ...over })
let notes = [note(2, "quizlm", { title: EVIL }), note(3, "quizlm")]
let posts: [string, Record<string, unknown>][] = []
let reply: Record<string, [number, object]> = {}
const realFetch = globalThis.fetch

beforeEach(() => {
  posts = []; reply = {}; notes = [note(2, "quizlm", { title: EVIL }), note(3, "quizlm")]
  globalThis.fetch = (async (input: string, init?: RequestInit) => {
    const url = new URL(input, "http://localhost"), path = url.pathname
    if (init?.method === "POST") {
      posts.push([path, JSON.parse(String(init.body))])
      const [status, body] = reply[path] ?? [200, { batch: "ui-1", result: { id: "quizlm#2" }, results: [{}], reverted: 1 }]
      return new Response(JSON.stringify(body), { status })
    }
    const one = notes.find((n) => n.note === Number(url.searchParams.get("id")))
    const data = path === "/notes/stamp" ? { stamp: 1, dream_active: false }
      : path === "/notes/overview" ? { stats: { live: 2, deleted: 0, categories: [{ slug: "quizlm", live: 2, about: "the app", aliases: ["mai-tools"] }] }, tags: [{ tag: "testing", notes: 2 }], kinds: {} }
      : path === "/notes/list" ? { total: notes.length, notes }
      : path === "/notes/note" ? one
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
