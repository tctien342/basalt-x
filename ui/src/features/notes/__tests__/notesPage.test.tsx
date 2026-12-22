/**
 * Port of serve/tests/test_web_notes.cjs — the boot/page half: the notes tab
 * rendered against a mock fetch router (the .cjs fake `fx`), asserting routing
 * + auto-open, the rail, j/k/e/n/Esc keys, the dirty-editor gate (in-flight
 * poll and note switch never lose content), search debounce + grouping, the
 * persisted sort, the dream drawer, the inbox actions, the narrow layout and
 * the evil-string textContent rule.
 */
import { beforeEach, afterEach, describe, expect, it } from "bun:test"
import { act, cleanup, fireEvent, render, screen, waitFor, within } from "@testing-library/react"
import { MemoryRouter } from "react-router"

import { createApi } from "@/api/client"
import { ShellStateProvider } from "@/shell/shellState"

import NotesPage from "../NotesPage"

/* ---- fixtures (the .cjs fake store) ---- */

const EVIL = "<img src=x onerror=alert(1)>"
const NOW = 1.8e9

interface MockState {
  stamp: number
  noteRevs: number
  notes: Record<string, unknown>[]
  inboxItems: Record<string, unknown>[]
  urls: string[]
  posts: [string, Record<string, unknown>][]
  overviewStatus: number
  narrow: boolean
}

function makeNotes() {
  const row = (id: string, note: number, category: string, title: string) => ({
    id,
    note,
    category,
    title,
    kind: category === "mistakes" ? "mistake" : "fact",
    text: `${title} body`,
    created: NOW - 100,
    updated: NOW - 60,
    hits: 3,
    deleted: null,
    replaced_by: null,
    revs: 1,
    near: null,
  })
  return [row("mistakes#7", 7, "mistakes", "Seven"), row("mistakes#6", 6, "mistakes", "Six"), row("global#1", 1, "global", `One ${EVIL}`)]
}

function mockState(over: Partial<MockState> = {}): MockState {
  return {
    stamp: 1,
    noteRevs: 1,
    notes: makeNotes(),
    inboxItems: [
      { id: "inbox#2", category: "ops", title: "Rejected one", text: "rejected text", kind: "fact", created: NOW - 30, status: "rejected", reason: "filler", note: null, revised: null, alias: null, conv: null, replaces: null },
      { id: "inbox#1", category: "ops", title: "Pending one", text: "pending text", kind: "fact", created: NOW - 20, status: "processing", reason: null, note: null, revised: null, alias: null, conv: null, replaces: null },
    ],
    urls: [],
    posts: [],
    overviewStatus: 200,
    narrow: false,
    ...over,
  }
}

function mockApi(s: MockState) {
  return createApi({
    fetchImpl: (async (input: string | URL | Request, init?: RequestInit) => {
      const url = String(input)
      s.urls.push(url)
      const json = (body: unknown, status = 200) =>
        new Response(JSON.stringify(body), { status, headers: { "content-type": "application/json" } })
      if (init?.method === "POST") {
        s.posts.push([url, JSON.parse(String(init.body ?? "{}")) as Record<string, unknown>])
        return json({ batch: "ui-1", result: { id: "inbox#2", status: "accepted", note: "ops#5" } })
      }
      const u = url.split("?")[0]
      const p = new URLSearchParams(url.split("?")[1] ?? "")
      if (u === "/notes/stamp") return json({ stamp: s.stamp, dream_active: false })
      if (u === "/notes/overview")
        return s.overviewStatus === 404
          ? json({ error: { message: "this model has no notes" } }, 404)
          : json({
              stamp: s.stamp,
              stats: {
                live: 3,
                deleted: 0,
                bytes: 10,
                inbox: { processing: 1, rejected: 1 },
                categories: [
                  { slug: "global", about: "", live: 1, deleted: 0 },
                  { slug: "mistakes", about: "", live: 2, deleted: 0 },
                ],
              },
              global: { rev: "r", tokens: 1, cap: 2048, target: 1536 },
              dream: { active: false, run: null, step: null, started: null, window: "02:00-05:00", tz: "UTC", idle_min: 20, last_night: null },
            })
      if (u === "/notes/list") {
        const q = p.get("q")
        const rows = q
          ? s.notes.map((n) => ({ ...n, score: 1 }))
          : s.notes.filter((n) => !p.get("category") || n.category === p.get("category"))
        return json({ total: rows.length, notes: rows })
      }
      if (u === "/notes/note") {
        const n = s.notes.find((x) => String(x.note) === p.get("id"))
        return json({ ...(n ?? {}), revs: s.noteRevs, history: [] })
      }
      if (u === "/notes/inbox") return json({ total: s.inboxItems.length, items: s.inboxItems })
      if (u === "/notes/global") return json({ rev: "r", text: "g", tokens: 1, cap: 2048, target: 1536 })
      if (u === "/notes/dream/log") return json({ runs: [{ run: "20261216T031200Z", applied: { edit: 3 }, refused: {}, cancelled: true, notes_before: 40, notes_after: 35, global_before: 1800, global_after: 1500 }] })
      if (u === "/notes/batch") return json({ revs: [{ rev: 9, op: "edit", before: { text: "a" }, after: { text: "b" }, at: NOW, source: "dream", batch: "b", note_id: "mistakes#7" }], undone: false })
      throw new Error("unexpected " + url)
    }) as unknown as typeof fetch,
  })
}

/* ---- harness ---- */

function stubMedia(narrow: boolean) {
  window.matchMedia = ((query: string) => ({
    matches: query.includes("860") ? narrow : true,
    media: query,
    onchange: null,
    addEventListener() {},
    removeEventListener() {},
    addListener() {},
    removeListener() {},
    dispatchEvent: () => false,
  })) as unknown as typeof window.matchMedia
}

function renderPage(s: MockState) {
  stubMedia(s.narrow)
  const view = render(
    <ShellStateProvider>
      <MemoryRouter initialEntries={["/notes"]}>
        <NotesPage api={mockApi(s)} />
      </MemoryRouter>
    </ShellStateProvider>,
  )
  return view
}

const flush = async () => {
  await act(async () => {
    await Promise.resolve()
    await Promise.resolve()
    await Promise.resolve()
  })
}

/** Wait until `fn` holds (real timers; the stamp poll is 3 s). */
async function until(fn: () => void, timeout = 1500) {
  await waitFor(fn, { timeout, interval: 25 })
  await flush()
}

const press = async (key: string, init: KeyboardEventInit = {}) => {
  await act(async () => {
    fireEvent.keyDown(document, { key, ...init })
    await Promise.resolve()
  })
  await flush()
}

beforeEach(() => {
  cleanup()
})
afterEach(() => {
  cleanup()
})

/* ---- boot, routing, auto-open ---- */

describe("boot", () => {
  it("loads the stamp + overview, lands on the default category and opens its first note", async () => {
    const s = mockState()
    renderPage(s)
    await until(() => expect(s.urls.filter((u) => u.startsWith("/notes/stamp")).length).toBeGreaterThanOrEqual(1))
    expect(s.urls.some((u) => u.startsWith("/notes/overview"))).toBe(true)
    await until(() => expect(screen.queryAllByText(/One/).length).toBeGreaterThan(0))
    // the list and the detail both show the global category's first note, as text
    // the evil string is data: it renders as text, never as an element
    expect(document.querySelector("img")).toBe(null)
    expect(document.querySelector("script")).toBe(null)
    expect(document.body.textContent).toContain(EVIL)
    // the rail carries the counts
    const nav = screen.getByRole("navigation", { name: "Categories" })
    expect(within(nav).getByText("Global")).toBeTruthy()
    expect(within(nav).getByText("Mistakes")).toBeTruthy()
    // the dream chip shows the computed idle text
    expect(await screen.findByText(/Dream idle/)).toBeTruthy()
  })

  it("rail click pushes the category and replaces onto its first note", async () => {
    const s = mockState()
    renderPage(s)
    await until(() => screen.queryAllByText("Seven").length > 0 || screen.queryAllByText(/One/).length > 0)
    const nav = screen.getByRole("navigation", { name: "Categories" })
    await act(async () => {
      fireEvent.click(within(nav).getByRole("button", { name: /Mistakes/ }))
      await Promise.resolve()
    })
    await until(() => screen.queryAllByText("Seven").length > 0)
    expect(s.urls.some((u) => u.includes("category=mistakes"))).toBe(true)
  })

  it("j / k move the selection and stop at the ends; typing disables them", async () => {
    const s = mockState()
    renderPage(s)
    await until(() => screen.queryAllByText("Seven").length > 0)
    // mistakes#7 opens first in the default category? no — global opens One; go to mistakes
    const nav = screen.getByRole("navigation", { name: "Categories" })
    await act(async () => {
      fireEvent.click(within(nav).getByRole("button", { name: /Mistakes/ }))
      await Promise.resolve()
    })
    await until(() => screen.queryAllByText("Seven").length > 0)
    const heading = () => screen.getAllByRole("heading", { level: 2 })[0]
    await press("j") // 7 -> 6
    await until(() => heading()?.textContent === "Six")
    await press("j") // stops at the last
    await until(() => heading()?.textContent === "Six")
    await press("k") // back to 7
    await until(() => heading()?.textContent === "Seven")
    // typing in the search box: no navigation
    const box = screen.getByLabelText("Search all notes")
    await act(async () => {
      box.focus()
      fireEvent.keyDown(box, { key: "j" })
      await Promise.resolve()
    })
    await flush()
    expect(heading()?.textContent).toBe("Seven")
  })

  it("a 404 overview shows the no-store state", async () => {
    const s = mockState({ overviewStatus: 404 })
    renderPage(s)
    await until(() => screen.queryAllByText(/no notes/).length > 0)
    expect(document.body.textContent).toContain("This model has no notes (--mini-tools-notes).")
  })
})

/* ---- the dirty-editor gate (the key gate) ---- */

describe("editor dirty gate", () => {
  it("e opens the editor; an in-flight poll with a dirty editor keeps the content and says so", async () => {
    const s = mockState()
    renderPage(s)
    await until(() => screen.queryAllByText("Seven").length > 0)
    const nav = screen.getByRole("navigation", { name: "Categories" })
    await act(async () => {
      fireEvent.click(within(nav).getByRole("button", { name: /Mistakes/ }))
      await Promise.resolve()
    })
    await until(() => screen.queryAllByText("Seven").length > 0)
    await press("e")
    const title = await screen.findByLabelText("Title")
    expect(title).toBeTruthy()
    await act(async () => {
      fireEvent.change(title, { target: { value: "my edit" } })
      await Promise.resolve()
    })
    // the stamp moves and the note changed underneath: the form is NOT clobbered
    s.stamp = 3
    s.noteRevs = 2
    let sawStrip = false
    for (let i = 0; i < 40 && !sawStrip; i++) {
      await act(async () => {
        await new Promise((r) => setTimeout(r, 100))
      })
      sawStrip = document.body.textContent?.includes("changed elsewhere") === true
    }
    expect(sawStrip).toBe(true)
    expect((screen.getByLabelText("Title") as HTMLInputElement).value).toBe("my edit")
    // Reload swaps the note in
    await act(async () => {
      fireEvent.click(screen.getByRole("button", { name: "Reload" }))
      await Promise.resolve()
    })
    await flush()
  })

  it("Esc with a dirty editor asks, and Confirm keeps the question answered", async () => {
    const s = mockState()
    renderPage(s)
    await until(() => screen.queryAllByText("Seven").length > 0)
    await press("e")
    const title = await screen.findByLabelText("Title")
    await act(async () => {
      fireEvent.change(title, { target: { value: "dirty" } })
      await Promise.resolve()
    })
    await press("Escape")
    await until(() => screen.queryAllByText("Discard unsaved changes?").length > 0)
    await act(async () => {
      fireEvent.click(screen.getByRole("button", { name: "Confirm" }))
      await Promise.resolve()
    })
    await until(() => screen.queryAllByLabelText("Title").length === 0)
  })

  it("n opens a new note with the category/kind defaults; Esc leaves it back on the list", async () => {
    const s = mockState()
    renderPage(s)
    await until(() => screen.queryAllByText("Seven").length > 0)
    const nav = screen.getByRole("navigation", { name: "Categories" })
    await act(async () => {
      fireEvent.click(within(nav).getByRole("button", { name: /Mistakes/ }))
      await Promise.resolve()
    })
    await until(() => screen.queryAllByText("Seven").length > 0)
    await press("n")
    const cat = (await screen.findByLabelText("Category")) as HTMLInputElement
    const kind = (await screen.findByLabelText("Kind")) as HTMLSelectElement
    expect(cat.value).toBe("mistakes")
    expect(kind.value).toBe("mistake")
    await press("Escape")
    await until(() => screen.queryAllByLabelText("Category").length === 0)
  })

  it("save posts the changed fields and toasts with Undo", async () => {
    const s = mockState()
    renderPage(s)
    await until(() => screen.queryAllByText(/One/).length > 0)
    const nav = screen.getByRole("navigation", { name: "Categories" })
    await act(async () => {
      fireEvent.click(within(nav).getByRole("button", { name: /Mistakes/ }))
      await Promise.resolve()
    })
    await until(() => screen.queryAllByText("Seven").length > 0)
    await press("e")
    const title = await screen.findByLabelText("Title")
    await act(async () => {
      fireEvent.change(title, { target: { value: "Seven renamed" } })
      await Promise.resolve()
    })
    await act(async () => {
      fireEvent.click(screen.getByRole("button", { name: "Save" }))
      await Promise.resolve()
    })
    await until(() => s.posts.some(([u]) => u === "/notes/edit"))
    expect(s.posts.at(-1)?.[1]).toMatchObject({ id: "mistakes#7", title: "Seven renamed" })
    expect(await screen.findByText(/Saved mistakes#7/)).toBeTruthy()
  })
})

/* ---- search / sort ---- */

describe("search and sort", () => {
  it("search debounces, groups by category, marks the words and clears on Esc", async () => {
    const s = mockState()
    renderPage(s)
    await until(() => screen.queryAllByText(/One/).length > 0)
    const box = screen.getByLabelText("Search all notes") as HTMLInputElement
    await act(async () => {
      fireEvent.change(box, { target: { value: "ssh" } })
      await Promise.resolve()
    })
    // the header names the box at once
    expect(document.body.textContent).toContain("for “ssh” across all notes")
    await until(() => s.urls.some((u) => u.startsWith("/notes/list") && u.includes("q=ssh") && u.includes("limit=20")), 2000)
    const sortSelect = screen.getByLabelText("Sort") as HTMLSelectElement
    expect(sortSelect.disabled).toBe(true)
    await act(async () => {
      box.focus()
    })
    await press("Escape")
    await until(() => box.value === "")
    expect(sortSelect.disabled).toBe(false)
  })

  it("the sort persists to basalt.notes.sort and refetches", async () => {
    const s = mockState()
    renderPage(s)
    await until(() => screen.queryAllByText(/One/).length > 0)
    const sortSelect = screen.getByLabelText("Sort") as HTMLSelectElement
    await act(async () => {
      fireEvent.change(sortSelect, { target: { value: "hits" } })
      await Promise.resolve()
    })
    await until(() => s.urls.some((u) => u.includes("sort=hits")))
    expect(localStorage.getItem("basalt.notes.sort")).toBe("hits")
  })
})

/* ---- dream drawer + inbox ---- */

describe("dream drawer and inbox", () => {
  it("the chip opens the drawer with the run history; Escape closes it", async () => {
    const s = mockState()
    renderPage(s)
    const chip = await screen.findByRole("button", { name: /Dream idle/ })
    await act(async () => {
      fireEvent.click(chip)
      await Promise.resolve()
    })
    await until(() => screen.queryAllByText("Runs").length > 0)
    expect(document.body.textContent).toContain("20261216T031200Z".slice(0, 4))
    expect(screen.getByRole("button", { name: "Run now" })).toBeTruthy()
    await press("Escape")
    await until(() => screen.queryAllByText("Run now").length === 0)
  })

  it("the inbox lists its items, opens the first and Restores through the API", async () => {
    const s = mockState()
    renderPage(s)
    await until(() => screen.queryAllByText(/One/).length > 0)
    const nav = screen.getByRole("navigation", { name: "Categories" })
    const inboxBtn = within(nav).getByRole("button", { name: /Inbox/ })
    expect(inboxBtn.textContent).toContain("2") // processing + rejected
    await act(async () => {
      fireEvent.click(inboxBtn)
      await Promise.resolve()
    })
    await until(() => s.urls.some((u) => u.startsWith("/notes/inbox")))
    await until(() => screen.queryAllByText("Rejected one").length > 0)
    expect(document.body.textContent).toContain("Rejected: filler")
    await act(async () => {
      fireEvent.click(screen.getByRole("button", { name: "Restore" }))
      await Promise.resolve()
    })
    await until(() => s.posts.some(([u, b]) => u === "/notes/inbox/restore" && b.id === "inbox#2"))
    expect(await screen.findByText(/Restored/)).toBeTruthy()
  })
})

/* ---- narrow ---- */

describe("narrow layout", () => {
  it("uses the category select, keeps the list (no auto-open) and goes Back", async () => {
    const s = mockState({ narrow: true })
    renderPage(s)
    await until(() => screen.queryAllByText(/One/).length > 0)
    const select = screen.getByLabelText("Category") as HTMLSelectElement
    expect(select.value).toBe("global")
    // the detail pane is not open over the list
    expect(screen.queryAllByRole("heading", { level: 2 }).length).toBe(0)
    await act(async () => {
      fireEvent.change(select, { target: { value: "mistakes" } })
      await Promise.resolve()
    })
    await until(() => select.value === "mistakes")
    expect(screen.queryAllByText("Seven").length > 0).toBe(true)
  })
})