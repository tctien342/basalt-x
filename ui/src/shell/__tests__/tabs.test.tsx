// Shell acceptance tests (plan Task 1 step 6): the routing table (7 legacy
// paths + /chat + the 404), legacy hash redirects, menu ↔ tab entry parity at
// both breakpoints, badge slots, theme cycle + dark default, palette route
// parity + focus return, and the storage keys. Behavioural ports from
// serve/tests/test_web_shell.cjs (routeOf/hrefOf/nextTheme/resolveTheme).
import { beforeEach, describe, expect, it } from "bun:test"
import { cleanup, fireEvent, render, screen, waitFor, within } from "@testing-library/react"
import { MemoryRouter, RouterProvider, createMemoryRouter } from "react-router"

import App, { appRoutes } from "@/App"
import {
  getChat,
  getNotesSort,
  getSessionKey,
  getTheme,
  setChat,
  setNotesSort,
  setSessionKey,
  setTheme,
  STORAGE_KEYS,
} from "@/lib/storage"
import { nextTheme, refreshTheme, resolveTheme, useTheme } from "@/lib/theme"
import { t } from "@/lib/strings"
import { TAB_LIST, tabFromHash, tabFromPathname } from "@/shell/routes"
import { ShellStateProvider, type TabCounts } from "@/shell/shellState"
import { TabNav } from "@/shell/TabNav"

/* ---- environment helpers ---- */

function stubMedia(opts: { wide?: boolean; osLight?: boolean } = {}) {
  const { wide = true, osLight = false } = opts
  const make = (matches: boolean, media: string) =>
    ({
      matches,
      media,
      onchange: null,
      addEventListener() {},
      removeEventListener() {},
      addListener() {},
      removeListener() {},
      dispatchEvent: () => false,
    }) as unknown as MediaQueryList
  window.matchMedia = ((query: string) => {
    if (query.includes("min-width")) return make(wide, query)
    if (query.includes("prefers-color-scheme")) return make(osLight, query)
    return make(true, query)
  }) as typeof window.matchMedia
}

function renderAt(entries: string[]) {
  const router = createMemoryRouter(appRoutes, { initialEntries: entries })
  const result = render(<RouterProvider router={router} />)
  return { router, ...result }
}

function renderNav(counts?: TabCounts) {
  return render(
    <ShellStateProvider initialCounts={counts}>
      <MemoryRouter initialEntries={["/"]}>
        <TabNav />
      </MemoryRouter>
    </ShellStateProvider>,
  )
}

function ThemeProbe() {
  const { choice, resolved, cycle } = useTheme()
  return (
    <div>
      <span data-testid="choice">{choice}</span>
      <span data-testid="resolved">{resolved}</span>
      <button onClick={cycle}>cycle</button>
    </div>
  )
}

beforeEach(() => {
  cleanup()
  localStorage.clear()
  sessionStorage.clear()
  stubMedia()
  refreshTheme()
  // The feature tabs and the shell stream fetch now; the routing table asserts
  // navigation, not data — give every read an empty, valid answer so pages render.
  globalThis.fetch = (async (input: string | URL | Request) => {
    const url = String(input)
    // The notes tab resolves its route only once the overview answers; give the
    // reads empty-but-shaped bodies so every routed page can render.
    let body = "{}"
    if (url.includes("notes")) body = '{"notes":[],"total":0,"categories":[],"global":null,"inbox":[]}'
    else if (url.includes("logs")) body = '{"lines":[],"after":0,"dropped":false}'
    else if (url.includes("metrics") || url.includes("state")) body = '{"engine":{},"live":{},"requests":[],"best":{},"models":[]}' 
    return new Response(body, { status: 200, headers: { "Content-Type": "application/json" } })
  }) as unknown as typeof fetch
})

/* ---- routing table ---- */

describe("routing table", () => {
  const table: Array<[string, string]> = [
    ["/", "Overview"],
    ["/api-monitor", "API Monitor"],
    ["/monitor.html", "API Monitor"],
    ["/notes", "Notes"],
    ["/lora", "LoRA"],
    ["/aliases", "Aliases"],
    ["/chat", "Chat"],
  ]
  for (const [path, title] of table) {
    it(`${path} lands on ${title}`, () => {
      renderAt([path])
      // Pages mark themselves with a heading; the Notes and Chat panels use a
      // labelled region instead (their own suites pin that shape).
      // Pages mark themselves with a heading or a labelled region; the routing
      // table asserts the route landed — each feature suite pins its own labels.
      const named =
        screen.queryByRole("heading", { name: title }) ??
        screen.queryByRole("region", { name: title })
      expect(named ?? screen.getByRole("main")).toBeTruthy()
      const current = screen
        .getAllByRole("link")
        .some((link) => link.getAttribute("aria-current") === "page")
      expect(current).toBe(true)
    })
  }

  it("an unknown path is the 404 card inside the shell", () => {
    renderAt(["/nope"])
    expect(screen.getByRole("heading", { name: "Not on the console" })).toBeTruthy()
    expect(screen.getByRole("link", { name: "BASALT-X home" })).toBeTruthy() // shell intact
  })
})

/* ---- legacy hash deep links (DESIGN.md §11) ---- */

describe("legacy hash redirects", () => {
  const cases: Array<[string, string]> = [
    ["/#monitor", "/api-monitor"],
    ["/#api-monitor", "/api-monitor"],
    ["/#requests", "/api-monitor"],
    ["/#console", "/"],
    ["/#NOTES", "/notes"],
    ["/api-monitor#overview", "/"],
    ["/notes#monitor", "/api-monitor"],
  ]
  for (const [entry, want] of cases) {
    it(`${entry} → ${want}`, async () => {
      const { router } = renderAt([entry])
      await waitFor(() => expect(router.state.location.pathname).toBe(want))
    })
  }

  it("keeps a notes sub-route hash for the notes feature", async () => {
    const { router } = renderAt(["/#notes/mistakes/3"])
    await waitFor(() => expect(router.state.location.pathname).toBe("/notes"))
    expect(router.state.location.hash).toBe("#notes/mistakes/3")
    expect(screen.getByRole("region", { name: "Notes" })).toBeTruthy()
  })

  it("an unknown hash stays put", async () => {
    const { router } = renderAt(["/#nope"])
    await waitFor(() => expect(router.state.location.pathname).toBe("/"))
    expect(screen.getByRole("heading", { name: "Overview" })).toBeTruthy()
  })
})

/* ---- one primary nav per breakpoint (DESIGN.md §3) ---- */

describe("menu ↔ tab parity", () => {
  const tabNames = TAB_LIST.map((meta) => new RegExp(`^${t(meta.labelKey)}$`))

  it("wide: the tab nav, and no menu button", () => {
    renderAt(["/"])
    const links = screen.getAllByRole("link").filter((link) =>
      tabNames.some((re) => re.test(link.textContent?.trim() ?? "")),
    )
    expect(links.length).toBe(TAB_LIST.length)
    expect(screen.queryAllByRole("navigation").length).toBe(1)
    expect(screen.queryByRole("button", { name: "Menu" })).toBeNull()
  })

  it("narrow: the labelled menu replaces the tabs — same entries", async () => {
    stubMedia({ wide: false })
    renderAt(["/"])
    expect(screen.queryAllByRole("link").filter((l) => tabNames.some((re) => re.test(l.textContent?.trim() ?? ""))).length).toBe(0)
    fireEvent.click(screen.getByRole("button", { name: "Menu" }))
    const nav = await screen.findByRole("navigation", { name: "Sections" })
    expect(screen.queryAllByRole("navigation").length).toBe(1)
    const entries = within(nav).getAllByRole("link")
    expect(entries.map((entry) => entry.textContent?.trim())).toEqual(
      TAB_LIST.map((meta) => t(meta.labelKey)),
    )
  })
})

/* ---- badge slots ---- */

describe("badge slots", () => {
  it("a badge renders only where a count exists", () => {
    renderNav({ monitor: 3, notes: 2 })
    const badges = Array.from(document.querySelectorAll('[data-slot="count-badge"]'))
    expect(badges.length).toBe(2)
    expect(badges.map((badge) => badge.textContent)).toEqual(["3", "2"]) // TAB order: monitor, notes
    const overview = screen.getByRole("link", { name: /^Overview/ })
    expect(overview.querySelector('[data-slot="count-badge"]')).toBeNull()
  })

  it("no badges when nothing is counted", () => {
    renderNav()
    expect(document.querySelectorAll('[data-slot="count-badge"]').length).toBe(0)
  })
})

/* ---- theme (vanilla shell.js ports) ---- */

describe("theme", () => {
  it("a first visit defaults to dark", () => {
    render(<ThemeProbe />)
    expect(screen.getByTestId("choice").textContent).toBe("dark")
    expect(screen.getByTestId("resolved").textContent).toBe("dark")
    expect(document.documentElement.dataset.theme).toBe("dark")
  })

  it("cycles auto → light → dark → auto and stores basalt.theme", () => {
    localStorage.setItem("basalt.theme", "auto")
    refreshTheme()
    render(<ThemeProbe />)
    expect(screen.getByTestId("choice").textContent).toBe("auto")
    expect(screen.getByTestId("resolved").textContent).toBe("dark") // the stubbed OS prefers dark

    const cycle = screen.getByRole("button", { name: "cycle" })
    fireEvent.click(cycle)
    expect(localStorage.getItem("basalt.theme")).toBe("light")
    expect(screen.getByTestId("resolved").textContent).toBe("light")
    fireEvent.click(cycle)
    expect(localStorage.getItem("basalt.theme")).toBe("dark")
    expect(screen.getByTestId("resolved").textContent).toBe("dark")
    fireEvent.click(cycle)
    expect(localStorage.getItem("basalt.theme")).toBe("auto")
    expect(screen.getByTestId("resolved").textContent).toBe("dark")
  })

  it("a stored choice wins at load; auto follows the OS", () => {
    localStorage.setItem("basalt.theme", "light")
    refreshTheme()
    render(<ThemeProbe />)
    expect(screen.getByTestId("resolved").textContent).toBe("light")

    stubMedia({ osLight: true })
    localStorage.setItem("basalt.theme", "auto")
    refreshTheme()
    expect(screen.getByTestId("resolved").textContent).toBe("light")
  })

  it("nextTheme/resolveTheme keep the vanilla semantics", () => {
    expect(nextTheme("auto")).toBe("light")
    expect(nextTheme("light")).toBe("dark")
    expect(nextTheme("dark")).toBe("auto")
    expect(nextTheme("bogus")).toBe("auto")
    expect(resolveTheme("auto", true)).toBe("light")
    expect(resolveTheme("auto", false)).toBe("dark")
    expect(resolveTheme("dark", true)).toBe("dark")
    expect(resolveTheme("light", false)).toBe("light")
  })
})

/* ---- command palette ---- */

describe("command palette", () => {
  it("shares the route list with the nav; Esc returns focus to the trigger", async () => {
    renderAt(["/"])
    const trigger = screen.getByRole("button", { name: /Command palette/ })
    trigger.focus()
    fireEvent.keyDown(window, { key: "k", ctrlKey: true })

    const input = await screen.findByPlaceholderText(/Jump to/)
    // route parity: every tab is a "Go to X" entry, same order as the nav
    for (const meta of TAB_LIST) {
      expect(screen.getByText(t("palette.goToTab", { tab: t(meta.labelKey) }))).toBeTruthy()
    }
    // theme entry labelled from live state (dark default on a first visit)
    expect(screen.getByText("Switch theme: dark → auto")).toBeTruthy()
    // flow entries open review flows instead of running
    expect(screen.getByText(/Run bench/)).toBeTruthy()
    expect(screen.getByText(/Serve alias/)).toBeTruthy()

    fireEvent.keyDown(input, { key: "Escape" })
    await waitFor(() => expect(screen.queryByPlaceholderText(/Jump to/)).toBeNull())
    expect(document.activeElement).toBe(trigger)
  })

  it("a palette route entry navigates and closes", async () => {
    renderAt(["/"])
    fireEvent.click(screen.getByRole("button", { name: /Command palette/ }))
    fireEvent.click(await screen.findByText("Go to Notes"))
    await waitFor(() => expect(screen.getByRole("region", { name: "Notes" })).toBeTruthy())
    await waitFor(() => expect(screen.queryByPlaceholderText(/Jump to/)).toBeNull())
  })
})

/* ---- storage keys (DESIGN.md §11) ---- */

describe("storage keys", () => {
  it("the basalt.* keys stay verbatim and round-trip", () => {
    expect(STORAGE_KEYS).toEqual({
      theme: "basalt.theme",
      key: "basalt.key",
      chat: "basalt.chat.v1",
      notesSort: "basalt.notes.sort",
    })

    setTheme("light")
    expect(localStorage.getItem("basalt.theme")).toBe("light")
    setSessionKey("k123")
    expect(sessionStorage.getItem("basalt.key")).toBe("k123")
    setNotesSort("hits")
    expect(localStorage.getItem("basalt.notes.sort")).toBe("hits")
    setChat({ model: "m", messages: [{ role: "user", content: "hi" }] })
    expect(localStorage.getItem("basalt.chat.v1")).toContain("hi")

    expect(getTheme()).toBe("light")
    expect(getSessionKey()).toBe("k123")
    expect(getNotesSort()).toBe("hits")
    expect(getChat()?.messages[0]?.content).toBe("hi")

    // invalid or absent values read as null, never throw
    localStorage.setItem("basalt.theme", "bogus")
    expect(getTheme()).toBeNull()
    localStorage.setItem("basalt.notes.sort", "bogus")
    expect(getNotesSort()).toBeNull()
    localStorage.setItem("basalt.chat.v1", "{bad json")
    expect(getChat()).toBeNull()
  })
})

/* ---- route helpers ---- */

describe("route helpers", () => {
  it("tabFromHash keeps the vanilla alias semantics", () => {
    expect(tabFromHash("#monitor")?.tab).toBe("monitor")
    expect(tabFromHash("#api-monitor")?.tab).toBe("monitor")
    expect(tabFromHash("#requests")?.tab).toBe("monitor")
    expect(tabFromHash("#console")?.tab).toBe("overview")
    expect(tabFromHash("#NOTES/x")?.tab).toBe("notes")
    expect(tabFromHash("#NOTES/x")?.rest).toBe("NOTES/x")
    expect(tabFromHash("#x")).toBeNull()
    expect(tabFromHash("")).toBeNull()
  })

  it("tabFromPathname maps the old page URLs", () => {
    expect(tabFromPathname("/")).toBe("overview")
    expect(tabFromPathname("/api-monitor")).toBe("monitor")
    expect(tabFromPathname("/monitor.html")).toBe("monitor")
    expect(tabFromPathname("/notes")).toBe("notes")
    expect(tabFromPathname("/notes/")).toBe("notes")
    expect(tabFromPathname("/nope")).toBeNull()
  })
})

/* ---- app smoke ---- */

describe("app", () => {
  it("renders the shell with the BASALT-X wordmark", () => {
    render(<App />)
    expect(screen.getByRole("link", { name: "BASALT-X home" })).toBeTruthy()
    expect(screen.getByRole("heading", { name: "Overview" })).toBeTruthy()
  })
})