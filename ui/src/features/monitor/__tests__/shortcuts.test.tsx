// The shortcut guards (plan Task 4: "j k 1-4 c / Escape active only on this
// tab, never in a field") — the useShortcuts unit guards ported from
// test_web_monitor.cjs §1's guarded-token table, plus the page-level wiring.
import { cleanup, fireEvent, render, screen } from "@testing-library/react"
import { afterEach, beforeEach, describe, expect, it, jest } from "bun:test"

import { useShortcuts, type ShortcutMap } from "@/lib/useShortcuts"

import { flush, jsonResponse, reqRecord, renderMonitor, stubClipboard, stubFetch, stubMedia } from "./harness"

function Spy({ map, when = true }: { map: ShortcutMap; when?: boolean }) {
  useShortcuts(map, when)
  return null
}

const press = (key: string, target?: Element | EventTarget, init?: KeyboardEventInit) =>
  // fireEvent wraps the event in act(): the state updates a raw
  // dispatchEvent schedules never flush under happy-dom.
  fireEvent.keyDown((target as Element | null) ?? document.body, { key, ...init })

beforeEach(() => {
  stubMedia(false)
  stubClipboard()
})
afterEach(cleanup)

describe("useShortcuts guards", () => {
  it("fires on the page, never inside a field", () => {
    let hits = 0
    const map: ShortcutMap = { j: () => (hits += 1) }
    render(
      <div>
        <input data-testid="field" />
        <textarea data-testid="area" />
        <select data-testid="select" />
        <div data-testid="editable" contentEditable />
        <Spy map={map} />
      </div>,
    )
    press("j")
    expect(hits).toBe(1)
    for (const id of ["field", "area", "select", "editable"]) {
      const el = screen.getByTestId(id)
      el.focus()
      press("j", el)
    }
    expect(hits).toBe(1)
  })

  it("stays dead with a modifier held or while inactive", () => {
    let hits = 0
    const map: ShortcutMap = { j: () => (hits += 1) }
    render(
      <div>
        <Spy map={map} when={false} />
        <Spy map={map} />
      </div>,
    )
    press("j", document.body, { ctrlKey: true })
    press("j", document.body, { metaKey: true })
    press("j", document.body, { altKey: true })
    expect(hits).toBe(0)
  })

  it("Escape inside an input blurs the field instead of acting", () => {
    let hits = 0
    render(
      <div>
        <input data-testid="search" />
        <Spy map={{ Escape: () => (hits += 1) }} />
      </div>,
    )
    const input = screen.getByTestId("search")
    const blur = jest.spyOn(input, "blur")
    input.focus()
    press("Escape", input)
    expect(blur).toHaveBeenCalledTimes(1)
    expect(hits).toBe(0)
  })

  it("chrome keeps its keys: header and dialogs guard the page", () => {
    let hits = 0
    render(
      <div>
        <header>
          <button data-testid="topbar" />
        </header>
        <div role="dialog">
          <button data-testid="dialog-btn" />
        </div>
        <Spy map={{ j: () => (hits += 1) }} />
      </div>,
    )
    press("j", screen.getByTestId("topbar"))
    press("j", screen.getByTestId("dialog-btn"))
    expect(hits).toBe(0)
    press("j")
    expect(hits).toBe(1)
  })
})

describe("MonitorPage shortcuts", () => {
  const list = { requests: [reqRecord("r1"), reqRecord("r2")], capacity: 50, in_flight: 0 }

  function mountMonitor() {
    const calls = stubFetch((url) => {
      if (url.startsWith("/api/monitor?id=")) {
        const id = new URL(url, "http://localhost").searchParams.get("id") ?? ""
        return jsonResponse(reqRecord(id))
      }
      if (url === "/api/monitor") return jsonResponse(list)
      if (url === "/metrics") return jsonResponse({ engine: { model: "" } })
      return jsonResponse({ lines: [], next: 0 })
    })
    const monitor = renderMonitor()
    return { calls, monitor }
  }

  it("j/k step the selection; 1-4 switch the reader views", async () => {
    mountMonitor()
    await flush()
    expect(document.querySelector(".mon-kick")?.textContent).toContain("model-r1") // auto-picked
    press("j")
    await flush()
    expect(document.querySelector(".mon-kick")?.textContent).toContain("model-r2")
    press("k")
    await flush()
    expect(document.querySelector(".mon-kick")?.textContent).toContain("model-r1")
    press("ArrowDown")
    await flush()
    expect(document.querySelector(".mon-kick")?.textContent).toContain("model-r2")
    press("2")
    expect(screen.getAllByRole("tab")[1]?.getAttribute("aria-selected")).toBe("true")
    press("4")
    expect(screen.getAllByRole("tab")[3]?.getAttribute("aria-selected")).toBe("true")
  })

  it("c copies the current view's payload; / focuses the search", async () => {
    const { copiedText } = stubClipboard()
    mountMonitor()
    await flush()
    press("c")
    await flush()
    expect(copiedText()).toBe("answer r1")
    press("/")
    expect(document.activeElement?.getAttribute("aria-label")).toBe("Filter requests")
  })

  it("never fires inside the search field", async () => {
    mountMonitor()
    await flush()
    const search = screen.getByLabelText("Filter requests")
    search.focus()
    press("j", search)
    await flush()
    expect(document.querySelector(".mon-kick")?.textContent).toContain("model-r1") // unmoved
  })

  it("Escape closes the narrow overlay; a picked row opens it", async () => {
    stubMedia(true)
    mountMonitor()
    await flush()
    const rows = screen.getAllByRole("option")
    expect(document.querySelector(".mon-read")?.className).not.toContain("open") // no auto-pick on phone
    fireEvent.click(rows[0]!)
    expect(document.querySelector(".mon-read")?.className).toContain("open")
    press("Escape")
    expect(document.querySelector(".mon-read")?.className).not.toContain("open")
  })
})
