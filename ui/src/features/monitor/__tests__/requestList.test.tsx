// The request list's behaviour (plan Task 4: filter logic at the component):
// the All/Active/Errors buttons with their counts, the search box, the row
// shapes (duration, state chips, the two-model naming rule), the footer
// contract and Clear all. Ports serve/tests/test_web_monitor.cjs §4's naming
// rule and the vanilla list drawing.
import { cleanup, fireEvent, render, screen, within } from "@testing-library/react"
import { afterEach, beforeEach, describe, expect, it } from "bun:test"

import { RequestList, type RequestListProps } from "../RequestList"
import { reqRecord, stubMedia } from "./harness"

function renderList(props: Partial<RequestListProps> = {}, records = defaultRecords()) {
  const seen: { query?: string; filter?: string; select?: string; clear?: number } = {}
  const view = render(
    <RequestList
      records={records}
      shown={records.filter(() => true)}
      query=""
      onQuery={(q) => {
        seen.query = q
      }}
      filter="all"
      onFilter={(f) => {
        seen.filter = f
      }}
      selected={null}
      onSelect={(id) => {
        seen.select = id
      }}
      loadedModels={["model-r1"]}
      connecting={false}
      capacity={50}
      inFlight={0}
      searchRef={{ current: null }}
      onClear={() => {
        seen.clear = (seen.clear ?? 0) + 1
      }}
      {...props}
    />,
  )
  return { ...view, seen }
}

function defaultRecords() {
  return [
    reqRecord("r1"),
    reqRecord("r2", { state: "generating" }),
    reqRecord("r3", { state: "error", http_status: 422 }),
  ]
}

beforeEach(() => stubMedia(false))
afterEach(cleanup)

describe("the filter buttons", () => {
  it("carry the All/Active/Errors counts and press state", () => {
    renderList()
    const group = screen.getByRole("group", { name: "Show" })
    const all = within(group).getByRole("button", { name: /All/ })
    const active = within(group).getByRole("button", { name: /Active/ })
    const errors = within(group).getByRole("button", { name: /Errors/ })
    expect(all.textContent).toContain("3")
    expect(active.textContent).toContain("1")
    expect(errors.textContent).toContain("1")
    expect(all.getAttribute("aria-pressed")).toBe("true")
    expect(active.getAttribute("aria-pressed")).toBe("false")
  })

  it("zero counts stay empty and clicking reports the filter", () => {
    const { seen } = renderList({}, [reqRecord("r1")])
    const group = screen.getByRole("group")
    expect(within(group).getByRole("button", { name: /Active/ }).textContent).toBe("Active")
    fireEvent.click(within(group).getByRole("button", { name: /Errors/ }))
    expect(seen.filter).toBe("error")
  })

  it("the search box reports its value", () => {
    const { seen } = renderList()
    const input = screen.getByLabelText("Filter requests")
    fireEvent.change(input, { target: { value: "r2" } })
    expect(seen.query).toBe("r2")
    expect(input.getAttribute("placeholder")).toBe("Filter by id, path or model")
  })
})

describe("the rows", () => {
  it("completed rows show the wall clock; live and error rows show state chips", () => {
    renderList()
    const rows = screen.getAllByRole("option")
    expect(rows).toHaveLength(3)
    expect(rows[0]?.textContent).toContain("1.25 s")
    const generating = rows[1]?.querySelector(".state")
    expect(generating?.getAttribute("data-s")).toBe("generating")
    expect(generating?.textContent).toBe("generating")
    const errored = rows[2]?.querySelector(".state")
    expect(errored?.getAttribute("data-s")).toBe("error")
    expect(errored?.textContent).toBe("422 error")
  })

  it("a row names its model only while two or more models are loaded", () => {
    const records = [reqRecord("r1"), reqRecord("r2", { state: "error", http_status: 422, model: "Other<b>" })]
    const { rerender } = renderList({ loadedModels: ["model-r1"] }, records)
    expect(screen.getAllByRole("option")[0]?.querySelector(".meta")?.textContent).not.toContain("model-r1")
    rerender(
      <RequestList
        records={records}
        shown={records}
        query=""
        onQuery={() => {}}
        filter="all"
        onFilter={() => {}}
        selected={null}
        onSelect={() => {}}
        loadedModels={["model-r1", "Other<b>"]}
        connecting={false}
        capacity={50}
        inFlight={0}
        searchRef={{ current: null }}
        onClear={() => {}}
      />,
    )
    const meta = screen.getAllByRole("option")[0]?.querySelector(".meta")?.textContent ?? ""
    expect(meta).toContain(" · model-r1 · ")
    // The escaped model name test (test_web_monitor.cjs §4): React renders the
    // literal text, never double-escaped entities.
    expect(screen.getAllByRole("option")[1]?.querySelector(".meta")?.textContent).toContain("Other<b>")
  })

  it("error rows carry the HTTP status; rate rows carry tok/s", () => {
    renderList()
    const meta = screen.getAllByRole("option").map((row) => row.querySelector(".meta")?.textContent ?? "")
    expect(meta[0]).toContain("100 tok/s")
    expect(meta[2]).toContain("HTTP 422")
  })

  it("the selected row is aria-selected and clicking reports the id", () => {
    const { seen } = renderList({ selected: "r2" })
    const rows = screen.getAllByRole("option")
    expect(rows[1]?.getAttribute("aria-selected")).toBe("true")
    expect(rows[0]?.getAttribute("aria-selected")).toBe("false")
    fireEvent.click(rows[0]!)
    expect(seen.select).toBe("r1")
  })
})

describe("the footer", () => {
  it("says Connecting before the first answer, then what is kept", () => {
    const { rerender } = renderList({ connecting: true })
    expect(screen.getByText("Connecting")).toBeTruthy()
    rerender(
      <RequestList
        records={defaultRecords()}
        shown={defaultRecords()}
        query=""
        onQuery={() => {}}
        filter="all"
        onFilter={() => {}}
        selected={null}
        onSelect={() => {}}
        loadedModels={["model-r1"]}
        connecting={false}
        capacity={50}
        inFlight={0}
        searchRef={{ current: null }}
        onClear={() => {}}
      />,
    )
    expect(
      screen.getByText("3 of 50 kept in memory until the server restarts"),
    ).toBeTruthy()
  })

  it("appends the in-flight count and shows fetch errors", () => {
    renderList({ inFlight: 2 })
    expect(screen.getByText("3 of 50 kept in memory until the server restarts · 2 in flight")).toBeTruthy()
    cleanup()
    renderList({ error: new Error("This server needs an API key") })
    expect(screen.getByText("This server needs an API key")).toBeTruthy()
  })

  it("carries the shortcut hints and Clear all", () => {
    const { seen } = renderList()
    const keys = screen.getByText(/move/).closest(".mon-keys")
    expect(keys?.textContent).toContain("j")
    expect(keys?.textContent).toContain("k")
    expect(keys?.textContent).toContain("tabs")
    expect(keys?.textContent).toContain("copy")
    expect(keys?.textContent).toContain("find")
    fireEvent.click(screen.getByRole("button", { name: "Clear all" }))
    expect(seen.clear).toBe(1)
  })
})

describe("the empty states", () => {
  it("no requests yet vs no match", () => {
    renderList({}, [])
    expect(screen.getByText("No requests yet. Calls to the API show up here as they happen.")).toBeTruthy()
    cleanup()
    const { rerender } = renderList()
    rerender(
      <RequestList
        records={defaultRecords()}
        shown={[]}
        query="zzz"
        onQuery={() => {}}
        filter="all"
        onFilter={() => {}}
        selected={null}
        onSelect={() => {}}
        loadedModels={["model-r1"]}
        connecting={false}
        capacity={50}
        inFlight={0}
        searchRef={{ current: null }}
        onClear={() => {}}
      />,
    )
    expect(screen.getByText("No request matches.")).toBeTruthy()
  })
})
