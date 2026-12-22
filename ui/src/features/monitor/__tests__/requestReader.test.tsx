// The request reader (plan Task 4: variant badge split rendering + the reader
// surface): kicker, timing stat strip, the Read/Tools/Request/Response views,
// the fold, the colophon, Copy and the narrow-screen back button. Ports the
// vanilla transcript drawing + test_web_monitor.cjs §3's single-escape rule.
import { cleanup, fireEvent, render, screen } from "@testing-library/react"
import { afterEach, beforeEach, describe, expect, it } from "bun:test"

import { RequestReader, type RequestReaderProps } from "../RequestReader"
import { reqRecord, stubMedia } from "./harness"

const base = {
  emptyHint: true,
  view: "read" as const,
  onView: () => {},
  copyLabel: "Copy",
  onCopy: () => {},
  phone: false,
  open: false,
  onBack: () => {},
  modelBase: "",
}

function renderReader(detail: RequestReaderProps["detail"], props: Partial<RequestReaderProps> = {}) {
  return render(<RequestReader detail={detail} {...base} {...props} />)
}

const longText = "x".repeat(950)

beforeEach(() => stubMedia(false))
afterEach(cleanup)

describe("the kicker", () => {
  it("names the route, the model, the start and the state", () => {
    renderReader(reqRecord("a", { first_token_s: undefined }))
    const kick = document.querySelector(".mon-kick")
    expect(kick?.textContent).toContain("POST /v1/chat/completions#a")
    expect(kick?.textContent).toContain("model-a")
    expect(kick?.querySelector(".state")?.textContent).toBe("completed")
  })

  it("splits the model into variant badges against the engine base", () => {
    renderReader(
      reqRecord("a", { model: "qwen4-35b-uncen-writer:looped" }),
      { modelBase: "qwen4-35b-base" },
    )
    const chips = [...document.querySelectorAll(".mon-chip")].map((c) => c.textContent)
    expect(chips).toEqual(["uncen", "writer", "looped"])
  })

  it("keeps a plain model as text when there is nothing to split", () => {
    renderReader(reqRecord("a", { model: "solo" }), { modelBase: "solo" })
    expect(document.querySelectorAll(".mon-chip")).toHaveLength(0)
    expect(document.querySelector(".mon-kick")?.textContent).toContain("solo")
  })
})

describe("the timing stat strip", () => {
  it("renders every reading with its unit", () => {
    renderReader(reqRecord("a", { first_token_s: 0.4 }))
    const text = document.querySelector(".mon-side")?.textContent ?? ""
    expect(text).toContain("First token")
    expect(text).toContain("400 ms")
    expect(text).toContain("Decode")
    expect(text).toContain("tok/s")
    expect(text).toContain("Wall clock")
    expect(text).toContain("1.25 s")
    expect(text).toContain("Format")
    expect(text).toContain("Request")
  })
})

describe("the view tabs", () => {
  it("offers Read/Tools/Request/Response and reports the switch", () => {
    const seen: (string | undefined)[] = []
    renderReader(reqRecord("a", { tools: [{ name: "search_docs", params: [] }] }), {
      onView: (v) => seen.push(v),
    })
    const tabs = screen.getAllByRole("tab")
    expect(tabs.map((tab) => tab.textContent)).toEqual(["Read", "Tools (1)", "Request", "Response"])
    expect(tabs[0]?.getAttribute("aria-selected")).toBe("true")
    fireEvent.click(tabs[2]!)
    expect(seen).toEqual(["input"])
  })

  it("Copy reports the press", () => {
    let copies = 0
    renderReader(reqRecord("a"), { onCopy: () => (copies += 1), copyLabel: "Copied" })
    fireEvent.click(screen.getByRole("button", { name: "Copied" }))
    expect(copies).toBe(1)
  })
})

describe("the Read view", () => {
  it("renders the conversation turns", () => {
    renderReader(reqRecord("a"))
    const roles = [...document.querySelectorAll(".mon-turn .role")].map((r) => r.textContent)
    expect(roles).toContain("user")
    expect(document.querySelector(".mon-tx")?.textContent).toContain("prompt a")
  })

  it("folds long turns behind Show all and unfolds on click", () => {
    renderReader(
      reqRecord("a", {
        input: JSON.stringify({ messages: [{ role: "user", content: `p ${longText}` }, { role: "user", content: "last" }] }),
      }),
    )
    const more = screen.getByRole("button", { name: /Show all 952 characters/ })
    expect(more.textContent).toContain("952")
    fireEvent.click(more)
    expect(screen.queryByRole("button", { name: /Show all/ })).toBeNull()
  })

  it("reads a cut-short body as unparseable", () => {
    renderReader(reqRecord("a", { input: "{\"messages\": [" }))
    expect(screen.getByText("The request body was cut short, so it can't be read as a conversation; see Request.")).toBeTruthy()
  })

  it("waits for the first token on a live request without output", () => {
    renderReader(reqRecord("a", { state: "generating", output: null, reasoning: null }))
    expect(screen.getByText("Waiting for the first token.")).toBeTruthy()
  })

  it("marks the answer turn of a finished request", () => {
    renderReader(reqRecord("a"))
    const roles = [...document.querySelectorAll(".mon-turn .role")].map((r) => r.textContent)
    expect(roles).toContain("answer")
    expect(document.querySelector(".mon-tx")?.textContent).toContain("answer a")
  })
})

describe("the Tools view (single-escaped labels)", () => {
  it("lists the offered tools without double-escaping", () => {
    renderReader(
      reqRecord("a", {
        tools: [
          {
            name: "search_docs",
            description: "Find <docs> & guides",
            params: [
              { name: "query", type: "string", required: true, description: "a & b" },
              { name: "limit", type: "int", required: false },
            ],
          },
        ],
      }),
      { view: "tools" },
    )
    const body = document.querySelector(".mon-tools")
    expect(body?.textContent).toContain("search_docs")
    expect(body?.textContent).toContain("Find <docs> & guides")
    expect(body?.textContent).toContain("string · required")
    expect(body?.textContent).toContain("int · optional")
    expect(body?.innerHTML).not.toContain("&amp;amp;")
    expect(body?.innerHTML).not.toContain("&amp;lt;")
  })

  it("says so when the request offered no tools", () => {
    renderReader(reqRecord("a", { tools: [] }), { view: "tools" })
    expect(screen.getByText("This request offered no tools.")).toBeTruthy()
  })
})

describe("the Request/Response raw views", () => {
  it("shows the body as it arrived", () => {
    renderReader(reqRecord("a", { input: '{"raw":true}' }), { view: "input" })
    expect(document.querySelector(".mon-raw")?.textContent).toBe('{"raw":true}')
    expect(screen.getByText("The body as it arrived.")).toBeTruthy()
  })

  it("explains streamed replies and formats JSON bodies", () => {
    renderReader(reqRecord("a", { stream: true }), { view: "response" })
    expect(
      screen.getByText("Streamed: the reply went out as events and has no single body. The text is under Read."),
    ).toBeTruthy()
    cleanup()
    renderReader(reqRecord("a", { response: '{"a":1}' }), { view: "response" })
    expect(document.querySelector(".mon-raw")?.textContent).toBe('{\n  "a": 1\n}')
    expect(screen.getByText("The JSON body the server replied with.")).toBeTruthy()
  })

  it("notes a pending written body", () => {
    renderReader(reqRecord("a", { state: "generating" }), { view: "response" })
    expect(screen.getByText("Written when the request finishes.")).toBeTruthy()
  })
})

describe("the colophon and the empty reader", () => {
  it("tells the request's story", () => {
    renderReader(reqRecord("a"))
    expect(document.querySelector(".mon-colo")?.textContent).toContain("Answered in 1.25 s.")
  })

  it("hints on wide screens when rows exist but nothing is picked", () => {
    renderReader(undefined)
    expect(
      screen.getByText("Pick a request to read its prompt, thinking and answer. j and k step through the list."),
    ).toBeTruthy()
  })

  it("stays quiet on narrow screens", () => {
    renderReader(undefined, { emptyHint: false, phone: true })
    expect(document.querySelector(".mon-none")?.textContent).toBe("")
  })

  it("the narrow overlay carries the back button", () => {
    let backs = 0
    renderReader(reqRecord("a"), { phone: true, onBack: () => (backs += 1), open: true })
    const article = document.querySelector(".mon-read")
    expect(article?.className).toContain("open")
    fireEvent.click(screen.getByRole("button", { name: "← Requests" }))
    expect(backs).toBe(1)
  })
})
