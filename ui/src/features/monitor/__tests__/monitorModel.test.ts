// The pure monitor model (plan Task 4 tests: filter logic + the reader's data
// shapes): formatters, token counts, the All/Active/Errors filter, the
// transcript turns, prose segments, colophon, stat rows and copy payloads.
// Ports of serve/web/monitor.js's shaping functions.
import { describe, expect, it } from "bun:test"

import {
  FOLD,
  argsText,
  colophonParts,
  copyableText,
  errorText,
  filterCounts,
  filterRecords,
  fmtClock,
  fmtInt,
  fmtMs,
  fmtSec,
  plainContent,
  proseParts,
  requestCounts,
  statRows,
  toolCallText,
  turnsOf,
  wallclock,
} from "../monitorModel"
import { reqRecord } from "./harness"

describe("formatting (vanilla int/sec/ms/clock/wall)", () => {
  it("keeps the vanilla shapes", () => {
    expect(fmtSec(1.25)).toBe("1.25 s")
    expect(fmtSec(90)).toBe("1 m 30 s")
    expect(fmtSec(65)).toBe("1 m 05 s")
    expect(fmtSec(null)).toBeNull()
    expect(fmtMs(0.85)).toBe("850 ms")
    expect(fmtMs(1.5)).toBe("1.50 s")
    expect(fmtMs(null)).toBeNull()
    expect(fmtInt(1204.6)).toBe("1,205")
    expect(fmtInt(null)).toBeNull()
  })

  it("clocks 24h HH:MM:SS", () => {
    expect(fmtClock(1_700_000_000)).toMatch(/^\d{2}:\d{2}:\d{2}$/)
  })

  it("wallclock prefers the server's number, else now minus the start", () => {
    expect(wallclock(reqRecord("a", { wallclock_s: 2.5 }))).toBe(2.5)
    expect(wallclock(reqRecord("a", { wallclock_s: null, started_at: 100 }), 110)).toBe(10)
  })

  it("FOLD is the vanilla 900 characters", () => {
    expect(FOLD).toBe(900)
  })
})

describe("requestCounts", () => {
  it("reads either API's token names", () => {
    const c = requestCounts(
      reqRecord("a", {
        usage: {
          prompt_tokens: 10,
          input_tokens: 99,
          completion_tokens: 20,
          completion_tokens_details: { reasoning_tokens: 5 },
        },
        timings: { cache_n: 4, predicted_per_second: 88, prompt_ms: 1200 },
      }),
    )
    expect(c.prompt).toBe(10)
    expect(c.cached).toBe(4)
    expect(c.out).toBe(20)
    expect(c.thinking).toBe(5)
    expect(c.rate).toBe(88)
    expect(c.read).toBeCloseTo(1.2)
  })

  it("falls back through the alternate names", () => {
    const c = requestCounts(
      reqRecord("a", {
        usage: { input_tokens: 7, output_tokens: 3, prompt_tokens_details: { cached_tokens: 2 } },
        timings: {},
      }),
    )
    expect(c.prompt).toBe(7)
    expect(c.out).toBe(3)
    expect(c.cached).toBe(2)
    expect(c.rate).toBeNull()
    expect(c.read).toBeNull()
  })
})

describe("filterRecords (the list's All/Active/Errors + search)", () => {
  const records = [
    reqRecord("r1"),
    reqRecord("r2", { state: "generating" }),
    reqRecord("r3", { state: "error", http_status: 422 }),
    reqRecord("r4", { state: "queued" }),
  ]

  it("All keeps everything, Active the live states, Errors the failed ones", () => {
    expect(filterRecords(records, { query: "", filter: "all" })).toHaveLength(4)
    expect(
      filterRecords(records, { query: "", filter: "active" }).map((r) => r.id),
    ).toEqual(["r2", "r4"])
    expect(filterRecords(records, { query: "", filter: "error" }).map((r) => r.id)).toEqual(["r3"])
  })

  it("search matches id, path or model, trimmed and case-insensitive", () => {
    expect(filterRecords(records, { query: " R2 ", filter: "all" }).map((r) => r.id)).toEqual(["r2"])
    expect(filterRecords(records, { query: "model-r3", filter: "all" }).map((r) => r.id)).toEqual(["r3"])
    expect(filterRecords(records, { query: "completions#r4", filter: "all" }).map((r) => r.id)).toEqual(["r4"])
    expect(filterRecords(records, { query: "nothing", filter: "all" })).toHaveLength(0)
  })

  it("search and filter compose", () => {
    expect(filterRecords(records, { query: "r3", filter: "error" })).toHaveLength(1)
    expect(filterRecords(records, { query: "r3", filter: "active" })).toHaveLength(0)
  })

  it("counts feed the filter buttons", () => {
    expect(filterCounts(records)).toEqual({ all: 4, active: 2, error: 1 })
    expect(filterCounts([])).toEqual({ all: 0, active: 0, error: 0 })
  })
})

describe("turnsOf (the transcript model)", () => {
  it("reads a messages conversation and marks the user ask", () => {
    const turns = turnsOf(
      reqRecord("a", {
        input: JSON.stringify({
          system: "be brief",
          messages: [
            { role: "user", content: "hello" },
            { role: "assistant", content: "hi" },
          ],
        }),
      }),
    )
    expect(turns?.map((t) => t.role)).toEqual(["system", "user", "assistant"])
    expect(turns?.[1]).toMatchObject({ asked: true, kind: "text" })
  })

  it("marks tool calls and results as tool turns", () => {
    const turns = turnsOf(
      reqRecord("a", {
        input: JSON.stringify({
          messages: [
            { type: "function_call", name: "search_docs", arguments: '{"q": "x"}' },
            { type: "function_call_output", output: "done" },
            { role: "tool", content: "again" },
            { role: "user", content: "ok", tool_calls: [{ function: { name: "finish", arguments: "{}" } }] },
          ],
        }),
      }),
    )
    expect(turns?.map((t) => [t.role, t.kind])).toEqual([
      ["Tool call", "tool"],
      ["Tool result", "tool"],
      ["Tool result", "tool"],
      ["user", "text"],
      ["Tool call", "tool"],
    ])
    expect(turns?.[0]?.text).toContain("search_docs")
    expect(turns?.[0]?.text).toContain('"q": "x"')
  })

  it("splits Anthropic blocks: text merges, each tool block stands alone", () => {
    const turns = turnsOf(
      reqRecord("a", {
        input: JSON.stringify({
          messages: [
            {
              role: "user",
              content: [
                { type: "text", text: "first" },
                { type: "tool_use", name: "read", input: { f: 1 } },
                { type: "text", text: "second" },
              ],
            },
          ],
        }),
      }),
    )
    expect(turns?.map((t) => t.role)).toEqual(["user", "Tool call", "user"])
    expect(turns?.[0]?.text).toBe("first")
    expect(turns?.[2]?.text).toBe("second")
  })

  it("handles prompt bodies, Responses-style input and cut-short bodies", () => {
    const prompt = turnsOf(reqRecord("a", { input: JSON.stringify({ prompt: "why?" }) }))
    expect(prompt?.[0]).toMatchObject({ role: "prompt", asked: true })
    const responses = turnsOf(reqRecord("a", { input: JSON.stringify({ input: [{ role: "user", content: "x" }] }) }))
    expect(responses?.map((t) => t.role)).toEqual(["user"])
    expect(turnsOf(reqRecord("a", { input: "{\"messages\": [" }))).toBeNull()
  })

  it("drops empty turns", () => {
    const turns = turnsOf(
      reqRecord("a", { input: JSON.stringify({ messages: [{ role: "user", content: "" }, { role: "user", content: "hi" }] }) }),
    )
    expect(turns?.map((t) => t.text)).toEqual(["hi"])
  })
})

describe("proseParts (vanilla prose)", () => {
  it("plain text stays one segment; fences become code", () => {
    expect(proseParts("hello")).toEqual([{ code: false, text: "hello" }])
    const parts = proseParts("before\n```js\nlet x = 1\n```\nafter")
    expect(parts.map((p) => p.code)).toEqual([false, true, false])
    expect(parts[1]?.text).toBe("let x = 1")
    expect(parts[0]?.text).toBe("before")
    expect(parts[2]?.text).toBe("after")
  })
})

describe("plainContent / argsText / toolCallText", () => {
  it("renders block arrays and lays JSON arguments out", () => {
    expect(plainContent("plain")).toBe("plain")
    expect(plainContent([{ type: "text", text: "a" }, { type: "image_url" }])).toBe("a\n\n[image]")
    expect(argsText('{"a":1}')).toBe('{\n  "a": 1\n}')
    expect(argsText("cut-off stream")).toBe("cut-off stream")
    expect(toolCallText("search", '{"q":1}')).toContain("search")
    expect(toolCallText(null, "x")).toBe("tool\nx")
  })
})

describe("colophonParts (the vanilla colophon sentences)", () => {
  it("answers a completed request with its timings, values marked strong", () => {
    const parts = colophonParts(
      reqRecord("a", {
        first_token_s: 0.4,
        wallclock_s: 2,
        usage: { prompt_tokens: 10, completion_tokens: 20 },
        timings: { predicted_per_second: 50, prompt_ms: 300 },
      }),
    )
    const text = parts.map((p) => p.text).join("")
    expect(text).toContain("Answered in 2.00 s.")
    expect(text).toContain("The first token came after 400 ms, 300 ms of it reading the prompt")
    expect(text).toContain("Then 20 tokens at 50 tok/s.")
    expect(text).toContain("Sent as one JSON body, HTTP 200.")
    expect(parts.some((p) => p.strong)).toBe(true)
  })

  it("refused errors and running requests read differently", () => {
    const refused = colophonParts(reqRecord("a", { state: "error", http_status: 500, wallclock_s: 1 }))
      .map((p) => p.text)
      .join("")
    expect(refused).toBe("Refused with HTTP 500 after 1.00 s.")
    const running = colophonParts(reqRecord("a", { state: "generating" }))
      .map((p) => p.text)
      .join("")
    expect(running).toContain("Running for")
    expect(running).not.toContain("Streamed")
  })

  it("names cache tokens and streamed bodies", () => {
    const parts = colophonParts(
      reqRecord("a", {
        first_token_s: 0.2,
        stream: true,
        usage: { prompt_tokens: 10, completion_tokens: 5 },
        timings: { cache_n: 8 },
      }),
    )
    const text = parts.map((p) => p.text).join("")
    expect(text).toContain("with 8 tokens from cache")
    expect(text).toContain("Streamed, HTTP 200.")
  })
})

describe("statRows (the timing stat strip)", () => {
  it("names every reading with its unit and scope", () => {
    const rows = statRows(reqRecord("a", { first_token_s: 0.4, tools: [{ name: "search_docs" }] }))
    const byLabel = new Map(rows.map((r) => [r.label, r]))
    expect(byLabel.get("First token")?.value).toBe("400 ms")
    expect(byLabel.get("Decode")?.value).toBe("100")
    expect(byLabel.get("Decode")?.small).toBe("tok/s")
    expect(byLabel.get("Prompt")?.value).toBe("10")
    expect(byLabel.get("Output")?.value).toBe("20")
    expect(byLabel.get("Wall clock")?.value).toBe("1.25 s")
    expect(byLabel.get("Status")?.value).toBe("200")
    expect(byLabel.get("Format")?.value).toBe("text")
    expect(byLabel.get("Tools")?.value).toBe("1")
    expect(byLabel.get("Tools")?.tip).toBe("search_docs")
    expect(byLabel.get("Request")?.value).toBe("a")
  })

  it("a live request reads pending and its decode runs hot", () => {
    const rows = statRows(reqRecord("a", { state: "generating", http_status: null }))
    const byLabel = new Map(rows.map((r) => [r.label, r]))
    expect(byLabel.get("Status")?.value).toBe("pending")
    expect(byLabel.get("Decode")?.tone).toBe("hot")
  })

  it("an errored request marks its status", () => {
    const rows = statRows(reqRecord("a", { state: "error", http_status: 422 }))
    const byLabel = new Map(rows.map((r) => [r.label, r]))
    expect(byLabel.get("Status")?.value).toBe("422")
    expect(byLabel.get("Status")?.tone).toBe("err")
  })
})

describe("copyableText / errorText", () => {
  it("the copy payload follows the reader's view", () => {
    const d = reqRecord("a", { input: "IN", response: "RE", reasoning: "TH" })
    expect(copyableText(d, "input")).toBe("IN")
    expect(copyableText(d, "response")).toBe("RE")
    expect(copyableText(d, "read")).toBe("answer a")
    expect(copyableText(d, "tools")).toBe("answer a")
    expect(copyableText({ ...d, output: null }, "read")).toBe("TH")
    expect(copyableText({ ...d, output: null, reasoning: null }, "read")).toBe("")
  })

  it("the error turn renders {message} bodies and bare strings", () => {
    expect(errorText(reqRecord("a", { error: { message: "boom" } }))).toBe("boom")
    expect(errorText(reqRecord("a", { error: "boom" }))).toBe("boom")
    expect(errorText(reqRecord("a"))).toBe("")
  })
})
