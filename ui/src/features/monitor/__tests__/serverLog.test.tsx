// The server log column: the SSE stream port of app.js's connectLogs —
// frames render as rows with WARN/ERR word labels, resume past `after`,
// instance resets clear the list, dropped-buffer notes, the 2 s retry, the
// 401 locked state and the hidden-tab pause.
import { cleanup, render, screen } from "@testing-library/react"
import { afterEach, beforeEach, describe, expect, it, jest } from "bun:test"

import { ServerLog } from "../ServerLog"
import { flush, jsonResponse, sseOpen, sseResponse, stubFetch, stubMedia } from "./harness"

const frame = (obj: unknown): string => `data: ${JSON.stringify(obj)}\n\n`

beforeEach(() => {
  stubMedia(false)
  jest.useFakeTimers()
})
afterEach(() => {
  cleanup()
  jest.useRealTimers()
})

describe("the log stream", () => {
  it("renders lines with times; warn and err rows carry their word labels", async () => {
    stubFetch(() =>
      sseOpen([
        frame({
          lines: [
            { id: 1, t: 1_700_000_000, src: "srv", msg: "hello" },
            { id: 2, t: 1_700_000_001, lvl: "warn", msg: "careful" },
            { id: 3, t: 1_700_000_002, lvl: "err", msg: "broke" },
          ],
          next: 3,
          instance_id: "i1",
        }),
      ]),
    )
    render(<ServerLog />)
    await flush()
    const entries = [...document.querySelectorAll(".log-entry")]
    expect(entries).toHaveLength(3)
    expect(entries[0]?.textContent).toContain("hello")
    expect(entries[1]?.getAttribute("data-level")).toBe("warn")
    expect(entries[1]?.querySelector("span")?.textContent).toContain("careful")
    expect(entries[2]?.getAttribute("data-level")).toBe("err")
    expect(entries[2]?.querySelector("time")?.textContent).toMatch(/^\d{2}:\d{2}:\d{2}$/)
    expect(screen.getByText("Live")).toBeTruthy()
  })

  it("stands in for the empty buffer", async () => {
    stubFetch(() => sseResponse([]))
    render(<ServerLog />)
    await flush()
    expect(screen.getByText("No log lines yet.")).toBeTruthy()
  })

  it("resumes past the newest line id on reconnect", async () => {
    let connects = 0
    const calls = stubFetch((url) => {
      connects += 1
      return connects === 1
        ? sseResponse([frame({ lines: [{ id: 5, t: 1_700_000_000, msg: "one" }], next: 5, instance_id: "i1" })])
        : sseResponse([])
    })
    render(<ServerLog />)
    await flush()
    jest.advanceTimersByTime(2000) // the connection closed: the vanilla retry
    await flush()
    expect(calls.length).toBe(2)
    expect(calls[1]?.url).toContain("after=5")
    expect(calls[1]?.url).toContain("instance=i1")
  })

  it("an instance change clears the list and says the server restarted", async () => {
    let connects = 0
    stubFetch(() => {
      connects += 1
      return connects === 1
        ? sseResponse([frame({ lines: [{ id: 1, t: 1_700_000_000, msg: "before" }], next: 1, instance_id: "i1" })])
        : sseResponse([frame({ next: 1, instance_id: "i2" })])
    })
    render(<ServerLog />)
    await flush()
    expect(document.querySelectorAll(".log-entry")).toHaveLength(1)
    jest.advanceTimersByTime(2000) // the connection closed: the vanilla retry resumes past `after`
    await flush()
    expect(document.querySelectorAll(".log-entry")).toHaveLength(0)
    expect(screen.getByText("The server restarted.")).toBeTruthy()
  })

  it("notes a dropped buffer", async () => {
    stubFetch(() => sseResponse([frame({ dropped: true, lines: [], next: 9, instance_id: "i1" })]))
    render(<ServerLog />)
    await flush()
    const warn = document.querySelector('.log-entry[data-level="warn"]')
    expect(warn?.textContent).toContain("Some log lines were dropped from the server buffer.")
  })

  it("401 locks, a closed stream retries", async () => {
    stubFetch(() => ({ ok: false, status: 401, json: async () => ({ error: { message: "key" } }) }) as unknown as Response)
    render(<ServerLog />)
    await flush()
    expect(screen.getByText("API key required")).toBeTruthy()

    cleanup()
    const calls = stubFetch(() => sseResponse([]))
    render(<ServerLog />)
    await flush()
    expect(screen.getByText("Disconnected; retrying")).toBeTruthy()
    jest.advanceTimersByTime(1999)
    await flush()
    expect(calls.length).toBe(1)
    jest.advanceTimersByTime(1)
    await flush()
    expect(calls.length).toBe(2)
  })
})
