// The monitor's polling contract (plan Task 4 + Global Constraints: 0.7–2 s
// shown / 10 s hidden, one feed per resource, stale-detail drops) against fake
// clocks — the port of test_web_monitor.cjs §2's pull races plus the cadence
// gate and the tab-badge in-flight count.
import { cleanup, fireEvent, screen } from "@testing-library/react"
import { afterEach, beforeEach, describe, expect, it, jest } from "bun:test"

import { flush, jsonResponse, reqRecord, renderMonitor, stubFetch, stubMedia } from "./harness"

function deferred<T>(): { promise: Promise<T>; resolve: (value: T) => void } {
  let resolve!: (value: T) => void
  const promise = new Promise<T>((res) => {
    resolve = res
  })
  return { promise, resolve }
}

function setVisibility(visible: boolean): void {
  Object.defineProperty(document, "hidden", { value: !visible, configurable: true })
  Object.defineProperty(document, "visibilityState", { value: visible ? "visible" : "hidden", configurable: true })
  fireEvent(document, new Event("visibilitychange"))
}

/** A fetch recorder answering the whole Monitor page (list, detail, metrics, log stream). */
function mountRecorder(answers: {
  list?: () => unknown
  detail?: (id: string) => Response | Promise<Response>
  metrics?: () => unknown
}) {
  const calls: string[] = []
  stubFetch((url) => {
    calls.push(url)
    if (url === "/api/monitor") return jsonResponse(answers.list?.() ?? { requests: [], capacity: 50, in_flight: 0 })
    if (url.startsWith("/api/monitor?id=")) {
      const id = new URL(url, "http://localhost").searchParams.get("id") ?? ""
      return answers.detail?.(id) ?? jsonResponse(reqRecord(id))
    }
    if (url === "/api/monitor/clear") return jsonResponse({ remaining: 0 })
    if (url === "/metrics") return jsonResponse(answers.metrics?.() ?? {})
    return jsonResponse({ lines: [], next: 0 })
  })
  const listCalls = () => calls.filter((u) => u === "/api/monitor").length
  return { calls, listCalls }
}

const idleList = [reqRecord("r1"), reqRecord("r2")]
const liveList = [reqRecord("r1"), reqRecord("r2", { state: "generating" })]

beforeEach(() => {
  jest.useFakeTimers()
  stubMedia(false)
})
afterEach(() => {
  cleanup()
  jest.useRealTimers()
})

describe("cadence (monitor: 0.7–2 s shown / 10 s hidden)", () => {
  it("live requests poll at 700 ms", async () => {
    const rec = mountRecorder({ list: () => ({ requests: liveList, capacity: 50, in_flight: 1 }) })
    renderMonitor()
    await flush()
    const afterMount = rec.listCalls()
    expect(afterMount).toBe(1)
    jest.advanceTimersByTime(699)
    await flush()
    expect(rec.listCalls()).toBe(afterMount)
    jest.advanceTimersByTime(1)
    await flush()
    expect(rec.listCalls()).toBe(afterMount + 1)
  })

  it("idle requests poll at 2 s", async () => {
    const rec = mountRecorder({ list: () => ({ requests: idleList, capacity: 50, in_flight: 0 }) })
    renderMonitor()
    await flush()
    const afterMount = rec.listCalls()
    jest.advanceTimersByTime(1999)
    await flush()
    expect(rec.listCalls()).toBe(afterMount)
    jest.advanceTimersByTime(1)
    await flush()
    expect(rec.listCalls()).toBe(afterMount + 1)
  })

  it("hidden tabs heartbeat at 10 s and refresh at once on return", async () => {
    const rec = mountRecorder({ list: () => ({ requests: idleList, capacity: 50, in_flight: 0 }) })
    renderMonitor()
    await flush()
    const afterMount = rec.listCalls()

    setVisibility(false)
    await flush()
    expect(rec.listCalls()).toBe(afterMount) // the hidden transition keeps the pending timer
    jest.advanceTimersByTime(2000) // it fires, then the loop re-reads the gate: 10 s hidden
    await flush()
    expect(rec.listCalls()).toBe(afterMount + 1)
    jest.advanceTimersByTime(9999)
    await flush()
    expect(rec.listCalls()).toBe(afterMount + 1)
    jest.advanceTimersByTime(1)
    await flush()
    expect(rec.listCalls()).toBe(afterMount + 2)

    setVisibility(true)
    await flush()
    expect(rec.listCalls()).toBe(afterMount + 3) // shown again: the page refreshes at once
  })
})

describe("the tab badge and the feeds", () => {
  it("puts the in-flight count on the monitor tab badge", async () => {
    mountRecorder({ list: () => ({ requests: idleList, capacity: 50, in_flight: 2 }) })
    const { counts } = renderMonitor()
    await flush()
    expect(counts().monitor).toBe(2)
  })

  it("reads the metrics feed once for the engine model and the loaded models", async () => {
    const rec = mountRecorder({ metrics: () => ({ engine: { model: "qwen4-35b-base" }, models: [] }) })
    renderMonitor()
    await flush()
    expect(rec.calls.filter((u) => u === "/metrics")).toHaveLength(1)
  })

  it("auto-picks the newest request on wide screens, never on phones", async () => {
    const rec = mountRecorder({ list: () => ({ requests: idleList, capacity: 50, in_flight: 0 }) })
    renderMonitor()
    await flush()
    expect(rec.calls).toContain("/api/monitor?id=r1")
    expect(document.querySelector(".mon-kick")?.textContent).toContain("model-r1")

    cleanup()
    stubMedia(true)
    const phone = mountRecorder({ list: () => ({ requests: idleList, capacity: 50, in_flight: 0 }) })
    renderMonitor()
    await flush()
    expect(phone.calls.some((u) => u.startsWith("/api/monitor?id="))).toBe(false)
  })
})

describe("the detail feed races (test_web_monitor.cjs §2)", () => {
  it("a stale resolve never clobbers the newer selection", async () => {
    const d1 = deferred<Response>()
    const d2 = deferred<Response>()
    mountRecorder({
      list: () => ({ requests: idleList, capacity: 50, in_flight: 0 }),
      detail: (id) => (id === "r1" ? d1.promise : d2.promise),
    })
    renderMonitor()
    await flush()
    // The auto-pick started pull(r1); one in-flight fetch per resource means
    // r2's pull waits for it. The stale r1 then resolves and is dropped.
    fireEvent.click(screen.getAllByRole("option")[1]!)
    await flush()
    d1.resolve(jsonResponse(reqRecord("r1", { output: "stale r1" })))
    await flush()
    expect(document.querySelector(".mon-kick")).toBeNull() // the stale settle never became the detail
    d2.resolve(jsonResponse(reqRecord("r2", { output: "fresh r2" })))
    await flush()
    expect(document.querySelector(".mon-kick")?.textContent).toContain("model-r2")
    expect(document.querySelector(".mon-tx")?.textContent).toContain("fresh r2")
  })

  it("a failed detail pull clears the selection", async () => {
    mountRecorder({
      list: () => ({ requests: idleList, capacity: 50, in_flight: 0 }),
      detail: (id) =>
        id === "r2"
          ? ({ ok: false, status: 404, json: async () => ({ error: { message: "gone" } }) } as unknown as Response)
          : jsonResponse(reqRecord(id)),
    })
    renderMonitor()
    await flush()
    fireEvent.click(screen.getAllByRole("option")[1]!)
    await flush()
    await flush() // the error clears the selection on the next commit
    expect(screen.getAllByRole("option")[1]?.getAttribute("aria-selected")).toBe("false")
    expect(
      screen.getByText("Pick a request to read its prompt, thinking and answer. j and k step through the list."),
    ).toBeTruthy()
  })

  it("a selection that leaves the list clears", async () => {
    let lists = 0
    mountRecorder({
      list: () => {
        lists += 1
        return { requests: lists === 1 ? [reqRecord("r1")] : [reqRecord("r2")], capacity: 50, in_flight: 0 }
      },
    })
    renderMonitor()
    await flush()
    expect(document.querySelector(".mon-kick")?.textContent).toContain("model-r1")
    jest.advanceTimersByTime(2000) // idle cadence: r1 leaves the kept list
    await flush()
    expect(screen.getAllByRole("option")[0]?.getAttribute("data-id")).toBe("r2")
    expect(document.querySelector(".mon-page")).toBeNull()
  })
})

describe("clear all", () => {
  it("posts the clear and refetches the list", async () => {
    const rec = mountRecorder({ list: () => ({ requests: idleList, capacity: 50, in_flight: 0 }) })
    renderMonitor()
    await flush()
    fireEvent.click(screen.getByRole("button", { name: "Clear all" }))
    await flush()
    expect(rec.calls).toContain("/api/monitor/clear")
    expect(rec.listCalls()).toBeGreaterThanOrEqual(2)
  })
})
