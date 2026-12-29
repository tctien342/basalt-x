/**
 * The state stream (plan Task 8): the vanilla stream() contract — one SSE
 * connection, Bearer key in headers, 401 → locked, failure → offline + 2 s
 * retry, pagehide/pageshow — plus the visibility rule and the shell's
 * dedupe: ONE connection for the whole shell, no leaks on tab switches or
 * StrictMode remounts (the invariants: at most one active reader, one retry
 * timer; a superseded reader never reports or re-arms).
 */
import { act, cleanup } from "@testing-library/react"
import { afterEach, beforeEach, describe, expect, it, jest } from "bun:test"

import type { Metrics } from "@/api/types"
import { createFrameParser, createStateStream, type StreamStatus } from "@/lib/stateStream"

/* ---- helpers ---- */

function sseResponse(frames: string[], keepOpen = false): Response {
  const enc = new TextEncoder()
  const stream = new ReadableStream<Uint8Array>({
    start(controller) {
      for (const f of frames) controller.enqueue(enc.encode(f))
      if (!keepOpen) controller.close()
    },
  })
  return new Response(stream, { status: 200, headers: { "Content-Type": "text/event-stream" } })
}

const frameEvent = (over: Record<string, unknown> = {}): string =>
  `event: state\ndata: ${JSON.stringify({ engine: { model: "m" }, live: { state: "idle" }, requests: [], best: {}, models: [], ...over })}\n\n`

interface Call {
  url: string
  signal: AbortSignal
  headers: Headers
}

function trackingFetch(impl: (call: Call, n: number) => Response | Promise<Response>): {
  calls: Call[]
  fetchImpl: typeof globalThis.fetch
} {
  const calls: Call[] = []
  const fetchImpl = ((input: string | URL | Request, init?: RequestInit) => {
    const call: Call = {
      url: String(input),
      signal: init?.signal as AbortSignal,
      headers: new Headers((init?.headers ?? {}) as HeadersInit),
    }
    calls.push(call)
    return impl(call, calls.length - 1)
  }) as unknown as typeof globalThis.fetch
  return { calls, fetchImpl }
}

const flush = async (): Promise<void> => {
  await act(async () => {
    for (let i = 0; i < 6; i++) await Promise.resolve()
  })
}

function setHidden(hidden: boolean): void {
  Object.defineProperty(document, "hidden", { value: hidden, configurable: true })
  Object.defineProperty(document, "visibilityState", { value: hidden ? "hidden" : "visible", configurable: true })
  act(() => {
    document.dispatchEvent(new Event("visibilitychange"))
  })
}

/* ---- the frame parser ---- */

describe("createFrameParser", () => {
  it("parses frames split across chunks", () => {
    const got: Metrics[] = []
    const parse = createFrameParser((f) => got.push(f))
    parse('event: state\ndata: {"a":1}\n\nevent: stat')
    parse('e\ndata: {"b":2}\n\n')
    expect(got).toEqual([{ a: 1 }, { b: 2 }] as unknown as Metrics[])
  })

  it("ignores comment-only and empty blocks, joins multi-line data", () => {
    const got: Metrics[] = []
    const parse = createFrameParser((f) => got.push(f))
    parse(": keep-alive\n\nevent: state\ndata: {\"a\":\ndata: 1}\n\n")
    expect(got).toEqual([{ a: 1 }] as unknown as Metrics[])
  })
})

/* ---- the controller ---- */

describe("createStateStream", () => {
  beforeEach(() => {
    jest.useFakeTimers()
    setHidden(false)
  })
  afterEach(() => {
    cleanup()
    jest.useRealTimers()
  })

  it("passes on the newest of many readings that come together", async () => {
    const got: string[] = []
    const { fetchImpl } = trackingFetch(() => sseResponse([frameEvent({ n: 0 }), ...Array.from({ length: 50 }, (_, i) => frameEvent({ n: i + 1 }))], true))
    const s = createStateStream({ url: "/s", getKey: () => "", fetchImpl, onState: (f) => got.push(String((f as unknown as { n: number }).n)), onStatus: () => {} })
    void s.open()
    await flush()
    for (let i = 0; i < 60; i++) await Promise.resolve()
    jest.advanceTimersByTime(250)
    await flush()
    expect([got[0], got.at(-1), got.length]).toEqual(["0", "50", 2])
    s.close()
  })

  it("delivers frames and reports live", async () => {
    const statuses: StreamStatus[] = []
    const frames: Metrics[] = []
    const { fetchImpl } = trackingFetch(() => sseResponse([frameEvent(), frameEvent({ started: 2 })], true))
    const stream = createStateStream({
      url: "/api/state/stream",
      getKey: () => "k1",
      fetchImpl,
      onStatus: (s) => statuses.push(s),
      onState: (f) => frames.push(f),
    })
    void stream.open() // keep-open: open() settles only when the stream ends
    await flush()
    jest.advanceTimersByTime(200)     // the second came at once: it waits its turn
    expect(frames).toHaveLength(2)
    expect(frames[1]).toMatchObject({ started: 2 })
    expect(statuses[0]).toBe("connecting")
    expect(statuses[statuses.length - 1]).toBe("live")
    stream.close()
  })

  it("puts the key in the headers, never in the URL", async () => {
    const seen: Headers[] = []
    const { fetchImpl } = trackingFetch((call) => {
      seen.push(call.headers)
      return sseResponse([], true)
    })
    const stream = createStateStream({
      url: "/api/state/stream",
      getKey: () => "secret",
      fetchImpl,
      onStatus: () => {},
      onState: () => {},
    })
    void stream.open()
    await flush()
    expect(seen[0].get("Authorization")).toBe("Bearer secret")
    stream.close()
  })

  it("401 locks without retrying", async () => {
    let calls = 0
    const statuses: StreamStatus[] = []
    const { fetchImpl } = trackingFetch(() => {
      calls += 1
      return new Response(null, { status: 401 })
    })
    const stream = createStateStream({
      url: "/api/state/stream",
      getKey: () => "",
      fetchImpl,
      onStatus: (s) => statuses.push(s),
      onState: () => {},
    })
    await act(async () => {
      await stream.open()
    })
    await flush()
    jest.advanceTimersByTime(5000)
    await flush()
    expect(calls).toBe(1)
    expect(statuses).toEqual(["connecting", "locked"])
    stream.close()
  })

  it("retries a failed connection every 2 s and recovers", async () => {
    let calls = 0
    const statuses: StreamStatus[] = []
    const { fetchImpl } = trackingFetch(() => {
      calls += 1
      return calls === 1 ? Promise.reject(new Error("boom")) : sseResponse([frameEvent()], true)
    })
    const stream = createStateStream({
      url: "/api/state/stream",
      getKey: () => "",
      fetchImpl,
      onStatus: (s) => statuses.push(s),
      onState: () => {},
    })
    await act(async () => {
      await stream.open()
    })
    await flush()
    expect(calls).toBe(1)
    expect(statuses).toContain("offline")
    jest.advanceTimersByTime(1999)
    await flush()
    expect(calls).toBe(1) // the retry is due at 2000 ms, not before
    jest.advanceTimersByTime(1)
    await flush()
    expect(calls).toBe(2)
    expect(statuses[statuses.length - 1]).toBe("live")
    stream.close()
  })

  it("a hidden tab pauses: no retry fires; showing resumes", async () => {
    let calls = 0
    const { fetchImpl } = trackingFetch(() => {
      calls += 1
      return calls === 1 ? Promise.reject(new Error("boom")) : sseResponse([frameEvent()], true)
    })
    const stream = createStateStream({
      url: "/api/state/stream",
      getKey: () => "",
      fetchImpl,
      onStatus: () => {},
      onState: () => {},
    })
    await act(async () => {
      await stream.open()
    })
    await flush()
    setHidden(true) // pause: the pending retry is cancelled
    act(() => {
      jest.advanceTimersByTime(5000)
    })
    await flush()
    expect(calls).toBe(1)
    setHidden(false)
    await flush()
    expect(calls).toBe(2) // showing resumes at once
    stream.close()
  })

  it("pagehide parks it; pageshow reconnects", async () => {
    let calls = 0
    const { fetchImpl } = trackingFetch(() => {
      calls += 1
      return sseResponse([frameEvent()], true)
    })
    const stream = createStateStream({
      url: "/api/state/stream",
      getKey: () => "",
      fetchImpl,
      onStatus: () => {},
      onState: () => {},
    })
    void stream.open()
    await flush()
    expect(calls).toBe(1)
    act(() => {
      window.dispatchEvent(new Event("pagehide"))
    })
    act(() => {
      window.dispatchEvent(new Event("pageshow"))
    })
    await flush()
    expect(calls).toBe(2)
    stream.close()
  })

  it("stop() kills the retry; open() resumes", async () => {
    let calls = 0
    const { fetchImpl } = trackingFetch(() => {
      calls += 1
      return calls <= 1 ? Promise.reject(new Error("boom")) : sseResponse([frameEvent()], true)
    })
    const stream = createStateStream({
      url: "/api/state/stream",
      getKey: () => "",
      fetchImpl,
      onStatus: () => {},
      onState: () => {},
    })
    await act(async () => {
      await stream.open()
    })
    await flush()
    stream.stop()
    act(() => {
      jest.advanceTimersByTime(5000)
    })
    await flush()
    expect(calls).toBe(1)
    void stream.open()
    await flush()
    expect(calls).toBe(2)
    stream.close()
  })

  it("a superseded reader never reports offline or arms a retry", async () => {
    // The first connection stays open; reopen() supersedes it. Neither
    // generation may surface an offline after the takeover.
    const statuses: StreamStatus[] = []
    let calls = 0
    const { fetchImpl } = trackingFetch(() => {
      calls += 1
      return sseResponse([frameEvent()], true)
    })
    const stream = createStateStream({
      url: "/api/state/stream",
      getKey: () => "",
      fetchImpl,
      retryMs: 2000,
      onStatus: (s) => statuses.push(s),
      onState: () => {},
    })
    void stream.open()
    await flush()
    void stream.open() // supersede the first connection
    await flush()
    expect(calls).toBe(2)
    expect(statuses).not.toContain("offline")
    stream.close()
  })
})

/* ---- engineOf: the LiveStatus word from the same snapshot ---- */
