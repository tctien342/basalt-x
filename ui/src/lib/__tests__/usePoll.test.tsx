/**
 * usePoll against fake clocks, slow responses and StrictMode (plan Task 2:
 * "no overlapping fetches, no stale overwrite after selection change, no
 * doubled poll after StrictMode remount"), plus the exact cadence contract of
 * the Global Constraints polling rule.
 */
import { act, cleanup, render } from "@testing-library/react"
import { StrictMode } from "react"
import { afterEach, beforeEach, describe, expect, it, jest } from "bun:test"

import { ApiError } from "@/api/client"
import { BEAT_MS, DEFAULT_INTERVAL_MS, usePoll, type UsePollOptions } from "@/lib/usePoll"

interface Captured {
  data: unknown
  error: unknown
  stale: boolean
  refresh: () => void
}

function Probe({
  resource,
  fetcher,
  options,
  capture,
}: {
  resource: string
  fetcher: () => Promise<unknown>
  options?: UsePollOptions
  capture: (state: Captured) => void
}) {
  const state = usePoll(resource, fetcher, options)
  capture({ data: state.data, error: state.error, stale: state.stale, refresh: state.refresh })
  return <span>{String(state.data ?? "")}</span>
}

function deferred<T>(): { promise: Promise<T>; resolve: (value: T) => void } {
  let resolve!: (value: T) => void
  const promise = new Promise<T>((res) => {
    resolve = res
  })
  return { promise, resolve }
}

/** Drain the microtask queue so settles land and React re-renders. */
const flush = async () => {
  await act(async () => {
    await Promise.resolve()
    await Promise.resolve()
    await Promise.resolve()
  })
}

function setVisibility(next: boolean) {
  Object.defineProperty(document, "hidden", { value: !next, configurable: true })
  Object.defineProperty(document, "visibilityState", { value: next ? "visible" : "hidden", configurable: true })
  act(() => {
    document.dispatchEvent(new Event("visibilitychange"))
  })
}

let seq = 0
const resource = (name: string) => `poll-${name}-${(seq += 1)}`

beforeEach(() => {
  seq = 0
  jest.useFakeTimers()
  setVisibility(true)
})

afterEach(() => {
  cleanup()
  jest.useRealTimers()
})

describe("cadence", () => {
  it("fetches immediately on attach, then on the interval — never early, never late", async () => {
    let calls = 0
    const fetcher = async () => `v${(calls += 1)}`
    const seen: Captured[] = []
    render(<Probe resource={resource("immediate")} fetcher={fetcher} options={{ intervalMs: 1000 }} capture={(s) => seen.push(s)} />)
    await flush()
    expect(calls).toBe(1)
    expect(seen.at(-1)?.data).toBe("v1")

    jest.advanceTimersByTime(999)
    await flush()
    expect(calls).toBe(1)
    jest.advanceTimersByTime(1)
    await flush()
    expect(calls).toBe(2)
    expect(seen.at(-1)?.data).toBe("v2")
  })

  it("defaults to the 15 s overview cadence when no interval is given", async () => {
    let calls = 0
    const fetcher = async () => (calls += 1)
    render(<Probe resource={resource("default")} fetcher={fetcher} capture={() => {}} />)
    await flush()
    expect(calls).toBe(1)
    jest.advanceTimersByTime(DEFAULT_INTERVAL_MS - 1)
    await flush()
    expect(calls).toBe(1)
    jest.advanceTimersByTime(1)
    await flush()
    expect(calls).toBe(2)
  })

  it("a gate function switches cadences (monitor shape: 700/2000 shown, 10 s hidden heartbeat)", async () => {
    let calls = 0
    let live = true
    const chosen: number[] = []
    const fetcher = async () => (calls += 1)
    render(
      <Probe
        resource={resource("gate")}
        fetcher={fetcher}
        options={{
          pollWhenHidden: true,
          intervalMs: ({ visible }) => {
            const ms = visible ? (live ? 700 : 2000) : 10_000
            chosen.push(ms)
            return ms
          },
        }}
        capture={() => {}}
      />,
    )
    await flush()
    expect(calls).toBe(1)

    jest.advanceTimersByTime(700) // shown + live: the fast cadence
    await flush()
    expect(calls).toBe(2)

    live = false
    setVisibility(false) // hidden: the pending 700 ms timer still fires, then the loop re-reads the gate
    jest.advanceTimersByTime(700)
    await flush()
    expect(calls).toBe(3)
    jest.advanceTimersByTime(9999)
    await flush()
    expect(calls).toBe(3)
    jest.advanceTimersByTime(1)
    await flush()
    expect(calls).toBe(4)
    expect(chosen).toContain(10_000)
  })
})

describe("one loop per resource", () => {
  it("a slow response never overlaps: the interval waits for the fetch", async () => {
    const slow = deferred<string>()
    let calls = 0
    const fetcher = () => {
      calls += 1
      return calls === 1 ? slow.promise : Promise.resolve(`v${calls}`)
    }
    render(<Probe resource={resource("overlap")} fetcher={fetcher} options={{ intervalMs: 1000 }} capture={() => {}} />)
    await flush()
    expect(calls).toBe(1)

    jest.advanceTimersByTime(5000) // several intervals pass while the first fetch is slow
    await flush()
    expect(calls).toBe(1)

    slow.resolve("v1")
    await flush()
    expect(calls).toBe(1) // the settle re-arms the loop; no catch-up storm

    jest.advanceTimersByTime(1000)
    await flush()
    expect(calls).toBe(2)
  })

  it("two consumers of one resource share a single loop", async () => {
    let calls = 0
    const fetcher = async () => (calls += 1)
    const name = resource("shared")
    render(
      <div>
        <Probe resource={name} fetcher={fetcher} options={{ intervalMs: 1000 }} capture={() => {}} />
        <Probe resource={name} fetcher={fetcher} options={{ intervalMs: 1000 }} capture={() => {}} />
      </div>,
    )
    await flush()
    expect(calls).toBe(1)
    jest.advanceTimersByTime(1000)
    await flush()
    expect(calls).toBe(2)
  })

  it("StrictMode remount does not double the poll", async () => {
    let calls = 0
    const fetcher = async () => (calls += 1)
    render(
      <StrictMode>
        <Probe resource={resource("strict")} fetcher={fetcher} options={{ intervalMs: 1000 }} capture={() => {}} />
      </StrictMode>,
    )
    await flush()
    expect(calls).toBe(1)
    jest.advanceTimersByTime(1000)
    await flush()
    expect(calls).toBe(2)
    jest.advanceTimersByTime(1000)
    await flush()
    expect(calls).toBe(3)
  })
})

describe("gating", () => {
  it("pauses on a hidden tab and refetches on show (default)", async () => {
    let calls = 0
    const fetcher = async () => (calls += 1)
    render(<Probe resource={resource("hidden")} fetcher={fetcher} options={{ intervalMs: 1000 }} capture={() => {}} />)
    await flush()
    expect(calls).toBe(1)

    setVisibility(false)
    jest.advanceTimersByTime(10_000)
    await flush()
    expect(calls).toBe(1)

    setVisibility(true)
    await flush()
    expect(calls).toBe(2) // showing the tab refreshes at once
  })

  it("active:false pauses the feed; re-activating resumes it", async () => {
    let calls = 0
    const fetcher = async () => (calls += 1)
    const name = resource("active")
    const { rerender } = render(<Probe resource={name} fetcher={fetcher} options={{ intervalMs: 1000, active: true }} capture={() => {}} />)
    await flush()
    expect(calls).toBe(1)

    rerender(<Probe resource={name} fetcher={fetcher} options={{ intervalMs: 1000, active: false }} capture={() => {}} />)
    jest.advanceTimersByTime(5000)
    await flush()
    expect(calls).toBe(1)

    rerender(<Probe resource={name} fetcher={fetcher} options={{ intervalMs: 1000, active: true }} capture={() => {}} />)
    await flush()
    expect(calls).toBe(2)
  })

  it("refresh() forces a fetch even while paused", async () => {
    let calls = 0
    const fetcher = async () => (calls += 1)
    const seen: Captured[] = []
    render(
      <Probe
        resource={resource("refresh")}
        fetcher={fetcher}
        options={{ intervalMs: 1000, active: false }}
        capture={(s) => seen.push(s)}
      />,
    )
    await flush()
    expect(calls).toBe(0) // paused: attach fetches nothing

    act(() => seen.at(-1)?.refresh())
    await flush()
    expect(calls).toBe(1) // an explicit refresh fetches regardless of gating

    jest.advanceTimersByTime(5000)
    await flush()
    expect(calls).toBe(1) // and does not re-arm the paused loop
  })
})

describe("selection changes", () => {
  it("drops the superseded selection's late response", async () => {
    const a = deferred<string>()
    const b = deferred<string>()
    let currentKey = "a"
    let calls = 0
    const fetcher = () => {
      calls += 1
      return currentKey === "a" ? a.promise : b.promise
    }
    const seen: Captured[] = []
    const name = resource("key")
    const { rerender } = render(<Probe resource={name} fetcher={fetcher} options={{ intervalMs: 1000, key: "a" }} capture={(s) => seen.push(s)} />)
    await flush()
    expect(calls).toBe(1)

    currentKey = "b"
    rerender(<Probe resource={name} fetcher={fetcher} options={{ intervalMs: 1000, key: "b" }} capture={(s) => seen.push(s)} />)
    await flush()

    a.resolve("A") // the superseded selection answers last
    await flush()
    expect(seen.at(-1)?.data).toBeUndefined() // A never overwrites
    expect(calls).toBe(2) // the new selection fetched at once

    b.resolve("B")
    await flush()
    expect(seen.at(-1)?.data).toBe("B")
  })
})

describe("errors", () => {
  it("keeps the last good data and flags it stale; a success clears both", async () => {
    let fail = false
    const fetcher = async () => {
      if (fail) throw new ApiError(500, "boom")
      return "v"
    }
    const seen: Captured[] = []
    render(<Probe resource={resource("error")} fetcher={fetcher} options={{ intervalMs: 1000 }} capture={(s) => seen.push(s)} />)
    await flush()
    expect(seen.at(-1)).toMatchObject({ data: "v", stale: false })

    fail = true
    jest.advanceTimersByTime(1000)
    await flush()
    expect(seen.at(-1)).toMatchObject({ data: "v", stale: true })
    const error = seen.at(-1)?.error
    expect(error).toBeInstanceOf(ApiError)
    expect((error as ApiError).message).toBe("boom")

    fail = false
    jest.advanceTimersByTime(1000)
    await flush()
    expect(seen.at(-1)).toMatchObject({ data: "v", stale: false })
  })
})
describe("an answer that says nothing new", () => {
  it("draws nothing until the beat, keeps its identity, and counts as new when it was asked for", async () => {
    let answer: object = { rows: [{ id: 1, n: 1 }, { id: 2, n: 1 }] }, asks = 0
    const fetcher = async () => { asks += 1; return structuredClone(answer) }
    const seen: Captured[] = [], name = resource("quiet")
    render(<Probe resource={name} fetcher={fetcher} options={{ intervalMs: 1000 }} capture={(s) => seen.push(s)} />)
    await flush()
    const first = seen.at(-1)!.data, drawn = seen.length
    for (let i = 0; i < 5; i += 1) { act(() => { jest.advanceTimersByTime(1000) }); await flush() }
    expect([asks, seen.length]).toEqual([6, drawn])
    for (let t = 5000; t < BEAT_MS; t += 1000) { act(() => { jest.advanceTimersByTime(1000) }); await flush() }
    expect(seen.length).toBe(drawn + 1)                       // the words that tell the time
    expect(seen.at(-1)!.data).toBe(first)
    answer = { rows: [{ id: 1, n: 1 }, { id: 2, n: 2 }] }
    act(() => { jest.advanceTimersByTime(1000) }); await flush()
    const next = seen.at(-1)!.data as { rows: object[] }
    expect([seen.length, next === first, next.rows[0] === (first as typeof next).rows[0]]).toEqual([drawn + 2, false, true])
    act(() => { seen.at(-1)!.refresh() }); await flush()
    expect(seen.length).toBe(drawn + 3)
    expect(seen.at(-1)!.data).not.toBe(next)
  })
})
