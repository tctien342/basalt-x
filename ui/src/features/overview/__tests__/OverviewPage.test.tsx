/**
 * Overview page tests — the polling contract wired through usePoll (plan Task
 * 3: "polling contract via usePoll"): the engine bundle (metrics+slots, with
 * the catalog refetch on engine-key change) and the log stream at the vanilla
 * 1 s, the notes overview at the 15 s contract, all visibility-gated; plus
 * the KPI row rendering from a real-shaped payload and the stale state.
 */
import { act, cleanup, render, screen } from "@testing-library/react"
import { afterEach, beforeEach, describe, expect, it, jest, mock } from "bun:test"

import { ShellStateProvider } from "@/shell/shellState"

import OverviewPage from "../OverviewPage"

interface FetchCall {
  url: string
}

const METRICS = {
  engine: { model: "qwen4-35b-base", max_context: 262_144, expert_total: 256, kv: "int8" },
  live: { state: "generating", tok_s: 117.2, phase: "", queued: 0, slots: { total: 4, active: 2, queue_depth: 1 } },
  requests: [{ id: "r-1", path: "/v1/chat/completions", model: "qwen4-35b-base", finish: "stop", time: 1_800_000_000, prompt_tokens: 1000, reused: 684, prompt_ms: 300, decode_tok_s: 117.2 }],
  best: { decode: { id: "r-0", tok_s: 121.5, output_tokens: 900, time: 1_799_999_000 } },
  experts_map: { tier: [0, 1, 2, 3, 0, 1], total: 256, recent: [3, 1, 6, 2, 0, 1] },
  gaps: { engine_start: 1_799_000_000 },
  totals: { since: 1_799_000_000, requests: 12, prompt: 9000, reused: 4000, written: 3000, prompt_ms: 4000, decode_ms: 9000 },
  conversation: { parked: 2, bytes: 16 * 1024 ** 3 },
  hardware: {
    gpus: [
      { index: 0, mem_used: 30 * 1024 ** 3, mem_total: 48 * 1024 ** 3, vram_parts: { experts: 6.1 * 1024 ** 3 }, util: 74, temp: 68, power: 180, power_limit: 300 },
      { index: 1, mem_used: 4.2 * 1024 ** 3, mem_total: 24 * 1024 ** 3, util: 66, temp: 64, power: 180, power_limit: 300 },
    ],
    cpu: 22,
    ram_used: 20 * 1024 ** 3,
    ram_total: 64 * 1024 ** 3,
  },
  hardware_static: { gpus: [{ index: 0, name: "NVIDIA GeForce RTX 5090" }, { index: 1, name: "NVIDIA GeForce RTX 5090" }], cpu_name: "Test CPU", driver: "570.x", cuda: "12.8" },
  history: { tok_s: Array.from({ length: 60 }, (_, i) => 100 + i), prefill_tok_s_mean: Array.from({ length: 60 }, (_, i) => 1500 + i), slot_tok_s: [[], []], gpus: [{ index: 0, mem_used: Array.from({ length: 60 }, () => 30 * 1024 ** 3) }, { index: 1, mem_used: Array.from({ length: 60 }, () => 4 * 1024 ** 3) }] },
  kv_pool: { used_cells: 1200, free_cells: 300, total_cells: 1500 },
  vision_policy: "auto",
}

function makeFetch(routes: Record<string, unknown> = {}) {
  const calls: FetchCall[] = []
  const fetchImpl = mock(async (input: string | URL | Request) => {
    const url = String(input)
    calls.push({ url })
    const body =
      url.startsWith("/metrics")
        ? METRICS
        : url.startsWith("/slots")
          ? [{ id: 0, model: "qwen4-35b-base", state: "decoding", is_processing: true, tok_s: 60, generated: 100, max_tokens: 512, ctx_used: 12_400, n_ctx: 32_768, drafts_offered: 8, drafts_accepted: 6 }]
          : url.startsWith("/api/logs")
            ? { lines: [{ id: 7, t: 1_800_000_100, src: "eng", lvl: "err", msg: "engine stuck 30 s" }], last: 7 }
            : url.startsWith("/notes/overview")
              ? { stats: { live: 5, deleted: 1, bytes: 2048, categories: [{ slug: "mistakes", live: 2 }] }, global: { rev: 9, tokens: 800, cap: 1000, target: 900 }, dream: { active: false } }
              : url.startsWith("/v1/models")
                ? { data: [{ id: "qwen4-35b-base" }, { id: "qwen4-35b-uncen", adapters: ["ucen"] }] }
                : url.startsWith("/health")
                  ? { status: "ok", images: true }
                  : (routes[url] ?? {})
    return new Response(JSON.stringify(body), { status: 200, headers: { "content-type": "application/json" } })
  })
  return { fetchImpl: fetchImpl as unknown as typeof fetch, calls }
}

function renderPage() {
  return render(
    <ShellStateProvider>
      <OverviewPage />
    </ShellStateProvider>,
  )
}

const flush = async () => {
  await act(async () => {
    for (let i = 0; i < 20; i++) await Promise.resolve()
  })
}

function setHidden(hidden: boolean) {
  Object.defineProperty(document, "hidden", { value: hidden, configurable: true })
  Object.defineProperty(document, "visibilityState", { value: hidden ? "hidden" : "visible", configurable: true })
  act(() => {
    document.dispatchEvent(new Event("visibilitychange"))
  })
}

let realFetch: typeof fetch
beforeEach(() => {
  realFetch = globalThis.fetch
  jest.useFakeTimers()
  setHidden(false)
})
afterEach(() => {
  cleanup()
  jest.useRealTimers()
  globalThis.fetch = realFetch
})

describe("OverviewPage polling contract", () => {
  it("fetches the engine bundle + logs + notes on attach and renders the KPI row", async () => {
    const { fetchImpl, calls } = makeFetch()
    globalThis.fetch = fetchImpl
    renderPage()
    await flush()
    const urls = calls.map((c) => c.url)
    expect(urls.some((u) => u.startsWith("/metrics"))).toBe(true)
    expect(urls.some((u) => u.startsWith("/slots"))).toBe(true)
    expect(urls.some((u) => u.startsWith("/api/logs"))).toBe(true)
    expect(urls.some((u) => u.startsWith("/notes/overview"))).toBe(true)
    // the catalog follows the engine-key change (vanilla catalogKey)
    expect(urls.some((u) => u.startsWith("/v1/models"))).toBe(true)
    expect(urls.some((u) => u.startsWith("/health"))).toBe(true)
    // KPI row from the payload
    await flush()
    expect(screen.getAllByText("117.2").length).toBeGreaterThan(0)
    expect(screen.getAllByText("State").length).toBeGreaterThan(0)
    expect(screen.getAllByText("qwen4-35b-base").length).toBeGreaterThan(0)
  })

  it("keeps the 1 s engine cadence while shown and pauses it while hidden", async () => {
    const { fetchImpl, calls } = makeFetch()
    globalThis.fetch = fetchImpl
    renderPage()
    await flush()
    const engineCalls = () => calls.filter((c) => c.url.startsWith("/metrics")).length
    const first = engineCalls()
    expect(first).toBe(1)
    // shown: the loop re-fires at the 1 s vanilla cadence
    await act(async () => {
      jest.advanceTimersByTime(1000)
      await Promise.resolve()
      await Promise.resolve()
    })
    expect(engineCalls()).toBe(2)
    // hidden: the loop pauses (visibility gate)
    setHidden(true)
    await act(async () => {
      jest.advanceTimersByTime(5000)
      await Promise.resolve()
    })
    expect(engineCalls()).toBe(2)
    // shown again: it resumes at once
    setHidden(false)
    await flush()
    expect(engineCalls()).toBeGreaterThanOrEqual(3)
  })

  it("polls the notes overview at the 15 s contract, not the 1 s engine cadence", async () => {
    const { fetchImpl, calls } = makeFetch()
    globalThis.fetch = fetchImpl
    renderPage()
    await flush()
    const notesCalls = () => calls.filter((c) => c.url.startsWith("/notes/overview")).length
    expect(notesCalls()).toBe(1)
    await act(async () => {
      jest.advanceTimersByTime(1000)
      await Promise.resolve()
      await Promise.resolve()
    })
    expect(notesCalls()).toBe(1) // one second in: engine only
    await act(async () => {
      jest.advanceTimersByTime(14_000)
      await Promise.resolve()
      await Promise.resolve()
    })
    expect(notesCalls()).toBe(2) // the 15 s contract fires
  })

  it("labels retained readings stale when the engine feed fails", async () => {
    const { fetchImpl } = makeFetch()
    let fail = false
    globalThis.fetch = (async (input: string | URL | Request, init?: RequestInit) => {
      const url = String(input)
      if (fail && url.startsWith("/metrics")) throw new Error("HTTP 500")
      return fetchImpl(input, init)
    }) as typeof fetch
    renderPage()
    await flush()
    fail = true
    await act(async () => {
      jest.advanceTimersByTime(1000)
      await Promise.resolve()
      await Promise.resolve()
    })
    await flush()
    expect(screen.getAllByText("stale").length).toBeGreaterThan(0)
    // retained readings keep rendering
    expect(screen.getByText("State")).toBeTruthy()
  })
})
