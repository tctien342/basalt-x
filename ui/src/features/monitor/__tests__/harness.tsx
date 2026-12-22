// Shared fixtures for the Monitor tests: the matchMedia stub, the fetch mock
// recorder, SSE responses, the clipboard stub and the request record factory
// (test_web_monitor.cjs's reqRecord shape, ported).
import { act, render } from "@testing-library/react"

import type { MonitorRequestRecord } from "@/api/types"
import MonitorPage from "@/features/monitor"
import { ShellStateProvider, useShellState, type TabCounts } from "@/shell/shellState"

/** Wide by default; `phone` flips the (max-width: 720px) monitor breakpoint. */
export function stubMedia(phone = false): void {
  window.matchMedia = ((query: string) => ({
    matches: query.includes("720") ? phone : false,
    media: query,
    onchange: null,
    addEventListener() {},
    removeEventListener() {},
    addListener() {},
    removeListener() {},
    dispatchEvent: () => false,
  })) as unknown as typeof window.matchMedia
}

/** Drain the microtask queue so settles land and React re-renders. */
export const flush = async (): Promise<void> => {
  await act(async () => {
    await Promise.resolve()
    await Promise.resolve()
    await Promise.resolve()
  })
}

export function jsonResponse(body: unknown): Response {
  return { ok: true, status: 200, json: async () => body } as unknown as Response
}

export interface FetchCall {
  url: string
  init?: RequestInit
}

/** Replace globalThis.fetch; every call is recorded and answered by `handler`. */
export function stubFetch(handler: (url: string, init?: RequestInit) => Response | Promise<Response>): FetchCall[] {
  const calls: FetchCall[] = []
  globalThis.fetch = ((input: RequestInfo | URL, init?: RequestInit) => {
    const url = String(input)
    calls.push({ url, init })
    return Promise.resolve(handler(url, init))
  }) as typeof fetch
  return calls
}

/** An SSE response body that yields `chunks` then closes. */
export function sseResponse(chunks: readonly string[], init: { ok?: boolean; status?: number } = {}): Response {
  const encode = new TextEncoder()
  let index = 0
  const body = {
    getReader() {
      return {
        read: async () =>
          index < chunks.length
            ? { value: encode.encode(chunks[index++]), done: false }
            : { value: undefined, done: true },
        cancel: async () => {},
        releaseLock: () => {},
      }
    },
  }
  return { ok: init.ok ?? true, status: init.status ?? 200, body, json: async () => ({}) } as unknown as Response
}

/** The async clipboard the vanilla page prefers (happy-dom ships none). */
export function stubClipboard(): { copiedText(): string | null } {
  let copied: string | null = null
  Object.defineProperty(globalThis.navigator, "clipboard", {
    value: {
      writeText: async (text: string) => {
        copied = text
      },
    },
    configurable: true,
  })
  Object.defineProperty(globalThis, "isSecureContext", { value: true, configurable: true })
  return { copiedText: () => copied }
}

export function reqRecord(id: string, extra: Partial<MonitorRequestRecord> = {}): MonitorRequestRecord {
  return {
    id,
    path: `/v1/chat/completions#${id}`,
    model: `model-${id}`,
    state: "completed",
    started_at: 1_700_000_000,
    wallclock_s: 1.25,
    http_status: 200,
    input: JSON.stringify({ messages: [{ role: "user", content: `prompt ${id}` }] }),
    output: `answer ${id}`,
    tools: [],
    usage: { prompt_tokens: 10, completion_tokens: 20 },
    timings: { predicted_per_second: 100 },
    ...extra,
  }
}

/** The page inside the shell's state provider; `counts()` reads the tab badge counts. */
export function renderMonitor(): { counts(): TabCounts } {
  const ref = { current: {} as TabCounts }
  function CountsProbe() {
    // Render-phase read: the probe re-renders whenever the counts change.
    ref.current = useShellState().counts
    return null
  }
  render(
    <ShellStateProvider>
      <CountsProbe />
      <MonitorPage />
    </ShellStateProvider>,
  )
  return { counts: () => ref.current }
}

/** An SSE response body that yields `chunks` then stays open (the connection lives). */
export function sseOpen(chunks: readonly string[]): Response {
  const encode = new TextEncoder()
  let index = 0
  const body = {
    getReader() {
      return {
        read: async () =>
          index < chunks.length
            ? { value: encode.encode(chunks[index++]), done: false }
            : new Promise<{ value: undefined; done: true }>(() => {}),
        cancel: async () => {},
        releaseLock: () => {},
      }
    },
  }
  return { ok: true, status: 200, body, json: async () => ({}) } as unknown as Response
}
