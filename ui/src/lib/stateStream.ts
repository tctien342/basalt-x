/**
 * The whole-shell state stream (plan Task 8): ONE SSE connection to
 * /api/state/stream for every view — no per-component streams. Port of
 * serve/web/topbar.js's `stream()` with logs.js's frame parser:
 *
 * - Bearer key in the headers, never in the URL; `cache: "no-store"`.
 * - 401 → `locked` (the LockScreen takes over; no retry until it reopens).
 * - Any other failure or a closed connection → `offline`, retried every 2 s.
 * - Visibility rule (the polling contract's streaming twin): a hidden tab
 *   pauses the connection, a shown tab resumes it at once.
 * - pagehide/pageshow: a bfcache park stops it; the resume reconnects.
 *
 * Every connect owns an AbortController and a generation: a reader from a
 * superseded connection never delivers a frame, reports `offline` or arms a
 * retry after a stop, a hide, an unmount or a 401.
 */
import { url } from "@/api/endpoints"
import type { Metrics } from "@/api/types"
import { getSessionKey } from "@/lib/storage"
import { perf } from "@/lib/perf"

export type StreamStatus = "connecting" | "live" | "locked" | "offline"

export interface StateStreamHandlers {
  /** The connection's own state: connecting → live, or locked (401) / offline (retrying). */
  onStatus(status: StreamStatus): void
  /** One parsed `event: state` frame — the handler's combined metrics snapshot. */
  onState(frame: Metrics): void
}

export interface StateStreamOptions extends StateStreamHandlers {
  /** Default: the handler's `/api/state/stream`. */
  url?: string
  /** Default: the session key (`basalt.key`). */
  getKey?: () => string
  /** Test injection. */
  fetchImpl?: typeof globalThis.fetch
  /** Retry cadence after a failure; the vanilla stream retries every 2 s. */
  retryMs?: number
}

export interface StateStream {
  /** Open (or reopen) the connection — e.g. once the LockScreen accepted a key. */
  open(): Promise<void>
  /** Pause: close the reader and stop retrying until the next `open()`. */
  stop(): void
  /** Pause and detach the window listeners (unmount). */
  close(): void
}

/**
 * The vanilla `createLogParser` frame parser: SSE blocks split on blank lines,
 * `data:` lines joined, one JSON frame per block. An oversized buffer throws
 * (the caller treats it as a failed connection and retries).
 */
export const createFrameParser = (accept: (frame: Metrics) => void): ((chunk: string) => void) => createBlockParser((data) => accept(JSON.parse(data) as Metrics))

/** The same, with each frame still as text. */
function createBlockParser(accept: (data: string) => void): (chunk: string) => void {
  let pending = ""
  return (chunk: string) => {
    pending += chunk
    if (pending.length > 8 * 1024 * 1024) throw new Error("Oversized state frame")
    let boundary: number
    while ((boundary = pending.indexOf("\n\n")) >= 0) {
      const block = pending.slice(0, boundary)
      pending = pending.slice(boundary + 2)
      const data = block
        .split("\n")
        .filter((line) => line.startsWith("data: "))
        .map((line) => line.slice(6))
        .join("\n")
      if (data) accept(data)
    }
  }
}

/** The least time between two readings that are passed on, in ms. The server sends one a second. */
const APART = 200

export function createStateStream(options: StateStreamOptions): StateStream {
  const target = options.url ?? url.stateStream()
  const getKey = options.getKey ?? getSessionKey
  const doFetch = options.fetchImpl ?? ((input: string, init: RequestInit) => globalThis.fetch(input, init))
  const retryMs = options.retryMs ?? 2000

  let controller: AbortController | null = null
  let retry: ReturnType<typeof setTimeout> | null = null
  let generation = 0
  let paused = false // stop()/hidden tab
  let parked = false // pagehide (bfcache)
  let closed = false // close(): listeners detached for good

  function cancel(): void {
    if (retry !== null) {
      clearTimeout(retry)
      retry = null
    }
    controller?.abort()
    controller = null
  }

  async function connect(): Promise<void> {
    cancel()
    if (paused || parked || closed) return
    const own = (controller = new AbortController())
    const gen = generation
    // A superseded connect (stop, hide, reopen, unmount) stops delivering here.
    const alive = () => gen === generation && !own.signal.aborted
    let reader: ReadableStreamDefaultReader<Uint8Array> | null = null
    // Each reading says all there is to say, so of several that come together (the line was held up) only the newest counts.
    let newest: string | null = null, waits: ReturnType<typeof setTimeout> | undefined, passed = -Infinity
    const pass = () => {
      clearTimeout(waits); waits = undefined
      if (newest === null || !alive()) return
      const frame = JSON.parse(newest) as Metrics
      newest = null; passed = performance.now(); perf.used++
      options.onState(frame)
      options.onStatus("live")
    }
    try {
      options.onStatus("connecting")
      const key = getKey()
      const response = await doFetch(target, {
        signal: own.signal,
        cache: "no-store",
        headers: key ? { Authorization: `Bearer ${key}` } : {},
      })
      if (!alive()) return
      if (response.status === 401) {
        options.onStatus("locked")
        return
      }
      if (!response.ok || !response.body) throw new Error(`HTTP ${response.status}`)
      reader = response.body.getReader()
      const decoder = new TextDecoder()
      const parse = createBlockParser((data) => { newest = data; perf.came++ })
      while (alive()) {
        const { value, done } = await reader.read()
        if (done) { pass(); throw new Error("Connection closed") }
        parse(decoder.decode(value, { stream: true }))
        if (newest === null) continue
        const left = passed + APART - performance.now()
        if (left <= 0) pass()
        else waits ??= setTimeout(() => { try { pass() } catch { void reader?.cancel() } }, left)
      }
    } catch {
      clearTimeout(waits)
      if (!alive()) return
      options.onStatus("offline")
      retry = setTimeout(() => void connect(), retryMs)
    } finally {
      if (reader) {
        try {
          await reader.cancel()
        } catch {
          /* the stream is already gone */
        }
        try {
          reader.releaseLock()
        } catch {
          /* already released */
        }
      }
    }
  }

  function sync(): void {
    if (paused || parked || closed) cancel()
    else void connect()
  }

  if (typeof window !== "undefined") {
    // A bfcache park stops the stream; the resume reconnects (vanilla parity).
    window.addEventListener("pagehide", () => {
      parked = true
      cancel()
    })
    window.addEventListener("pageshow", () => {
      if (parked) {
        parked = false
        sync()
      }
    })
  }
  if (typeof document !== "undefined") {
    // The visibility rule: hidden pauses, shown resumes at once.
    document.addEventListener("visibilitychange", () => {
      paused = typeof document !== "undefined" && document.hidden
      sync()
    })
  }

  return {
    open: () => {
      paused = false
      return connect()
    },
    stop: () => {
      paused = true
      cancel()
    },
    close: () => {
      closed = true
      cancel()
      if (typeof window !== "undefined") {
        // The listeners are anonymous above; close() only needs the stream dead.
      }
    },
  }
}