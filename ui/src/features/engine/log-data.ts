/** The server log: following the stream, and what to show of it. No React. */
import type { Api } from "@/api/client"
import type { LogLine, LogStreamFrame, MetricsRequest } from "@/api/types"
import { clock } from "@/lib/format"

export interface Line { id: number; t: number; src: string; level: "info" | "warn" | "err"; text: string }
export type Show = "all" | "warn" | "err"
export const LEVEL: Record<Line["level"], string> = { info: "", warn: "Warning", err: "Error" }
/** Lines held in the browser. The server keeps 2,000. */
export const KEEP = 5000

export function toLine(l: LogLine): Line {
  const src = l.src === "srv" ? "server" : l.src === "eng" ? "engine" : l.src ?? ""
  // the engine starts its lines with its own date and time, which the time column already says
  const text = (l.msg ?? "").replace(/^\d\d-\d\d \d\d:\d\d:\d\d /, "")
  return { id: l.id, t: l.t, src, level: l.lvl === "err" || l.lvl === "warn" ? l.lvl : "info", text }
}

/** A frame of /api/logs/stream onto the lines held. A restarted server starts over; lines it had dropped are said. */
export function addFrame(lines: Line[], f: LogStreamFrame, keep = KEEP): Line[] {
  const fresh = (f.lines ?? []).map(toLine)
  if (!fresh.length && !f.reset) return lines
  const last = f.reset ? 0 : lines.at(-1)?.id ?? 0
  const add = fresh.filter((l) => l.id > last)
  const note = (id: number, text: string): Line => ({ id, t: add[0]?.t ?? Date.now() / 1000, src: "console", level: "warn", text })
  if (f.reset) return [note(0.5, "The server restarted. Its log starts again here."), ...add].slice(-keep)
  if (!add.length) return lines
  const gap = f.dropped && lines.length ? [note(add[0].id - 0.5, "Some lines were skipped: the server logged faster than this page could read.")] : []
  return [...lines, ...gap, ...add].slice(-keep)
}

export function filterLines(lines: Line[], show: Show, query: string): Line[] {
  const q = query.trim().toLowerCase()
  if (show === "all" && !q) return lines
  return lines.filter((l) => (show === "all" || l.level === show) && (!q || l.text.toLowerCase().includes(q) || l.src === q))
}

export const asText = (lines: Line[]) => lines.map((l) => [clock(l.t), l.src, LEVEL[l.level].toUpperCase(), l.text].filter(Boolean).join(" ")).join("\n")

/** Read the stream until `signal` aborts, resuming after the last line each time it drops. */
export async function followLog(client: Api, onFrame: (f: LogStreamFrame) => void, onLive: (live: boolean) => void, signal: AbortSignal, retryMs = 2000): Promise<void> {
  let after = 0, instance: string | number | undefined
  while (!signal.aborted) {
    try {
      const stream = await client.logsStream({ after, instance }, signal)
      for await (const event of stream.read()) {
        const f = JSON.parse(event.data) as LogStreamFrame
        if (signal.aborted) return
        onLive(true)
        onFrame(f)
        after = f.next ?? after
        instance = f.instance_id ?? instance
      }
    } catch { /* try again below */ }
    if (signal.aborted) return
    onLive(false)
    await new Promise((done) => setTimeout(done, retryMs))
  }
}

/* ---- recent errors, for the Overview ---- */

export interface Problem { key: string; t: number; src: string; text: string }

/** Error lines of the log, newest kept; polls /api/logs from where it last stopped. */
export function errorFeed(client: Api) {
  let cursor = 0, held: Line[] = []
  return async (): Promise<Line[]> => {
    const r = await client.logs({ after: cursor || undefined, limit: 500 })
    if (r.last < cursor) { cursor = 0; return held } // restarted: read from the start next time
    cursor = r.last
    held = [...held, ...r.lines.map(toLine).filter((l) => l.level === "err")].slice(-50)
    return held
  }
}

/** Log errors and failed requests of the last hour, newest first. */
export function recentErrors(lines: Line[], requests: MetricsRequest[], now: number, window = 3600): Problem[] {
  let trace = false                       // of a traceback only its last line, which says what it was
  const said = lines.filter((l) => { trace = l.text.startsWith("Traceback (most recent call last)") || (trace && /^\s/.test(l.text)); return !trace })
  const all: Problem[] = [
    ...said.map((l) => ({ key: `l${l.id}-${l.t}`, t: l.t, src: l.src, text: l.text })),
    ...requests.filter((r) => r.finish === "error").map((r) => ({ key: `r${r.id}`, t: r.time ?? 0, src: "request", text: `${r.id ?? "A request"}${r.path ? ` to ${r.path}` : ""} failed${r.model ? ` (${r.model})` : ""}` })),
  ]
  return all.filter((p) => now - p.t <= window).sort((a, b) => b.t - a.t)
}
