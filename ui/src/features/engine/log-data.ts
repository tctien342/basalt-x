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

/** Many frames at once, as after a pause: those that only bring lines go on as one. */
export function addFrames(lines: Line[], frames: LogStreamFrame[], keep = KEEP): Line[] {
  const joined: LogStreamFrame[] = []
  for (const f of frames) {
    const last = joined.at(-1)
    if (last && !f.reset && !f.dropped) last.lines!.push(...(f.lines ?? []))
    else joined.push({ ...f, lines: [...(f.lines ?? [])] })
  }
  return joined.reduce((all, f) => addFrame(all, f, keep), lines)
}

export function filterLines(lines: Line[], show: Show, query: string): Line[] {
  const q = query.trim().toLowerCase()
  if (show === "all" && !q) return lines
  return lines.filter((l) => (show === "all" || l.level === show) && (!q || l.text.toLowerCase().includes(q) || l.src === q))
}

export const asText = (lines: Line[]) => lines.map((l) => [clock(l.t), l.src, LEVEL[l.level].toUpperCase(), l.text].filter(Boolean).join(" ")).join("\n")

/* ---- reading it: what repeats, when, and how often ---- */

/** The line without its figures: lines of one shape say the same about something else. */
export const shapeOf = (text: string): string => text.replace(/\[[=> ]+\]/g, "[]").replace(/\d[\d.,]*/g, "0")
const known = new WeakMap<Line, string>()
/** The shape of a held line, worked out once. */
const shaped = (l: Line): string => { let s = known.get(l); if (s === undefined) known.set(l, (s = shapeOf(l.text))); return s }
/** A line about one request of one slot ("s2 done ..."). It is news each time, however alike it looks. */
const REQUEST = /^s\d+ (read|done)\b/

export interface Entry { key: number; /** One line, or several of a few shapes in a row, oldest first. */ lines: Line[]; shapes: number }

/** Progress and other lines that keep coming in the same few shapes become one entry. Warnings and errors never do. */
export function foldLines(lines: Line[], near = 8, least = 5): Entry[] {
  const shapes = lines.map((l) => (l.level === "info" && !REQUEST.test(l.text) ? shaped(l) : ""))
  const again = shapes.map((s, i) => {
    if (!s) return false
    let n = 0
    for (let k = Math.max(0, i - near); k <= Math.min(lines.length - 1, i + near); k++) if (shapes[k] === s) n++
    return n >= 3
  })
  const out: Entry[] = []
  for (let i = 0; i < lines.length;) {
    let end = i
    while (end < lines.length && again[end]) end++
    if (end - i >= least) { out.push({ key: lines[i].id, lines: lines.slice(i, end), shapes: new Set(shapes.slice(i, end)).size }); i = end }
    else do { out.push({ key: lines[i].id, lines: [lines[i]], shapes: 1 }); i++ } while (i < end)
  }
  return out
}

export interface Moment { from: number; to: number; info: number; warn: number; err: number; /** The first line of the span. */ id: number | null }

/** The lines over time, in `count` equal spans. */
export function moments(lines: Line[], count = 60): Moment[] {
  if (lines.length < 2) return []
  const start = lines[0].t, step = Math.max(1, lines.at(-1)!.t - start) / count
  const out: Moment[] = Array.from({ length: count }, (_, i) => ({ from: start + i * step, to: start + (i + 1) * step, info: 0, warn: 0, err: 0, id: null }))
  for (const l of lines) { const m = out[Math.max(0, Math.min(count - 1, Math.floor((l.t - start) / step)))]; m[l.level]++; m.id ??= l.id }
  return out
}

export interface Kind { key: string; level: Line["level"]; count: number; /** The newest line of it. */ line: Line; /** Its words, without who says it and that it is a warning. */ text: string; /** Its longest stretch without a figure: what to search for to see them all. */ find: string }

/** The warnings and errors by kind, the errors and then the newest first. Lines that differ in their figures only are of one kind,
 * and so are a warning of the engine and the server's line that repeats it. */
export function troubles(lines: Line[]): Kind[] {
  const by = new Map<string, Kind>()
  for (const l of lines) {
    if (l.level === "info") continue
    const text = l.text.replace(/^(?:basalt[^:]*: )?(?:warning|error): /, ""), shape = shapeOf(text), key = `${l.level} ${shape}`, had = by.get(key)
    if (had) { had.count++; had.line = l; had.text = text }
    else by.set(key, { key, level: l.level, count: 1, line: l, text, find: shape.split("0").reduce((a, b) => (b.trim().length > a.length ? b.trim() : a), "") })
  }
  return [...by.values()].sort((a, b) => Number(b.level === "err") - Number(a.level === "err") || b.line.id - a.line.id)
}

export interface Word { text: string; kind: "plain" | "name" | "figure" | "found" }

/** A line's words by weight: `name=`, figures, and what was searched for. */
export function wordsOf(text: string, query = ""): Word[] {
  const q = query.trim().toLowerCase(), out: Word[] = []
  const split = (t: string) => { for (const m of t.matchAll(/([A-Za-z_][\w.-]*=)|((?<![\w/.-])\d[\d.,:]*(?:%|[A-Za-z/]{1,5}(?![\w-]))?)|([\s\S]+?(?=[A-Za-z_][\w.-]*=|(?<![\w/.-])\d|$))/g)) out.push({ text: m[0], kind: m[1] ? "name" : m[2] ? "figure" : "plain" }) }
  if (!q) { split(text); return out }
  let at = 0
  for (let i = text.toLowerCase().indexOf(q); i >= 0; i = text.toLowerCase().indexOf(q, at)) { split(text.slice(at, i)); out.push({ text: text.slice(i, i + q.length), kind: "found" }); at = i + q.length }
  split(text.slice(at))
  return out
}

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
