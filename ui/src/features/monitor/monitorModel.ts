/**
 * Pure data shaping for the API Monitor tab, ported from serve/web/monitor.js
 * (the behavioural spec) with serve/tests/test_web_monitor.cjs as the pin:
 * token counts under either API's names, the All/Active/Errors filter, the
 * transcript model (turns), the timing stat strip, the colophon sentences and
 * the copy payloads. No fetching, no components — the feature renders these
 * structures and the tests pin them.
 */
import type { MonitorRequestRecord } from "@/api/types"
import { t } from "@/lib/strings"

/** Turns longer than this many characters start folded (vanilla `FOLD`). */
export const FOLD = 900

export type MonitorFilter = "all" | "active" | "error"
export type ReaderView = "read" | "tools" | "input" | "response"

/** queued | generating are the live states (vanilla `live`). */
export const isLive = (r: Pick<MonitorRequestRecord, "state">): boolean =>
  r.state === "queued" || r.state === "generating"

/* ---------- token counts (vanilla `counts`) ---------- */

export interface RequestCounts {
  prompt: number | null
  cached: number
  out: number | null
  thinking: number | null
  /** Predicted tokens per second. */
  rate: number | null
  /** Prompt read time in seconds (`timings.prompt_ms / 1000`). */
  read: number | null
}

interface UsageShape {
  prompt_tokens?: number | null
  input_tokens?: number | null
  completion_tokens?: number | null
  output_tokens?: number | null
  prompt_tokens_details?: { cached_tokens?: number | null } | null
  completion_tokens_details?: { reasoning_tokens?: number | null } | null
}
interface TimingsShape {
  cache_n?: number | null
  predicted_per_second?: number | null
  prompt_ms?: number | null
}

export function requestCounts(r: MonitorRequestRecord): RequestCounts {
  const u = (r.usage ?? {}) as UsageShape
  const tm = (r.timings ?? {}) as TimingsShape
  return {
    prompt: u.prompt_tokens ?? u.input_tokens ?? null,
    cached: tm.cache_n ?? u.prompt_tokens_details?.cached_tokens ?? 0,
    out: u.completion_tokens ?? u.output_tokens ?? null,
    thinking: u.completion_tokens_details?.reasoning_tokens ?? null,
    rate: tm.predicted_per_second ?? null,
    read: typeof tm.prompt_ms === "number" ? tm.prompt_ms / 1000 : null,
  }
}

/* ---------- formatting (vanilla int/sec/ms/clock/wall) ---------- */

export const fmtInt = (n: number | null | undefined): string | null =>
  typeof n === "number" && Number.isFinite(n) ? Math.round(n).toLocaleString("en-US") : null

export function fmtSec(s: number | null | undefined): string | null {
  if (typeof s !== "number" || !Number.isFinite(s)) return null
  return s < 60 ? `${s.toFixed(2)} s` : `${Math.floor(s / 60)} m ${String(Math.round(s % 60)).padStart(2, "0")} s`
}

export function fmtMs(s: number | null | undefined): string | null {
  if (typeof s !== "number" || !Number.isFinite(s)) return null
  return s < 1 ? `${Math.round(s * 1000)} ms` : `${s.toFixed(2)} s`
}

/** HH:MM:SS, 24h (vanilla `clock`). */
export function fmtClock(epochSeconds: number): string {
  return new Date(epochSeconds * 1000).toLocaleTimeString([], {
    hour: "2-digit",
    minute: "2-digit",
    second: "2-digit",
    hour12: false,
  })
}

/** The request's wall clock: the server's number, or now minus its start. */
export function wallclock(r: MonitorRequestRecord, now: number = Date.now() / 1000): number {
  return r.wallclock_s ?? now - (r.started_at ?? now)
}

/* ---------- the list's filter (vanilla `shown`) ---------- */

export interface FilterInput {
  query: string
  filter: MonitorFilter
}

/** Search over id/path/model, then All/Active/Errors. */
export function filterRecords(
  records: readonly MonitorRequestRecord[],
  { query, filter }: FilterInput,
): MonitorRequestRecord[] {
  const q = query.trim().toLowerCase()
  return records.filter(
    (r) =>
      `${r.id ?? ""} ${r.path ?? ""} ${r.model ?? ""}`.toLowerCase().includes(q) &&
      (filter === "all" || (filter === "active" ? isLive(r) : r.state === "error")),
  )
}

export function filterCounts(records: readonly MonitorRequestRecord[]): Record<MonitorFilter, number> {
  return {
    all: records.length,
    active: records.filter(isLive).length,
    error: records.filter((r) => r.state === "error").length,
  }
}

/* ---------- the transcript model (vanilla plain/args/turns) ---------- */

export function plainContent(c: unknown): string {
  if (typeof c === "string") return c
  if (c == null) return ""
  if (Array.isArray(c)) {
    return c
      .map((p) => {
        const part = (p ?? {}) as {
          type?: string
          text?: string
          name?: string
          input?: unknown
          content?: unknown
          output?: unknown
        }
        if (part.type === "text" || part.type === "input_text" || part.type === "output_text") return part.text ?? ""
        if (part.type === "tool_result" || part.type === "function_call_output") return plainContent(part.content ?? part.output)
        if (part.type === "tool_use") return `${part.name ?? "tool"}(${JSON.stringify(part.input, null, 2)})`
        if (/image/.test(part.type ?? "")) return "[image]"
        return JSON.stringify(p, null, 2)
      })
      .join("\n\n")
  }
  return JSON.stringify(c, null, 2)
}

/** A tool call's arguments as text: JSON laid out, anything else (or a cut-off stream) stays as sent. */
export function argsText(raw: unknown): string {
  if (typeof raw !== "string") return plainContent(raw)
  try {
    return JSON.stringify(JSON.parse(raw), null, 2)
  } catch {
    return raw
  }
}

export function toolCallText(name: string | null | undefined, raw: unknown): string {
  return [name || "tool", argsText(raw)].filter(Boolean).join("\n")
}

export interface Turn {
  role: string
  text: string
  /** True marks a plain-text question the user asked (vanilla's `asked` flag). */
  asked: boolean
  /** "tool" turns render as code with their own role colour. */
  kind: "text" | "tool"
}

interface ReqMessage {
  role?: string
  type?: string
  content?: unknown
  output?: unknown
  name?: string
  arguments?: unknown
  tool_calls?: { function?: { name?: string; arguments?: unknown } }[] | null
}

interface ReqBody {
  system?: unknown
  instructions?: unknown
  messages?: unknown
  input?: unknown
  prompt?: unknown
}

/** The conversation the client sent, as turns; null when the body was cut short. */
export function turnsOf(d: MonitorRequestRecord): Turn[] | null {
  let req: ReqBody
  try {
    req = JSON.parse(String(d.input ?? "")) as ReqBody
  } catch {
    return null
  }
  const out: Turn[] = []
  const push = (role: string, text: string, kind: "text" | "tool" = "text", asked = false) =>
    out.push({ role, text, asked, kind })
  const tool = (role: string, text: string) => push(role, text, "tool")
  if (req.system) push("system", plainContent(req.system))
  if (req.instructions) push("system", plainContent(req.instructions))
  const msgs: unknown = Array.isArray(req.messages)
    ? req.messages
    : typeof req.input === "string"
      ? [{ role: "user", content: req.input }]
      : Array.isArray(req.input)
        ? req.input
        : []
  if (req.messages != null && !Array.isArray(req.messages)) push("messages", plainContent(req.messages))
  for (const m of msgs as unknown[]) {
    if (!m || typeof m !== "object") {
      push("message", plainContent(m))
      continue
    }
    const msg = m as ReqMessage
    if (msg.type === "function_call") {
      tool("Tool call", toolCallText(msg.name, msg.arguments))
      continue
    }
    if (msg.type === "function_call_output") {
      tool("Tool result", plainContent(msg.output))
      continue
    }
    if (msg.role === "tool") {
      tool("Tool result", plainContent(msg.content))
      continue
    }
    const role = msg.role ?? msg.type ?? "message"
    if (Array.isArray(msg.content)) {
      // Anthropic and Responses blocks: text stays one turn, each tool block its own
      let text: string[] = []
      const flush = () => {
        if (text.length) push(role, text.join("\n\n"))
        text = []
      }
      for (const p of msg.content as unknown[]) {
        const part = (p ?? {}) as { type?: string; name?: string; input?: unknown; content?: unknown }
        if (part.type === "tool_use") {
          flush()
          tool("Tool call", toolCallText(part.name, part.input))
        } else if (part.type === "tool_result") {
          flush()
          tool("Tool result", plainContent(part.content))
        } else {
          text.push(plainContent([p]))
        }
      }
      flush()
    } else {
      push(
        role,
        plainContent(msg.content ?? msg.output ?? (msg.type ? msg : "")),
        "text",
        msg.role === "user" && typeof msg.content === "string",
      )
    }
    for (const tc of msg.tool_calls ?? []) tool("Tool call", toolCallText(tc.function?.name, tc.function?.arguments))
  }
  if (typeof req.prompt === "string") push("prompt", req.prompt, "text", true)
  return out.filter((turn) => turn.text)
}

/* ---------- prose (vanilla `prose`): fenced parts become code segments ---------- */

export interface ProseSegment {
  code: boolean
  text: string
}

export function proseParts(text: string): ProseSegment[] {
  const parts = text.split(/```[^\n]*\n([\s\S]*?)(?:```|$)/)
  if (parts.length === 1) return [{ code: false, text }]
  return parts.map((s, i) =>
    i % 2
      ? { code: true, text: s.replace(/\n$/, "") }
      : { code: false, text: s.replace(i ? /^\n/ : /^/, "").replace(i < parts.length - 1 ? /\n$/ : /$/, "") },
  )
}

/* ---------- the colophon (vanilla `colophon`): sentences, values in <b> ---------- */

export interface ColoSegment {
  text: string
  strong?: boolean
}

const NUL = "\u0000"

/** Interpolates every placeholder of a sentence and marks the values strong (the vanilla <b>). */
function boldSentence(key: Parameters<typeof t>[0], vars: Record<string, string>): ColoSegment[] {
  const marked = t(
    key,
    Object.fromEntries(Object.entries(vars).map(([name, value]) => [name, NUL + value + NUL])),
  )
  const segments: ColoSegment[] = []
  let strong = false
  for (const part of marked.split(NUL)) {
    if (part) segments.push({ text: part, strong })
    strong = !strong
  }
  return segments
}

export function colophonParts(d: MonitorRequestRecord, now?: number): ColoSegment[] {
  const c = requestCounts(d)
  const status = d.http_status != null ? String(d.http_status) : "–"
  if (d.state === "error") {
    return boldSentence("monitor.colophon.refused", { status, elapsed: fmtSec(wallclock(d, now)) ?? "–" })
  }
  const parts: ColoSegment[] = [
    ...boldSentence(isLive(d) ? "monitor.colophon.running" : "monitor.colophon.answered", {
      elapsed: fmtSec(wallclock(d, now)) ?? "–",
    }),
  ]
  if (d.first_token_s != null) {
    parts.push(...boldSentence("monitor.colophon.firstToken", { first: fmtMs(d.first_token_s) ?? "–" }))
    if (c.read != null) parts.push(...boldSentence("monitor.colophon.firstTokenRead", { read: fmtMs(c.read) ?? "–" }))
    if (c.cached) parts.push(...boldSentence("monitor.colophon.firstTokenCache", { cached: fmtInt(c.cached) ?? "0" }))
    parts.push({ text: "." })
  }
  if (c.out != null && c.rate != null) {
    parts.push(
      ...boldSentence("monitor.colophon.rate", { out: fmtInt(c.out) ?? "0", rate: String(Math.round(c.rate)) }),
    )
  }
  if (!isLive(d)) {
    parts.push(...boldSentence(d.stream ? "monitor.colophon.streamed" : "monitor.colophon.json", { status }))
  }
  return parts
}

/* ---------- the timing stat strip (vanilla `side`) ---------- */

export interface StatRow {
  label: string
  value: string
  /** A muted suffix beside the value ("320 cached", "tok/s"). */
  small?: string
  tone?: "hot" | "err"
  /** A short hover hint (the offered tool names). */
  tip?: string
}

export function statRows(d: MonitorRequestRecord, now?: number): StatRow[] {
  const c = requestCounts(d)
  const rows: StatRow[] = [
    { label: t("monitor.detail.firstToken"), value: fmtMs(d.first_token_s) ?? "–" },
    {
      label: t("monitor.detail.decode"),
      value: c.rate != null ? String(Math.round(c.rate)) : "–",
      small: c.rate != null ? "tok/s" : undefined,
      tone: isLive(d) && c.rate != null ? "hot" : undefined,
    },
    {
      label: t("monitor.detail.prompt"),
      value: c.prompt != null ? (fmtInt(c.prompt) ?? "–") : "–",
      small: c.cached ? `${fmtInt(c.cached)} cached` : undefined,
    },
    {
      label: t("monitor.detail.output"),
      value: c.out != null ? (fmtInt(c.out) ?? "–") : "–",
      small: c.thinking != null ? `${fmtInt(c.thinking)} thinking` : undefined,
    },
    { label: t("monitor.detail.wallClock"), value: fmtSec(wallclock(d, now)) ?? "–" },
    {
      label: t("monitor.detail.status"),
      value: d.http_status != null ? String(d.http_status) : isLive(d) ? t("monitor.detail.pending") : "–",
      tone: d.state === "error" ? "err" : undefined,
    },
    { label: t("monitor.detail.format"), value: d.response_format || "text" },
  ]
  if (d.tools?.length) {
    rows.push({
      label: t("monitor.detail.tools"),
      value: String(d.tools.length),
      tip: d.tools.map((tool) => tool.name ?? "").join(", "),
    })
  }
  rows.push({ label: t("monitor.detail.request"), value: String(d.id ?? "–") })
  return rows
}

/* ---------- the reader's copy payload (vanilla `copyable`) ---------- */

export function copyableText(d: MonitorRequestRecord, view: ReaderView): string {
  if (view === "input") return d.input ?? ""
  if (view === "response") return d.response ?? ""
  return d.output ?? d.reasoning ?? ""
}

/** The error turn's text: `{message}` bodies and bare strings both render. */
export function errorText(d: MonitorRequestRecord): string {
  if (d.error == null) return ""
  return typeof d.error === "string" ? d.error : (d.error.message ?? "")
}

/** Clipboard with the vanilla fallback: plain http on a LAN address has no clipboard API. */
export async function copyToClipboard(text: string): Promise<boolean> {
  let ok = false
  try {
    if (navigator.clipboard && isSecureContext) {
      await navigator.clipboard.writeText(text)
      ok = true
    }
  } catch {
    /* fall through to the textarea trick */
  }
  if (!ok) {
    const ta = document.createElement("textarea")
    ta.value = text
    ta.style.cssText = "position:fixed;opacity:0"
    document.body.append(ta)
    ta.select()
    try {
      ok = document.execCommand("copy")
    } catch {
      ok = false
    }
    ta.remove()
  }
  return ok
}
