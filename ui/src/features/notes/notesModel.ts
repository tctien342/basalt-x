/**
 * The notes tab's pure model — ported from serve/web/notes.js (the behavioural
 * spec) with every assertion of serve/tests/test_web_notes.cjs kept in
 * __tests__/notesModel.test.ts. Data in, values out; no DOM, no fetching.
 *
 * Rendering rule (vanilla: "textContent and created elements only"): every
 * string here is data — the components render it as text, and <mark>
 * highlights come from highlightSegments(), never from markup in the data.
 */
import type { DreamRun, DreamState, DreamStep, InboxItem, NotesOverview, NoteSummary } from "@/api/types"
import { t } from "@/lib/strings"

/* ---- constants (vanilla notes.js) ---- */

export const PAGE = 50
export const SEARCH_MAX = 20
export const STALE_DAYS = 14
export const TOKEN_CAP = 2048
export const TEXT_MAX = 1000
export const KINDS = ["fact", "pref", "decision", "mistake"] as const
export const SORTS = ["updated", "hits", "created"] as const
export type NoteSort = (typeof SORTS)[number]

/** The editor's read fields (vanilla renderEditor's read()). */
export interface NoteFields {
  title: string
  text: string
  category: string
  kind: string
}

const num = (v: unknown): v is number => typeof v === "number" && Number.isFinite(v)
const p2 = (n: number) => String(n).padStart(2, "0")

/* ---- formatting ---- */

/** "2026-12-16 01:00" — the vanilla `when()` (local time, minute precision). */
export function when(sec: number | null | undefined): string {
  if (!num(sec)) return "-"
  const d = new Date(sec * 1000)
  return `${d.getFullYear()}-${p2(d.getMonth() + 1)}-${p2(d.getDate())} ${p2(d.getHours())}:${p2(d.getMinutes())}`
}

/** "20.0 KiB" — the vanilla `size()`. */
export function size(n: number | null | undefined): string {
  if (!num(n)) return "-"
  if (n >= 1048576) return `${(n / 1048576).toFixed(1)} MiB`
  if (n >= 1024) return `${(n / 1024).toFixed(1)} KiB`
  return `${n} B`
}

/** Sum of the finite numbers of a counter object — the vanilla `total()`. */
export function total(o: Record<string, number> | null | undefined): number {
  if (!o || typeof o !== "object") return 0
  return Object.values(o).reduce((acc, n) => acc + (num(n) ? n : 0), 0)
}

/** The note number of "mistakes#7" (7); null when the id carries none. */
export function noteNum(id: string | number | null | undefined): number | null {
  const n = Number(String(id ?? "").split("#").pop())
  return Number.isInteger(n) && n > 0 ? n : null
}

/* ---- routing (vanilla parseRoute / routeHash) ---- */

export interface NotesRoute {
  /** "" = default category, a slug, or "all" / "deleted" / "inbox". */
  cat: string
  /** The note number, or null. */
  id: number | null
}

/** #notes[/<cat>[/<n>]] -> { cat, id }; cat/url-decoded, "all"/"deleted" special. */
export function parseRoute(hash: string): NotesRoute {
  const parts = String(hash || "")
    .replace(/^#\/?/, "")
    .split("/")
  if (parts[0].toLowerCase() !== "notes") return { cat: "", id: null }
  let cat = parts[1] || ""
  try {
    cat = decodeURIComponent(cat)
  } catch {
    /* keep the raw segment */
  }
  const n = parts[2] && /^\d+$/.test(parts[2]) ? Number(parts[2]) : null
  return { cat, id: n !== null && n > 0 ? n : null }
}

export function routeHash(cat: string, id: string | number | null): string {
  const n = noteNum(id)
  return !cat ? "#notes" : `#notes/${encodeURIComponent(cat)}${n ? `/${n}` : ""}`
}

/* ---- keyboard (vanilla keyAction) ---- */

export interface KeyContext {
  tab: string
  drawer: boolean
  /** Focus is in a form field (input/textarea/select/contentEditable). */
  typing: boolean
  /** Focus is in the chat panel. */
  chat: boolean
  editing: boolean
  q: string
  searchFocus: boolean
  canEdit: boolean
  narrow: boolean
  /** A note (or the editor) is shown over the list. */
  open: boolean
}

export interface KeyEventLike {
  key: string
  ctrlKey?: boolean
  metaKey?: boolean
  altKey?: boolean
  shiftKey?: boolean
  defaultPrevented?: boolean
  isComposing?: boolean
}

/**
 * The action a key stands for on the notes tab, or null. Esc cascades
 * drawer → editor → search → narrow back; Ctrl/Cmd+Enter saves the editor;
 * / j k e n work only outside fields, the drawer, chat and other tabs.
 */
export function keyAction(ev: KeyEventLike | null, c: KeyContext | null): string | null {
  if (!ev || !c || c.tab !== "notes" || c.chat || ev.defaultPrevented || ev.isComposing) return null
  const k = ev.key
  if (k === "Escape") {
    if (c.drawer) return "close-drawer"
    if (c.editing) return "cancel-edit"
    if (c.q || c.searchFocus) return "clear-search"
    return c.narrow && c.open ? "back" : null
  }
  if (k === "Enter" && (ev.ctrlKey || ev.metaKey) && !ev.altKey) return c.editing && !c.drawer ? "save" : null
  if (ev.ctrlKey || ev.metaKey || ev.altKey || ev.shiftKey || c.typing || c.drawer) return null
  if (k === "/") return "focus-search"
  if (c.editing) return null
  if (k === "j") return "next"
  if (k === "k") return "prev"
  if (k === "e") return c.canEdit ? "edit" : null
  if (k === "n") return "new"
  return null
}

/* ---- search text (vanilla highlight / snippet / queryWords) ---- */

const escRe = (s: string) => s.replace(/[.*+?^${}()|[\]\\]/g, "\\$&")

/** Unique query words of 2+ characters, longest first — the vanilla queryWords(). */
export function queryWords(q: string): string[] {
  return [...new Set(String(q || "").toLowerCase().split(/\s+/).filter((w) => w.length >= 2))].sort(
    (a, b) => b.length - a.length,
  )
}

export interface HighlightSegment {
  text: string
  mark: boolean
}

/**
 * Splits `text` into text/mark segments: each query word, case-insensitive,
 * regex characters escaped, marks never nested (the vanilla highlight(), which
 * fills a box with text nodes and <mark> elements only).
 */
export function highlightSegments(text: string | null | undefined, query: string): HighlightSegment[] {
  const s = String(text ?? "")
  const words = queryWords(query)
  if (!words.length) return s ? [{ text: s, mark: false }] : []
  const re = new RegExp(words.map(escRe).join("|"), "gi")
  const out: HighlightSegment[] = []
  let at = 0
  let m: RegExpExecArray | null
  while ((m = re.exec(s))) {
    if (m.index > at) out.push({ text: s.slice(at, m.index), mark: false })
    out.push({ text: m[0], mark: true })
    at = m.index + m[0].length
  }
  if (at < s.length) out.push({ text: s.slice(at), mark: false })
  return out
}

/** A one-line window of `text` showing the first query match (row preview). */
export function snippet(text: string | null | undefined, query: string): string {
  const s = String(text ?? "").replace(/\s+/g, " ")
  const words = queryWords(query)
  if (!words.length) return s
  const i = s.search(new RegExp(words.map(escRe).join("|"), "i"))
  return i > 48 ? "…" + s.slice(i - 24) : s
}

/* ---- staleness / relative time / selection movement ---- */

export function isStale(n: NoteSummary | null, nowSec: number): boolean {
  return (
    !!n &&
    !n.deleted &&
    !((n.hits ?? 0) > 0) &&
    num(n.created) &&
    n.created < nowSec - STALE_DAYS * 86400
  )
}

export function relTime(sec: number | null | undefined, nowSec: number): string {
  if (!num(sec)) return "-"
  const d = Math.max(0, nowSec - sec)
  if (d < 60) return "just now"
  if (d < 3600) return `${Math.floor(d / 60)}m ago`
  if (d < 86400) return `${Math.floor(d / 3600)}h ago`
  if (d < 30 * 86400) return `${Math.floor(d / 86400)}d ago`
  if (d < 365 * 86400) return `${Math.floor(d / (30 * 86400))}mo ago`
  return `${Math.floor(d / (365 * 86400))}y ago`
}

/** The id `delta` away from `cur` in `ids`, stopping at both ends. */
export function moveSel(ids: (number | null)[] | null, cur: number | null, delta: number): number | null {
  if (!ids || !ids.length) return null
  const i = ids.indexOf(cur)
  if (i < 0) return delta > 0 ? ids[0] : ids[ids.length - 1]
  return ids[Math.min(ids.length - 1, Math.max(0, i + delta))]
}

/* ---- grouping (vanilla groupResults / splitResults) ---- */

export interface ResultGroup {
  cat: string
  rows: NoteSummary[]
}

/** Rows grouped by category in `order`; unknown categories follow, by slug. */
export function groupResults(rows: NoteSummary[] | null | undefined, order: string[]): ResultGroup[] {
  const by = new Map<string, NoteSummary[]>()
  for (const r of rows || []) {
    const cat = r.category ?? ""
    if (!by.has(cat)) by.set(cat, [])
    by.get(cat)!.push(r)
  }
  const known = (order || []).filter((c) => by.has(c))
  const rest = [...by.keys()].filter((c) => !known.includes(c)).sort()
  return [...known, ...rest].map((cat) => ({ cat, rows: by.get(cat)! }))
}

/** Literal query-word matches vs vector neighbours ("related by meaning"). */
export function splitResults(
  rows: NoteSummary[] | null | undefined,
  query: string,
): { literal: NoteSummary[]; related: NoteSummary[] } {
  const words = queryWords(query)
  if (!words.length) return { literal: rows || [], related: [] }
  const hit = (n: NoteSummary) => {
    const s = `${n.title ?? ""}\n${n.text ?? ""}`.toLowerCase()
    return words.some((w) => s.includes(w))
  }
  const literal: NoteSummary[] = []
  const related: NoteSummary[] = []
  for (const n of rows || []) (hit(n) ? literal : related).push(n)
  return { literal, related }
}

/* ---- labels / rail / empty states ---- */

/** One rule for every place a category is named: first letter capitalized. */
export function catLabel(c: string | null | undefined): string {
  if (c === "all") return t("notes.allNotes")
  if (c === "inbox") return t("notes.inbox")
  const s = String(c ?? "")
  return s.charAt(0).toUpperCase() + s.slice(1)
}

/** Rail order: global, mistakes, the others by slug. */
export function railOrder(ov: NotesOverview | null | undefined): string[] {
  const cats = ((ov?.stats?.categories ?? []) as Array<{ slug?: string }>)
    .map((c) => c.slug)
    .filter((s): s is string => !!s && s !== "global" && s !== "mistakes")
    .sort()
  return ["global", "mistakes", ...cats]
}

export function emptyText(cat: string, q: string): string {
  if (q) return t("notes.emptySearch", { q })
  if (cat === "deleted") return t("notes.emptyDeleted")
  if (cat === "inbox") return t("notes.inboxEmpty")
  return cat === "all"
    ? t("notes.emptyAll")
    : t("notes.emptyCategory", { cat: catLabel(cat) })
}

/* ---- dream schedule (vanilla zoned / zoneOffset / nextWindow / windowLabel) ---- */

function zoned(ms: number, tz: string | null | undefined): Record<string, number> {
  const f = new Intl.DateTimeFormat("en-US", {
    timeZone: tz || undefined,
    hourCycle: "h23",
    year: "numeric",
    month: "numeric",
    day: "numeric",
    hour: "numeric",
    minute: "numeric",
    second: "numeric",
  })
  const o: Record<string, number> = {}
  for (const p of f.formatToParts(new Date(ms))) if (p.type !== "era") o[p.type] = Number(p.value)
  o.hour = (o.hour ?? 0) % 24
  return o
}

function zoneOffset(ms: number, tz: string | null | undefined): number {
  const p = zoned(ms, tz)
  return Date.UTC(p.year, p.month - 1, p.day, p.hour, p.minute, p.second) - Math.floor(ms / 1000) * 1000
}

/** The next start of "HH:MM-HH:MM" (wall clock in `tz`) after nowMs, as epoch ms. */
export function nextWindow(window: string | null | undefined, tz: string | null | undefined, nowMs: number): number | null {
  const m = /^\s*(\d{1,2}):(\d{2})\s*-/.exec(String(window ?? ""))
  if (!m || !num(nowMs) || +m[1] > 23 || +m[2] > 59) return null
  try {
    const p = zoned(nowMs, tz)
    for (let add = 0; add < 3; add++) {
      const wall = Date.UTC(p.year, p.month - 1, p.day + add, +m[1], +m[2])
      const time = wall - zoneOffset(wall - zoneOffset(nowMs, tz), tz)
      if (time > nowMs) return time
    }
  } catch {
    /* unknown time zone */
  }
  return null
}

/** "01:00 GMT+7": the next window start as wall clock in the DREAM's zone. */
export function windowLabel(window: string | null | undefined, tz: string | null | undefined, nowMs: number): string | null {
  const nx = nextWindow(window, tz, nowMs)
  if (nx === null) return null
  try {
    const parts = new Intl.DateTimeFormat("en-US", {
      timeZone: tz || undefined,
      hourCycle: "h23",
      hour: "2-digit",
      minute: "2-digit",
      timeZoneName: "short",
    }).formatToParts(new Date(nx))
    const o: Record<string, string> = {}
    for (const p of parts) o[p.type] = p.value
    return `${o.hour === "24" ? "00" : o.hour}:${o.minute} ${o.timeZoneName || tz || ""}`.trim()
  } catch {
    return null
  }
}

/** The dream chip text: "Dream idle · next 01:00 · last: 3 ops". */
export function chipText(d: DreamState | null, last: DreamRun | null | undefined, nowMs: number): string {
  if (!d) return ""
  let s: string
  if (d.active) s = `Dream running${d.step ? ` · ${d.step}` : ""}`
  else {
    const nx = windowLabel(d.window, d.tz, nowMs)
    s = `Dream idle · ${nx ? `next ${nx}` : `window ${d.window ?? "-"}${d.tz ? ` ${d.tz}` : ""}`}`
  }
  if (last)
    s += last.cancelled
      ? " · last: cancelled"
      : last.nothing
        ? " · last: nothing to tidy"
        : ` · last: ${total(last.applied)} ops`
  return s
}

/** The drawer's state line: "idle · next … · window … · idle N min" / "running · …". */
export function dreamLabel(d: DreamState | null, nowMs?: number): string {
  if (!d) return "not configured"
  if (!d.active) {
    const nx = windowLabel(d.window, d.tz, nowMs ?? Date.now())
    return `idle${nx ? ` · next ${nx}` : ""} · window ${d.window ?? "-"} ${d.tz ?? ""} · idle ${d.idle_min ?? "-"} min`
  }
  return `running${d.step ? ` · ${d.step}` : ""}${num(d.started) ? ` · since ${when(d.started)}` : ""}`
}

/* ---- dream runs (vanilla runTime / stepsOf / runLine / STEP_MARK / counts) ---- */

/** The dream run id is its UTC start: 20261216T031200Z -> the `when()` line. */
export function runTime(id: string | null | undefined): string {
  const m = /^(\d{4})(\d\d)(\d\d)T(\d\d)(\d\d)(\d\d)Z$/.exec(String(id))
  return m ? when(Date.UTC(+m[1], +m[2] - 1, +m[3], +m[4], +m[5], +m[6]) / 1000) : String(id)
}

export const stepsOf = (r: DreamRun | null | undefined): DreamStep[] | null =>
  Array.isArray(r?.steps) ? (r!.steps as DreamStep[]) : null

/** "edit 3, merge 2" — the vanilla counts() for applied/refused maps. */
export function counts(o: Record<string, number> | null | undefined): string {
  return Object.entries(o && typeof o === "object" ? o : {})
    .filter(([, n]) => n)
    .map(([k, n]) => `${k} ${n}`)
    .join(", ")
}

export const STEP_MARK: Record<string, string> = {
  done: "✓ done",
  skipped: "– skipped",
  cancelled: "■ cancelled",
  failed: "✕ failed",
}

/** One run summary line: time · steps · calls · tokens · applied/refused · notes · global. */
export function runLine(r: DreamRun): string {
  const out = [runTime(r.run)]
  const st = stepsOf(r)
  if (st) out.push(`steps ${st.filter((x) => x && x.status !== "skipped").length}/${st.length}`)
  if ((r.calls ?? 0) > 0) out.push(`${r.calls} call${r.calls === 1 ? "" : "s"}`)
  if ((r.tokens_in ?? 0) > 0 || (r.tokens_out ?? 0) > 0) out.push(`tokens ${r.tokens_in ?? 0}/${r.tokens_out ?? 0}`)
  if (r.nothing) out.push(`Nothing to tidy: ${r.nothing}`)
  else out.push(`applied ${total(r.applied)}`, `refused ${total(r.refused)}`)
  if (num(r.notes_before) && num(r.notes_after)) out.push(`notes ${r.notes_before} → ${r.notes_after}`)
  if (num(r.global_before) && num(r.global_after)) out.push(`global ${r.global_before} → ${r.global_after} tok`)
  return out.join(" · ")
}

/** One compact step row: name, status word + glyph, why, calls, tokens, ms, applied counts. */
export function stepBits(x: DreamStep): string[] {
  const bits: string[] = []
  if (x.why) bits.push(x.why)
  if ((x.calls ?? 0) > 0) bits.push(`${x.calls} call${x.calls === 1 ? "" : "s"}`)
  if ((x.tokens_in ?? 0) > 0 || (x.tokens_out ?? 0) > 0) bits.push(`tokens ${x.tokens_in ?? 0}/${x.tokens_out ?? 0}`)
  if (num(x.ms)) bits.push(x.ms >= 1000 ? `${(x.ms / 1000).toFixed(1)} s` : `${x.ms} ms`)
  if (counts(x.applied)) bits.push(`applied ${counts(x.applied)}`)
  if (counts(x.refused)) bits.push(`refused ${counts(x.refused)}`)
  return bits
}

/* ---- inbox (vanilla inboxBadge / inboxOpen / inboxChanges / inboxCount) ---- */

export function inboxBadge(s: string | null | undefined): "err" | "ok" | "accent" {
  return s === "rejected" ? "err" : s === "accepted" || s === "merged" ? "ok" : "accent"
}

export const inboxOpen = (item: InboxItem | null): boolean =>
  !!item && (item.status === "processing" || item.status === "rejected")

export function inboxStatusText(s: string | null | undefined): string {
  const key = `notes.status.${s ?? ""}`
  const v = t(key as Parameters<typeof t>[0])
  return typeof v === "string" && v !== key ? v : String(s ?? "")
}

export interface InboxChange {
  field: string
  raw: unknown
  final: unknown
}

/** What the curator changed between the raw note and the final fields. */
export function inboxChanges(item: InboxItem | null): InboxChange[] {
  const r = item?.revised && typeof item.revised === "object" ? item.revised : null
  if (!r) return []
  const out: InboxChange[] = []
  for (const f of ["category", "title", "kind", "text"] as const)
    if (r[f] != null && String(r[f]) !== String(item?.[f] ?? "")) out.push({ field: f, raw: item?.[f], final: r[f] })
  return out
}

/** The inbox rail count: processing plus the rejected ones kept for review. */
export function inboxCount(ov: NotesOverview | null | undefined): number {
  const ib = ov?.stats?.inbox ?? {}
  return (num(ib.processing) ? ib.processing : 0) + (num(ib.rejected) ? ib.rejected : 0)
}

/* ---- revisions (vanilla revDiff, as data) ---- */

export interface RevDiffRow {
  kind: "del" | "add"
  text: string
}

const show = (k: string, v: unknown): string =>
  k === "deleted" && num(v) ? when(v) : typeof v === "string" ? v : JSON.stringify(v)

/** One revision's change: only the fields that differ, `key: before` / `key: after`. */
export function revDiff(r: { before?: unknown; after?: unknown }): RevDiffRow[] {
  const b = r.before && typeof r.before === "object" ? (r.before as Record<string, unknown>) : {}
  const a = r.after && typeof r.after === "object" ? (r.after as Record<string, unknown>) : {}
  const out: RevDiffRow[] = []
  for (const k of [...new Set([...Object.keys(b), ...Object.keys(a)])]) {
    if (JSON.stringify(b[k]) === JSON.stringify(a[k])) continue
    if (k in b && b[k] != null) out.push({ kind: "del", text: `${k}: ${show(k, b[k])}` })
    if (k in a && a[k] != null) out.push({ kind: "add", text: `${k}: ${show(k, a[k])}` })
  }
  return out
}