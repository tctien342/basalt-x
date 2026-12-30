/** The Notes page without React: routes, labels, search, what a write sends, inbox and dream readings. */
import type { DreamRun, DreamState, FactFields, InboxItem, NoteDetail, NotesOverview, NoteSummary } from "@/api/types"
import { ago, int, isNum } from "@/lib/format"

export const PAGE = 50, SEARCH_MAX = 20, TEXT_MAX = 1000, TITLE_MAX = 80, ABOUT_MAX = 120, MAX_TAGS = 3, STALE_DAYS = 14
export const KINDS = ["pref", "fact", "decision", "mistake"] as const
const KIND_WORDS: Record<string, string> = { pref: "Pref", fact: "Fact", decision: "Decision", mistake: "Mistake" }
/** What belongs in a note of the kind. */
export const KIND_ABOUT: Record<string, string> = { pref: "How you like things done.", fact: "Something that is so.", decision: "What was chosen, and why.", mistake: "What went wrong, so that it is not done again." }
export const kindLabel = (k: string | null | undefined): string => KIND_WORDS[k ?? ""] ?? String(k ?? "")

export const catLabel = (c: string | null | undefined): string => {
  if (c === "all") return "All notes"
  const s = String(c ?? "")
  return s.charAt(0).toUpperCase() + s.slice(1)
}
/** The views that are not a place a note can live in. */
export const isView = (c: string) => c === "all" || c === "deleted" || c === "inbox"

/** "general#12" -> 12 */
export function noteNum(id: string | number | null | undefined): number | null {
  const n = Number(String(id ?? "").split("#").pop())
  return Number.isInteger(n) && n > 0 ? n : null
}

export interface Where { kind?: string; tag?: string; q?: string; create?: boolean }

export function notesPath(category: string, note?: number | null, where: Where = {}): string {
  const p = new URLSearchParams()
  if (where.q) p.set("q", where.q)
  if (where.kind) p.set("kind", where.kind)
  if (where.tag) p.set("tag", where.tag)
  if (where.create) p.set("new", "1")
  const query = p.toString()
  return `/notes/${encodeURIComponent(category)}${note ? `/${note}` : ""}${query ? `?${query}` : ""}`
}

/* ---- projects column ---- */

export interface Place { key: string; category: string; kind?: string; label: string; count: number; group: "fixed" | "project" | "view"; title?: string }

export function projects(ov: NotesOverview): string[] {
  return (ov.stats?.categories ?? []).map((c) => c.slug ?? "").filter((s) => s && s !== "global" && s !== "general").sort()
}

export function places(ov: NotesOverview): Place[] {
  const by = new Map((ov.stats?.categories ?? []).map((c) => [c.slug, c]))
  const of = (slug: string, group: Place["group"]): Place => {
    const c = by.get(slug), aka = c?.aliases?.length ? `Also: ${c.aliases.join(", ")}` : ""
    return { key: slug, category: slug, label: catLabel(slug), count: c?.live ?? 0, group, title: [c?.about, aka].filter(Boolean).join("\n") || undefined }
  }
  const inbox = ov.stats?.inbox
  return [
    of("global", "fixed"), of("general", "fixed"),
    ...projects(ov).map((s) => of(s, "project")),
    { key: "inbox", category: "inbox", label: "Inbox", count: (inbox?.processing ?? 0) + (inbox?.rejected ?? 0), group: "view", title: "Notes waiting for the curator, and notes it rejected" },
    { key: "all:mistake", category: "all", kind: "mistake", label: "All mistakes", count: ov.kinds?.mistake ?? 0, group: "view" },
    { key: "all", category: "all", label: "All notes", count: ov.stats?.live ?? 0, group: "view" },
    { key: "deleted", category: "deleted", label: "Deleted", count: ov.stats?.deleted ?? 0, group: "view" },
  ]
}

export const placeKey = (category: string, kind: string, tag: string) => (category === "all" && kind === "mistake" && !tag ? "all:mistake" : category)

/* ---- search text ---- */

const queryWords = (q: string) => [...new Set(q.toLowerCase().split(/\s+/).filter((w) => w.length >= 2))].sort((a, b) => b.length - a.length)
const wordsRe = (words: string[], flags: string) => new RegExp(words.map((w) => w.replace(/[.*+?^${}()|[\]\\]/g, "\\$&")).join("|"), flags)

/** `text` cut into plain and matching pieces; matching pieces are the odd ones. */
export function marks(text: string, q: string): string[] {
  const words = queryWords(q)
  return words.length ? text.split(new RegExp(`(${wordsRe(words, "i").source})`, "i")) : [text]
}

/** Two lines of preview that include the first match. */
export function snippet(text: string, q: string): string {
  const s = text.replace(/\s+/g, " "), words = queryWords(q)
  if (!words.length) return s
  const i = s.search(wordsRe(words, "i"))
  return i > 60 ? `…${s.slice(i - 30)}` : s
}

export interface Group { label: string; rows: NoteSummary[]; related: boolean }

/** Search results: literal matches by project (in the column's order), then what only matches by meaning. */
export function searchGroups(rows: NoteSummary[], q: string, order: string[]): Group[] {
  const words = queryWords(q)
  const literal = (n: NoteSummary) => !words.length || words.some((w) => `${n.title ?? ""}\n${n.text ?? ""}`.toLowerCase().includes(w))
  const by = new Map<string, NoteSummary[]>()
  for (const n of rows.filter(literal)) by.set(n.category ?? "", [...(by.get(n.category ?? "") ?? []), n])
  const cats = [...order.filter((c) => by.has(c)), ...[...by.keys()].filter((c) => !order.includes(c)).sort()]
  const groups = cats.map((c) => ({ label: catLabel(c), rows: by.get(c)!, related: false }))
  const related = rows.filter((n) => !literal(n))
  return related.length ? [...groups, { label: "Related by meaning", rows: related, related: true }] : groups
}

/** The row `step` away from the current one, stopping at both ends. */
export function moveSel(ids: number[], current: number | null, step: 1 | -1): number | null {
  if (!ids.length) return null
  const i = current === null ? -1 : ids.indexOf(current)
  if (i < 0) return step > 0 ? ids[0] : ids[ids.length - 1]
  return ids[Math.min(ids.length - 1, Math.max(0, i + step))]
}

export const isStale = (n: NoteSummary, now = Date.now() / 1000) => !n.deleted && !n.hits && isNum(n.created) && n.created < now - STALE_DAYS * 86_400

export const dateTime = (s: unknown): string => (isNum(s) ? new Date(s * 1000).toLocaleString([], { dateStyle: "medium", timeStyle: "short" }) : "–")

/* ---- what a write sends ---- */

export interface Fields { title: string; category: string; kind: string; tags: string[]; text: string }

/** "#Git, testing" -> ["git", "testing"] */
export const slugs = (s: string): string[] => [...new Set(s.split(/[\s,]+/).map((x) => x.replace(/^#+/, "").toLowerCase()).filter(Boolean))]

export function fieldsOf(n: NoteSummary | undefined, defaults: { category: string; kind: string }): Fields {
  return {
    title: n?.title ?? "", category: n?.category ?? defaults.category, kind: n?.kind ?? defaults.kind,
    tags: Array.from({ length: MAX_TAGS }, (_, i) => n?.tags?.[i] ?? ""), text: n?.text ?? "",
  }
}

const clean = (f: Fields) => ({ title: f.title.trim(), category: f.category.trim(), kind: f.kind, tags: slugs(f.tags.join(",")), text: f.text })

export function createBody(f: Fields): Record<string, unknown> {
  const { title, category, kind, tags, text } = clean(f)
  return { category, kind, text, ...(title ? { title } : {}), ...(tags.length ? { tags } : {}) }
}

/** Only what was changed since the editor opened, so an edit made elsewhere in another field survives. Null: nothing. */
export function editBody(id: string, before: Fields, after: Fields): Record<string, unknown> | null {
  const a = clean(before), b = clean(after), body: Record<string, unknown> = {}
  for (const k of ["title", "category", "kind", "tags", "text"] as const) if (JSON.stringify(a[k]) !== JSON.stringify(b[k])) body[k] = b[k]
  return Object.keys(body).length ? { id, ...body } : null
}

export function projectBody(category: string, before: { about: string; aliases: string[] }, about: string, aliases: string): Record<string, unknown> | null {
  const names = slugs(aliases), body: Record<string, unknown> = {}
  if (about.trim() !== before.about) body.about = about.trim()
  if (JSON.stringify(names) !== JSON.stringify(before.aliases)) body.aliases = names
  return Object.keys(body).length ? { category, ...body } : null
}

/* ---- facts ---- */

/** The name of their switch among the server's tools. */
export const FACTS = "facts"
/** Who gets them, and how the switch says it. */
export const FACTS_WHO = {
  off: { label: "Nobody", about: "Switched off for every alias.", set: { enabled: false } },
  chosen: { label: "Chosen aliases", about: "An alias gets them when it is switched on there, under Tools.", set: { enabled: true, default: false } },
  all: { label: "Every alias", about: "Every alias gets them that is not switched off itself.", set: { enabled: true, default: true } },
} as const
export const factsWho = (t: { enabled: boolean; default: boolean }): keyof typeof FACTS_WHO => (!t.enabled ? "off" : t.default ? "all" : "chosen")

export interface FactForm { name: string; relation: string; answer: string; names: string; words: string }
export const factForm = (f: FactFields): FactForm => ({ name: f.name, relation: f.relation, answer: f.answer, names: f.names.join(", "), words: f.words.join(", ") })
/** Only what was changed; null: nothing. */
export function factChange(f: FactFields, form: FactForm): Partial<FactFields> | null {
  const list = (s: string) => [...new Set(s.split(",").map((x) => x.trim()).filter(Boolean))]
  const now: FactFields = { name: form.name.trim(), relation: form.relation, answer: form.answer.trim(), names: list(form.names), words: list(form.words) }
  const out = Object.fromEntries(Object.entries(now).filter(([k, v]) => JSON.stringify(v) !== JSON.stringify(f[k as keyof FactFields])))
  return Object.keys(out).length ? out : null
}

/* ---- revisions and inbox ---- */

const FIELD_WORDS: Record<string, string> = { title: "Title", text: "Text", kind: "Kind", tags: "Tags", category: "Project", deleted: "Deleted", replaced_by: "Replaced by", about: "Line", aliases: "Aliases", slug: "Name", verdict: "Followed" }

function shown(key: string, v: unknown): string {
  if (v === null || v === undefined || v === "") return ""
  if (key === "deleted" && isNum(v)) return dateTime(v)
  if (key === "kind") return kindLabel(String(v))
  if (key === "verdict") return String(v).split("\n")[0] === "follow" ? "Yes" : "No"
  if (Array.isArray(v)) return v.join(", ")
  return typeof v === "object" ? JSON.stringify(v) : String(v)
}

export interface Change { field: string; before: string; after: string }

/** The fields one revision changed. */
export function changes(before: Record<string, unknown> | null | undefined, after: Record<string, unknown> | null | undefined): Change[] {
  const b = before ?? {}, a = after ?? {}
  return [...new Set([...Object.keys(b), ...Object.keys(a)])]
    .map((k) => ({ field: FIELD_WORDS[k] ?? k, before: shown(k, b[k]), after: shown(k, a[k]) }))
    .filter((c) => c.before !== c.after)
}

/** One text turned into another, in pieces: the words both have, those that went and those that came. */
export function wordDiff(before: string, after: string): { text: string; was: "same" | "gone" | "new" }[] {
  const a = before.match(/\s+|[^\s]+/g) ?? [], b = after.match(/\s+|[^\s]+/g) ?? []
  // common[i][j]: how many pieces the rests from i and j have in common
  const common = Array.from({ length: a.length + 1 }, () => new Uint16Array(b.length + 1))
  for (let i = a.length - 1; i >= 0; i--) for (let j = b.length - 1; j >= 0; j--) common[i][j] = a[i] === b[j] ? common[i + 1][j + 1] + 1 : Math.max(common[i + 1][j], common[i][j + 1])
  const gone: string[] = [], came: string[] = [], out: { text: string; was: "same" | "gone" | "new" }[] = []
  // a space alone between two changed words belongs to the change
  const flush = () => { if (gone.length) out.push({ text: gone.join(""), was: "gone" }); if (came.length) out.push({ text: came.join(""), was: "new" }); gone.length = came.length = 0 }
  for (let i = 0, j = 0; i < a.length || j < b.length;) {
    if (i < a.length && j < b.length && a[i] === b[j]) {
      if (!a[i].trim() && (gone.length || came.length) && i + 1 < a.length && j + 1 < b.length && a[i + 1] !== b[j + 1]) { gone.push(a[i]); came.push(b[j]) }
      else { flush(); const last = out.at(-1); if (last?.was === "same") last.text += a[i]; else out.push({ text: a[i], was: "same" }) }
      i++; j++
    } else if (j >= b.length || (i < a.length && common[i + 1][j] >= common[i][j + 1])) gone.push(a[i++])
    else came.push(b[j++])
  }
  flush()
  return out
}

/** Where the nearest notes stand around the open one, from their closeness (highest first): a turn outwards, the first next to it. */
export function orbit(scores: number[]): { angle: number; r: number }[] {
  const top = scores[0] ?? 0, wide = Math.max(top - (scores.at(-1) ?? 0), 0.02)
  return scores.map((s, i) => ({ angle: ((i * 360) / scores.length - 60) * (Math.PI / 180), r: 36 + ((top - s) / wide) * 60 }))
}

export const INBOX_STATUS: Record<string, { word: string; tone: "warn" | "ok" | "err" | "neutral" }> = {
  processing: { word: "Waiting", tone: "warn" }, accepted: { word: "Accepted", tone: "ok" }, merged: { word: "Merged", tone: "ok" }, rejected: { word: "Rejected", tone: "err" },
}
export const inboxStatus = (s: string | undefined) => INBOX_STATUS[s ?? ""] ?? { word: s ?? "", tone: "neutral" as const }
export const canRestore = (i: InboxItem) => i.status === "processing" || i.status === "rejected"

export interface Version { category: string; title: string; kind: string; tags: string[]; text: string }

export function rawVersion(i: InboxItem): Version {
  return { category: i.category ?? "", title: i.title ?? "", kind: i.kind ?? "", tags: i.tags ?? [], text: i.text ?? "" }
}

/** What the curator made of the note (null before it has), and which fields differ from what the agent wrote. */
export function curated(i: InboxItem): { version: Version; changed: Set<keyof Version> } | null {
  if (!i.revised) return null
  const raw = rawVersion(i), version = { ...raw }, changed = new Set<keyof Version>()
  for (const k of ["category", "title", "kind", "tags", "text"] as const) {
    const v = i.revised[k]
    if (v === null || v === undefined || String(v) === String(raw[k])) continue
    changed.add(k)
    Object.assign(version, { [k]: v })
  }
  return { version, changed }
}

/* ---- dream ---- */

export const total = (o: Record<string, number> | undefined | null): number => Object.values(o ?? {}).reduce((t, n) => t + (isNum(n) ? n : 0), 0)
export const counts = (o: Record<string, number> | undefined | null): string => Object.entries(o ?? {}).filter(([, n]) => n).map(([k, n]) => `${k} ${n}`).join(", ")
export const plural = (n: number, word: string) => `${int(n)} ${word}${n === 1 ? "" : "s"}`

/** A run's id is its UTC start, 20261216T031200Z, and behind that the name of the notes it went over (none for the shared ones). */
export function runEpoch(id: string | undefined): number | null {
  const m = /^(\d{4})(\d\d)(\d\d)T(\d\d)(\d\d)(\d\d)Z(?:-|$)/.exec(id ?? "")
  return m ? Date.UTC(+m[1], +m[2] - 1, +m[3], +m[4], +m[5], +m[6]) / 1000 : null
}

export function runResult(r: DreamRun): string {
  if (r.cancelled) return `Cancelled after ${plural(total(r.applied), "change")}`
  if (r.nothing) return `Nothing to tidy: ${r.nothing}`
  const refused = total(r.refused)
  return `${plural(total(r.applied), "change")}${refused ? `, ${refused} refused` : ""}`
}

function zoned(ms: number, tz: string | undefined): Record<string, number> {
  const f = new Intl.DateTimeFormat("en-US", { timeZone: tz || undefined, hourCycle: "h23", year: "numeric", month: "numeric", day: "numeric", hour: "numeric", minute: "numeric", second: "numeric" })
  const o: Record<string, number> = {}
  for (const p of f.formatToParts(new Date(ms))) o[p.type] = Number(p.value)
  o.hour %= 24
  return o
}
const zoneOffset = (ms: number, tz: string | undefined) => { const p = zoned(ms, tz); return Date.UTC(p.year, p.month - 1, p.day, p.hour, p.minute, p.second) - Math.floor(ms / 1000) * 1000 }

/** The next start of "HH:MM-HH:MM" (wall clock in `tz`) after now, in epoch ms; null when unknown. */
export function nextWindow(window: string | null | undefined, tz: string | null | undefined, now: number): number | null {
  const m = /^\s*(\d{1,2}):(\d{2})\s*-/.exec(window ?? "")
  if (!m || +m[1] > 23 || +m[2] > 59) return null
  const zone = tz || undefined
  try {
    const p = zoned(now, zone)
    for (let add = 0; add < 3; add++) {
      const wall = Date.UTC(p.year, p.month - 1, p.day + add, +m[1], +m[2])
      const t = wall - zoneOffset(wall - zoneOffset(now, zone), zone)
      if (t > now) return t
    }
  } catch { /* unknown time zone */ }
  return null
}

/** "20:00": the next start, on the viewer's clock. */
export function nextRun(d: DreamState, now = Date.now()): string | null {
  const next = nextWindow(d.window, d.tz, now)
  if (next === null) return null
  return new Intl.DateTimeFormat("en-GB", { hourCycle: "h23", hour: "2-digit", minute: "2-digit" }).format(new Date(next))
}

/** The one line on the page: when the dream ran and what it did. `last`: null when it never ran, undefined while that is loading. */
export function dreamLine(d: DreamState, last: DreamRun | null | undefined, now = Date.now()): string {
  if (d.active) return `Dream running${d.step ? `: ${d.step}` : ""}`
  const at = last && runEpoch(last.run)
  const ran = last ? `Tidied ${ago(at, now / 1000)}: ${runResult(last).replace(/^./, (c) => c.toLowerCase())}${last.undone ? " (undone)" : ""}` : last === null ? "No dream run yet" : "Dream"
  const next = nextRun(d, now)
  return next ? `${ran} · next ${next}` : ran
}

/** The steps of a run in their order (serve/dream.py), as somebody watching would say them. */
export const DREAM_STAGES = ["Sorting", "Duplicates", "Projects", "Tags", "Global block"]
const STEPS = ["taxonomy", "duplicates", "category", "tags", "global"]

/** Where a running dream is: `at` is -1 while it only starts. */
export function dreamStage(step: string | null | undefined): { at: number; detail: string; paused: boolean } {
  const paused = !!step?.includes("(paused"), [word = "", ...rest] = (step ?? "").replace(/ \(.*/, "").split(" "), at = STEPS.indexOf(word)
  return { at, detail: word === "category" && rest.length ? catLabel(rest.join(" ")) : "", paused }
}

/** Did the open note change since this copy was taken? */
export const changedElsewhere = (base: NoteSummary, now: NoteDetail | undefined) => !!now && (now.revs !== base.revs || now.updated !== base.updated || now.deleted !== base.deleted)
