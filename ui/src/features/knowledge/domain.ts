/** The server's shapes (serve/knowledge/center.py) and how a source is said in words. No React. */
import { ago, duration, int } from "@/lib/format"

export interface Check { at: number; ok: boolean; error?: string; new?: number; changed?: number; removed?: number; failed?: number; seconds?: number | null }
export interface Source {
  id: string; name: string; kind: "link" | "upload"; link: string | null; how: string; licence: string | null; commit: string | null
  every_h: number; pages: number; chars: number; version: number; changed: number | null; note: string; created: number
  state: "idle" | "waiting" | "checking"; progress: { done: number; total: number } | null; last: Check | null; next: number | null
}
export interface PageRow { key: string; title: string; sha: string | null; chars: number | null; fetched: number | null; error: string | null; url: string | null }
export interface VersionRow { v: number; at: number; pages: number; commit: string | null; new: number; changed: number; removed: number }
export interface SourceDetail extends Source { checks: Check[]; versions: VersionRow[]; page_list: PageRow[] }
export interface Overview { available: boolean; reason: string | null; sources: Source[]; files?: string[]; upload_mib?: number }
export interface Look {
  link: string; kind: string; how: string; name: string; licence: string | null; pages: number | null; limit: number; links: number | null; sample: string[]; same: string | null
}

export const INTERVALS = [{ h: 6, label: "every 6 hours" }, { h: 24, label: "every day" }, { h: 168, label: "every week" }, { h: 0, label: "only when I ask" }]
/** The choices with the one a source has, which the chat or the API may have set to something else. */
export const intervals = (h: number) => (INTERVALS.some((x) => x.h === h) ? INTERVALS : [...INTERVALS, { h, label: `every ${h} hours` }])

export const count = (n: number, one: string) => `${int(n)} ${n === 1 ? one : `${one}s`}`
export const things = (s: Pick<Source, "kind">) => (s.kind === "upload" ? "file" : "page")

/** What a check found: "2 new, 1 changed", "nothing new". */
export function foundText(c: Pick<Check, "new" | "changed" | "removed">): string {
  return [c.new ? `${int(c.new)} new` : "", c.changed ? `${int(c.changed)} changed` : "", c.removed ? `${int(c.removed)} removed` : ""].filter(Boolean).join(", ") || "nothing new"
}

/** The state line of a source, with its tone. */
export function stateText(s: Source, now = Date.now() / 1000): { text: string; tone: "read" | "ok" | "warn" | "err" | "neutral"; live?: boolean } {
  if (s.state === "checking") return { text: s.progress?.total ? `Reading, ${int(s.progress.done)} of ${int(s.progress.total)}` : "Reading", tone: "read", live: true }
  if (s.state === "waiting") return { text: "Waiting to be read", tone: "neutral" }
  if (s.kind === "upload") return s.pages ? { text: "Ready", tone: "ok" } : { text: "No files yet", tone: "neutral" }
  if (!s.last) return { text: "Not read yet", tone: "neutral" }
  if (!s.last.ok) return { text: s.pages ? "Last check failed" : "Could not be read", tone: s.pages ? "warn" : "err" }
  return { text: `Checked ${ago(s.last.at, now)}`, tone: "ok" }
}

/** When it is read again by itself. */
export function nextText(s: Source, now = Date.now() / 1000): string {
  if (s.kind === "upload" || s.state !== "idle") return ""
  if (s.next === null) return "read again only when you ask"
  return s.next <= now + 60 ? "read again in a moment" : `read again in ${duration(s.next - now).replace(/ \d+ s$/, "")}`
}

/** What a link holds, before it is added. */
export function lookText(l: Look): string {
  if (l.pages === null) return l.links ? `At least ${count(l.links + 1, "page")}, found by ${l.how}` : "One page"
  if (l.pages === 1) return "One page"
  return `${count(l.pages, "page")} from ${l.how}${l.pages > l.limit ? `. The first ${int(l.limit)} are read: link to a part of it for the rest` : ""}`
}
