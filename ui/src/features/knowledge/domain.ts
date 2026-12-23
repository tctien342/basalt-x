/** The server's shapes (serve/knowledge/center.py) and how a source is said in words. No React. */
import { ago, duration, int } from "@/lib/format"

export interface Check { at: number; ok: boolean; error?: string; new?: number; changed?: number; removed?: number; failed?: number; seconds?: number | null }
export interface Learn { languages: string[]; facts: number; night: boolean; subject: string; /** Different questions trained for a fact. */ wordings?: number; /** Languages that are only tested. */ test_in?: string[] }
export interface Learnt {
  v?: number; at?: number; facts?: number; pages?: number; of?: number; rows?: number; test?: Partial<Record<"wording" | "update" | "sentence" | "free" | "unnamed" | "two" | "stay", number>>
  /** Of all candidates: found on the pages, known to the model already, left for lack of room, the same as another, contradicting another, refused by the checker; sections whose answer could not be read. */
  found?: number; known?: number; left?: number; same?: number; against?: number; out?: number; unread?: number
  languages?: string[]; test_in?: string[]; subject?: string; by?: By; seconds?: number; error: string | null
  /** Replies of the writer or checker that were empty or cut. */
  cut?: { replies: number; last: string } | null
}
/** Which model wrote and which checked: `at` is "this engine" or the endpoint's host. */
export type AuthorRole = "writer" | "checker"
export type By = Record<AuthorRole, { model: string; at: string }> & { date?: number }
export interface Author { url: string; model: string; calls: number; key: boolean; public: boolean; thinking: boolean | null; temperature: number | null }
export interface EndpointLook { url: string; models: { id: string; owner: string; refused: boolean }[]; slots: number | null; calls: number; public: boolean; thinking: boolean | null; temperature: number | null }
export interface EndpointTry { page: string; seconds: number; tok_s: number; facts: number; held: number; problems: string[] }
export interface Writing { step: "facts" | "asking" | "checking" | "wordings" | "abroad"; done: number; total: number; facts: number; why: string }
export interface Wordings { answer: string; statements: string[]; questions: string[]; thoughts?: string[]; /** Only for the test: by somebody who does not know the name. */ unnamed?: string[]; chat: [string, string] | null; free: string[] }
export interface Fact { fact: string; quote: string; answer: string; /** The value the answer replaced, as the page says. */ old?: string; version: string; by?: By; forms: Record<string, Wordings | null> }
/** What becomes of a fact. "look": the models disagree about it. */
export type FactState = "in" | "look" | "left" | "known" | "same" | "dropped"
export interface FactRow { ident: string; sha: string; fact: string; /** The name the pack finds it by. */ subject?: string; quote: string; answer: string; old: string | null; version: string | null; first: string | null; by: By | null; edited: number | null; pin: boolean; page: string; url: string | null; why: string }
export interface FactsAnswer { counts: Partial<Record<FactState, number>>; facts: FactRow[] }
export interface PageText { text: string; facts: Fact[]; dropped: { fact: string; why: string }[] }
export interface Source {
  id: string; name: string; kind: "link" | "upload"; link: string | null; how: string; licence: string | null; commit: string | null
  every_h: number; pages: number; chars: number; version: number; changed: number | null; note: string; created: number
  state: "idle" | "waiting" | "checking"; progress: { done: number; total: number } | null; last: Check | null; next: number | null
  /** What the sentences call the product, until the owner says otherwise. */
  subject: string; learn: Learn | null; learnt: Learnt | null; writing: Writing | null
}
export interface PageRow { key: string; title: string; sha: string | null; chars: number | null; fetched: number | null; error: string | null; url: string | null }
export interface VersionRow { v: number; at: number; pages: number; commit: string | null; new: number; changed: number; removed: number }
export interface SourceDetail extends Source { checks: Check[]; versions: VersionRow[]; page_list: PageRow[]
  /** Facts that did not fit, by section, best first. */
  /** What the facts of the learning text are about: the words that wake a pack taught with it. */
  names?: string[]
  left?: { page: string; sha: string; section: string; n: number; facts: number }[]
}
export interface Range { min: number; max: number; default: number }
export interface Overview { available: boolean; reason: string | null; sources: Source[]; files?: string[]; upload_mib?: number; languages?: Record<string, string>; facts?: Range; wordings?: Range
  /** Languages a pack is taught in, and those its test asks in besides, until the owner says otherwise. */
  trained?: string[]; tested?: string[]
  /** null for a role: this engine. Not sent by an older server. */
  models?: Record<AuthorRole, Author | null> | null
}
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

const STEPS: Record<Writing["step"], (w: Writing) => string> = {
  facts: (w) => `Picking facts, ${int(w.facts)} from ${int(w.done)} of ${count(w.total, "section")}`,
  asking: (w) => `Asking the model what it knows already, ${int(w.done)} of ${count(w.total, "question")}`,
  checking: (w) => `Checking the chosen facts, ${int(w.done)} of ${int(w.total)}`,
  abroad: (w) => `Writing test questions in other languages, ${int(w.done)} of ${int(w.total)}`,
  wordings: (w) => `Writing the sentences, ${int(w.done)} of ${int(w.total)} done`,
}

/** Why there are fewer facts than were found: "412 found; 120 the model knows already, 9 the same as another". */
export function chosenText(l: Learnt): string {
  const parts = [[l.known, "the model knows already"], [l.left, "did not fit"], [l.same, "said the same as another"], [l.against, "contradicted another"], [l.out, "did not hold"]] as const
  const why = parts.filter(([n]) => n).map(([n, text]) => `${int(n)} ${text}`)
  return l.found ? `${count(l.found, "fact")} found${why.length ? `: ${why.join(", ")}` : ""}` : ""
}

/** What the model wrote of it for a pack, or what it does about it now. */
export function learntText(s: Source): string {
  const w = s.writing
  if (w) return w.why || STEPS[w.step](w)
  const l = s.learnt
  if (!l?.v) return ""
  return `${count(l.facts ?? 0, "fact")} from ${int(l.pages)} of ${count(l.of ?? 0, things(s))}${l.v !== s.version ? `, written for version ${l.v}` : ""}`
}

export const authorText = (a: Author | null) => (a ? `${a.model} at ${a.url.replace(/^https?:\/\//, "").replace(/\/v1$/, "")}` : "This engine")

/** "gemma at 192.168.1.20:8080, checked by qwen at this engine". */
export function byText(by: By): string {
  const { writer: w, checker: c } = by
  return `${w.model} at ${w.at}${w.model === c.model && w.at === c.at ? "" : `, checked by ${c.model} at ${c.at}`}`
}

/** What an endpoint made of one page. */
export function tryText(t: EndpointTry): string {
  const speed = t.tok_s ? `, ${int(t.tok_s)} tokens a second` : ""
  const found = t.facts ? `${int(t.held)} of ${count(t.facts, "fact")} have their answer in the line they name.` : "No usable fact."
  return `"${t.page}" in ${t.seconds} s${speed}. ${found}${t.problems.length ? ` Not usable: ${t.problems.join("; ")}.` : ""}`
}

/** What a link holds, before it is added. */
export function lookText(l: Look): string {
  if (l.pages === null) return l.links ? `At least ${count(l.links + 1, "page")}, found by ${l.how}` : "One page"
  if (l.pages === 1) return "One page"
  return `${count(l.pages, "page")} from ${l.how}${l.pages > l.limit ? `. The first ${int(l.limit)} are read: link to a part of it for the rest` : ""}`
}
