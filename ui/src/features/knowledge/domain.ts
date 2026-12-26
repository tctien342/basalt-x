/** The server's shapes (serve/knowledge/center.py) and how a source is said in words. No React. */
import type { Limit } from "@/components/ui/failure"
import { every, type Counts, type Script } from "@/features/script/domain"
import type { Stage } from "@/features/script/Way"
import { stateWord } from "@/features/train/domain"
import type { Origin } from "@/features/train/domain"
import { ago, duration, int } from "@/lib/format"

export interface Check { at: number; ok: boolean; error?: string; limit?: Limit; new?: number; changed?: number; removed?: number; failed?: number; seconds?: number | null }
export interface Learn { languages: string[]; facts: number; night: boolean; subject: string; /** Different questions trained for a fact. */ wordings?: number; }
export interface Learnt {
  v?: number; at?: number; facts?: number; pages?: number; of?: number; rows?: number; test?: Partial<Record<"wording" | "update" | "sentence" | "free" | "two" | "stay", number>>
  /** Of all candidates: found on the pages, known to the model already, left for lack of room, the same as another, contradicting another, refused as not worth learning (`refused`) or by the checker (`out`); sections whose answer could not be read. */
  found?: number; known?: number; left?: number; same?: number; /** Left out: a pack would not find them reliably by their name. */ weak?: number; against?: number; refused?: number; out?: number; unread?: number
  languages?: string[]; subject?: string; by?: By; seconds?: number; error: string | null
  /** The owner's blocks behind the facts, when it was written: `changed` and `left_out` count facts, `sha` tells which blocks. */
  blocks?: { sha: string; in: number; changed: number; left_out: number; failed: number }
  /** Replies of the writer or checker that were empty or cut. */
  cut?: { replies: number; last: string } | null
}
/** Which model read, which wrote and which checked: `at` is "this engine" or the endpoint's host. */
export type AuthorRole = "reader" | "writer" | "checker"
type Author = { model: string; at: string; /** The alias that stepped in for it. */ also?: string }
/** `reader`: not on texts from before it was a job of its own; then the writer read too. */
export type By = Record<"writer" | "checker", Author> & { reader?: Author; date?: number }
export interface Writing { step: "facts" | "blocks" | "sorting" | "asking" | "checking" | "wordings"; done: number; total: number; facts: number; why: string; /** Nobody asked for it: the server began it. */ auto?: boolean; /** The steps at work at the same time. */ beside?: Pick<Writing, "step" | "done" | "total">[] }
export interface Wordings { answer: string; statements: string[]; questions: string[]; chat: [string, string] | null; free: string[] }
export interface Fact { fact: string; quote: string; answer: string; /** The value the answer replaced, as the page says. */ old?: string; version: string; by?: By; /** The model whose answer a script put into it. */ answered?: string; forms: Record<string, Wordings | null> }
/** What becomes of a fact. "look": the models disagree about it. "refused": the model that is to learn it found it not worth learning. */
export type FactState = "in" | "look" | "refused" | "weak" | "left" | "known" | "same" | "dropped"
export interface FactRow { ident: string; sha: string; fact: string; /** The name the pack finds it by. */ subject?: string; quote: string; answer: string; old: string | null; version: string | null; first: string | null; by: By | null; answered?: string | null; edited: number | null; pin: boolean; page: string; url: string | null; why: string }
export interface FactsAnswer { counts: Partial<Record<FactState, number>>; facts: FactRow[] }
export interface PageText { text: string; facts: Fact[]; dropped: { fact: string; why: string }[] }
/** Which column of a dataset holds what (serve/knowledge/dataset.py). */
export type Columns = Partial<Record<"question" | "answer" | "subject" | "relation" | "messages" | "text" | "title", string>>
/** Rows read, taken, and left out by the reason. */
export interface Taken { read: number; kept: number; dropped: Record<string, number> }
export interface DatasetLook {
  repo: string; config: string; split: string; configs: string[]; splits: string[]; origin: Origin; available: number | null; /** All columns. */ names: string[]; columns: Columns; /** Told by their names, though they are not enough. */ known?: Columns; shape: "facts" | "text" | null; rows: number
  samples: { name?: string; question?: string; answer?: string; title?: string; text?: string }[]; tried: Taken | null; /** Why it is nothing for a pack. */ why: string | null
}
/** What a source keeps of its dataset; the counts are there once it was read. */
export interface Dataset extends Partial<Taken> { repo: string; config: string; split: string; columns: Columns | null; rows: number; shape?: "facts" | "text"; origin: Origin; refused?: string | null }
/** What of a source can be looked up: `vectors` of its `passages` can be found by their meaning too, all of them by their words from the first moment. */
export interface Index { state: "none" | "building" | "ready" | "failed"; passages: number; vectors: number; at: number | null; error: string | null
  /** Passages that still get their vector: how many a second, why they wait, or that another source goes first (`next`). Null: none is left. Not sent by an older server. */
  making?: { left: number; per_s: number | null; waits: string | null; next: boolean } | null
}
/** The most letters of `about`. */
export const ABOUT_MAX = 200
export interface Source {
  /** Not sent by an older server, which cannot look anything up; nor are the next five. */
  index?: Index; /** One line: what the set is good for. The model reads it. */ about?: string | null; /** A pack may be trained on it; else `why_not`. */ trainable?: boolean; why_not?: string | null
  /** The owner wants a pack of it. `false`: nothing is picked, written or trained (`noPack`). */ wants_pack?: boolean
  /** Text by Claude is in it. */ origin_note?: "claude" | null; /** The aliases that look things up in it. */ looked_up_by?: string[]
  id: string; name: string; kind: "link" | "upload" | "dataset"; dataset?: Dataset | null; script?: Script | null; /** The blocks behind the facts, before the sieve; they work when the learning text is written. */ fact_script?: Script | null; /** The learning text was written with other blocks behind the facts than there are now: the server trains no pack on it. */ stale?: boolean; /** What the script did with the pages or rows that are there now. */ prepared?: (Counts & { sha: string; origin?: Origin | null; shape?: "facts" | "text"; kept?: number; dropped?: Record<string, number> }) | null; link: string | null; how: string; licence: string | null; commit: string | null
  every_h: number; pages: number; chars: number; version: number; changed: number | null; note: string; created: number
  state: "idle" | "waiting" | "checking"; progress: { done: number; total: number } | null; last: Check | null; next: number | null
  /** What the sentences call the product, until the owner says otherwise. */
  subject: string; /** When its text was written anew by itself, its pack is trained again in the night. */ retrain?: boolean
  learn: Learn | null; learnt: Learnt | null; writing: Writing | null; /** Why its text, which the server writes by itself, is not begun. */ waits?: string | null
}
export interface PageRow { key: string; title: string; sha: string | null; chars: number | null; fetched: number | null; error: string | null; url: string | null }
export interface VersionRow { v: number; at: number; pages: number; commit: string | null; new: number; changed: number; removed: number }
export interface SourceDetail extends Source { checks: Check[]; versions: VersionRow[]; page_list: PageRow[]
  /** Facts that did not fit, by section, best first. */
  /** What the facts of the learning text are about: the words that wake a pack taught with it. */
  names?: string[]
  /** What training a pack on the learning text comes to; null without a text. `seconds`: null while this way of training has not been measured. */
  pack?: { seconds: number | null; job: { id: string; state: string; mode?: string | null; why?: string | null } | null; why: string | null; night?: { start: string; end: string; tz: string; enabled: boolean }; /** It is trained while the engine answers. */ beside?: boolean } | null
  left?: { page: string; sha: string; section: string; n: number; facts: number }[]
  /** The first facts of a dataset whose rows are facts. */
  sample?: { subject: string; question: string; answer: string }[]
}
export interface Range { min: number; max: number; default: number }
export interface Overview { available: boolean; reason: string | null; sources: Source[]; files?: string[]; upload_mib?: number; languages?: Record<string, string>; facts?: Range; wordings?: Range
  /** Languages a pack is taught in, and those its test asks in besides, until the owner says otherwise. */
  trained?: string[]
  /** Who does it from the next writing on. Not sent by an older server. */
  who?: Partial<Record<AuthorRole, { model: string; at: string }>> | null
}
export interface Look {
  link: string; kind: string; how: string; name: string; licence: string | null; pages: number | null; limit: number; links: number | null; sample: string[]; same: string | null
  dataset?: DatasetLook
}

/** What was typed instead of a link: a library's name, or its page on Context7, which only names where the documentation is. */
export interface Library { id: string; name: string; about: string; stars: number | null; site: boolean }
export interface LibraryDocs { name: string; links: { link: string; label: string; files: number | null }[] }
export function asked(text: string): { link: string } | { name: string } | { library: string } {
  const t = text.trim()
  if (/^(https?:\/\/)?(www\.)?context7\.com\/[^/\s]+\/[^/\s]/i.test(t)) return { library: t.replace(/^(http:\/\/|(?!https:\/\/))/i, "https://") }
  if (/^[a-z][a-z\d+.-]*:\/\//i.test(t)) return { link: t }
  return /^[\w-]+(\.[\w-]+)+\/\S*$/.test(t) ? { link: `https://${t}` } : { name: t }          // nextjs.org/docs; "next.js" and "vercel/next.js" are names
}

export const INTERVALS = [{ h: 6, label: "every 6 hours" }, { h: 24, label: "every day" }, { h: 168, label: "every week" }, { h: 0, label: "only when I ask" }]
/** The choices with the one a source has, which the chat or the API may have set to something else. */
export const intervals = (h: number) => (INTERVALS.some((x) => x.h === h) ? INTERVALS : [...INTERVALS, { h, label: `every ${h} hours` }])

export const count = (n: number, one: string) => `${int(n)} ${n === 1 ? one : `${one}s`}`
export const things = (s: Pick<Source, "kind" | "prepared">) => (s.prepared?.shape === "facts" ? "row" : s.kind === "upload" ? "file" : s.kind === "dataset" ? "row" : "page")
/** The rows of the source are facts as they stand: no model picks them. */
export const isRows = (s: Pick<Source, "dataset" | "prepared">): boolean => s.dataset?.shape === "facts" || s.prepared?.shape === "facts"

export type Layout = "questions" | "chat" | "text"
export const COLUMN_NAMES: Record<keyof Columns, string> = { question: "Question", answer: "Answer", subject: "Subject", relation: "Relation", messages: "Messages", text: "Text", title: "Title" }
/** `ready`: the columns say enough to look at rows. */
export const LAYOUTS: Record<Layout, { label: string; columns: (keyof Columns)[]; ready(c: Columns): boolean; hint: string }> = {
  questions: { label: "Question and answer", columns: ["question", "answer", "subject", "relation"], ready: (c) => !!c.answer && (!!c.question || !!(c.subject && c.relation)),
    hint: "Each row is one fact with a short answer. Without a question, subject and relation make one. The subject is the name that wakes the pack; without that column it is looked for in the question, by its capitals or quotes." },
  chat: { label: "Chat messages", columns: ["messages"], ready: (c) => !!c.messages, hint: "The first question of each chat and its reply, when that is short." },
  text: { label: "Long text", columns: ["text", "title"], ready: (c) => !!c.text, hint: "Each row is read like a page of documentation. This suits a set that is about one thing: every fact is said of the one name you give it." },
}
export const layoutOf = (c: Columns): Layout => (c.text ? "text" : c.messages ? "chat" : "questions")
/** "3 its answer is long, 1 the same row again", the most first. */
export const leftOut = (t: Partial<Taken>): string => Object.entries(t.dropped ?? {}).sort((a, b) => b[1] - a[1]).map(([why, n]) => `${int(n)} because ${why}`).join("; ")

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
  sorting: (w) => `Sorting the facts: what the model knows and what is worth learning, ${int(w.done)} of ${int(w.total)}`,
  asking: (w) => `Asking the model what it knows already, ${int(w.done)} of ${count(w.total, "question")}`,
  blocks: (w) => `Your blocks go over the facts, ${int(w.done)} of ${int(w.total)}`,
  checking: (w) => `Checking the chosen facts, ${int(w.done)} of ${int(w.total)}`,
  wordings: (w) => `Writing the sentences, ${int(w.done)} of ${int(w.total)} done`,
}

/** Why there are fewer facts than were found: "412 found; 120 the model knows already, 9 the same as another". */
export function chosenText(l: Learnt): string {
  const parts = [[l.known, "the model knows already"], [l.left, "did not fit"], [l.same, "said the same as another"], [l.weak, "have a name a pack would not find reliably"], [l.against, "contradicted another"], [l.blocks?.left_out, "left out by your blocks"], [l.refused, "not worth learning"], [l.out, "did not hold"]] as const
  const why = parts.filter(([n]) => n).map(([n, text]) => `${int(n)} ${text}`)
  return l.found ? `${count(l.found, "fact")} found${why.length ? `: ${why.join(", ")}` : ""}` : ""
}

/** What the model wrote of it for a pack, or what it does about it now. */
export function learntText(s: Source): string {
  const w = s.writing
  if (w) return w.why || [w, ...(w.beside ?? []).map((b) => ({ ...w, ...b }))].map((x) => STEPS[x.step](x)).join(". ")
  const l = s.learnt
  if (!l?.v) return ""
  return `${count(l.facts ?? 0, "fact")}${l.of ? ` from ${int(l.pages)} of ${count(l.of, things(s))}` : ""}${l.v !== s.version ? `, written for version ${l.v}` : ""}`
}

/** What a writing goes by: "with at most 300 facts, 8 questions a fact, in English". */
export const choiceText = (l: Learn, names: Record<string, string>) => `with at most ${count(l.facts, "fact")}${l.wordings ? `, ${l.wordings} questions a fact` : ""}, in ${l.languages.map((x) => names[x] ?? x).join(" and ")}`

/** "gemma at 192.168.1.20:8080". */
export const authorText = (a?: { model: string; at: string } | null) => (!a ? "the model on this server" : a.at === "this engine" ? a.model : `${a.model} at ${a.at}`)

/** Who will write a text, and who reads the pages for it when that is somebody else: their text goes there. */
export const doneBy = (who: Overview["who"]) => { const w = authorText(who?.writer), r = authorText(who?.reader ?? who?.writer); return r === w ? w : `${w}, from facts that ${r} reads out` }

/** "gemma at 192.168.1.20:8080, checked by qwen at this engine". */
export function byText(by: By, who: "reader" | "writer" = "writer"): string {
  const { checker: c } = by, w = by[who] ?? by.writer
  const also = [w.also, c.also].filter(Boolean)
  return `${w.model} at ${w.at}${w.model === c.model && w.at === c.at ? "" : `, checked by ${c.model} at ${c.at}`}${also.length ? `, in part by ${also[0]}` : ""}`
}

/** What a link holds, before it is added. */
export function lookText(l: Look): string {
  if (l.dataset) return `${l.pages === null ? "Rows" : count(l.pages, "row")} from ${l.how}`
  if (l.pages === null) return l.links ? `At least ${count(l.links + 1, "page")}, found by ${l.how}` : "One page"
  if (l.pages === 1) return "One page"
  return `${count(l.pages, "page")} from ${l.how}${l.pages > l.limit ? `. The first ${int(l.limit)} are read: link to a part of it for the rest` : ""}`
}

/** The way of a source on one strip: read, blocks, facts, sieve, sentences, training, use. `on`: the aliases that have its pack on; undefined: there is no pack. `open`: shows the blocks before the facts, or those behind them. */
export function wayOf(s: Source & Pick<SourceDetail, "pack">, on: string[] | undefined, open: (at: "in" | "facts") => void): Stage[] {
  const l = s.learnt, w = s.writing, made = s.prepared, some = every(s.script).filter((b) => !b.off).length, told = l?.v ? l : null, job = s.pack?.job
  const fresh = (made?.sha ?? "") === (s.script?.sha ?? ""), rows = !!s.dataset, at = (steps: Writing["step"][]) => !!w && !w.why && steps.includes(w.step)
  const behind = every(s.fact_script).filter((b) => !b.off).length, went = told?.blocks?.sha === s.fact_script?.sha ? told?.blocks : undefined
  const chosen = told && told.found !== undefined ? told.found : told?.facts, word = job && stateWord(job.state, job.mode)
  const read = (some && fresh ? made?.in : undefined) ?? s.dataset?.read ?? (rows ? undefined : s.pages || undefined), taken = isRows(s) && s.pages ? s.pages : undefined      // finished facts: nobody picks them
  return [
    { id: "read", name: rows ? "Dataset" : s.kind === "upload" ? "Files" : "Pages", go: "source", live: s.state === "checking", out: read,
      tone: s.last && !s.last.ok ? (s.pages ? "warn" : "err") : s.pages ? "ok" : "neutral",
      note: s.progress ? `reading ${int(s.progress.done)} of ${int(s.progress.total)}` : s.last && !s.last.ok ? "the last reading failed" : count(read ?? s.pages, rows ? "row" : things(s)) },
    { id: "blocks", name: "Blocks", go: () => open("in"), tone: !some ? "neutral" : !fresh ? "read" : made?.failed ? "warn" : "ok", out: some && fresh ? made?.out : undefined,
      note: !some ? "none, rows go through as they are" : `${count(some, "block")}${!fresh ? ", not run yet" : made ? `, ${int(made.out)} out` : ""}` },
    { id: "facts", name: "Facts", go: told ? "facts" : "next", live: at(["facts"]), tone: told || taken ? "ok" : "neutral", out: chosen ?? taken, note: at(["facts"]) ? `${int(w!.facts)} from ${int(w!.done)} of ${int(w!.total)}` : chosen !== undefined ? `${int(chosen)} found` : taken ? `${int(taken)} taken` : "not picked yet" },
    ...(isRows(s) ? [] : [{ id: "facts-blocks", name: "Fact blocks", go: chosen !== undefined && s.version ? () => open("facts") : undefined, live: at(["blocks"]), tone: !behind ? "neutral" : went ? "ok" : "read", out: chosen !== undefined && behind && went ? chosen - went.left_out : chosen,
      note: at(["blocks"]) ? `${int(w!.done)} of ${int(w!.total)}` : !behind ? "none, facts go on as they are" : `${count(behind, "block")}${went ? `, ${int(went.left_out)} left out` : ", at the next writing"}` } satisfies Stage]),
    { id: "sieve", name: "Sieve", go: told ? "facts" : "next", live: at(["sorting", "asking", "checking"]), tone: told ? (told.facts ? "ok" : "warn") : "neutral", out: told?.facts,
      note: at(["sorting", "asking", "checking"]) ? `${int(w!.done)} of ${int(w!.total)}` : told ? `${int(told.facts)} worth learning` : "leaves out what the model knows" },
    { id: "wordings", name: "Sentences", go: told && !w ? "learning" : "next", live: at(["wordings"]), tone: told?.facts ? "ok" : "neutral", note: at(["wordings"]) ? `${int(w!.done)} of ${int(w!.total)}` : told ? `${int(told.rows ?? 0)} to learn from` : "each fact in other words" },
    { id: "train", name: "Training", go: "next", live: word?.live, tone: word ? (job!.why && !word.live ? "warn" : word.tone) : on ? "ok" : "neutral", note: word ? word.word.toLowerCase() : on ? "done" : "not trained yet" },
    { id: "use", name: "In use", go: on ? "pack" : "next", tone: on?.length ? "ok" : "neutral", note: on?.length ? `on for ${on.join(", ")}` : on ? "on for no alias" : "no pack yet" },
  ]
}
