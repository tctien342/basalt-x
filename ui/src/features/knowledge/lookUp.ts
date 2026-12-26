/** Looking things up in a source: what the server finds, and how a call of the model stands in its thinking. No React. */
import type { Indexing } from "@/api/types"
import { duration, int } from "@/lib/format"
import { doneText, paceText, stillText, waitsFor } from "@/lib/indexing"
import { count, type Index, type Source } from "./domain"

/** A piece of a page. `heading`: its headings from the top, joined by " › ". */
export interface Passage { id: string; source: string; source_name: string; title: string; heading: string; text: string; link: string | null; at: number | null; score?: number }
export interface Found { passages: Passage[]; ms: number; how: "words" | "words+meaning"; /** Whether a model put them in order after the search, and how long that took. Not sent by an older server. */ reranked?: boolean; rerank_ms?: number | null }
type Near = Pick<Passage, "id" | "heading" | "text">
/** A passage with its neighbours in the page. `before`, `after`: the ids of those next to it, null at the ends. */
export interface PassageAt extends Omit<Passage, "source_name" | "score"> { before: string | null; after: string | null; around?: { before: Near[]; after: Near[] } }

/** Whether the server can look things up at all. */
export const canLookUp = (s: Pick<Source, "index">): boolean => !!s.index
export const hasPassages = (s: Pick<Source, "index">): boolean => !!s.index?.passages
/** No pack is trained on it, whatever its text holds. */
export const onlyLookUp = (s: Pick<Source, "trainable">): boolean => s.trainable === false
/** Nobody asked for a pack of it (yet): the source is read and can be looked up, and no more is done. */
export const noPack = (s: Pick<Source, "wants_pack">): boolean => s.wants_pack === false

/** The passages' vectors under way: how far, how fast and how long still, or what they wait for. `share`: 0..1. */
export interface Making { done: number; total: number; share: number; far: string; pace: string; word: "Indexing" | "Waits for the engine" | "Next to be indexed"; why: string; live: boolean }
/** `now`: what the engine's own frames say, which come each second; the sources are asked for less often. */
export function makingOf(x: Index | undefined, id: string, now?: Indexing | null): Making | null {
  if (!x?.making || !x.passages) return null
  const own = now?.source === id ? now : null, total = own?.total ?? x.passages, done = own?.done ?? Math.max(0, x.passages - x.making.left), waits = now ? now.waits : x.making.waits, next = now ? !own : x.making.next
  const live = !next && !waits, perS = own ? own.per_s : x.making.per_s
  return { done, total, share: done / total, far: doneText({ done, total }), word: next ? "Next to be indexed" : waits ? "Waits for the engine" : "Indexing", why: !next && waits ? waitsFor(waits) : "", live,
    pace: live ? [paceText(perS), stillText(total - done, perS)].filter(Boolean).join(", ") : "" }
}

/** The state of what can be looked up, with one line on it. */
export function indexText(s: Pick<Source, "index" | "state">, making: Making | null = makingOf(s.index, "")): { text: string; tone: "ok" | "read" | "index" | "warn" | "err" | "neutral"; live?: boolean; /** Things can be looked up in it as it should be; the rest comes by itself. */ ready?: boolean; note: string } {
  const x = s.index!, all = count(x.passages, "passage")
  if (x.state === "failed") return { text: x.passages ? "Not up to date" : "Failed", tone: x.passages ? "warn" : "err", note: `${x.error ?? "The server does not say why"}.${x.passages ? ` ${all} from before can be found.` : ""}` }
  if (x.state === "building") return { text: "Being prepared", tone: "read", live: true, note: x.passages ? `${all} can be found by their words already${x.vectors ? `, ${int(x.vectors)} by their meaning too` : ""}.` : "The first passages can be found in a moment." }
  if (x.state === "none" || !x.passages) return { text: "Nothing to look up", tone: "neutral", note: s.state === "idle" ? "It holds no text yet." : "It is ready soon after the source was read." }
  if (making) return { text: making.word, tone: making.live ? "index" : "neutral", live: making.live, ready: true, note: `${all}, found by ${x.passages === 1 ? "its" : "their"} words from the first moment.` }
  return { text: "Ready", tone: "ok", ready: true, note: `${all}, found by ${x.passages === 1 ? "its" : "their"} words${x.vectors >= x.passages ? ` and ${x.passages === 1 ? "its" : "their"} meaning` : x.vectors ? `, ${int(x.vectors)} of them by their meaning too` : ""}.` }
}

const lasted = (ms: number): string => (ms < 1000 ? `${int(ms)} ms` : duration(ms / 1000))
export const foundLine = (f: Found): string => `${f.passages.length ? count(f.passages.length, "passage") : "Nothing found"} in ${lasted(f.ms)}, by ${f.how === "words" ? "words" : "words and meaning"}` +
  (f.reranked ? `, then put in order by the model${f.rerank_ms ? ` (${lasted(f.rerank_ms)} of it)` : ""}` : f.reranked === false && f.passages.length ? ", not put in order by the model" : "")

/* ---- the found words ---- */

const flat = (s: string) => s.normalize("NFD").replace(/\p{M}/gu, "").replace(/[đĐ]/g, "d").toLowerCase()
/** Words that stand everywhere: marked, they would hide the others. */
const COMMON = new Set("a an and are as at be by can do does for from how i in is it its my of on or that the this to use what when where which who why will with you your la co cua va cho voi cac mot nhung thi nao gi khi de bi duoc trong".split(" "))
/** The words of a question that are worth marking, without accents and capitals. */
export const wordsOf = (query: string): string[] => [...new Set((flat(query).match(/[\p{L}\p{N}_]+/gu) ?? []).filter((w) => w.length > 1 && !COMMON.has(w)))]
/** Another form of the same word: "watchpoints" for "watchpoint". */
const same = (word: string, asked: string) => word === asked || (asked.length > 3 && word.length > 3 && (word.startsWith(asked) || asked.startsWith(word)) && Math.abs(word.length - asked.length) < 4)
/** The text in parts, those that are found words set apart. */
export function marked(text: string, words: string[]): { text: string; found: boolean }[] {
  const out: { text: string; found: boolean }[] = []
  let at = 0
  if (words.length) for (const m of text.matchAll(/[\p{L}\p{M}\p{N}_]+/gu)) {
    const w = flat(m[0])
    if (!words.some((x) => same(w, x))) continue
    if (m.index > at) out.push({ text: text.slice(at, m.index), found: false })
    out.push({ text: m[0], found: true })
    at = m.index + m[0].length
  }
  if (at < text.length) out.push({ text: text.slice(at), found: false })
  return out
}
/** Markdown as one plain line, for a short look at a text. */
export const plain = (text: string): string => text.replace(/^\s*(```|~~~).*$/gm, "").replace(/!?\[([^\]]*)\]\([^)\s]*\)/g, "$1").replace(/^\s*(#{1,6}|[-*+>]|\|)\s+/gm, "").replace(/\*\*|`/g, "").replace(/(^|\s)_([^_\n]* [^_\n]*)_(?=[\s.,;:]|$)/g, "$1$2").replace(/\s+/g, " ").trim()
/** The text of a passage without the heading that it begins with, where that already stands over it. */
export function unheaded(text: string, over: string): string {
  const first = /^\s*#{1,6}\s+(.+?)\s*#*\s*(?:\n+|$)/.exec(text)
  return first && plain(over).endsWith(plain(first[1])) ? text.slice(first[0].length) || text : text
}
/** About `most` letters of a text, from a little before the place where most of the words stand. */
export function excerpt(text: string, words: string[], most = 280): string {
  const line = plain(text)
  if (line.length <= most) return line
  const hits: { at: number; word: string }[] = []
  let place = 0
  for (const p of marked(line, words)) { if (p.found) hits.push({ at: place, word: flat(p.text) }); place += p.text.length }
  const worth = (from: number) => new Set(hits.filter((h) => h.at >= from && h.at < from + most - 40).map((h) => h.word)).size
  const best = hits.reduce((a, h) => (worth(h.at) > worth(a) ? h.at : a), hits[0]?.at ?? 0), from = best < 60 ? 0 : line.indexOf(" ", best - 50) + 1
  const end = from + most >= line.length ? line.length : Math.max(line.lastIndexOf(" ", from + most), from + most / 2)
  return `${from ? "… " : ""}${line.slice(from, end)}${end < line.length ? " …" : ""}`
}

/* ---- a call of the model, as it stands in the thinking (serve/mini_batch.py, notice) ---- */

export interface LookedUp { queries: string[]; /** Passages that were read by their id. */ read: number; source: string; ms: string; passages: { heading: string; link: string; source: string; date: string; text: string }[]; error: string }
const HEAD = "**📚 Knowledge** · "
const ROW = /^\d+\. (?:\[(.*)\]\((https?:\/\/\S*)\)|(.*?))((?: · [^·]*)*)$/

/** The calls that stand in a thinking, and the thinking without them. What cannot be read stays in the text. */
export function lookedUp(text: string): { calls: LookedUp[]; rest: string } {
  if (!text.includes(HEAD)) return { calls: [], rest: text }
  const lines = text.split("\n"), rest: string[] = [], calls: LookedUp[] = []
  for (let i = 0; i < lines.length; i++) {
    if (!lines[i].startsWith(HEAD) || !/^(Searched|Read) /.test(lines[i + 1] ?? "")) { rest.push(lines[i]); continue }
    const head = lines[i].slice(HEAD.length).split(" · "), said = lines[++i], failed = lines[i - 1].slice(HEAD.length).startsWith("✗ ")
    const call: LookedUp = { queries: [...said.matchAll(/“([^”]*)”/g)].map((m) => m[1]), read: Number(/Read (\d+) passage/.exec(said)?.[1] ?? 0), source: /” in (.+?)(?:; Read \d+ passages?)?$/.exec(said)?.[1] ?? "",
      ms: failed ? "" : head[1] ?? "", passages: [], error: failed ? lines[i - 1].slice(HEAD.length + 2).replace(/ · \d+\/\d+ left$/, "") : "" }
    for (let m = ROW.exec(lines[i + 1] ?? ""); m; m = ROW.exec(lines[i + 1] ?? "")) {
      i++
      const more = m[4].split(" · ").filter(Boolean), dated = /^\d{4}-\d\d-\d\d$/.test(more.at(-1) ?? "")
      const quote = /^\s+> ?(.*)$/.exec(lines[i + 1] ?? "")
      if (quote) i++
      call.passages.push({ heading: m[1] ?? m[3] ?? "", link: m[2] ?? "", source: more[0] && !(dated && more.length === 1) ? more[0] : "", date: dated ? more.at(-1)! : "", text: quote?.[1] ?? "" })
    }
    calls.push(call)
  }
  return { calls, rest: rest.join("\n").replace(/\n{3,}/g, "\n\n").trim() }
}

/** "Looked up “a” and “b” in GDB manual: 2 passages". */
export function lookedUpText(c: Pick<LookedUp, "queries" | "read" | "source" | "error"> & { passages: unknown[] }): string {
  const asked = c.queries.map((q) => `“${q}”`).join(", "), what = [asked && `Looked up ${asked}${c.source ? ` in ${c.source}` : ""}`, c.read ? `${asked ? "read" : "Read"} ${count(c.read, "passage")}` : ""].filter(Boolean).join(" and ") || "Looked something up"
  return c.error ? `${what}: ${c.error}` : `${what}: ${c.passages.length ? count(c.passages.length, "passage") : "nothing found"}`
}

/* ---- a passage in its page ---- */

/** The date of a passage. */
export const dayOf = (at: number): string => new Date(at * 1000).toLocaleDateString("en-GB", { day: "numeric", month: "short", year: "numeric" })
/** Pieces of a page in their order, what two of them share (up to 200 letters, where a long section was divided) only once; `main` stays whole. */
export function apart<T extends { id: string; text: string }>(list: T[], main: string): T[] {
  const out = list.map((x) => ({ ...x }))
  for (let i = 1; i < out.length; i++) {
    const a = out[i - 1].text, b = out[i].text
    let n = Math.min(400, a.length, b.length)
    while (n > 0 && !a.endsWith(b.slice(0, n))) n--
    if (n < 12) continue             // a few equal letters say nothing
    if (out[i].id === main) out[i - 1].text = a.slice(0, -n).trimEnd()
    else out[i].text = b.slice(n).trimStart()
  }
  return out.filter((x) => x.text || x.id === main)
}
