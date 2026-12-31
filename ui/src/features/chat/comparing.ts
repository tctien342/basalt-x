// What a comparison of the agent is made from. The test goes to the aliases word for word: the model only says where it stands (a message of the
// user's or a file, by its first and last words), and it is taken from there. Aliases are looked up and never guessed. No request is made here.
import { isText, textOf, type Attachment } from "./attach"
import { heard, type Said } from "./web"

type Obj = Record<string, unknown>
const FEWEST = 2, MOST = 6, REPEATS_MAX = 3, RETRIES_MAX = 5
export interface Refused { error: string; [more: string]: unknown }
export const refused = <T extends object>(r: T | Refused): r is Refused => "error" in r

/* ---- the test ---- */

/** `source`: where the user's text is from, in words for the card. */
export interface Test { prompt: string; files: Attachment[]; source: string; /** The assistant wrote it. */ own?: true; /** Files beside it that do not go along. */ out: string[] }

/** A text as it is compared: one space for any white space, small letters, one form of accents and quotes. `from` and `to` are the places in the original. */
function flat(text: string): { text: string; from: number[]; to: number[] } {
  const from: number[] = [], to: number[] = []
  let out = ""
  for (const m of text.matchAll(/\s+|\S\p{M}*/gu)) {
    const as = /\s/.test(m[0]) ? " " : m[0].normalize("NFC").toLowerCase().replace(/[“”„«»]/g, '"').replace(/[‘’‚]/g, "'")
    for (let i = 0; i < as.length; i++) { from.push(m.index); to.push(m.index + m[0].length) }
    out += as
  }
  return { text: out, from, to }
}
const places = (text: string, words: string): number[] => {
  const out: number[] = []
  for (let at = text.indexOf(words); at >= 0; at = text.indexOf(words, at + 1)) out.push(at)
  return out
}
/** How often the words stand in the text. */
const times = (text: string, words: string) => places(flat(text).text, flat(words.trim()).text).length

/** The piece from the first words to the last ones, both with it; without last words to the end. */
export function piece(text: string, starts: string, ends: string): string | Refused {
  const t = flat(text), first = flat(starts.trim()).text, last = flat(ends.trim()).text
  const begins = first ? places(t.text, first) : [0]
  if (!begins.length) return { error: `starts: "${starts}" does not stand there. Copy the first words exactly.` }
  if (begins.length > 1) return { error: `starts: "${starts}" stands there ${begins.length} times. Give more of the first words.` }
  if (!last) return text.slice(first ? t.from[begins[0]] : 0)
  const stops = places(t.text, last).filter((p) => p >= begins[0] && p + last.length >= begins[0] + first.length)
  if (!stops.length) return { error: `ends: "${ends}" does not stand behind the first words. Copy the last words exactly.` }
  if (stops.length > 1) return { error: `ends: "${ends}" stands there ${stops.length} times. Give more of the last words.` }
  return text.slice(first ? t.from[begins[0]] : 0, t.to[stops[0] + last.length - 1])
}

/** What the user wrote and attached, the newest first. */
const messages = (said: Said[]) => said.flatMap((m) => heard(m).map((text) => ({ text, files: m.role === "user" ? (m.files ?? []).filter((f) => !f.fix) : [] }))).reverse()
/** Files by the names the model is told; pasted pictures are all called alike. */
const labelled = (files: Attachment[]) => files.map((file, i) => { const nth = files.slice(0, i).filter((f) => f.name === file.name).length; return { name: nth ? `${file.name} (${nth + 1})` : file.name, file } })

/** The file of that name in the newest message that has it. */
function fileOf(name: string, said: Said[]): Attachment | Refused {
  const all = messages(said).map((m) => labelled(m.files)), low = name.trim().toLowerCase()
  const hit = all.flat().find((f) => f.name.toLowerCase() === low)?.file
  if (!hit) return { error: `There is no file "${name}" in this conversation.`, files: [...new Set(all.flat().map((f) => f.name))] }
  if (!hit.url) return { error: hit.later ? `${name} is still being loaded: try again in a moment.` : `${name} is not kept any more: ask the user to attach it again.` }
  return hit
}

const str = (v: unknown) => (typeof v === "string" ? v : "")

/** The test that a call names. `files` left out: those of its message go with it; beside a text file or words of the assistant none does. */
export function testOf(a: Obj, said: Said[]): Test | Refused {
  const starts = str(a.starts), ends = str(a.ends), all = messages(said)
  let test: Omit<Test, "out">, beside: Attachment[] = []
  if (a.from === "file") {
    const file = fileOf(str(a.file), said)
    if (refused(file)) return file
    if (!isText(file)) return { error: `${file.name} is no text file: name it in files, and take the test's words from a message or write them (from: own).` }
    const prompt = piece(textOf(file), starts, ends)
    if (typeof prompt !== "string") return prompt
    beside = all.find((m) => m.files.includes(file))!.files.filter((f) => f !== file)
    test = { prompt, files: [], source: `${starts || ends ? "part of " : ""}the file ${file.name}` }
  } else if (a.from === "own") {
    const text = str(a.text)
    // the user's words typed anew: theirs are taken
    const theirs = text.trim() ? all.map((m) => m.text).find((t) => times(t, text) === 1) : undefined
    beside = all[0]?.files ?? []
    test = theirs ? { prompt: piece(theirs, text, text) as string, files: [], source: "part of your message" } : { prompt: text, files: [], source: "", own: true }
  } else if (a.from === "message") {
    const from = starts ? all.find((m) => times(m.text, starts)) : all[0]
    if (!from) return { error: starts ? `starts: "${starts}" stands in no message of the user's. Copy the first words exactly.` : "There is no message of the user's." }
    const prompt = piece(from.text, starts, ends)
    if (typeof prompt !== "string") return prompt
    beside = from.files
    test = { prompt, files: from.files, source: `${prompt.trim() === from.text.trim() ? "" : "part of "}${from === all[0] ? "your message" : "an earlier message of yours"}` }
  } else return { error: "from: message, file or own" }
  if (!test.prompt.trim()) return { error: "The test is empty." }
  if (Array.isArray(a.files)) {
    const files = a.files.map((n) => fileOf(String(n), said)), bad = files.find(refused)
    if (bad) return bad
    test.files = files as Attachment[]
  }
  const gone = test.files.find((f) => !f.url)
  return gone ? fileOf(gone.name, said) as Refused : { ...test, out: beside.filter((f) => !test.files.includes(f)).map((f) => f.name) }
}

/* ---- to whom ---- */

export interface Served { id: string; /** Its name on the page. */ display?: string; efforts?: string[] }
export interface Asked { model: string; effort?: string }

/** Letters and digits alone, for a name said loosely. */
const bare = (s: string) => s.normalize("NFD").replace(/\p{M}/gu, "").toLowerCase().replace(/đ/g, "d").replace(/[^\p{L}\p{N}]/gu, "")

/** The aliases a call names, as they are served. One that is unknown, or fits several, is not chosen here: the user is asked. */
export function aliasesOf(given: unknown, served: Served[]): Asked[] | Refused {
  const names = Array.isArray(given) ? given : []
  if (names.length < FEWEST || names.length > MOST) return { error: `aliases: ${FEWEST} to ${MOST}. For more answers of one alias use repeats.`, served: served.map((s) => s.id) }
  const out: Asked[] = [], wrong: string[] = [], maybe: Record<string, string[]> = {}
  for (const n of names) {
    const row = n && typeof n === "object" ? (n as Obj) : {}, name = (typeof n === "string" ? n : str(row.name)).trim(), effort = str(row.effort)
    const exact = served.filter((s) => s.id === name), alike = exact.length ? exact : served.filter((s) => name && (bare(s.id) === bare(name) || (s.display && bare(s.display) === bare(name))))
    if (alike.length !== 1) {
      const near = alike.length ? alike : served.filter((s) => bare(name).length > 1 && [s.id, s.display ?? ""].some((x) => bare(x).includes(bare(name))))
      wrong.push(name)
      if (near.length) maybe[name] = near.map((s) => s.id)
      continue
    }
    if (effort && alike[0].efforts && !alike[0].efforts.includes(effort)) return { error: `effort: ${alike[0].id} has ${alike[0].efforts.join(", ")}` }
    out.push({ model: alike[0].id, ...(effort ? { effort } : {}) })
  }
  return wrong.length ? { error: `Not one alias alone is called ${wrong.join(", ")}. Do not choose: ask the user which they mean (ask_user).`, ...(Object.keys(maybe).length ? { near: maybe } : {}), served: served.map((s) => s.id) } : out
}

/** How often each is asked; a number that cannot be is told to the user, not changed. */
export function repeatsOf(v: unknown): number | Refused {
  const n = v === undefined ? 1 : Number(v)
  return Number.isInteger(n) && n >= 1 && n <= REPEATS_MAX ? n
    : { error: `repeats: 1 to ${REPEATS_MAX}, not ${String(v)}. Tell the user, and ask whether ${REPEATS_MAX} will do or whether to add the comparison more than once.` }
}

/** How often a faulty page or drawing goes back to its alias; undefined for the server's own default. */
export function retriesOf(v: unknown, kind: string): number | undefined | Refused {
  if (v === undefined) return undefined
  if (kind === "text") return { error: "retries: only html and svg are checked and mended. Leave it out for text, and tell the user." }
  const n = Number(v)
  return Number.isInteger(n) && n >= 0 && n <= RETRIES_MAX ? n : { error: `retries: 0 to ${RETRIES_MAX}, not ${String(v)}. Tell the user, and ask whether ${RETRIES_MAX} will do.` }
}

/* ---- reading back ---- */

/** Letters of one part of a whole answer, and of all answers together in an overview. */
export const PART = 18_000, OVERVIEW = 16_000
/** The start and the end of a long answer, as both say something about it. */
export function shortened(text: string, room: number): string {
  if (text.length <= room) return text
  const tail = Math.floor(room / 4)
  return `${text.slice(0, room - tail)}\n[… ${text.length - room} letters left out …]\n${text.slice(-tail)}`
}
/** One part of a text, counted from 1. */
export function partOfText(text: string, part: number): { text: string; part: number; parts: number } {
  const parts = Math.max(1, Math.ceil(text.length / PART)), n = Math.min(parts, Math.max(1, Math.floor(part) || 1))
  return { text: text.slice((n - 1) * PART, n * PART), part: n, parts }
}
