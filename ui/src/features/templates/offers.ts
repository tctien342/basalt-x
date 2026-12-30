/** What the editor offers at a place, and what it says about a word: the server's words (`GET /v1/chat-templates/words`) and the names the template sets itself. No editor here. */
import type { Word, Words } from "./domain"
import { locals, localsAt, PAIRS, placeAt, unclosed, type Block, type Local, type Path, type Read } from "./jinja"

export type OfferKind = "variable" | "setting" | "field" | "filter" | "test" | "function" | "statement" | "end" | "marker" | "snippet" | "here"
export interface Offer extends Word { kind: OfferKind; /** Closes this block: its line goes back to where the block began. */ closes?: Block; /** Higher comes first. */ first?: number }
export interface Offers { from: number; options: Offer[] }

/** What a name stands for: its fields, and whether it is a list of such things. */
interface Thing { fields: Word[]; list: boolean }
const isList = (w: Word) => /^(list|array)\b/i.test(w.type ?? "") || /\[\]$/.test(w.type ?? "")
const thing = (w: Word): Thing => ({ fields: w.fields ?? [], list: isList(w) })
/** `tool_call` where nothing says what it is: one of the list `tool_calls`, wherever the words have it. */
function byName(name: string, words: readonly Word[]): Thing | null {
  for (const w of words) {
    if (w.name === `${name}s` && isList(w) && w.fields?.length) return { fields: w.fields, list: false }
    const deeper = w.fields && byName(name, w.fields)
    if (deeper) return deeper
  }
  return null
}
function resolve(path: Path, words: Words, here: Local[], depth = 0): Thing | null {
  if (depth > 8) return null
  const own = here.findLast((l) => l.name === path.name && l.how !== "macro")
  let now: Thing | null = null
  if (own?.fields) now = { fields: own.fields.map((name) => ({ name, doc: `Kept in ${own.name}, which this template makes.` })), list: false }
  else if (own?.of) now = resolve(own.of, words, here.filter((l) => l !== own), depth + 1)
  else if (!own || own.name === "loop") { const w = [...words.variables, ...words.functions].find((x) => x.name === path.name); now = w ? thing(w) : null }
  now ??= byName(path.name, words.variables)
  for (const s of path.steps) {
    if (!now) return null
    if ("item" in s) { now = { ...now, list: false }; continue }
    if (now.list) return null
    const field: Word | undefined = now.fields.find((f) => f.name === s.field)
    now = field ? thing(field) : null
  }
  return now
}

const HOW: Record<Local["how"], string> = { set: "Set", for: "Goes through a loop", macro: "A macro", argument: "An argument of the macro" }
export const localWord = (l: Local, r: Read): Word => ({ name: l.name, type: l.how === "macro" ? `macro(${l.args?.join(", ") ?? ""})` : undefined, doc: `${HOW[l.how]} in line ${r.text.slice(0, l.tag.from).split("\n").length} of this template.`, example: r.text.slice(l.tag.from, l.tag.to).slice(0, 160), ...(l.how === "macro" ? { insert: `${l.name}(\${})` } : {}) })
const as = (kind: OfferKind, words: readonly Word[], first?: number): Offer[] => words.map((w) => ({ ...w, kind, ...(first ? { first } : {}) }))
const line = (r: Read, pos: number) => r.text.slice(0, pos).split("\n").length

/** What fits at `pos`; null where nothing does. `asked`: the reader pressed for it, so also before a letter was typed. */
export function offersAt(r: Read, pos: number, words: Words, asked: boolean): Offers | null {
  const p = placeAt(r, pos)
  if (p.in === "nothing") return null
  const give = (options: Offer[]): Offers | null => (options.length ? { from: p.from, options } : null)
  if (p.in === "text") {
    if (!p.word && !asked) return null
    return give(p.word.startsWith("<") || p.quoted ? as("marker", words.markers) : [...as("snippet", words.snippets), ...(p.word ? [] : as("marker", words.markers))])
  }
  if (p.in === "statement") {
    const open = unclosed(r, pos), inner = open[0], ends = open.map((b, i): Offer => ({ kind: "end", closes: b, first: 90 - i, name: PAIRS[b.open.word], doc: `Closes the ${b.open.word} of line ${line(r, b.open.from)}.`, example: r.text.slice(b.open.from, b.open.to) }))
    const names = new Set(ends.map((e) => e.name)), mids = inner ? { if: ["else", "elif"], for: ["else"] }[inner.open.word] ?? [] : []
    // a closing tag that nothing waits for would only be a mistake
    const rest = words.statements.filter((w) => !names.has(w.name) && !/^end/.test(w.name))
    return give([...ends.filter((e, i) => ends.findIndex((x) => x.name === e.name) === i), ...rest.map((w): Offer => ({ ...w, kind: "statement", ...(mids.includes(w.name) ? { first: 80, closes: inner } : {}) }))])
  }
  if (p.in === "filter") return give(as("filter", words.filters))
  if (p.in === "test") return give([...as("test", words.tests), { name: "not", doc: "Turns the test round.", kind: "test" }])
  const here = localsAt(locals(r), pos)
  if (p.in === "field") {
    const at = p.of && resolve(p.of, words, here)
    return at && !at.list ? give(as("field", at.fields.filter((f) => /^\w+$/.test(f.name)))) : null
  }
  // unasked only where nothing but a name can come, so that Enter behind a finished word stays a new line
  if (!p.word && !asked && !/(?:\{\{[-+]?|\{%[-+]?\s*(?:if|elif)|\bin) $/.test(r.text.slice(Math.max(0, pos - 40), pos))) return null
  const own = here.map((l): Offer => { const known = l.name === "loop" ? words.variables.find((w) => w.name === "loop") : undefined; return { ...(known ?? localWord(l, r)), kind: "here", first: 20 } }), taken = new Set(own.map((o) => o.name))
  return give([...own, ...[...as("variable", words.variables, 10), ...as("setting", words.settings, 5), ...as("function", words.functions)].filter((o) => !taken.has(o.name) && o.name !== "loop")])
}

export interface About { from: number; to: number; kind: OfferKind; word: Word }
/** What is known about the word at a place. */
export function aboutAt(r: Read, pos: number, words: Words): About | null {
  const marker = words.markers.find((m) => { const at = r.text.lastIndexOf(m.name, pos); return at >= 0 && pos <= at + m.name.length })
  if (marker) { const from = r.text.lastIndexOf(marker.name, pos); return { from, to: from + marker.name.length, kind: "marker", word: marker } }
  const tag = r.tags.find((t) => t.from <= pos && pos <= t.to), at = tag?.tokens.findIndex((t) => t.from <= pos && pos <= t.to && !["op", "string", "number"].includes(t.kind)) ?? -1
  if (!tag || at < 0) return null
  const t = tag.tokens[at], is = (kind: OfferKind, list: readonly Word[]): About | null => { const word = list.find((w) => w.name === t.text); return word ? { from: t.from, to: t.to, kind, word } : null }
  if (t.kind === "filter") return is("filter", words.filters)
  if (t.kind === "test") return is("test", words.tests)
  if (t.kind === "keyword") return is("statement", words.statements)
  const here = localsAt(locals(r), t.to)
  if (t.kind === "field") { const p = placeAt(r, t.to), of = p.in === "field" && p.of ? resolve(p.of, words, here) : null; return of ? is("field", of.fields) : null }
  const own = here.find((l) => l.name === t.text)
  if (own && own.name !== "loop") return { from: t.from, to: t.to, kind: "here", word: localWord(own, r) }
  return is("variable", words.variables) ?? is("setting", words.settings) ?? is("function", words.functions)
}
