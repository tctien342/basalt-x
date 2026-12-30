/** Reads the text of a Jinja template as far as an editor needs it: tags and their words, blocks, the names it sets, and what stands at a place. It never runs one: that is the server's work. */

export type Kind = "keyword" | "name" | "field" | "filter" | "test" | "call" | "string" | "number" | "op"
export interface Token { from: number; to: number; kind: Kind; text: string }
/** One `{% %}`, `{{ }}` or `{# #}`. `inner`: what lies between its marks. */
export interface Tag { kind: "statement" | "expression" | "comment"; from: number; to: number; inner: [number, number]; closed: boolean; tokens: Token[]; /** The first word of a statement. */ word: string }
export interface Block { open: Tag; mids: Tag[]; close: Tag | null }
export interface Read { text: string; tags: Tag[]; blocks: Block[]; /** Closing tags without an opening one. */ stray: Tag[] }

const KEYWORDS = new Set("and or not in is if else elif endif for endfor recursive set endset macro endmacro call endcall filter endfilter block endblock raw endraw with endwith autoescape endautoescape extends include import from as do break continue generation endgeneration".split(" "))
const CONSTANTS = new Set(["true", "false", "none", "True", "False", "None"])
export const PAIRS: Readonly<Record<string, string>> = { if: "endif", for: "endfor", macro: "endmacro", call: "endcall", filter: "endfilter", set: "endset", block: "endblock", with: "endwith", raw: "endraw", autoescape: "endautoescape", generation: "endgeneration" }
const ENDS = new Set(Object.values(PAIRS))
const MIDS: Readonly<Record<string, readonly string[]>> = { if: ["elif", "else"], for: ["else"] }

export function read(text: string): Read {
  const tags: Tag[] = []
  let at = 0
  while (at < text.length) {
    const from = text.indexOf("{", at)
    if (from < 0) break
    const mark = text[from + 1]
    if (mark !== "%" && mark !== "{" && mark !== "#") { at = from + 1; continue }
    const tag = mark === "#" ? comment(text, from) : words(text, from, mark === "%" ? "statement" : "expression")
    tags.push(tag)
    at = Math.max(tag.to, from + 2)
    if (tag.word === "raw" && tag.closed) {
      const end = /\{%[-+]?\s*endraw/g
      end.lastIndex = at
      at = end.exec(text)?.index ?? text.length
    }
  }
  return { text, tags, ...pair(tags) }
}

function comment(text: string, from: number): Tag {
  const end = text.indexOf("#}", from + 2), to = end < 0 ? text.length : end + 2
  return { kind: "comment", from, to, inner: [from + 2, end < 0 ? to : end], closed: end >= 0, tokens: [], word: "" }
}

const NUMBER = /\d[\d_]*(?:\.\d+)?(?:[eE][+-]?\d+)?/y, NAME = /[\p{L}_][\p{L}\p{N}_]*/uy, OP = /\*\*|\/\/|==|!=|<=|>=|[^\s\w]/y
const take = (re: RegExp, text: string, at: number) => { re.lastIndex = at; return re.exec(text)?.[0] ?? "" }
function words(text: string, from: number, kind: "statement" | "expression"): Tag {
  const start = from + 2 + (/[-+]/.test(text[from + 2] ?? "") ? 1 : 0), end = kind === "statement" ? "%}" : "}}", tokens: Token[] = []
  let at = start, depth = 0
  const done = (to: number, inner: number, closed: boolean): Tag => ({ kind, from, to, inner: [start, inner], closed, tokens: named(tokens), word: kind === "statement" ? tokens[0]?.text ?? "" : "" })
  while (at < text.length) {
    const c = text[at]
    if (/\s/.test(c)) { at++; continue }
    if (!depth || kind === "statement") {
      if (text.startsWith(end, at)) return done(at + 2, at, true)
      if ((c === "-" || c === "+") && text.startsWith(end, at + 1)) return done(at + 3, at, true)
    }
    // a tag that was never closed ends where the next one begins, so that one slip does not turn the rest of the text over
    if (c === "{" && text[at + 1] === "%") return done(at, at, false)
    if (c === '"' || c === "'") {
      let to = at + 1
      while (to < text.length && text[to] !== c) to += text[to] === "\\" ? 2 : 1
      to = Math.min(text.length, to + 1)
      tokens.push({ from: at, to, kind: "string", text: text.slice(at, to) }); at = to; continue
    }
    const number = take(NUMBER, text, at), name = number ? "" : take(NAME, text, at), got = number || name || take(OP, text, at) || c
    if (got === "{" || got === "(" || got === "[") depth++
    else if (got === "}" || got === ")" || got === "]") depth = Math.max(0, depth - 1)
    tokens.push({ from: at, to: at + got.length, kind: number ? "number" : name ? "name" : "op", text: got })
    at += got.length
  }
  return done(text.length, text.length, false)
}
/** What each name is, by what stands around it. */
function named(tokens: Token[]): Token[] {
  tokens.forEach((t, i) => {
    if (t.kind !== "name") return
    const before = tokens[i - 1]?.text, isTest = before === "is" || (before === "not" && tokens[i - 2]?.text === "is")
    t.kind = before === "." ? "field" : before === "|" ? "filter" : isTest && t.text !== "not" ? "test" : KEYWORDS.has(t.text) || CONSTANTS.has(t.text) ? "keyword" : tokens[i + 1]?.text === "(" ? "call" : "name"
  })
  return tokens
}

/** `{% set x = 1 %}` stands alone; `{% set x %}` begins a block. */
const opens = (t: Tag) => Object.hasOwn(PAIRS, t.word) && !(t.word === "set" && t.tokens.some((x) => x.text === "="))
function pair(tags: Tag[]): Pick<Read, "blocks" | "stray"> {
  const blocks: Block[] = [], stray: Tag[] = [], stack: Block[] = []
  for (const t of tags) {
    if (t.kind !== "statement") continue
    if (opens(t)) { const b: Block = { open: t, mids: [], close: null }; blocks.push(b); stack.push(b); continue }
    const top = stack.at(-1)
    if (top && MIDS[top.open.word]?.includes(t.word)) { top.mids.push(t); continue }
    if (t.word === "else" || t.word === "elif") { stray.push(t); continue }
    if (!ENDS.has(t.word)) continue
    // one that was forgotten inside does not take the closing tag of the block around it
    const n = stack.findLastIndex((b) => PAIRS[b.open.word] === t.word)
    if (n < 0) { stray.push(t); continue }
    stack[n].close = t
    stack.length = n
  }
  return { blocks, stray }
}
/** The blocks around a place, from the outside in. */
export const around = (r: Read, pos: number): Block[] => r.blocks.filter((b) => b.open.to <= pos && (!b.close || pos <= b.close.from))
/** Those that are open at a place because no closing tag comes, from the inside out: what a closing tag there would close. */
export const unclosed = (r: Read, pos: number): Block[] => r.blocks.filter((b) => !b.close && b.open.to <= pos).reverse()
/** All tags of the block that one of them belongs to. */
export function partners(r: Read, pos: number): Tag[] {
  const on = (t: Tag | null) => !!t && t.from <= pos && pos <= t.to, b = r.blocks.find((x) => on(x.open) || on(x.close) || x.mids.some(on))
  return b ? [b.open, ...b.mids, ...(b.close ? [b.close] : [])] : []
}
/** The tag that a place lies in, between its marks. */
export const tagAt = (r: Read, pos: number): Tag | undefined => r.tags.find((t) => t.from + 2 <= pos && (t.closed ? pos <= t.inner[1] : pos <= t.to))

/** The parts of the text outside tags that reach the model, as the server's renderer cuts them (`trim_blocks`, `lstrip_blocks`): `-` takes all space on its side, a statement the line end behind it and the indent before it, and the last line end of the file goes. */
export function kept(r: Read): [number, number][] {
  const out: [number, number][] = [], { text, tags } = r
  let at = 0
  for (let i = 0; i <= tags.length; i++) {
    const before = tags[i - 1] as Tag | undefined, after = tags[i] as Tag | undefined
    let from = at, to = after?.from ?? text.length
    if (before?.closed) {
      const sign = text[before.to - 3]
      if (sign === "-") while (from < to && /\s/.test(text[from])) from++
      else if (before.kind !== "expression" && sign !== "+" && text[from] === "\n") from++
    }
    if (after) {
      const sign = text[after.from + 2]
      if (sign === "-") while (to > from && /\s/.test(text[to - 1])) to--
      else if (after.kind !== "expression" && sign !== "+") { const start = text.lastIndexOf("\n", to - 1) + 1; if (start >= at && !text.slice(start, to).trim()) to = Math.max(from, start) }
      at = after.to
    } else if (text[to - 1] === "\n") to = Math.max(from, to - 1)
    if (to > from) out.push([from, to])
  }
  return out
}

/* ---- the names it sets ---- */

/** A step from a name to what is meant: a field, or one item of a list. */
export type Step = { field: string } | { item: true }
export interface Path { name: string; steps: Step[] }
export interface Local { name: string; how: "set" | "for" | "macro" | "argument"; tag: Tag; /** Where it can be used. */ from: number; to: number; /** What it was made from, when that is a name with fields. */ of?: Path; /** The names in `namespace(…)`. */ fields?: string[]; /** The arguments of a macro. */ args?: string[] }

/** `name.field[0].field` from token `i` on, and the token behind it. A slice of a list is that list. */
function pathFrom(tokens: Token[], i: number): { path: Path; next: number } | null {
  if (tokens[i]?.kind !== "name") return null
  const path: Path = { name: tokens[i].text, steps: [] }
  let n = i + 1
  for (;;) {
    if (tokens[n]?.text === "." && tokens[n + 1]?.kind === "field") { path.steps.push({ field: tokens[n + 1].text }); n += 2; continue }
    if (tokens[n]?.text !== "[") break
    const end = closing(tokens, n), inside = tokens.slice(n + 1, end), [only] = inside
    if (inside.length === 1 && only.kind === "string") path.steps.push({ field: only.text.slice(1, -1) })
    else if (!inside.some((t) => t.text === ":")) path.steps.push({ item: true })
    n = end + 1
  }
  return { path, next: n }
}
function closing(tokens: Token[], i: number): number {
  let depth = 0
  for (let n = i; n < tokens.length; n++) { if ("([{".includes(tokens[n].text)) depth++; else if (")]}".includes(tokens[n].text) && !--depth) return n }
  return tokens.length
}
/** The path that ends right before token `i`: what a point there would open. */
export function pathBefore(tokens: Token[], i: number): Path | null {
  let n = i - 1
  while (n >= 0) {
    if (tokens[n].text === "]") { let depth = 0; do { if (tokens[n].text === "]") depth++; else if (tokens[n].text === "[") depth--; n-- } while (n >= 0 && depth); continue }
    if (tokens[n].kind === "field") { n -= 2; continue }
    break
  }
  const got = n >= 0 ? pathFrom(tokens.slice(0, i), n) : null
  return got && got.next === i ? got.path : null
}

const names = (tokens: Token[]) => tokens.filter((t) => t.kind === "name" || t.kind === "call")
export function locals(r: Read): Local[] {
  const out: Local[] = [], scopes = r.blocks.filter((b) => b.open.word === "for" || b.open.word === "macro" || b.open.word === "call"), end = (b: Block) => b.close?.from ?? r.text.length
  for (const tag of r.tags) {
    if (tag.kind !== "statement") continue
    const t = tag.tokens, block = r.blocks.find((b) => b.open === tag)
    const outer = scopes.filter((b) => b.open !== tag && b.open.to <= tag.from && tag.from <= end(b)).at(-1), scope = { from: tag.to, to: outer ? end(outer) : r.text.length }
    if (tag.word === "set") {
      const eq = t.findIndex((x) => x.text === "="), left = t.slice(1, eq < 0 ? undefined : eq)
      if (left.some((x) => x.text === ".")) continue        // a field of a namespace that is there already
      const got = eq < 0 ? null : pathFrom(t, eq + 1), call = eq >= 0 && t[eq + 1]?.text === "namespace" ? t.slice(eq + 2) : null
      for (const x of names(left)) out.push({ name: x.text, how: "set", tag, ...scope, ...(got && got.next === t.length ? { of: got.path } : {}), ...(call ? { fields: call.flatMap((k, i) => (k.kind === "name" && call[i + 1]?.text === "=" ? [k.text] : [])) } : {}) })
    } else if (tag.word === "for" && block) {
      const at = t.findIndex((x) => x.text === "in"), left = names(t.slice(1, at < 0 ? undefined : at)), got = at < 0 ? null : pathFrom(t, at + 1), after = got && t[got.next]?.text
      const whole = got && (!after || after === "if" || after === "recursive" || (after === "|" && ["reverse", "list", "sort", "unique"].includes(t[got.next + 1]?.text)))
      for (const x of left) out.push({ name: x.text, how: "for", tag, from: tag.to, to: end(block), ...(whole && left.length === 1 ? { of: { ...got.path, steps: [...got.path.steps, { item: true }] } } : {}) })
      out.push({ name: "loop", how: "for", tag, from: tag.to, to: end(block) })
    } else if (tag.word === "macro" && block && t[1]) {
      const args = t.slice(3).flatMap((x, i, all) => (x.kind === "name" && (all[i - 1]?.text === "," || i === 0) ? [x.text] : []))
      out.push({ name: t[1].text, how: "macro", tag, from: tag.from, to: scope.to, args })
      for (const name of args) out.push({ name, how: "argument", tag, from: tag.to, to: end(block) })
    }
  }
  return out
}
/** Those that can be used at a place; of two with one name the one that was set last. */
export function localsAt(all: Local[], pos: number): Local[] {
  const at = new Map<string, Local>()
  for (const l of all) if (l.from <= pos && pos <= l.to) at.set(l.name, l)
  return [...at.values()]
}

/* ---- what stands at a place ---- */

export type Place =
  /** The first word of a statement. */ | { in: "statement"; from: number; word: string }
  | { in: "expression" | "filter" | "test"; from: number; word: string }
  | { in: "field"; from: number; word: string; of: Path | null }
  /** Text that goes to the model, also inside quotes. */ | { in: "text"; from: number; word: string; quoted: boolean }
  /** Where a new name is made up, or a comment is written. */ | { in: "nothing" }
/** What a word that is typed at `pos` would be; `from`: where it begins. */
export function placeAt(r: Read, pos: number): Place {
  const tag = tagAt(r, pos)
  if (!tag) return textPlace(r.text, pos, false, r.tags.findLast((t) => t.to <= pos)?.to ?? 0)
  if (tag.kind === "comment") return { in: "nothing" }
  if (pos < tag.inner[0]) return { in: "nothing" }
  const t = tag.tokens, string = t.find((x) => x.kind === "string" && x.from < pos && (pos < x.to || x.text.length < 2 || x.text.at(-1) !== x.text[0]))
  if (string) return textPlace(r.text, pos, true, string.from + 1)
  const n = t.findIndex((x) => x.from < pos && pos <= x.to && !["op", "string", "number"].includes(x.kind)), before = n < 0 ? t.findLastIndex((x) => x.to <= pos) : n - 1
  const from = n < 0 ? pos : t[n].from, word = n < 0 ? "" : r.text.slice(from, pos), prev = t[before]
  if (t.some((x) => x.kind === "number" && x.from < pos && pos <= x.to)) return { in: "nothing" }
  if (!prev) return { in: tag.kind === "statement" ? "statement" : "expression", from, word }
  if (prev.text === ".") return { in: "field", from, word, of: pathBefore(t, before) }
  if (prev.text === "|") return { in: "filter", from, word }
  if (prev.text === "is" || (prev.text === "not" && t[before - 1]?.text === "is")) return { in: "test", from, word }
  const made = (tag.word === "for" && !t.slice(0, before + 1).some((x) => x.text === "in")) || (tag.word === "macro" && !t.slice(0, before + 1).some((x) => x.text === "=")) || tag.word === "block" || (tag.word === "set" && before === 0)
  return made ? { in: "nothing" } : { in: "expression", from, word }
}
function textPlace(text: string, pos: number, quoted: boolean, start: number): Place {
  const before = text.slice(Math.max(start, pos - 60), pos), marker = /<[/|]?[\w|]*$/.exec(before), word = marker?.[0] ?? (quoted ? "" : /(?:^|[\n}])[ \t]*(\w+)$/.exec(before)?.[1] ?? "")
  return { in: "text", from: pos - word.length, word, quoted }
}
