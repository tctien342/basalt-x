/**
 * Small Markdown renderer for console surfaces — the port of serve/web/md.js
 * (window.BasaltMD). Model output is untrusted, so it only ever BUILDS DOM
 * nodes (createElement / textContent / append); there is no HTML parsing
 * anywhere, so raw markup in the text shows as literal text. Links: http,
 * https, mailto only (target=_blank, rel=noopener noreferrer); images are
 * never loaded (an image becomes a link labelled with its alt text), but for
 * those that are in the text itself or in the owner's own file storage, which
 * load when they come near (picture.ts); several in a row become a gallery.
 * A link to another file of that storage becomes a badge with Preview and
 * Download: links to it like the name, which the chat takes over (markdown.tsx).
 * Supported: headings, bold/italic/strike, inline code, fenced code (with
 * Copy), nested lists, blockquotes, GFM tables, links, hr.
 *
 * `createView` keeps the blocks that did not change between two updates, so a
 * growing reply re-renders only its tail (the alias test card streams through
 * it; the chat tab reuses it). Styles live in index.css (.md rules).
 */

import { lazyPicture, ours, sidesOf, storedName } from "./picture"

const MAX_INLINE = 20000 // a longer paragraph skips emphasis (keeps the scan linear)

/* ---- nodes ---- */

export type InlineNode =
  | { t: "text"; v: string }
  | { t: "br" }
  | { t: "code"; v: string }
  | { t: "a"; href: string; c: InlineNode[] }
  | { t: "img"; src: string; alt: string }
  | { t: "file"; href: string; /** As the reply calls it. */ name: string; /** To save it as. */ file: string; size: string; /** Where the model has it on the server, when the link says so. */ path?: string }
  | { t: "strong" | "em" | "del"; c: InlineNode[] }

export type Block =
  | { t: "p"; c: InlineNode[] }
  | { t: "h"; n: number; c: InlineNode[] }
  | { t: "pics"; c: Extract<InlineNode, { t: "img" }>[] }
  | { t: "hr" }
  | { t: "code"; lang: string; text: string; open: boolean }
  | { t: "quote"; c: Block[] }
  | { t: "ul" | "ol"; start: number | null; items: Block[][] }
  | { t: "table"; align: string[]; head: InlineNode[][]; rows: InlineNode[][][] }

/** Anything with createElement — the real Document, or a test fake. */
export type MdDoc = Pick<Document, "createElement">

const defaultDoc = (): MdDoc => {
  if (typeof document !== "undefined") return document
  throw new Error("md.ts needs a document")
}

/* ---- urls ---- */

/** An absolute http(s)/mailto url without whitespace or control characters
 *  (a tab inside "java\tscript:" is ignored by browsers). */
export function safeUrl(u: unknown): string | null {
  const s = String(u ?? "").trim()
  if (!s || /[\x00-\x20\x7f-\x9f\u2028\u2029]/.test(s)) return null
  const m = /^([a-zA-Z][a-zA-Z0-9+.-]*):([\s\S]*)$/.exec(s)
  if (!m) return null
  const scheme = m[1].toLowerCase()
  if (scheme === "mailto") return m[2] ? s : null
  if ((scheme === "http" || scheme === "https") && /^\/\/[^/?#]+/.test(m[2])) return s
  return null
}

/** A picture that is in the text itself (serve/workspace.py writes it there). One from an address is never loaded: that would tell its host what a chat holds. */
const PICTURE = /^data:image\/(?:png|jpeg|webp|gif);base64,[A-Za-z0-9+/]+={0,2}$/

/* ---- inline ---- */

/** The id of a training job, as the chat's tools name it: a link to the job's page. */
const JOB = /^t-\d{8}-[0-9a-f]{4}(?![\w-])/
const jobPage = (id: string) => `#/models/training/${id}`

const PUNCT = /[!-/:-@[-`{-~]/
const isAlnum = (c: string | undefined): boolean => !!c && /[A-Za-z0-9]/.test(c)
const isSpace = (c: string | undefined): boolean => !c || /\s/.test(c)

/** The end of a code span that opens at i (a run of n backticks), or -1. */
function codeEnd(s: string, i: number, n: number): number {
  for (let j = s.indexOf("`", i + n); j >= 0; j = s.indexOf("`", j)) {
    let k = j
    while (s[k] === "`") k++
    if (k - j === n) return j
    j = k
  }
  return -1
}

const tick = (s: string, i: number): number => {
  let n = 0
  while (s[i + n] === "`") n++
  return n
}

/** The index of the closing `marker` for an emphasis opened before `from`, or -1. */
function findClose(s: string, from: number, marker: string): number {
  const c = marker[0]
  for (let j = from; j < s.length; j++) {
    const ch = s[j]
    if (ch === "\\") {
      j++
      continue
    }
    if (ch === "`") {
      const n = tick(s, j)
      const e = codeEnd(s, j, n)
      j = e >= 0 ? e + n - 1 : j + n - 1
      continue
    }
    if (ch !== c) continue
    let r = 0
    while (s[j + r] === c) r++
    if (r === marker.length && j > from && !isSpace(s[j - 1]) && !(c === "_" && isAlnum(s[j + r]))) return j
    j += r - 1
  }
  return -1
}

/** What an address holds without a meaning of its own, taken at once: a picture's is millions of characters. */
const PLAIN = /[A-Za-z0-9+/=:;,._-]+/y

/** "[text](dest "title")" at s[i] === "[": { text, url, end } or null. */
function parseLink(s: string, i: number): { text: string; url: string; end: number } | null {
  let depth = 0
  let j = i
  for (; j < s.length; j++) {
    const ch = s[j]
    if (ch === "\\") {
      j++
      continue
    }
    if (ch === "`") {
      const n = tick(s, j)
      const e = codeEnd(s, j, n)
      j = e >= 0 ? e + n - 1 : j + n - 1
      continue
    }
    if (ch === "[") depth++
    else if (ch === "]" && --depth === 0) break
  }
  if (j >= s.length || s[j + 1] !== "(") return null
  const text = s.slice(i + 1, j)
  let k = j + 2
  while (s[k] === " ") k++
  let url = ""
  if (s[k] === "<") {
    const e = s.indexOf(">", k)
    if (e < 0 || s.slice(k, e).includes("\n")) return null
    url = s.slice(k + 1, e)
    k = e + 1
  } else {
    let par = 0
    for (; k < s.length; k++) {
      PLAIN.lastIndex = k
      const run = PLAIN.exec(s)?.[0]
      if (run) {
        url += run
        k += run.length - 1
        continue
      }
      const ch = s[k]
      if (/\s/.test(ch)) break
      if (ch === "\\" && k + 1 < s.length) {
        url += s[++k]
        continue
      }
      if (ch === "(") par++
      else if (ch === ")") {
        if (!par) break
        par--
      }
      url += ch
    }
  }
  while (s[k] === " ") k++
  const q = s[k]
  if (q === '"' || q === "'" || q === "(") {
    // an optional title, dropped
    const e = s.indexOf(q === "(" ? ")" : q, k + 1)
    if (e < 0) return null
    k = e + 1
    while (s[k] === " ") k++
  }
  return s[k] === ")" ? { text, url, end: k + 1 } : null
}

const plain = (nodes: InlineNode[]): string =>
  nodes
    .map((n) => ("v" in n && typeof n.v === "string" ? n.v : "c" in n ? plain(n.c) : ""))
    .join("")

const EXT = /\.([a-z0-9]{1,8})$/i
const extOf = (name: string): string => EXT.exec(name)?.[1].toLowerCase() ?? ""
/** What the server writes behind the link of a file (serve/workspace.py `send`). */
const SAID = /^ \((\d[\d.]* [KM]B), the link (?:works for \d+ days?|does not end)\)/

/** The badge for a link to a file in the owner's storage, null for every other link. */
function fileNode(href: string, label: string): Extract<InlineNode, { t: "file" }> | null {
  const kept = storedName(href)
  if (!kept) return null
  const name = label.trim() === href ? kept : label.trim().split("/").at(-1) || kept
  return { t: "file", href, name, file: extOf(name) === extOf(kept) ? name : kept, size: "", ...(label.trim().startsWith("/tmp/") ? { path: label.trim() } : {}) }
}

/** Markdown text → inline nodes: text, br, code, strong, em, del, a (links
 *  are flat — never nested). `noLink` keeps links plain text (link labels). */
export function inline(s: string, noLink = false): InlineNode[] {
  const out: InlineNode[] = []
  let buf = ""
  let i = 0
  const flush = () => {
    if (buf) {
      out.push({ t: "text", v: buf })
      buf = ""
    }
  }
  /** Of the server's own line around a file only the badge stays. Returns where the text goes on. */
  const file = (node: Extract<InlineNode, { t: "file" }>, end: number): number => {
    const said = SAID.exec(s.slice(end, end + 80))
    if (said) { node.size = said[1]; buf = buf.replace(/📎 $/, "") }
    flush()
    out.push(node)
    return end + (said?.[0].length ?? 0)
  }
  const emph = s.length <= MAX_INLINE
  while (i < s.length) {
    const c = s[i]
    if (c === "\\" && i + 1 < s.length && PUNCT.test(s[i + 1])) {
      buf += s[i + 1]
      i += 2
      continue
    }
    if (c === "\n") {
      flush()
      out.push({ t: "br" })
      i++
      continue
    }
    if (c === "`") {
      const n = tick(s, i)
      const e = codeEnd(s, i, n)
      if (e < 0) {
        buf += s.slice(i, i + n)
        i += n
        continue
      }
      let v = s.slice(i + n, e).replace(/\n/g, " ")
      if (v.length > 2 && v[0] === " " && v[v.length - 1] === " " && v.trim()) v = v.slice(1, -1)
      flush()
      out.push(!noLink && JOB.exec(v)?.[0] === v ? { t: "a", href: jobPage(v), c: [{ t: "code", v }] } : { t: "code", v })
      i = e + n
      continue
    }
    if (!noLink && (c === "[" || (c === "!" && s[i + 1] === "["))) {
      const img = c === "!"
      const l = parseLink(s, img ? i + 1 : i)
      if (l) {
        const href = safeUrl(l.url), kept = href && !(img && ours(l.url)) ? fileNode(href, plain(inline(l.text, true))) : null
        if (kept) { i = file(kept, l.end); continue }
        flush()
        if (img) {
          // never loaded: a link labelled with the alt text, or the alt text
          const alt = plain(inline(l.text, true)).trim()
          if (PICTURE.test(l.url) || ours(l.url)) out.push({ t: "img", src: l.url, alt })
          else out.push(href ? { t: "a", href, c: [{ t: "text", v: alt || href }] } : { t: "text", v: alt || "[image]" })
        } else if (href) out.push({ t: "a", href, c: inline(l.text, true) })
        else out.push(...inline(l.text, true)) // a link we do not follow is plain text
        i = l.end
        continue
      }
    }
    if (!noLink && c === "<") {
      const m = /^<((?:https?:\/\/|mailto:)[^\s<>]+)>/i.exec(s.slice(i, i + 2000))
      if (m && safeUrl(m[1])) {
        flush()
        out.push(fileNode(m[1], m[1]) ?? { t: "a", href: m[1], c: [{ t: "text", v: m[1] }] })
        i += m[0].length
        continue
      }
    }
    const job = !noLink && c === "t" && !/[\w/-]/.test(s[i - 1] ?? " ") ? JOB.exec(s.slice(i, i + 20))?.[0] : undefined
    if (job) {
      flush()
      out.push({ t: "a", href: jobPage(job), c: [{ t: "text", v: job }] })
      i += job.length
      continue
    }
    if (!noLink && c === "h" && /^https?:\/\//i.test(s.slice(i, i + 8)) && !isAlnum(s[i - 1])) {
      const m = /^https?:\/\/[^\s<>]+/i.exec(s.slice(i, i + 2000))
      let u = m ? m[0] : ""
      for (; u; ) {
        // trailing punctuation and an unbalanced ")" are not part of the url
        const last = u[u.length - 1]
        if (/[.,;:!?'"\]*_~]/.test(last) || (last === ")" && (u.match(/\(/g) || []).length < (u.match(/\)/g) || []).length)) u = u.slice(0, -1)
        else break
      }
      if (safeUrl(u)) {
        flush()
        out.push(fileNode(u, u) ?? { t: "a", href: u, c: [{ t: "text", v: u }] })
        i += u.length
        continue
      }
    }
    if (emph && (c === "*" || c === "_" || c === "~")) {
      let r = 0
      while (s[i + r] === c) r++
      const prev = s[i - 1]
      const tries = c === "~" ? (r >= 2 ? ["~~"] : []) : r >= 3 ? [c.repeat(3), c.repeat(2), c] : r === 2 ? [c.repeat(2), c] : [c]
      let done = false
      for (const mk of tries) {
        if (c === "_" && isAlnum(prev)) break // snake_case stays text
        if (isSpace(s[i + mk.length])) continue
        const e = findClose(s, i + mk.length, mk)
        if (e < 0) continue
        const inner = inline(s.slice(i + mk.length, e), noLink)
        flush()
        const node: InlineNode =
          mk.length === 3
            ? { t: "strong", c: [{ t: "em", c: inner }] }
            : mk === "~~"
              ? { t: "del", c: inner }
              : { t: mk.length === 2 ? "strong" : "em", c: inner }
        out.push(node)
        i = e + mk.length
        done = true
        break
      }
      if (!done) {
        buf += s.slice(i, i + r)
        i += r
      }
      continue
    }
    buf += c
    i++
  }
  flush()
  return out
}

/* ---- blocks ---- */

const FENCE = /^ {0,3}(`{3,}|~{3,})(.*)$/
const HEAD = /^ {0,3}(#{1,6})(?:[ \t]+(.*?))?(?:[ \t]+#+)?[ \t]*$/
const HR = /^ {0,3}([-*_])(?:[ \t]*\1){2,}[ \t]*$/
const QUOTE = /^ {0,3}>/
const ITEM = /^( *)([-+*]|\d{1,9}[.)])( +|$)(.*)$/
const DELIM = /^\s*\|?\s*:?-+:?\s*(\|\s*:?-+:?\s*)*\|?\s*$/
const indentOf = (l: string): number => /^ */.exec(l)![0].length

function fenceOpen(l: string): { ch: string; n: number; indent: number; lang: string } | null {
  const m = FENCE.exec(l)
  if (!m || (m[1][0] === "`" && m[2].includes("`"))) return null
  return { ch: m[1][0], n: m[1].length, indent: indentOf(l), lang: (m[2].trim().split(/\s+/)[0] || "").slice(0, 30) }
}

const isFenceClose = (l: string, f: { ch: string; n: number }): boolean => {
  const m = /^ {0,3}(`{3,}|~{3,})[ \t]*$/.exec(l)
  return !!m && m[1][0] === f.ch && m[1].length >= f.n
}

/** Split a table row into its cells (the | inside a code span or after a
 *  backslash does not split). */
function cells(line: string): string[] {
  const s = line.trim()
  const out: string[] = []
  let cur = ""
  for (let i = 0; i < s.length; i++) {
    const ch = s[i]
    if (ch === "\\" && s[i + 1] === "|") {
      cur += "|"
      i++
      continue
    }
    if (ch === "`") {
      const n = tick(s, i)
      const e = codeEnd(s, i, n)
      if (e >= 0) {
        cur += s.slice(i, e + n)
        i = e + n - 1
        continue
      }
    }
    if (ch === "|") {
      out.push(cur)
      cur = ""
      continue
    }
    cur += ch
  }
  out.push(cur)
  if (s[0] === "|") out.shift()
  if (out.length && /^\s*$/.test(out[out.length - 1]) && s[s.length - 1] === "|") out.pop()
  return out.map((x) => x.trim())
}

const tableAt = (lines: string[], i: number): boolean =>
  i + 1 < lines.length &&
  lines[i].includes("|") &&
  DELIM.test(lines[i + 1]) &&
  lines[i + 1].includes("|") &&
  cells(lines[i]).length === cells(lines[i + 1]).length

/** Does this line start a block that ends a paragraph? */
function interrupts(lines: string[], j: number): boolean {
  const l = lines[j]
  if (fenceOpen(l) || HEAD.test(l) || HR.test(l) || QUOTE.test(l)) return true
  const m = ITEM.exec(l)
  if (m && m[4].trim() && (!/\d/.test(m[2][0]) || parseInt(m[2], 10) === 1)) return true
  return tableAt(lines, j)
}

function parseBlocks(lines: string[]): Block[] {
  const out: Block[] = []
  let i = 0
  while (i < lines.length) {
    const line = lines[i]
    if (!line.trim()) {
      i++
      continue
    }
    const f = fenceOpen(line)
    if (f) {
      const body: string[] = []
      let j = i + 1
      while (j < lines.length && !isFenceClose(lines[j], f)) {
        let l = lines[j]
        for (let k = 0; k < f.indent && l[0] === " "; k++) l = l.slice(1)
        body.push(l)
        j++
      }
      out.push({ t: "code", lang: f.lang, text: body.join("\n"), open: j >= lines.length })
      i = j + 1
      continue
    }
    const h = HEAD.exec(line)
    if (h) {
      out.push({ t: "h", n: h[1].length, c: inline((h[2] || "").trim()) })
      i++
      continue
    }
    if (HR.test(line)) {
      out.push({ t: "hr" })
      i++
      continue
    }
    if (QUOTE.test(line)) {
      const q: string[] = []
      let j = i
      while (j < lines.length && lines[j].trim()) {
        if (QUOTE.test(lines[j])) q.push(lines[j].replace(/^ {0,3}> ?/, ""))
        else if (q.length && q[q.length - 1].trim() && !interrupts(lines, j)) q.push(lines[j]) // lazy continuation
        else break
        j++
      }
      out.push({ t: "quote", c: parseBlocks(q) })
      i = j
      continue
    }
    if (ITEM.test(line)) {
      i = parseList(lines, i, out)
      continue
    }
    if (tableAt(lines, i)) {
      const head = cells(line)
      const align = cells(lines[i + 1]).map((c) => (c[0] === ":" ? (c.endsWith(":") ? "center" : "left") : c.endsWith(":") ? "right" : ""))
      const rows: InlineNode[][][] = []
      let j = i + 2
      while (j < lines.length && lines[j].trim() && lines[j].includes("|") && !fenceOpen(lines[j]) && !QUOTE.test(lines[j])) {
        const r = cells(lines[j])
        while (r.length < head.length) r.push("")
        rows.push(r.slice(0, head.length).map((x) => inline(x)))
        j++
      }
      out.push({ t: "table", align, head: head.map((x) => inline(x)), rows })
      i = j
      continue
    }
    const p = [line.replace(/^\s+/, "")]
    let j = i + 1
    while (j < lines.length && lines[j].trim() && !interrupts(lines, j)) p.push(lines[j++].replace(/^\s+/, ""))
    out.push({ t: "p", c: inline(p.join("\n")) })
    i = j
  }
  return out
}

/** Paragraphs that hold nothing but pictures, one after the other: one gallery. */
function galleries(blocks: Block[]): Block[] {
  const out: Block[] = []
  let pics: Extract<InlineNode, { t: "img" }>[] = [], from: Block[] = []
  const end = () => { if (pics.length > 1) out.push({ t: "pics", c: pics }); else out.push(...from); pics = []; from = [] }
  for (const b of blocks) {
    const own = b.t === "p" && b.c.every((n) => n.t === "img" || n.t === "br" || (n.t === "text" && !n.v.trim())) ? b.c.filter((n) => n.t === "img") : []
    if (own.length) { pics.push(...own); from.push(b) } else { end(); out.push(b) }
  }
  end()
  return out
}

export function parse(text: string): Block[] {
  return galleries(parseBlocks(
    String(text ?? "")
      .replace(/\r\n?/g, "\n")
      .replace(/\t/g, "    ")
      .split("\n"),
  ))
}

/** A list starting at lines[i]; nested lists and indented lines belong to the
 *  item above them. Returns the next line index. */
function parseList(lines: string[], i: number, out: Block[]): number {
  const first = ITEM.exec(lines[i])!
  const base = first[1].length
  const ordered = /\d/.test(first[2][0])
  const items: Block[][] = []
  while (i < lines.length) {
    const m = ITEM.exec(lines[i])
    if (!m || m[1].length < base || m[1].length - base >= 2 || /\d/.test(m[2][0]) !== ordered) break
    const off = m[1].length + m[2].length + (m[3].length > 4 || !m[4] ? 1 : m[3].length)
    const body = [m[4]]
    i++
    while (i < lines.length) {
      const l = lines[i]
      if (!l.trim()) {
        // a blank line stays in the item only if the list goes on
        let k = i + 1
        while (k < lines.length && !lines[k].trim()) k++
        if (k >= lines.length) {
          i = k
          break
        }
        const n = ITEM.exec(lines[k])
        const ind = indentOf(lines[k])
        const sibling = n && ind >= base && ind - base < 2 && /\d/.test(n[2][0]) === ordered
        if (sibling || ind > base) {
          for (; i < k; i++) body.push("")
          continue
        }
        break
      }
      const ind = indentOf(l)
      const n = ITEM.exec(l)
      if (n && ind - base < 2) break // the next sibling (or the end of this list)
      if (ind > base) {
        body.push(l.slice(Math.min(ind, off)))
        i++
        continue
      }
      if (body[body.length - 1].trim() && !interrupts(lines, i)) {
        body.push(l)
        i++
        continue
      } // lazy continuation
      break
    }
    items.push(parseBlocks(body))
  }
  const start = ordered ? parseInt(first[2], 10) : null
  out.push({ t: ordered ? "ol" : "ul", start: start !== 1 ? start : null, items })
  return i
}

/* ---- DOM ---- */

export type CodeBlock = Extract<Block, { t: "code" }>
/** The place of a fenced block that somebody else draws. It stays the same while the block grows. `settled`: nothing more comes. */
export interface FenceView { el: HTMLElement; update(b: CodeBlock, settled: boolean): void }
export type Fence = (b: CodeBlock, settled: boolean) => FenceView
interface Own { view: FenceView; b: CodeBlock }
/** `old`: places of the same part as it was, taken again in their order; `now`: those it has. */
interface Fences { make: Fence; old: Own[]; now: Own[]; settled(b: CodeBlock): boolean }

const mk = (doc: MdDoc, tag: string, cls?: string, text?: string): HTMLElement => {
  const e = doc.createElement(tag)
  if (cls) e.className = cls
  if (text != null) e.textContent = text
  return e
}

/** A small link with only a picture on it, which the style draws. */
function small(doc: MdDoc, cls: string, label: string, href: string | null, name: string): HTMLElement {
  const a = mk(doc, "a", cls)
  for (const [k, v] of [["aria-label", `${label} ${name}`], ["title", label], ["download", name], ["target", "_blank"], ["rel", "noopener noreferrer"]]) a.setAttribute(k, v)
  if (href) a.setAttribute("href", href)
  return a
}

/** What the picture on a file's badge shows. */
const KINDS: [RegExp, string][] = [
  [/^pdf$/, "pdf"], [/^(?:xlsx?|csv|tsv|ods)$/, "sheet"], [/^(?:pptx?|odp)$/, "slides"], [/^(?:png|jpe?g|webp|gif|svg|avif|bmp|tiff?)$/, "picture"], [/^(?:zip|gz|tgz|xz|zst|7z|rar|tar)$/, "zip"],
  [/^(?:docx?|odt|rtf|md|markdown|txt|log)$/, "text"], [/^(?:html?|xml|json|jsonl|ya?ml|toml|css|jsx?|tsx?|py|ipynb|sh|c|h|cc|cpp|hpp|cu|cs|go|rs|java|kt|swift|rb|php|lua|sql|diff|patch)$/, "code"],
]

function inlineDom(doc: MdDoc, nodes: InlineNode[], parent: HTMLElement): HTMLElement {
  for (const n of nodes) {
    if (n.t === "text") parent.append(n.v)
    else if (n.t === "br") parent.append(mk(doc, "br"))
    else if (n.t === "code") parent.append(mk(doc, "code", "md-ic", n.v))
    else if (n.t === "img") {
      const fig = mk(doc, "span", "md-fig"), a = mk(doc, "a", "md-pic"), img = mk(doc, "img"), name = n.alt.split("/").at(-1) || "picture", get = small(doc, "md-get", "Download", null, name)
      a.setAttribute("download", name)
      a.setAttribute("title", name)
      if (n.alt.startsWith("/tmp/")) a.setAttribute("data-path", n.alt)
      img.setAttribute("alt", name)
      const size = sidesOf(n.src)
      // the room it will take, so that nothing moves when it comes
      if (size) fig.setAttribute("style", `--w:${size[0]};--h:${size[1]}`)
      lazyPicture(img as HTMLImageElement, n.src, (url) => { a.setAttribute("href", url); get.setAttribute("href", url) })
      a.append(img)
      fig.append(a, get)
      parent.append(fig)
    } else if (n.t === "file") {
      const box = mk(doc, "span", "md-file"), a = small(doc, "md-file-name", "Preview", n.href, n.file)
      a.removeAttribute("aria-label")
      a.setAttribute("title", n.name)
      if (n.path) a.setAttribute("data-path", n.path)
      a.setAttribute("data-kind", KINDS.find(([is]) => is.test(extOf(n.file)))?.[1] ?? "file")
      a.append(mk(doc, "span", "md-file-text", n.name))
      if (n.size) a.append(mk(doc, "span", "md-file-size", n.size))
      const see = small(doc, "md-file-see", "Preview", n.href, n.file)
      if (n.path) see.setAttribute("data-path", n.path)
      box.append(a, see, small(doc, "md-get", "Download", n.href, n.file))
      parent.append(box)
    } else if (n.t === "a") {
      const a = mk(doc, "a")
      a.setAttribute("href", n.href)
      if (n.href.startsWith("#/")) a.setAttribute("title", "Open its page")
      else {
        a.setAttribute("target", "_blank")
        a.setAttribute("rel", "noopener noreferrer")
        a.setAttribute("title", n.href)
      }
      inlineDom(doc, n.c, a)
      parent.append(a)
    } else {
      const e = mk(doc, n.t)
      inlineDom(doc, n.c, e)
      parent.append(e)
    }
  }
  return parent
}

function copyText(text: string): Promise<void> {
  try {
    if (typeof navigator !== "undefined" && navigator.clipboard?.writeText) return navigator.clipboard.writeText(text)
  } catch {
    /* fall through */
  }
  return new Promise((resolve, reject) => {
    try {
      const t = document.createElement("textarea")
      t.value = text
      t.setAttribute("readonly", "")
      t.style.position = "fixed"
      t.style.opacity = "0"
      document.body.append(t)
      t.select()
      const ok = document.execCommand("copy")
      t.remove()
      ok ? resolve() : reject(new Error("copy refused"))
    } catch (e) {
      reject(e instanceof Error ? e : new Error(String(e)))
    }
  })
}

function codeDom(doc: MdDoc, b: Extract<Block, { t: "code" }>): HTMLElement {
  const wrap = mk(doc, "div", "md-code")
  const hd = mk(doc, "div", "md-code-hd")
  const btn = mk(doc, "button", "md-copy", "Copy")
  btn.setAttribute("type", "button")
  btn.setAttribute("aria-label", "Copy code")
  let timer: ReturnType<typeof setTimeout> | null = null
  btn.addEventListener("click", () => {
    const done = (label: string) => {
      btn.textContent = label
      if (timer) clearTimeout(timer)
      timer = setTimeout(() => {
        btn.textContent = "Copy"
      }, 1400)
    }
    copyText(b.text).then(
      () => done("Copied"),
      () => done("Copy failed"),
    )
  })
  hd.append(mk(doc, "span", "md-lang", b.lang), btn)
  const pre = mk(doc, "pre")
  pre.setAttribute("tabindex", "0")
  pre.append(mk(doc, "code", "", b.text))
  wrap.append(hd, pre)
  return wrap
}

function fenceDom(b: CodeBlock, f: Fences): HTMLElement {
  const kept = f.old.shift()?.view
  kept?.update(b, f.settled(b))
  const view = kept ?? f.make(b, f.settled(b))
  f.now.push({ view, b })
  return view.el
}

function itemDom(doc: MdDoc, item: Block[], f?: Fences): HTMLElement {
  const li = mk(doc, "li")
  for (const x of item) li.append(blockDom(doc, x, f))
  return li
}

function blockDom(doc: MdDoc, b: Block, f?: Fences): HTMLElement {
  switch (b.t) {
    case "p":
      return inlineDom(doc, b.c, mk(doc, "p"))
    case "h":
      return inlineDom(doc, b.c, mk(doc, "h" + b.n, "md-h"))
    case "pics": {
      const box = inlineDom(doc, b.c, mk(doc, "div", "md-pics"))
      box.setAttribute("data-n", String(b.c.length))
      return box
    }
    case "hr":
      return mk(doc, "hr")
    case "code":
      return f ? fenceDom(b, f) : codeDom(doc, b)
    case "quote": {
      const q = mk(doc, "blockquote")
      for (const x of b.c) q.append(blockDom(doc, x, f))
      return q
    }
    case "ul":
    case "ol": {
      const l = mk(doc, b.t)
      if (b.start != null) l.setAttribute("start", String(b.start))
      for (const it of b.items) l.append(itemDom(doc, it, f))
      return l
    }
    case "table": {
      const wrap = mk(doc, "div", "md-table")
      const table = mk(doc, "table")
      const thead = mk(doc, "thead")
      const tbody = mk(doc, "tbody")
      const row = (cellsOf: InlineNode[][], tag: string, into: HTMLElement) => {
        const tr = mk(doc, "tr")
        cellsOf.forEach((c, k) => {
          const td = mk(doc, tag)
          if (b.align[k]) td.setAttribute("data-align", b.align[k])
          inlineDom(doc, c, td)
          tr.append(td)
        })
        into.append(tr)
      }
      row(b.head, "th", thead)
      for (const r of b.rows) row(r, "td", tbody)
      table.append(thead, tbody)
      wrap.append(table)
      return wrap
    }
    default:
      return mk(doc, "div")
  }
}

/** The text without a picture at its end that is not all there yet: its megabytes would be read again with every piece. */
function settled(text: string): string {
  const at = text.lastIndexOf("](data:image/")
  if (at < 0 || text.includes(")", at)) return text
  const from = text.lastIndexOf("![", at)
  return from < 0 ? text : `${text.slice(0, from)}*Loading a picture…*`
}

/** A view keeps the blocks that did not change between two updates (a growing
 *  reply re-renders only its tail). With `fence` the fenced blocks are drawn by
 *  the caller; one inside a list or a quote settles only when the text is `done`,
 *  as the part around it is drawn anew until then. */
export function createView(container: HTMLElement, doc?: MdDoc, fence?: Fence): { update(text: string, done?: boolean): void } {
  const d = doc ?? defaultDoc()
  let prev: { key: string; el: HTMLElement; own: Own[]; /** Of a list: its kind, and each item. */ list?: string; items?: string[] }[] = [], over = false
  return {
    update(text: string, done = false): void {
      const blocks = parse(done ? text : settled(text))
      const lists = blocks.map((b) => (b.t === "ul" || b.t === "ol" ? b.items.map((it) => JSON.stringify(it)) : undefined))
      const keys = blocks.map((b, i) => (b.t === "ul" || b.t === "ol" ? `${b.t} ${b.start} ${lists[i]!.join()}` : JSON.stringify(b)))
      let k = 0
      while (k < prev.length && k < keys.length && prev[k].key === keys[k]) k++
      if (done && !over && fence) for (const p of prev.slice(0, k)) for (const o of p.own) o.view.update(o.b, true)
      over = done
      for (const p of prev.splice(blocks.length)) p.el.remove()
      for (let j = k; j < blocks.length; j++) {
        const b = blocks[j], was = prev[j] as (typeof prev)[number] | undefined
        const f: Fences | undefined = fence && { make: fence, old: was?.own ?? [], now: [], settled: (c) => done || (c === b && !c.open) }
        const items = lists[j], list = items && (b.t === "ul" || b.t === "ol") ? `${b.t} ${b.start}` : undefined
        let el: HTMLElement
        if (items && (b.t === "ul" || b.t === "ol") && was?.items && was.list === list && !was.own.length) {
          // a list that grows, however long: only the items that changed are made anew
          el = was.el
          let same = 0
          while (same < items.length && items[same] === was.items[same]) same++
          while (el.children.length > same) el.lastElementChild!.remove()
          for (const it of b.items.slice(same)) el.append(itemDom(d, it, f))
        } else el = blockDom(d, b, f)
        if (!was) container.append(el)
        else if (was.el !== el) { container.insertBefore(el, was.el); was.el.remove() }
        prev[j] = { key: keys[j], el, own: f?.now ?? [], list, items }
      }
    },
  }
}

/** Render markdown to a detached `.md` element (DOM nodes only). The vanilla
 *  BasaltMD API also calls this `render` — the alias keeps both names. */
export function renderMarkdown(text: string, doc?: MdDoc): HTMLElement {
  const d = doc ?? defaultDoc()
  const el = mk(d, "div", "md")
  createView(el, d).update(text)
  return el
}

/** Vanilla BasaltMD.render parity (the test suite uses this name). */
export const render = renderMarkdown
