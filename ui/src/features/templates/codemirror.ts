// The editor of a template: Jinja on top of the console's code editor (features/script/base.ts). Loaded with the first template that is opened; the page only knows JinjaEditor.tsx.
import { snippet, type Completion, type CompletionSource } from "@codemirror/autocomplete"
import { foldService, indentService, indentUnit } from "@codemirror/language"
import { lintGutter, setDiagnostics, type Diagnostic } from "@codemirror/lint"
import { Compartment, EditorSelection, EditorState, Prec, RangeSetBuilder, StateEffect, StateField, type Extension } from "@codemirror/state"
import { Decoration, EditorView, highlightWhitespace, hoverTooltip, keymap, ViewPlugin, WidgetType, type DecorationSet, type ViewUpdate } from "@codemirror/view"

import { base, withText } from "@/features/script/base"
import { NO_WORDS, offsetOf, type Checked, type Word, type Words } from "./domain"
import { kept, partners, read, type Kind, type Read } from "./jinja"
import { aboutAt, offersAt, type Offer, type OfferKind } from "./offers"

const reading = StateField.define<Read>({ create: (s) => read(s.doc.toString()), update: (r, tr) => (tr.docChanged ? read(tr.newDoc.toString()) : r) })
const setWords = StateEffect.define<Words>()
const known = StateField.define<Words>({ create: () => NO_WORDS, update: (w, tr) => tr.effects.reduce((now, e) => (e.is(setWords) ? e.value : now), w) })

/* ---- colours ---- */

const KIND: Record<Kind, string> = { keyword: "tj-key", name: "tj-name", field: "tj-field", filter: "tj-filter", test: "tj-filter", call: "tj-call", string: "tj-string", number: "tj-number", op: "tj-op" }
const mark = Object.fromEntries([...new Set(Object.values(KIND)), "tj-text", "tj-mark", "tj-comment", "tj-statement", "tj-expression", "tj-partner", "tj-escape"].map((c) => [c, Decoration.mark({ class: c })]))
/** Special tokens as the server lists them; before that, whatever looks like one. */
const markers = (w: Words) => (w.markers.length ? new RegExp(w.markers.map((m) => m.name.replace(/[.*+?^${}()|[\]\\]/g, "\\$&")).sort((a, b) => b.length - a.length).join("|"), "g") : /<\|\w+\|>|<\/?think>/g)

const looks: Extension = EditorView.theme({
  ".tj-text": { backgroundColor: "color-mix(in oklab, var(--fg) 7%, transparent)", borderRadius: "2px" },
  ".tj-mark": { color: "var(--fg)", fontWeight: "600", boxShadow: "inset 0 0 0 1px var(--line-strong)", borderRadius: "2px" },
  ".tj-comment": { color: "var(--fg-3)", fontStyle: "italic" }, ".tj-statement": { color: "var(--code-key)", fontWeight: "600" }, ".tj-expression": { color: "var(--code-name)", fontWeight: "600" },
  ".tj-key": { color: "var(--code-key)" }, ".tj-name": { color: "var(--fg)" }, ".tj-field": { color: "var(--fg-2)" }, ".tj-filter": { color: "var(--code-type)" }, ".tj-call": { color: "var(--code-name)" },
  ".tj-string": { color: "var(--code-text)" }, ".tj-escape": { color: "var(--code-number)" }, ".tj-number": { color: "var(--code-number)" }, ".tj-op": { color: "var(--fg-3)" },
  ".tj-partner": { backgroundColor: "color-mix(in oklab, var(--ember) 22%, transparent)", borderRadius: "2px" },
  ".tj-end": { color: "var(--fg-3)", opacity: "0.55" }, ".tj-end-kept": { color: "var(--fg)", fontWeight: "600" }, ".cm-highlightSpace": { backgroundImage: "radial-gradient(circle at 50% 55%, var(--fg-3) 12%, transparent 16%)" },
  ".cm-lintRange-error": { backgroundImage: "none", textDecoration: "underline wavy var(--err)", textUnderlineOffset: "3px" }, ".cm-lintRange-warning": { backgroundImage: "none", textDecoration: "underline wavy var(--warn)", textUnderlineOffset: "3px" },
  ".cm-diagnostic": { fontFamily: "var(--font-sans)", padding: "0.375rem 0.75rem" }, ".cm-diagnostic-error": { borderLeft: "3px solid var(--err)" }, ".cm-diagnostic-warning": { borderLeft: "3px solid var(--warn)" },
  ".cm-diagnosticAction": { backgroundColor: "var(--solid)", color: "var(--on-solid)", borderRadius: "3px", padding: "0.125rem 0.5rem", marginLeft: "0.5rem", font: "inherit" },
  ".cm-gutter-lint": { width: "1.125rem" }, ".cm-lint-marker": { width: "0.75rem", height: "0.75rem", margin: "0.375rem 0.125rem", content: "none", borderRadius: "999px" }, ".cm-lint-marker-error": { backgroundColor: "var(--err)" }, ".cm-lint-marker-warning": { backgroundColor: "var(--warn)", borderRadius: "2px" },
  ".cm-completionInfo": { padding: "0" }, ".tj-about": { fontFamily: "var(--font-sans)", maxWidth: "22rem", padding: "0.5rem 0.75rem" }, ".tj-about p": { margin: "0.125rem 0", color: "var(--fg-2)" }, ".tj-about b": { fontFamily: "var(--font-mono)", fontWeight: "600" }, ".tj-about i": { fontStyle: "normal", color: "var(--fg-3)", marginLeft: "0.5rem" },
  ".tj-about pre": { fontFamily: "var(--font-mono)", whiteSpace: "pre-wrap", overflowWrap: "anywhere", backgroundColor: "var(--bg)", padding: "0.25rem 0.5rem", margin: "0.375rem 0 0", borderRadius: "3px" },
  ".cm-snippetField": { backgroundColor: "color-mix(in oklab, var(--read) 22%, transparent)" },
})

function decorate(view: EditorView): DecorationSet {
  const r = view.state.field(reading), re = markers(view.state.field(known)), out: { from: number; to: number; as: string }[] = [], at = view.state.selection.main.head
  const seen = (from: number, to: number) => view.visibleRanges.some((v) => v.from <= to && from <= v.to)
  const within = (from: number, to: number, escapes: boolean) => {
    const text = r.text.slice(from, to)
    for (const m of text.matchAll(re)) out.push({ from: from + m.index, to: from + m.index + m[0].length, as: "tj-mark" })
    if (escapes) for (const m of text.matchAll(/\\(?:[nrt\\'"]|x\w\w|u\w{4})/g)) out.push({ from: from + m.index, to: from + m.index + m[0].length, as: "tj-escape" })
  }
  for (const [from, to] of kept(r)) if (seen(from, to)) { out.push({ from, to, as: "tj-text" }); within(from, to, false) }
  for (const t of r.tags) {
    if (!seen(t.from, t.to)) continue
    if (t.kind === "comment") { out.push({ from: t.from, to: t.to, as: "tj-comment" }); continue }
    const as = t.kind === "statement" ? "tj-statement" : "tj-expression"
    out.push({ from: t.from, to: t.inner[0], as })
    if (t.closed) out.push({ from: t.inner[1], to: t.to, as })
    for (const x of t.tokens) { out.push({ from: x.from, to: x.to, as: KIND[x.kind] }); if (x.kind === "string") within(x.from, x.to, true) }
  }
  for (const t of partners(r, at)) out.push({ from: t.from, to: t.to, as: "tj-partner" })
  const made = new RangeSetBuilder<Decoration>()
  // of two that begin together the longer one goes around the other
  for (const d of out.filter((x) => x.to > x.from).sort((a, b) => a.from - b.from || b.to - a.to)) made.add(d.from, d.to, mark[d.as])
  return made.finish()
}
const colours = ViewPlugin.fromClass(class {
  decorations: DecorationSet
  constructor(view: EditorView) { this.decorations = decorate(view) }
  update(u: ViewUpdate) { if (u.docChanged || u.viewportChanged || u.selectionSet || u.startState.field(known) !== u.state.field(known)) this.decorations = decorate(u.view) }
}, { decorations: (p) => p.decorations })

/** The end of a line. `kept`: it reaches the model; else the renderer takes it away. */
class LineEnd extends WidgetType {
  readonly kept: boolean
  constructor(kept: boolean) { super(); this.kept = kept }
  eq(o: LineEnd) { return o.kept === this.kept }
  toDOM() { const s = document.createElement("span"); s.className = this.kept ? "tj-end-kept" : "tj-end"; s.textContent = "↵"; s.setAttribute("aria-hidden", "true"); return s }
}
const lineEnds = (view: EditorView): DecorationSet => {
  const parts = kept(view.state.field(reading)), made = new RangeSetBuilder<Decoration>()
  for (const v of view.visibleRanges) for (let at = v.from; at <= v.to;) {
    const line = view.state.doc.lineAt(at)
    if (line.to < view.state.doc.length) made.add(line.to, line.to, Decoration.widget({ widget: new LineEnd(parts.some(([a, b]) => a <= line.to && line.to < b)), side: 1 }))
    at = line.to + 1
  }
  return made.finish()
}
const whitespace: Extension = [highlightWhitespace(), ViewPlugin.fromClass(class {
  decorations: DecorationSet
  constructor(view: EditorView) { this.decorations = lineEnds(view) }
  update(u: ViewUpdate) { if (u.docChanged || u.viewportChanged) this.decorations = lineEnds(u.view) }
}, { decorations: (p) => p.decorations })]

/* ---- blocks: folding, indent, tags that complete themselves ---- */

const folds = foldService.of((state, from, to) => {
  const b = state.field(reading).blocks.find((x) => x.open.from >= from && x.open.from <= to && x.close && x.close.from > to)
  if (!b) return null
  const last = state.doc.lineAt(b.close!.from), end = last.from - 1
  return end > b.open.to ? { from: b.open.to, to: end } : null
})
const UNIT = "    "
const indents = indentService.of((cx, pos) => {
  const r = cx.state.field(reading), line = cx.lineAt(pos, -1)
  if (!line.text.trim()) return cx.lineIndent(pos, -1)
  const own = cx.lineIndent(pos, -1), opened = r.blocks.some((b) => [b.open, ...b.mids].some((t) => t.from >= line.from && t.to <= pos) && !(b.close && b.close.from >= line.from && b.close.to <= pos))
  return own + (opened ? UNIT.length : 0)
})
/** `{`, `%` or `#` behind a `{` makes the whole tag, a `-` right behind the mark belongs to it, and what was put in by itself is stepped over when it is typed. */
const typed = EditorView.inputHandler.of((view, from, to, text) => {
  if (from !== to || view.state.selection.ranges.length > 1) return false
  const doc = view.state.doc, before = doc.sliceString(Math.max(0, from - 4), from), after = doc.sliceString(from, Math.min(doc.length, from + 4))
  const put = (a: number, b: number, insert: string, cursor: number) => { view.dispatch({ changes: { from: a, to: b, insert }, selection: { anchor: cursor }, userEvent: "input.type", scrollIntoView: true }); return true }
  if (/^[{%#]$/.test(text) && before.endsWith("{") && !before.endsWith("{{")) return put(from, after.startsWith("}") ? from + 1 : from, `${text}  ${text === "{" ? "}" : text}}`, from + 2)
  const close = /^(\s?)([%}#])\}/.exec(after)
  if (text === "-" && /\{[%{#] $/.test(before) && close) return put(from - 1, from, "- ", from + 1)
  if (text === " " && /\{[%{#]-? $/.test(before) && close?.[1]) return true
  if (close?.[2] === text) { const twice = close[1] && /\s$/.test(before) ? 1 : 0; return put(from - twice, from, "", from - twice + close[0].length - 1) }
  if (text === "}" && after.startsWith("}") && /[%#}]$/.test(before)) return put(from, from, "", from + 1)
  return false
})

const SIGN: Record<OfferKind, string> = { variable: "variable", setting: "constant", field: "property", filter: "function", test: "function", function: "function", statement: "keyword", end: "keyword", marker: "text", snippet: "class", here: "variable" }
const WHAT: Record<OfferKind, string> = { variable: "from the server", setting: "setting of the request", field: "field", filter: "filter", test: "test", function: "function", statement: "statement", end: "closing tag", marker: "special token", snippet: "ready-made piece", here: "made in this template" }
function about(kind: OfferKind, w: Word): HTMLElement {
  const box = document.createElement("div"), head = document.createElement("div"), name = document.createElement("b"), what = document.createElement("i"), doc = document.createElement("p")
  box.className = "tj-about"; name.textContent = w.name; what.textContent = [w.type, WHAT[kind]].filter(Boolean).join(", "); doc.textContent = w.doc
  head.append(name, what); box.append(head, doc)
  if (w.example) { const pre = document.createElement("pre"); pre.textContent = w.example; box.append(pre) }
  return box
}
const apply = (o: Offer): Completion["apply"] => {
  const text = o.insert ?? o.name, filled = text.includes("${")
  if (!o.closes) return filled ? snippet(text) : undefined
  return (view, _, from, to) => {
    const state = view.state, line = state.doc.lineAt(from), own = /^[ \t]*/.exec(line.text)![0], want = /^[ \t]*/.exec(state.doc.lineAt(o.closes!.open.from).text)![0]
    // only a tag that stands first in its line goes back to where the block began
    if (own !== want && /^[ \t]*\{%[-+]?\s*$/.test(line.text.slice(0, from - line.from))) {
      view.dispatch({ changes: { from: line.from, to: line.from + own.length, insert: want } })
      from += want.length - own.length; to += want.length - own.length
    }
    if (filled) snippet(text)(view, null, from, to)
    else view.dispatch({ changes: { from, to, insert: text }, selection: { anchor: from + text.length }, userEvent: "input.complete" })
  }
}
const completes: CompletionSource = (cx) => {
  const got = offersAt(cx.state.field(reading), cx.pos, cx.state.field(known), cx.explicit)
  return got && { from: got.from, options: got.options.map((o) => ({ label: o.name, detail: o.type, type: SIGN[o.kind], boost: o.first, info: () => about(o.kind, o), apply: apply(o) })), validFor: /^(?:\w*|<[/|]?[\w|]*>?)$/ }
}
const hover = hoverTooltip((view, pos) => {
  const a = aboutAt(view.state.field(reading), pos, view.state.field(known))
  return a && { pos: a.from, end: a.to, above: true, create: () => ({ dom: about(a.kind, a.word) }) }
})

/* ---- what the server found ---- */

interface Fix { from: number; to: number; insert: string }
const setFixes = StateEffect.define<Fix[]>()
/** The places of the fixes; they move with what is typed around them. */
const fixes = StateField.define<Fix[]>({ create: () => [], update(list, tr) {
  const now = tr.docChanged ? list.map((f) => ({ ...f, from: tr.changes.mapPos(f.from, 1), to: Math.max(tr.changes.mapPos(f.from, 1), tr.changes.mapPos(f.to, -1)) })) : list
  return tr.effects.reduce((l, e) => (e.is(setFixes) ? e.value : l), now)
} })
const put = (view: EditorView, f: Fix) => view.dispatch({ changes: f, selection: { anchor: f.from + f.insert.length }, userEvent: "input.fix", scrollIntoView: true })

export interface JinjaView {
  show(text: string): void
  words(w: Words): void
  /** What a check found in `text`; an answer about another text than the one on screen is left out. */ found(text: string, c: Checked): void
  /** Which fix of the last answer; false: there is none any more. */ fix(hint: number): boolean
  whitespace(on: boolean): void; editable(on: boolean): void
  goTo(line: number, column?: number): void
  /** At the cursor. */ insert(text: string): void
  close(): void
}
export interface Wants { label: string; changed(text: string): void; cursor(line: number, word: string | null): void; /** F1 on a word. */ help(word: string): void; submit(): void }

export function mount(host: HTMLElement, text: string, wants: Wants): JinjaView {
  const spaces = new Compartment(), locked = new Compartment(), wordAt = (s: EditorState) => aboutAt(s.field(reading), s.selection.main.head, s.field(known))?.word.name ?? null
  let line = 0, word: string | null = null
  const view = new EditorView({ parent: host, state: EditorState.create({ doc: text, extensions: [
    Prec.highest(keymap.of([{ key: "F1", preventDefault: true, run: (v) => { wants.help(wordAt(v.state) ?? ""); return true } }])), typed,
    lintGutter(), base(wants.label, wants), looks, reading, known, fixes, colours, folds, indents, indentUnit.of(UNIT), hover, spaces.of([]), locked.of([]),
    EditorState.languageData.of(() => [{ autocomplete: completes, commentTokens: { block: { open: "{#", close: "#}" } }, closeBrackets: { brackets: ["(", "[", "{", "'", '"'] } }]),
    EditorView.updateListener.of((u) => {
      if (!u.selectionSet && !u.docChanged) return
      const at = u.state.doc.lineAt(u.state.selection.main.head).number, now = wordAt(u.state)
      if (at !== line || now !== word) { line = at; word = now; wants.cursor(at, now) }
    }),
  ] }) })
  return {
    show: (t) => withText(view, t),
    words: (w) => view.dispatch({ effects: setWords.of(w) }),
    found(of, c) {
      const now = view.state.doc.toString()
      if (of !== now) return
      const end = (at: number) => { const l = view.state.doc.lineAt(at); return Math.max(at, Math.min(l.to, at + 1)) }
      const list: Diagnostic[] = [], places: Fix[] = [], at = (l: number, col: number) => Math.min(now.length, offsetOf(now, l, col))
      if (c.error?.line) { const from = at(c.error.line, c.error.column ?? 1); list.push({ from, to: c.error.column ? end(from) : view.state.doc.lineAt(from).to, severity: "error", message: c.error.message }) }
      c.hints.forEach((h, n) => {
        const from = at(h.line, h.column), f = h.fix
        places.push(f ? { from: at(...f.from), to: at(...f.to), insert: f.insert } : { from, to: from, insert: "" })
        list.push({ from, to: Math.max(from, at(h.end_line, h.end_column)), severity: "warning", message: h.message, ...(f ? { actions: [{ name: f.label, apply: (v: EditorView) => { const now = v.state.field(fixes)[n]; if (now) put(v, now) } }] } : {}) })
      })
      for (const x of c.checks) if (x.line && x.level !== "ok" && x.line <= view.state.doc.lines) { const l = view.state.doc.line(x.line); list.push({ from: l.from + /^\s*/.exec(l.text)![0].length, to: l.to, severity: x.level === "stop" ? "error" : "warning", message: `${x.title}. ${x.detail}` }) }
      view.dispatch(setDiagnostics(view.state, list.sort((a, b) => a.from - b.from)), { effects: setFixes.of(places) })
    },
    fix(n) { const f = view.state.readOnly ? undefined : view.state.field(fixes)[n]; if (f) { put(view, f); view.focus() } return !!f },
    whitespace: (on) => view.dispatch({ effects: spaces.reconfigure(on ? whitespace : []) }),
    editable: (on) => view.dispatch({ effects: locked.reconfigure(on ? [] : [EditorState.readOnly.of(true), EditorView.editable.of(false), EditorView.contentAttributes.of({ tabindex: "0", "aria-readonly": "true" })]) }),
    goTo(n, column = 1) {
      const l = view.state.doc.line(Math.max(1, Math.min(view.state.doc.lines, n))), at = Math.min(l.to, offsetOf(view.state.doc.toString(), l.number, column))
      view.dispatch({ selection: EditorSelection.cursor(column > 1 ? at : l.from + /^\s*/.exec(l.text)![0].length), effects: EditorView.scrollIntoView(l.from, { y: "center" }) })
      view.focus()
    },
    insert(t) { if (view.state.readOnly) return; view.dispatch(view.state.replaceSelection(t), { userEvent: "input.paste", scrollIntoView: true }); view.focus() },
    close: () => view.destroy(),
  }
}
