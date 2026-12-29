// The code editor itself (CodeMirror 6), loaded with the first file that is opened. The page only knows CodeEditor.tsx.
import { acceptCompletion, completeAnyWord, type CompletionSource } from "@codemirror/autocomplete"
import { indentWithTab } from "@codemirror/commands"
import { javascript } from "@codemirror/lang-javascript"
import { json } from "@codemirror/lang-json"
import { markdown } from "@codemirror/lang-markdown"
import { python } from "@codemirror/lang-python"
import { HighlightStyle, LanguageDescription, LanguageSupport, StreamLanguage, syntaxHighlighting, type StreamParser } from "@codemirror/language"
import { css } from "@codemirror/legacy-modes/mode/css"
import { shell } from "@codemirror/legacy-modes/mode/shell"
import { toml } from "@codemirror/legacy-modes/mode/toml"
import { html } from "@codemirror/legacy-modes/mode/xml"
import { yaml } from "@codemirror/legacy-modes/mode/yaml"
import { Annotation, EditorState, Prec, type Extension } from "@codemirror/state"
import { EditorView, keymap } from "@codemirror/view"
import { tags as t } from "@lezer/highlight"
import { basicSetup } from "codemirror"

import { offers, type Around, type Offer } from "./complete"

const old = (mode: StreamParser<unknown>) => new LanguageSupport(StreamLanguage.define(mode))
const of = (name: string, alias: string[], support: () => LanguageSupport) => LanguageDescription.of({ name, alias, extensions: alias, support: support() })
const CODE = [
  of("python", ["py"], python), of("javascript", ["js", "mjs", "cjs", "jsx"], () => javascript({ jsx: true })), of("typescript", ["ts", "tsx"], () => javascript({ jsx: true, typescript: true })),
  of("json", ["json", "jsonl"], json), of("shell", ["sh", "bash", "zsh"], () => old(shell as StreamParser<unknown>)), of("yaml", ["yaml", "yml"], () => old(yaml as StreamParser<unknown>)),
  of("toml", ["toml"], () => old(toml as StreamParser<unknown>)), of("css", ["css"], () => old(css as StreamParser<unknown>)), of("html", ["html", "xml", "svg"], () => old(html as StreamParser<unknown>)),
]
function languageOf(path: string): Extension {
  const end = path.split(".").at(-1)!.toLowerCase()
  return end === "md" || end === "markdown" ? markdown({ codeLanguages: CODE }) : CODE.find((l) => l.alias.includes(end))?.support ?? []
}

const colours = HighlightStyle.define([
  { tag: [t.comment, t.meta, t.processingInstruction, t.quote], color: "var(--fg-3)" },
  { tag: [t.keyword, t.modifier, t.operatorKeyword, t.tagName, t.self], color: "var(--code-key)" },
  { tag: [t.string, t.regexp, t.special(t.string), t.monospace, t.url], color: "var(--code-text)" },
  { tag: [t.number, t.bool, t.null, t.atom], color: "var(--code-number)" },
  { tag: [t.function(t.variableName), t.function(t.propertyName), t.definition(t.function(t.variableName)), t.propertyName, t.attributeName], color: "var(--code-name)" },
  { tag: [t.typeName, t.className, t.namespace, t.standard(t.name), t.labelName], color: "var(--code-type)" },
  { tag: t.heading, color: "var(--code-key)", fontWeight: "600" }, { tag: t.strong, fontWeight: "600" }, { tag: t.emphasis, fontStyle: "italic" }, { tag: t.link, textDecoration: "underline" },
  { tag: t.invalid, color: "var(--err)" },
])
const look = EditorView.theme({
  "&": { height: "100%", color: "var(--fg)", backgroundColor: "transparent", fontSize: "var(--text-sm)" },
  "&.cm-focused": { outline: "none" },
  ".cm-scroller": { fontFamily: "var(--font-mono)", lineHeight: "1.5rem" },
  ".cm-content": { caretColor: "var(--ember)", padding: "0.5rem 0" }, ".cm-line": { padding: "0 0.75rem" }, ".cm-cursor": { borderLeftColor: "var(--ember)" },
  ".cm-gutters": { backgroundColor: "transparent", color: "var(--fg-3)", borderRight: "1px solid var(--line)" },
  ".cm-activeLine, .cm-activeLineGutter": { backgroundColor: "color-mix(in oklab, var(--fg) 5%, transparent)" }, ".cm-activeLineGutter": { color: "var(--fg)" },
  "&.cm-focused > .cm-scroller > .cm-selectionLayer .cm-selectionBackground, .cm-selectionBackground": { background: "color-mix(in oklab, var(--ember) 28%, transparent)" },
  "&.cm-focused .cm-matchingBracket, .cm-selectionMatch": { backgroundColor: "color-mix(in oklab, var(--fg) 14%, transparent)" },
  ".cm-foldPlaceholder": { backgroundColor: "var(--raised)", border: "1px solid var(--line-strong)", color: "var(--fg-2)" },
  ".cm-panels, .cm-tooltip": { backgroundColor: "var(--raised)", color: "var(--fg)", border: "1px solid var(--line-strong)" }, ".cm-tooltip": { borderRadius: "0.375rem", overflow: "hidden" },
  ".cm-tooltip.cm-tooltip-autocomplete > ul": { fontFamily: "var(--font-mono)", maxHeight: "16rem" }, ".cm-tooltip.cm-tooltip-autocomplete > ul > li": { padding: "0.25rem 0.75rem" },
  ".cm-tooltip-autocomplete > ul > li[aria-selected]": { backgroundColor: "color-mix(in oklab, var(--ember) 24%, transparent)", color: "var(--fg)" },
  ".cm-completionMatchedText": { textDecoration: "none", color: "var(--ember)" }, ".cm-completionDetail": { color: "var(--fg-3)" },
  ".cm-textfield, .cm-button": { backgroundImage: "none", backgroundColor: "var(--bg)", color: "var(--fg)", border: "1px solid var(--line-strong)", borderRadius: "0.25rem" },
})

/** The signs that CodeMirror has. */
const ICON: Record<Offer["type"], string> = { file: "text", module: "namespace", command: "function", section: "keyword" }
const outside = Annotation.define<boolean>()
const lines = (text: string) => text.replace(/\r\n?/g, "\n")
export interface CodeView { /** Each file keeps its own history, cursor and folds. */ show(path: string, text: string): void; close(): void }

export function mount(host: HTMLElement, { around, changed }: { around(): Around; changed(text: string): void }): CodeView {
  const kept = new Map<string, EditorState>()
  let open: string | null = null
  const make = (path: string, text: string) => {
    const ours: CompletionSource = (c) => {
      const line = c.state.doc.lineAt(c.pos), got = offers(path, line.text.slice(0, c.pos - line.from), around())
      return got && { from: line.from + got.from, options: got.options.map((o) => ({ label: o.label, detail: o.detail, type: ICON[o.type], boost: 50 })), validFor: /^[\w./# -]*$/ }
    }
    return EditorState.create({ doc: text, extensions: [
      Prec.high(keymap.of([{ key: "Tab", run: acceptCompletion }, { key: "Mod-s", preventDefault: true, run: () => { host.closest("form")?.requestSubmit(); return true } }])),
      basicSetup, keymap.of([indentWithTab]), languageOf(path), syntaxHighlighting(colours), look, EditorView.lineWrapping, EditorState.tabSize.of(4),
      EditorState.languageData.of(() => [{ autocomplete: ours }, { autocomplete: completeAnyWord }]),
      EditorView.contentAttributes.of({ "aria-label": path, spellcheck: "false" }),
      EditorView.updateListener.of((u) => { if (u.docChanged && !u.transactions.some((tr) => tr.annotation(outside))) changed(u.state.doc.toString()) }),
    ] })
  }
  const view = new EditorView({ parent: host })
  return {
    show(path, text) {
      const now = lines(text)
      if (path !== open) {
        if (open !== null) kept.set(open, view.state)
        open = path
        view.setState(kept.get(path) ?? make(path, now))
      }
      if (view.state.doc.toString() !== now) view.dispatch({ changes: { from: 0, to: view.state.doc.length, insert: now }, annotations: outside.of(true) })
    },
    close: () => view.destroy(),
  }
}
