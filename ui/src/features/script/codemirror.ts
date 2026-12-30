// The code editor itself (CodeMirror 6), loaded with the first file that is opened. The page only knows CodeEditor.tsx.
import { completeAnyWord, type CompletionSource } from "@codemirror/autocomplete"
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
import { EditorState, type Extension } from "@codemirror/state"
import { EditorView } from "@codemirror/view"
import { tags as t } from "@lezer/highlight"

import { base, lineEnds, withText } from "./base"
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

/** The signs that CodeMirror has. */
const ICON: Record<Offer["type"], string> = { file: "text", module: "namespace", command: "function", section: "keyword" }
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
      base(path, { changed, submit: () => host.closest("form")?.requestSubmit() }), languageOf(path), syntaxHighlighting(colours),
      EditorState.languageData.of(() => [{ autocomplete: ours }, { autocomplete: completeAnyWord }]),
    ] })
  }
  const view = new EditorView({ parent: host })
  return {
    show(path, text) {
      const now = lineEnds(text)
      if (path !== open) {
        if (open !== null) kept.set(open, view.state)
        open = path
        view.setState(kept.get(path) ?? make(path, now))
      }
      withText(view, now)
    },
    close: () => view.destroy(),
  }
}
