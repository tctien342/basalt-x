// What every code editor of the console has (CodeMirror 6): its look, keys, history, search, folding. Loaded with the first editor that opens; a language comes on top of it.
import { acceptCompletion } from "@codemirror/autocomplete"
import { indentWithTab } from "@codemirror/commands"
import { Annotation, EditorState, Prec, type Extension } from "@codemirror/state"
import { EditorView, keymap } from "@codemirror/view"
import { basicSetup } from "codemirror"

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

const outside = Annotation.define<boolean>()
export const lineEnds = (text: string) => text.replace(/\r\n?/g, "\n")
/** `changed`: what was typed; a text that the page puts in is not reported back. */
export const base = (label: string, { changed, submit }: { changed(text: string): void; submit(): void }): Extension => [
  Prec.high(keymap.of([{ key: "Tab", run: acceptCompletion }, { key: "Mod-s", preventDefault: true, run: () => { submit(); return true } }])),
  basicSetup, keymap.of([indentWithTab]), look, EditorView.lineWrapping, EditorState.tabSize.of(4),
  EditorView.contentAttributes.of({ "aria-label": label, spellcheck: "false" }),
  EditorView.updateListener.of((u) => { if (u.docChanged && !u.transactions.some((tr) => tr.annotation(outside))) changed(u.state.doc.toString()) }),
]
/** Puts the page's text in where it is another one. */
export function withText(view: EditorView, text: string) {
  const now = lineEnds(text)
  if (view.state.doc.toString() !== now) view.dispatch({ changes: { from: 0, to: view.state.doc.length, insert: now }, annotations: outside.of(true) })
}
