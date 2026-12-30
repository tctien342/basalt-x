/** The editor of a template; the plain one until it has loaded, when it cannot load, and on a narrow screen. */
import { useEffect, useImperativeHandle, useRef, useState, type Ref } from "react"
import { cn } from "cn"

import { Editor } from "@/features/script/Code"
import type { JinjaView } from "./codemirror"
import { NO_WORDS, offsetOf, type Checked, type Words } from "./domain"

type Rich = typeof import("./codemirror")
/** What the page does to the text beside typing in it. */
export interface Hand { goTo(line: number, column?: number): void; insert(text: string): void; fix(hint: number): boolean }
export interface EditorProps {
  label: string; text: string; setText(v: string): void; readOnly?: boolean; plain?: boolean; words?: Words; /** The last answer of the check, and the text it is about. */ found?: { of: string; checked: Checked } | null; spaces?: boolean; invalid?: boolean; hand?: Ref<Hand>
  onCursor?(line: number, word: string | null): void; onHelp?(word: string): void; onSave?(): void
}

export function JinjaEditor(props: EditorProps) {
  const [rich, setRich] = useState<Rich | null>(null), { plain = false } = props
  useEffect(() => {
    if (plain) return
    let gone = false
    import("./codemirror").then((m) => { if (!gone) setRich(m) }, () => {})
    return () => { gone = true }
  }, [plain])
  return (
    <div tabIndex={-1} aria-invalid={props.invalid || undefined} className="h-full min-h-0 overflow-hidden outline-offset-[-1px] focus-within:outline-1 focus-within:outline-ember">
      {rich && !plain ? <Coloured {...props} rich={rich} /> : <Plain {...props} />}
    </div>
  )
}

function Plain({ label, text, setText, readOnly, hand, found }: EditorProps) {
  const box = useRef<HTMLDivElement>(null)
  useImperativeHandle(hand, () => {
    const area = () => box.current!.querySelector("textarea")!
    const put = (from: number, to: number, insert: string) => setText(text.slice(0, from) + insert + text.slice(to))
    return {
      goTo(line, column = 1) { const a = area(), at = offsetOf(text, line, column); a.focus(); a.setSelectionRange(at, at); a.scrollTop = (line - 4) * 24 },
      insert: (t) => { const a = area(); put(a.selectionStart, a.selectionEnd, t) },
      fix(n) { const f = found?.of === text ? found.checked.hints[n]?.fix : null; if (f) put(offsetOf(text, ...f.from), offsetOf(text, ...f.to), f.insert); return !!f },
    }
  })
  return <div ref={box} className={cn("h-full", readOnly && "[&_textarea]:text-fg-2")}><Editor label={label} text={text} setText={readOnly ? () => {} : setText} fill /></div>
}

function Coloured({ rich, label, text, setText, readOnly = false, words = NO_WORDS, found, spaces = false, hand, onCursor, onHelp, onSave }: EditorProps & { rich: Rich }) {
  const host = useRef<HTMLDivElement>(null), view = useRef<JinjaView | null>(null), now = useRef({ text, setText, onCursor, onHelp, onSave })
  useEffect(() => { now.current = { text, setText, onCursor, onHelp, onSave } })
  useEffect(() => {
    const made = rich.mount(host.current!, now.current.text, { label, changed: (v) => now.current.setText(v), cursor: (l, w) => now.current.onCursor?.(l, w), help: (w) => now.current.onHelp?.(w), submit: () => now.current.onSave?.() })
    view.current = made
    return () => { view.current = null; made.close() }
  }, [rich, label])
  useEffect(() => { view.current?.show(text) }, [rich, label, text])
  useEffect(() => { view.current?.words(words) }, [rich, label, words])
  useEffect(() => { view.current?.whitespace(spaces) }, [rich, label, spaces])
  useEffect(() => { view.current?.editable(!readOnly) }, [rich, label, readOnly])
  useEffect(() => { if (found) view.current?.found(found.of, found.checked) }, [rich, label, found])
  useImperativeHandle(hand, () => ({ goTo: (l, c) => view.current?.goTo(l, c), insert: (t) => view.current?.insert(t), fix: (n) => view.current?.fix(n) ?? false }))
  return <div ref={host} className="h-full" />
}
