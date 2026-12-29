/** A file with colours, folding, search and completion; the plain editor until that has loaded, and when it cannot. */
import { useEffect, useRef, useState } from "react"
import { cn } from "cn"

import { Editor } from "./Code"
import type { CodeView } from "./codemirror"
import type { Around } from "./complete"

type Rich = typeof import("./codemirror")
interface Props { path: string; text: string; setText(v: string): void; around: Around; invalid?: boolean }

export function CodeEditor(props: Props) {
  const [rich, setRich] = useState<Rich | null>(null)
  useEffect(() => {
    let gone = false
    import("./codemirror").then((m) => { if (!gone) setRich(m) }, () => {})
    return () => { gone = true }
  }, [])
  return (
    <div tabIndex={-1} aria-invalid={props.invalid || undefined} className={cn("h-full min-h-0 overflow-hidden outline-offset-[-1px] focus-within:outline-1 focus-within:outline-ember", props.invalid && "outline-2 outline-err")}>
      {rich ? <Coloured {...props} rich={rich} /> : <Editor key={props.path} label={props.path} text={props.text} setText={props.setText} fill />}
    </div>
  )
}

function Coloured({ rich, path, text, setText, around }: Props & { rich: Rich }) {
  const host = useRef<HTMLDivElement>(null), view = useRef<CodeView | null>(null), now = useRef({ setText, around })
  useEffect(() => { now.current = { setText, around } })
  useEffect(() => {
    const made = rich.mount(host.current!, { around: () => now.current.around, changed: (v) => now.current.setText(v) })
    view.current = made
    return () => { view.current = null; made.close() }
  }, [rich])
  useEffect(() => { view.current?.show(path, text) }, [rich, path, text])
  return <div ref={host} className="h-full" />
}
