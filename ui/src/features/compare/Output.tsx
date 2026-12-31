// What a column shows of its reply: text, a page or a drawing as it grows, or the code.
import { createContext, useCallback, useContext, useEffect, useLayoutEffect, useMemo, useRef, useState, type ReactNode } from "react"
import { cn } from "cn"

import { Code } from "@/features/chat/block"
import { LiveView, type Width } from "@/features/chat/live-view"
import { Markdown } from "@/features/chat/markdown"
import { atTry, codeOf, fileFault, isOver, type Kind, type Side } from "./domain"

export type View = "shown" | "code"

/** Boxes that scroll as one, by how far each is through its text. */
export function createTogether() {
  const boxes = new Map<HTMLElement, number>()       // the place we put it at, so that our own scrolling is not taken for the reader's
  let on = false
  return {
    turn(v: boolean) { on = v },
    add(el: HTMLElement) { boxes.set(el, -1); return () => { boxes.delete(el) } },
    moved(el: HTMLElement) {
      if (!on || Math.abs((boxes.get(el) ?? -1) - el.scrollTop) < 2) return
      const part = el.scrollTop / Math.max(1, el.scrollHeight - el.clientHeight)
      for (const other of boxes.keys()) if (other !== el) { other.scrollTop = part * (other.scrollHeight - other.clientHeight); boxes.set(other, other.scrollTop) }
    },
  }
}
export const Together = createContext<ReturnType<typeof createTogether> | null>(null)

/** Scrolls by itself while the text grows, as long as the reader is at its end. */
function Scroller({ writing, mark, children, className }: { writing: boolean; /** Changes with the text. */ mark: number; children: ReactNode; className?: string }) {
  const box = useRef<HTMLDivElement>(null), end = useRef(true), all = useContext(Together)
  useEffect(() => all?.add(box.current!), [all])
  useLayoutEffect(() => { const el = box.current!; if (writing && end.current) el.scrollTop = el.scrollHeight }, [writing, mark])
  return (
    <div ref={box} className={cn("h-full overflow-y-auto overscroll-contain", className)} tabIndex={0} role="group" aria-label="Output"
      onScroll={(e) => { const el = e.currentTarget; end.current = el.scrollHeight - el.scrollTop - el.clientHeight < 24; all?.moved(el) }}>
      {children}
    </div>
  )
}

export function Output({ kind, side, view, width, title, zoom, roomy = false }: { kind: Kind; side: Side; view: View; width: Width; title: string; zoom?: number; /** It has the whole window. */ roomy?: boolean }) {
  const writing = !isOver(side.state) && side.state !== "checks", code = useMemo(() => codeOf(side.text, kind, writing), [side.text, kind, writing])
  const fault = useMemo(() => (kind === "svg" && !writing && code ? fileFault(code) : ""), [kind, writing, code])
  // while a retry has nothing to show yet, the try before it stays to be seen
  const last = side.earlier.length ? atTry(side, side.earlier.length - 1) : null, old = useMemo(() => (last && writing ? codeOf(last.text, kind, false) : ""), [last?.text, kind, writing]), key = `${side.go}.${side.earlier.length}`, [seen, setSeen] = useState(""), onSeen = useCallback(() => setSeen(key), [key])
  if (kind === "text" || (!code && !old && (!writing || side.text.length > 400))) {
    return (
      <Scroller writing={writing} mark={side.text.length} className={cn("px-4 py-3", roomy && "py-6")}>
        <div className={cn(roomy && "mx-auto max-w-3xl text-lg")}>
          {kind !== "text" && !writing ? <p role="status" className="mb-3 border-l-2 border-warn pl-3 text-sm text-fg-2">No {kind === "svg" ? "SVG" : "HTML"} in this reply. This is what it says:</p> : null}
          <Markdown text={side.text} writing={writing} mend={false} />
        </div>
      </Scroller>
    )
  }
  if (view === "code") {
    return <Scroller writing={writing} mark={(code || old).length} className="md"><div className="md-code min-h-full border-0!"><Code lang={kind === "svg" ? "xml" : "html"} text={code || old} settled={!writing} /></div></Scroller>
  }
  return (
    <div className="flex h-full min-h-0 flex-col">
      <div className="relative min-h-0 flex-1">
        {old && seen !== key ? <LiveView key={`${side.go}.${side.earlier.length - 1}`} source={old} writing={false} picture={kind === "svg"} width={width} zoom={zoom} title={`${title}, the try before`} className="absolute inset-0" /> : null}
        {code || !old ? <LiveView key={key} source={code} writing={writing} picture={kind === "svg"} width={width} zoom={zoom} title={title} onSeen={onSeen} className={cn("absolute inset-0 transition-opacity duration-200", old && seen !== key && "opacity-0")} /> : null}
      </div>
      {fault ? <p role="status" className="line-clamp-2 border-t border-line px-3 py-1.5 text-xs text-warn" title={fault}>It would not open as a file of its own: {fault}</p> : null}
    </div>
  )
}
