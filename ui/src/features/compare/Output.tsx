// What a column shows of its reply: text, a page or a drawing as it grows, or the code.
import { createContext, useCallback, useContext, useEffect, useLayoutEffect, useMemo, useRef, useState, type ComponentProps, type ReactNode } from "react"
import { cn } from "cn"

import { Code } from "@/features/chat/block"
import type { Width } from "@/features/chat/live-page"
import { Markdown } from "@/features/chat/markdown"
import { Segmented } from "@/components/ui/segmented"
import { Lines } from "@/features/script/Code"
import { diffLines } from "@/features/script/domain"
import { shortened } from "@/features/templates/Diff"
import { changesOf, codeOf, fileFault, isOver, placesSaid, type Kind, type Side } from "./domain"
import { Page } from "./Page"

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

export function Output({ kind, side, view, width, title, zoom, roomy = false, runs = roomy }: { kind: Kind; side: Side; view: View; width: Width; title: string; zoom?: number; /** It has the whole window. */ roomy?: boolean; /** Its page runs by itself. */ runs?: boolean }) {
  const writing = !isOver(side.state) && side.state !== "checks", code = useMemo(() => codeOf(side.text, kind, writing), [side.text, kind, writing])
  const fault = useMemo(() => (kind === "svg" && !writing && code ? fileFault(code) : ""), [kind, writing, code])
  // while a retry has no file yet, what there was before it is what there is
  const n = side.earlier.length, last = side.drawn ?? (n ? side.earlier[n - 1].text : ""), before = useMemo(() => (last ? codeOf(last, kind, false) : ""), [last, kind]), old = writing || !side.text.trim() ? before : ""
  // The newest sheet that was seen stays to be seen until a newer one shows something; those between are drawn unseen. Each has its number: that of its try, and a half more when that try had one before it.
  const top = side.drawn === undefined ? n : n + 0.5, [stood, setStood] = useState({ go: side.go, at: code ? top : Math.max(0, n - 1) })
  if (stood.go !== side.go) setStood({ go: side.go, at: code ? top : Math.max(0, n - 1) })
  const from = !code && n && stood.at >= top ? Math.ceil(top) - 1 : Math.min(stood.at, top), onSeen = useCallback((at: number) => setStood((s) => (at > s.at ? { ...s, at } : s)), []), late = !!code && !writing && from < top
  useEffect(() => { if (!late) return; const t = setTimeout(() => onSeen(top), 2500); return () => clearTimeout(t) }, [late, top, onSeen])          // one that never shows anything is shown as that
  const sheets = useMemo(() => {
    const texts = side.earlier.map((t) => t.text), first = Math.floor(from)
    if (side.drawn !== undefined) texts.push(side.drawn)
    const all = from === top ? [] : texts.slice(first).map((t, k) => ({ at: k ? first + k : from, code: codeOf(t, kind, false) })).filter((t) => t.code)
    return code || !all.length ? [...all, { at: top, code }] : all
  }, [side.earlier, side.drawn, from, top, kind, code])
  const [part, setPart] = useState<"file" | "changes">("file"), patched = side.by === "patch" && !!code && !!before
  const coming = useMemo(() => (view === "code" && writing && !code && side.by !== "file" ? changesOf(side.patch) : []), [view, writing, code, side.by, side.patch])
  const lines = useMemo(() => (view !== "code" ? null : coming.length ? coming : patched && part === "changes" ? shortened(diffLines(before, code)) : null), [view, code, coming, patched, part, before])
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
    if (lines || patched) {
      return (
        <div className="flex h-full min-h-0 flex-col">
          {patched ? <div className="shrink-0 border-b border-line px-3 py-1.5"><Segmented label="Code" value={part} onChange={(v) => setPart(v as "file" | "changes")} options={[{ value: "file", label: "Whole file" }, { value: "changes", label: placesSaid(side.places ?? 1) }]} /></div> : null}
          <div className="min-h-0 flex-1">
            {lines ? <Scroller writing={writing} mark={side.patch.length} className="[&_pre]:min-h-full [&_pre]:max-h-none [&_pre]:rounded-none [&_pre]:border-0"><Lines label={writing ? "The changes as they are written" : "What was changed"} lines={lines} /></Scroller>
              : <Scroller writing={false} mark={0} className="md"><div className="md-code min-h-full border-0!"><Code calm lang={kind === "svg" ? "xml" : "html"} text={code} settled /></div></Scroller>}
          </div>
        </div>
      )
    }
    return <Scroller writing={writing} mark={(code || old).length} className="md"><div className="md-code min-h-full border-0!"><Code calm lang={kind === "svg" ? "xml" : "html"} text={code || old} settled={!writing} /></div></Scroller>
  }
  return (
    <div className="flex h-full min-h-0 flex-col">
      <div className="relative min-h-0 flex-1">
        {sheets.map((t, k) => <Sheet key={`${side.go}.${t.at}`} at={t.at} onSeen={onSeen} source={t.code} writing={writing && t.at === top} kind={kind} width={width} zoom={zoom} large={runs && t.at === top} title={t.at === top ? title : `${title}, try ${Math.floor(t.at) + 1}`} className={cn("absolute inset-0", k > 0 && "opacity-0")} />)}
      </div>
      {fault ? <p role="status" className="line-clamp-2 border-t border-line px-3 py-1.5 text-xs text-warn" title={fault}>It would not open as a file of its own: {fault}</p> : null}
    </div>
  )
}
/** One try as it is drawn. It is said to be seen when its own cover has faded, so that it can take the place of another at once. */
function Sheet({ at, onSeen, ...rest }: { at: number; onSeen(at: number): void } & Omit<ComponentProps<typeof Page>, "onSeen">) {
  const [seen, setSeen] = useState(false), shows = useCallback(() => setSeen(true), [])
  useEffect(() => { if (!seen) return; const t = setTimeout(() => onSeen(at), 220); return () => clearTimeout(t) }, [seen, onSeen, at])
  return <Page {...rest} onSeen={shows} />
}
