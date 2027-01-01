// A page or a drawing of a model in a box of a given size, while it is written and when it is run (live-page.ts). The reader's choice of width makes the page as wide as that and the picture of it small enough to fit.
import { useEffect, useLayoutEffect, useRef, useState, type CSSProperties, type RefObject } from "react"
import { cn } from "cn"

import { Button } from "@/components/ui/button"
import { growingPage, livePage, WINDOWS, type GrowingPage, type LivePage, type PageState, type Width } from "./live-page"

/** Where the frame stands in its box. `full`: a page may be as large as the box, and is only made smaller when that is too narrow for its width. `zoom`, of a picture: 1 shows all of it. */
function useFit(area: RefObject<HTMLDivElement | null>, picture: boolean, width: Width, full: boolean, zoom = 1): CSSProperties {
  const [size, setSize] = useState({ w: 0, h: 0 })
  useLayoutEffect(() => {
    const seen = new ResizeObserver(([e]) => { if (e) setSize({ w: e.contentRect.width, h: e.contentRect.height }) })
    seen.observe(area.current!)
    return () => seen.disconnect()
  }, [area])
  if (picture) return { width: `${zoom * 100}%`, height: `${zoom * 100}%` }
  const { w, h } = WINDOWS[width], k = !size.w ? 1 : full ? Math.min(1, size.w / w) : Math.min(size.w / w, size.h / h)
  if (full) { const wide = width === "phone" ? w : Math.max(w, size.w); return { width: wide, height: size.h / k, left: (size.w - wide * k) / 2, transform: `scale(${k})` } }
  return { width: w, height: h, left: (size.w - w * k) / 2, top: (size.h - h * k) / 2, transform: `scale(${k})` }
}

/** While it is written: nothing of it runs or moves. `paused`: it is covered. */
export function GrowingView({ source, writing, picture, width, title, paused, onSeen, ref }: { source: string; /** More of it may come. */ writing: boolean; /** It is an SVG. */ picture: boolean; width: Width; title: string; paused: boolean; /** Something of it can be seen now. */ onSeen(): void; ref?: RefObject<GrowingPage | null> }) {
  const area = useRef<HTMLDivElement>(null), host = useRef<HTMLDivElement>(null), page = useRef<GrowingPage>(null), first = useRef({ title, onSeen }), style = useFit(area, picture, width, false)
  useEffect(() => {
    const mine = page.current = growingPage(host.current!, { picture, title: first.current.title, onSeen: () => first.current.onSeen() })
    if (ref) ref.current = mine
    return () => { mine.destroy(); page.current = null; if (ref) ref.current = null }
  }, [picture, ref])
  useEffect(() => { page.current?.update(source, writing) }, [source, writing, picture])
  useEffect(() => { page.current?.pause(paused) }, [paused, picture])
  return <div ref={area} className="absolute inset-0 overflow-hidden bg-raised"><div ref={host} className="absolute top-0 left-0 origin-top-left" style={style} /></div>
}

/** One that runs, from when it is mounted. */
export function LiveView({ source, picture = false, width, full = false, title, zoom = 1, net = false, focused = false, onSeen, onFault, className }: {
  source: string; /** It is an SVG. */ picture?: boolean; width: Width; /** As large as the box, not in the window all are drawn in. */ full?: boolean; title: string; /** Of a picture: 1 shows all of it. */ zoom?: number; /** It may load from the internet. */ net?: boolean; /** The keys are for it once it stands. */ focused?: boolean; onSeen?(): void; /** Its first error, with the lines of the page it comes from. */ onFault?(error: string, lines: number[]): void; className?: string
}) {
  const area = useRef<HTMLDivElement>(null), host = useRef<HTMLDivElement>(null), page = useRef<LivePage>(null), first = useRef({ title, net }), [state, setState] = useState<PageState | null>(null), style = useFit(area, picture, width, full, zoom)
  useEffect(() => {
    const mine = page.current = livePage(host.current!, source, { picture, ...first.current, tell: setState })
    return () => { mine.destroy(); page.current = null; setState(null) }
  }, [source, picture])
  // what stood in the middle stays there
  const was = useRef(zoom)
  useLayoutEffect(() => {
    const el = area.current!, by = zoom / was.current
    was.current = zoom
    if (by === 1) return
    el.scrollLeft = (el.scrollLeft + el.clientWidth / 2) * by - el.clientWidth / 2
    el.scrollTop = (el.scrollTop + el.clientHeight / 2) * by - el.clientHeight / 2
  }, [zoom])
  const { seen, error, lines, stopped, wants } = state ?? { seen: false, error: "", lines: undefined, stopped: "", wants: [] }, shown = seen || !!stopped
  useEffect(() => { if (shown) onSeen?.() }, [shown, onSeen])
  useEffect(() => { if (error && lines) onFault?.(error, lines) }, [error, lines, onFault])
  useEffect(() => { if (seen && focused) page.current?.focus() }, [seen, focused])
  return (
    <div className={cn("flex min-h-0 flex-col", !shown && "opacity-0", className)}>
      {wants.length && !stopped ? <Wants hosts={wants} onAllow={() => page.current?.again(true)} /> : null}
      <div ref={area} className={cn("relative min-h-0 flex-1 bg-raised", picture && zoom > 1 ? "overflow-auto" : "overflow-hidden")}>
        <div ref={host} className={cn("absolute top-0 left-0 origin-top-left", picture && zoom > 1 && "pointer-events-none", stopped && "invisible")} style={style} />
        {stopped ? <Stopped title={stopped === "endless" ? "The page was stopped" : "The page loads itself again and again"} onRun={() => page.current?.again()}>{stopped === "endless" ? "One of its scripts did not come to an end. The other pages go on." : "It was stopped. Its code is one click away."}</Stopped> : null}
      </div>
      {error ? <PageError>{error}</PageError> : null}
    </div>
  )
}
export function Wants({ hosts, onAllow }: { hosts: string[]; onAllow(): void }) {
  return (
    <div className="flex flex-wrap items-center gap-x-3 gap-y-1.5 border-b border-line bg-surface px-3 py-1.5 text-sm text-fg-2">
      <p className="min-w-0 flex-1 text-pretty">It loads parts from {hosts.slice(0, 2).join(", ")}{hosts.length > 2 ? ` and ${hosts.length - 2} more` : ""}. Previews have no internet unless you allow it.</p>
      <Button size="sm" onClick={onAllow}>Allow internet</Button>
    </div>
  )
}
export function Stopped({ title, children, onRun }: { title: string; children: string; onRun(): void }) {
  return (
    <div className="absolute inset-0 grid place-items-center overflow-auto bg-surface p-6 text-center">
      <div>
        <p className="font-medium">{title}</p>
        <p className="mx-auto mt-1 max-w-80 text-sm text-pretty text-fg-3">{children}</p>
        <Button size="sm" className="mt-3" onClick={onRun}>Run it</Button>
      </div>
    </div>
  )
}
export const PageError = ({ children }: { children: string }) => <p role="status" className="line-clamp-2 border-t border-line px-3 py-1.5 font-mono text-xs text-warn [overflow-wrap:anywhere]" title={children}>{children}</p>

/** Until something of the page can be seen: the end of its code, faint. A page begins with its styles, and an empty white sheet says nothing. Whole lines only: so it is not laid out again with every piece that comes, and out of view not at all. */
export function Cover({ source, gone }: { source: string; gone: boolean }) {
  const end = source.lastIndexOf("\n"), lines = source.slice(0, end < 0 || source.length - end > 400 ? undefined : end).slice(-900)
  return (
    <div aria-hidden="true" className={cn("pointer-events-none absolute inset-0 flex flex-col justify-end overflow-hidden bg-surface contain-strict [content-visibility:auto] transition-opacity duration-200", gone && "opacity-0")}>
      {gone ? null : <pre className="px-3 py-2 font-mono text-xs whitespace-pre-wrap text-fg-3 opacity-70 [mask-image:linear-gradient(transparent,#000_70%)] [overflow-wrap:anywhere]">{lines}</pre>}
    </div>
  )
}
