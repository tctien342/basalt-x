// A page or a drawing of a model, shown from its first words on (live-page.ts). In a box of a given size; the reader's choice of width makes the page as wide as that and the picture of it small enough to fit.
import { useEffect, useLayoutEffect, useRef, useState } from "react"
import { cn } from "cn"

import { Button } from "@/components/ui/button"
import { livePage, type LivePage, type PageState } from "./live-page"

/** How wide a page thinks its window is. */
export const WIDTHS = { desktop: 1280, phone: 390 }
export type Width = keyof typeof WIDTHS

export function LiveView({ source, writing, picture = false, width, title, zoom = 1, onSeen, className }: {
  source: string; /** More of it may come. */ writing: boolean; /** It is an SVG. */ picture?: boolean; width?: Width; title: string; /** Of a picture: 1 shows all of it. */ zoom?: number; /** Something of it can be seen now. */ onSeen?(): void; className?: string
}) {
  const area = useRef<HTMLDivElement>(null), host = useRef<HTMLDivElement>(null), page = useRef<LivePage>(null), name = useRef(title)
  const [state, setState] = useState<PageState | null>(null), [size, setSize] = useState({ w: 0, h: 0 })
  useEffect(() => {
    const mine = page.current = livePage(host.current!, { picture, title: name.current, tell: setState })
    return () => { mine.destroy(); page.current = null; setState(null) }
  }, [picture])
  useEffect(() => { page.current?.update(source, writing) }, [source, writing, picture])
  useLayoutEffect(() => {
    const seen = new ResizeObserver(([e]) => { if (e) setSize({ w: e.contentRect.width, h: e.contentRect.height }) })
    seen.observe(area.current!)
    return () => seen.disconnect()
  }, [])
  // what stood in the middle stays there
  const was = useRef(zoom)
  useLayoutEffect(() => {
    const el = area.current!, by = zoom / was.current
    was.current = zoom
    if (by === 1) return
    el.scrollLeft = (el.scrollLeft + el.clientWidth / 2) * by - el.clientWidth / 2
    el.scrollTop = (el.scrollTop + el.clientHeight / 2) * by - el.clientHeight / 2
  }, [zoom])
  const shown = !!state?.seen || !!state?.stopped
  useEffect(() => { if (shown) onSeen?.() }, [shown, onSeen])
  const wide = picture || !width ? 0 : WIDTHS[width], scale = wide && size.w ? Math.min(1, size.w / wide) : 1, narrow = width === "phone" && size.w > WIDTHS.phone
  const box = picture ? { width: `${zoom * 100}%`, height: `${zoom * 100}%` }
    : { width: narrow ? WIDTHS.phone : scale < 1 ? wide : "100%", height: scale < 1 ? size.h / scale : "100%", transform: scale < 1 ? `scale(${scale})` : undefined }
  const { seen, error, stopped, wants } = state ?? { seen: false, error: "", stopped: "", wants: [] }
  return (
    <div className={cn("flex min-h-0 flex-col", className)}>
      {wants.length && !stopped ? (
        <div className="flex flex-wrap items-center gap-x-3 gap-y-1.5 border-b border-line px-3 py-1.5 text-sm text-fg-2">
          <p className="min-w-0 flex-1 text-pretty">It loads parts from {wants.slice(0, 2).join(", ")}{wants.length > 2 ? ` and ${wants.length - 2} more` : ""}. Previews have no internet unless you allow it.</p>
          <Button size="sm" onClick={() => page.current?.again(true)}>Allow internet</Button>
        </div>
      ) : null}
      <div ref={area} className={cn("relative min-h-0 flex-1", picture && zoom > 1 ? "overflow-auto" : "overflow-hidden", narrow && "bg-raised")}>
        <div ref={host} className={cn("absolute top-0 left-0 origin-top-left", narrow && "left-1/2 -translate-x-1/2", picture && zoom > 1 && "pointer-events-none", stopped && "invisible")} style={box} />
        {stopped ? (
          <div className="absolute inset-0 grid place-items-center overflow-auto p-6 text-center">
            <div>
              <p className="font-medium">{stopped === "endless" ? "The page was stopped" : "The page loads itself again and again"}</p>
              <p className="mx-auto mt-1 max-w-80 text-sm text-pretty text-fg-3">{stopped === "endless" ? "One of its scripts did not come to an end. The other pages go on." : "It was stopped. Its code is one click away."}</p>
              {writing ? null : <Button size="sm" className="mt-3" onClick={() => page.current?.again()}>Run it again</Button>}
            </div>
          </div>
        ) : <Cover source={source} gone={seen} />}
      </div>
      {error ? <p role="status" className="line-clamp-2 border-t border-line px-3 py-1.5 font-mono text-xs text-warn [overflow-wrap:anywhere]" title={error}>{error}</p> : null}
    </div>
  )
}

/** Until something of the page can be seen: the end of its code, faint. A page begins with its styles, and an empty white sheet says nothing. */
function Cover({ source, gone }: { source: string; gone: boolean }) {
  return (
    <div aria-hidden="true" className={cn("pointer-events-none absolute inset-0 flex flex-col justify-end overflow-hidden bg-surface transition-opacity duration-200", gone && "opacity-0")}>
      {gone ? null : <pre className="px-3 py-2 font-mono text-xs whitespace-pre-wrap text-fg-3 opacity-70 [mask-image:linear-gradient(transparent,#000_70%)] [overflow-wrap:anywhere]">{source.slice(-1600)}</pre>}
    </div>
  )
}
