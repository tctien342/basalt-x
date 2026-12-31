/**
 * One line of like things (tabs, chips, clients) that never wraps: what has no room is scrolled to sideways. It fades out at a side where there is more,
 * with a small arrow there; fingers, trackpads and Shift with the wheel scroll it as such, and the plain wheel goes on scrolling the page.
 * Not for what must be seen to be chosen or found: fields, texts, the main action of a page.
 */
import { useCallback, useEffect, useLayoutEffect, useRef, useState, type ComponentProps } from "react"
import { IconChevronLeft, IconChevronRight } from "@tabler/icons-react"
import { cn } from "cn"

import { reduced } from "@/components/motion/clock"

/** The chosen one says so in one of these ways. */
const CHOSEN = "[data-on], [aria-pressed=true], [aria-selected=true], [aria-current]:not([aria-current=false])"
/** So much of the line lies under the fade and its arrow (`.sideways` in index.css). */
const EDGE = 44

/** What is in it stands in the row, which gets all that is not named here (role, label, keys). `at`: which one is chosen, by any name; it is brought into sight when that changes. `className`: of the box around, `row`: of the row. */
export function Sideways({ at, className, row, children, ...props }: Omit<ComponentProps<"div">, "ref"> & { at?: string; row?: string }) {
  const view = useRef<HTMLDivElement>(null), line = useRef<HTMLDivElement>(null), [more, setMore] = useState({ left: false, right: false })
  // `put`: where this put the line; a scroll to elsewhere is the reader's, whose place is left alone until another one is chosen
  const put = useRef(0), theirs = useRef(false)

  const look = useCallback(() => {
    const el = view.current!, left = el.scrollLeft > 1, right = el.scrollLeft + el.clientWidth < el.scrollWidth - 1
    setMore((was) => (was.left === left && was.right === right ? was : { left, right }))
  }, [])
  // not with `scrollIntoView`, which would move the page too, nor by where it is on the screen, which a page that comes in is still growing to
  const into = useCallback((on: HTMLElement) => {
    const el = view.current!; let from = 0
    for (let e: HTMLElement | null = on; e && e !== line.current; e = e.offsetParent as HTMLElement | null) from += e.offsetLeft
    const to = from + on.offsetWidth
    if (from - EDGE < el.scrollLeft) el.scrollLeft = from - EDGE
    else if (to + EDGE > el.scrollLeft + el.clientWidth) el.scrollLeft = Math.min(from - EDGE, to + EDGE - el.clientWidth)
  }, [])
  const show = useCallback(() => {
    const el = view.current!, on = line.current!.querySelector<HTMLElement>(CHOSEN)
    if (!on || theirs.current || !el.clientWidth) return
    into(on)
    put.current = el.scrollLeft
  }, [into])
  useLayoutEffect(() => { theirs.current = false; show(); look() }, [at, show, look])
  // the box may get narrower, and what is in it may grow
  useEffect(() => {
    const seen = new ResizeObserver(() => { show(); look() })
    seen.observe(view.current!); seen.observe(line.current!)
    return () => seen.disconnect()
  }, [show, look])

  const swipe = useRef<{ x: number; left: number } | null>(null)
  const go = (way: 1 | -1) => view.current!.scrollBy({ left: way * Math.max(80, view.current!.clientWidth - 2 * EDGE), behavior: reduced() ? "auto" : "smooth" })
  return (
    <div className={cn("relative max-w-full min-w-0", className)}>
      <div ref={view} data-left={more.left ? "" : undefined} data-right={more.right ? "" : undefined} className="sideways flex-auto" onScroll={() => { if (Math.abs(view.current!.scrollLeft - put.current) > 1) theirs.current = true; look() }}>
        <div ref={line} {...props} onFocus={(e) => { if (e.target.matches(":focus-visible")) into(e.target) }} className={cn("relative flex w-max min-w-full", row)}>{children}</div>
      </div>
      {/* no stop for the keyboard, which goes through the things themselves; a finger that sets out from an arrow, which lies on the line, moves the line all the same */}
      {([["left", -1, IconChevronLeft], ["right", 1, IconChevronRight]] as const).map(([side, way, Icon]) => more[side] ? (
        <button key={side} type="button" tabIndex={-1} aria-hidden="true" onClick={() => go(way)}
          onPointerDown={(e) => { swipe.current = e.pointerType === "touch" ? { x: e.clientX, left: view.current!.scrollLeft } : null }}
          onPointerMove={(e) => { if (swipe.current) view.current!.scrollLeft = swipe.current.left + swipe.current.x - e.clientX }}
          className={cn("absolute top-1/2 grid size-6 -translate-y-1/2 place-items-center rounded-md text-fg-3 transition-colors hover:bg-hover hover:text-fg pointer-coarse:touch-pan-y [&_svg]:size-4", side === "left" ? "left-0" : "right-0")}><Icon /></button>
      ) : null)}
    </div>
  )
}
