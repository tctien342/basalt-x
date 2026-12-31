/** The whole conversation at a glance, over its steps: a square for each in the order they were made, one row each for the user, the model and the tools. A click goes to the step. */
import { memo, useEffect, useMemo, useRef, useState, type KeyboardEvent } from "react"
import { cn } from "cn"

import { marksOf, type Mark, type Step } from "./trace"

const LOOK: Record<Mark["look"], string> = { user: "bg-solid", read: "bg-read", thinking: "bg-ember/60", answer: "bg-ember", own: "bg-fg-2", client: "bg-line-strong", failed: "bg-err" }
/** A column with its gap, a row with its gap, and the room before the first column, in pixels. */
const COLUMN = 17, LANE = 20, LEFT = 30
/** Columns that are drawn beside those in sight, and in sight before the width is known. */
const SPARE = 30, SIGHT = 50

/** `at`: the step at the top of what one reads. */
export const Strip = memo(function Strip({ steps, at, live, more, onEarlier, onGo }: { steps: readonly Step[]; at: string | null; live: boolean; more: boolean; onEarlier(): void; onGo(id: string): void }) {
  const marks = useMemo(() => marksOf(steps), [steps]), box = useRef<HTMLDivElement>(null), on = marks.findIndex((m) => m.ids.includes(at ?? "")), n = marks.length
  // a strip of a thousand squares has only those near its view
  const [seen, setSeen] = useState(() => ({ from: Math.max(0, n - SIGHT), end: Infinity })), first = Math.max(0, Math.min(seen.from, n - SIGHT))
  const look = () => {
    const strip = box.current!, from = Math.floor(strip.scrollLeft / COLUMN), end = from + Math.ceil(strip.clientWidth / COLUMN)
    if ((from < first + 5 && first > 0) || (end > seen.end - 5 && seen.end < n)) setSeen({ from: Math.max(0, from - SPARE), end: end + SPARE })
  }
  useEffect(() => {
    const strip = box.current
    if (!strip || on < 0) return
    const x = LEFT + on * COLUMN, room = strip.clientWidth
    if (x < strip.scrollLeft + 40 || x > strip.scrollLeft + room - 60) strip.scrollLeft = x - room / 2
  }, [on, n])
  const keys = (e: KeyboardEvent) => {
    const by = e.key === "ArrowRight" ? 1 : e.key === "ArrowLeft" ? -1 : 0
    if (!by) return
    e.preventDefault()
    const id = marks[on]?.ids[0]
    for (let i = Math.max(on, 0) + by; i >= 0 && i < n; i += by) if (marks[i].ids[0] !== id) return onGo(marks[i].ids[0])
  }
  if (!n) return null
  return (
    <div ref={box} role="group" aria-label="All steps, left and right arrows go from one to the next" tabIndex={0} onKeyDown={keys} onScroll={look} className="overflow-x-auto py-2.5 -outline-offset-2 [scrollbar-width:none]">
      <div className="relative h-13.5" style={{ width: LEFT + n * COLUMN + 16 }}>
        {more ? <button type="button" title="Show earlier steps" aria-label="Show earlier steps" onClick={onEarlier} style={{ top: LANE }} className="absolute left-1 w-6 rounded-xs text-center text-sm leading-none text-fg-3 hover:text-fg">…</button> : null}
        {marks.slice(first, seen.end).map((m, i) => (
          <button key={m.key} type="button" tabIndex={-1} title={m.label} aria-label={m.label} data-on={on >= 0 && m.ids[0] === marks[on].ids[0] ? "" : undefined} onClick={() => onGo(m.ids[0])}
            style={{ left: LEFT + (first + i) * COLUMN, top: m.lane * LANE }}
            className={cn("absolute flex size-3.5 overflow-hidden rounded-xs outline-offset-1 hover:opacity-80 data-on:outline-2 data-on:outline-fg", m.live && live && "animate-pulse motion-reduce:animate-none")}>
            {m.read ? <i className="h-full w-2/5 bg-read" /> : null}<i className={cn("h-full flex-1", LOOK[m.look])} />
          </button>
        ))}
      </div>
    </div>
  )
})
