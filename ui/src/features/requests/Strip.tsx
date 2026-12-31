/** The whole conversation at a glance, over its steps: a square for each in the order they were made, one row each for the user, the model and the tools. A click goes to the step. */
import { memo, useEffect, useMemo, useRef, useState, type KeyboardEvent } from "react"
import { cn } from "cn"

import { marksOf, type Mark, type Step } from "./trace"

const LOOK: Record<Mark["look"], string> = { user: "bg-solid", read: "bg-read", thinking: "bg-ember/60", answer: "bg-ember", own: "bg-fg-2", client: "bg-line-strong", failed: "bg-err" }

export const Strip = memo(function Strip({ steps, live, more, onEarlier, onGo }: { steps: readonly Step[]; live: boolean; more: boolean; onEarlier(): void; onGo(id: string): void }) {
  const marks = useMemo(() => marksOf(steps), [steps]), box = useRef<HTMLDivElement>(null), [at, setAt] = useState<string | null>(null), end = marks.at(-1)?.key
  // the step at the top of what one reads
  useEffect(() => {
    const strip = box.current, reader = strip?.closest<HTMLElement>("[data-reader]")
    if (!strip || !reader) return
    let frame = 0
    const look = () => {
      frame = 0
      const line = strip.parentElement!.getBoundingClientRect().bottom + 28, rows = [...reader.querySelectorAll<HTMLElement>("[data-step]")]
      const last = reader.scrollTop > 0 && reader.scrollHeight - reader.scrollTop - reader.clientHeight < 4
      setAt((last ? rows.at(-1) : rows.find((r) => r.getBoundingClientRect().bottom > line))?.dataset.step ?? null)
    }
    const soon = () => { frame ||= requestAnimationFrame(look) }
    soon(); reader.addEventListener("scroll", soon, { passive: true })
    return () => { cancelAnimationFrame(frame); reader.removeEventListener("scroll", soon) }
  }, [end])
  const on = marks.find((m) => m.ids.includes(at ?? ""))?.ids[0]
  useEffect(() => {
    const strip = box.current, mark = strip?.querySelector<HTMLElement>("[data-on]")
    if (!strip || !mark) return
    const x = mark.offsetLeft, room = strip.clientWidth
    if (x < strip.scrollLeft + 40 || x > strip.scrollLeft + room - 60) strip.scrollLeft = x - room / 2
  }, [on, end])
  const keys = (e: KeyboardEvent) => {
    const by = e.key === "ArrowRight" ? 1 : e.key === "ArrowLeft" ? -1 : 0
    if (!by) return
    e.preventDefault()
    const own = marks.filter((m, i) => marks[i - 1]?.ids[0] !== m.ids[0]), i = own.findIndex((m) => m.ids[0] === on), next = own[Math.max(0, Math.min(own.length - 1, i + by))]
    if (next) onGo(next.ids[0])
  }
  if (!marks.length) return null
  return (
    <div ref={box} role="group" aria-label="All steps, left and right arrows go from one to the next" tabIndex={0} onKeyDown={keys} className="relative overflow-x-auto py-2.5 pr-4 pl-3.25 -outline-offset-2 [scrollbar-width:none]">
      <div className="grid w-max grid-rows-[repeat(3,0.875rem)] gap-x-0.75 gap-y-1.5">
        {more ? <button type="button" title="Show earlier steps" aria-label="Show earlier steps" onClick={onEarlier} style={{ gridRowStart: 2, gridColumnStart: 1 }} className="w-6 rounded-xs text-center text-sm leading-none text-fg-3 hover:text-fg">…</button> : null}
        {marks.map((m, i) => (
          <button key={m.key} type="button" tabIndex={-1} title={m.label} aria-label={m.label} data-on={m.ids[0] === on ? "" : undefined} onClick={() => onGo(m.ids[0])}
            style={{ gridRowStart: m.lane + 1, gridColumnStart: i + 2 }}
            className={cn("relative flex size-3.5 overflow-hidden rounded-xs outline-offset-1 hover:opacity-80 data-on:outline-2 data-on:outline-fg", m.live && live && "animate-pulse motion-reduce:animate-none")}>
            {m.read ? <i className="h-full w-2/5 bg-read" /> : null}<i className={cn("h-full flex-1", LOOK[m.look])} />
          </button>
        ))}
      </div>
    </div>
  )
})
