/** The motion kit: README.md here says when to use what. */
import { Component, createRef, useLayoutEffect, useRef, useState, type CSSProperties, type ReactNode } from "react"
import { cn } from "cn"

import { EASE_OUT, off, reduced, run, shape, still, stop, write } from "./clock"
import { useGlide } from "./hooks"

/** A text whose number rolls to its new value. Without exactly one number, or with other words around it, it just changes. */
export function Roll({ children: text, className, ms = 500 }: { children: string; className?: string; ms?: number }) {
  const ref = useRef<HTMLSpanElement>(null), before = useRef(text), shown = useRef<number | null>(null)
  useLayoutEffect(() => {
    const el = ref.current!, from = shape(before.current), to = shape(text)
    if (before.current === text) return
    before.current = text
    if (!from || !to || from.after !== to.after || from.before !== to.before || still()) { stop(el); shown.current = null; return }
    el.style.willChange = "transform"   // from its first roll on a layer of its own: every step would else paint a whole piece of the page anew
    let begin = 0, drawn = 0
    const start = shown.current ?? from.value   // a roll that was not over goes on from where it stood
    el.textContent = write(to, start)
    run(el, (t) => {
      begin ||= t
      const p = Math.min(1, (t - begin) / ms), next = start + (to.value - start) * (1 - (1 - p) ** 3)
      if (p < 1 && t - drawn < 48) return true   // twenty times a second are enough for the eye, and every one is a new layout
      drawn = t; shown.current = p < 1 ? next : null
      el.textContent = p < 1 ? write(to, next) : text
      return p < 1
    })
    return () => stop(el)
  }, [text, ms])
  return <span ref={ref} className={cn("num inline-block", className)}>{text}</span>
}

type Spot = { x: number; y: number; w: number }
interface RowsProps { as?: "ul" | "ol" | "div" | "tbody"; className?: string; children: ReactNode; label?: string; /** From how far above a new row comes, in px; less than 0: from below. */ above?: number }

/**
 * A list whose rows arrive, change place and leave. It goes by the elements React keeps, so every row needs a `key` that stays its own.
 * Rows of a table do not fade out: a row outside its table loses its columns.
 */
export class Rows extends Component<RowsProps> {
  box = createRef<HTMLElement>()

  spots(): Map<HTMLElement, Spot> {
    const rows = [...(this.box.current?.children ?? [])] as HTMLElement[]
    return new Map(rows.length > 200 ? [] : rows.filter((r) => !r.dataset.ghost).map((r) => [r, { x: r.offsetLeft, y: r.offsetTop, w: r.offsetWidth }]))
  }

  arrive(rows: HTMLElement[]) {
    if (reduced()) { rows.forEach((r) => r.animate({ opacity: [0, 1] }, 140)); return }
    rows.slice(0, 16).forEach((r, i) => r.animate({ opacity: [0, 1], transform: [`translateY(${-(this.props.above ?? 8)}px)`, "none"] }, { duration: 320, delay: i * 26, easing: EASE_OUT, fill: "backwards" }))
  }

  componentDidMount() { if (!off()) this.arrive([...this.spots().keys()]) }
  getSnapshotBeforeUpdate() { return off() ? null : this.spots() }

  componentDidUpdate(_: RowsProps, __: unknown, before: Map<HTMLElement, Spot> | null) {
    if (!before?.size) { if (before) this.arrive([...this.spots().keys()]); return }
    const now = this.spots(), box = this.box.current!, calm = reduced()
    this.arrive([...now.keys()].filter((r) => !before.has(r)))
    for (const [row, was] of before) {
      const at = now.get(row)
      if (at) {
        if (!calm && (at.x !== was.x || at.y !== was.y)) row.animate({ transform: [`translate(${was.x - at.x}px, ${was.y - at.y}px)`, "none"] }, { duration: 340, easing: EASE_OUT })
      } else if (now.size && this.props.as !== "tbody") {
        const ghost = row.cloneNode(true) as HTMLElement
        ghost.dataset.ghost = "1"; ghost.inert = true; ghost.setAttribute("aria-hidden", "true")
        Object.assign(ghost.style, { position: "absolute", left: `${was.x}px`, top: `${was.y}px`, width: `${was.w}px`, margin: "0", pointerEvents: "none" })
        box.append(ghost)
        void ghost.animate({ opacity: [1, 0], transform: ["none", calm ? "none" : "translateX(18px)"] }, { duration: 160, easing: "ease-in", fill: "forwards" }).finished.catch(() => {}).then(() => ghost.remove())
      }
    }
  }

  render() {
    const { as: Tag = "ul", className, children, label } = this.props
    return <Tag ref={this.box as never} data-rows aria-label={label} className={cn(Tag !== "tbody" && "relative", className)}>{children}</Tag>
  }
}

/** What stands under a tab, coming from the side its tab lies on. `order` is the place of the tab. A new `id` begins anew: state inside is lost. */
export function Swap({ id, order = 0, className, children }: { id: string; order?: number; className?: string; children: ReactNode }) {
  const [was, setWas] = useState({ id, order, from: 0 })
  if (was.id !== id) setWas({ id, order, from: Math.sign(order - was.order) || 1 })
  return <div key={id} className={cn("min-w-0", was.from !== 0 && "swap", className)} style={{ "--from": was.from } as CSSProperties}>{children}</div>
}

/** The mark of a choice, gliding to the child of its parent that has `data-on`. The parent needs `relative`; put this first in it. */
export function Glider({ className }: { className: string }) {
  const ref = useRef<HTMLElement>(null)
  useGlide(ref)
  return <i ref={ref} aria-hidden="true" className={cn("pointer-events-none absolute top-0 left-0 transition-[transform,width,height,opacity] duration-(--t-move) ease-(--ease-out)", className)} />
}

/** How something ended, drawn as it is said: a tick with one ring, or a cross that shakes. The word stands beside it. */
export function Outcome({ ok, className }: { ok: boolean; className?: string }) {
  return (
    <span aria-hidden="true" className={cn("relative inline-grid size-5 shrink-0 place-items-center", ok ? "text-ok" : "text-err shake", className)}>
      {ok ? <i className="burst absolute inset-0 rounded-full border border-current" /> : null}
      <svg viewBox="0 0 20 20" fill="none" stroke="currentColor" strokeWidth="2" strokeLinecap="round" strokeLinejoin="round" className="size-full">
        <circle cx="10" cy="10" r="8.5" pathLength="1" strokeWidth="1.25" opacity=".55" className="stroke-draw" />
        {ok ? <path d="M6 10.4 8.8 13 14 7.4" pathLength="1" className="stroke-draw" style={{ "--i": 1.5 } as CSSProperties} />
          : <><path d="M7 7l6 6" pathLength="1" className="stroke-draw" style={{ "--i": 1.5 } as CSSProperties} /><path d="M13 7l-6 6" pathLength="1" className="stroke-draw" style={{ "--i": 2.5 } as CSSProperties} /></>}
      </svg>
    </span>
  )
}

/** One thing on its way: `value` 0..1, or null while nobody knows how far it is. A light runs along it as long as it works. */
export function Progress({ value, label, className = "bg-ember", live = true }: { value: number | null; label: string; className?: string; live?: boolean }) {
  const known = value === null ? undefined : Math.round(Math.max(0, Math.min(1, value)) * 100)
  // cut only where the light leaves the bar: round corners cut around something that moves cost a picture of their own in every frame
  return (
    <div role="progressbar" aria-label={label} aria-valuenow={known} aria-valuemin={0} aria-valuemax={100} className={cn("relative h-1.5 rounded-full bg-raised", known === undefined && "overflow-hidden")}>
      {known === undefined ? <div className={cn("seek h-full w-1/3 rounded-full", className)} />
        : <div className={cn("h-full origin-left rounded-full transition-transform duration-500 ease-(--ease-out)", live && known < 100 && "sweep [--sweep:55%]", className)} style={{ transform: `scaleX(${known / 100})` }} />}
    </div>
  )
}
