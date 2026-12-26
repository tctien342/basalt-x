/** The phases of a template as one bar: to look at, to drag, and with what a reply used of it. */
import { useRef, type CSSProperties, type KeyboardEvent, type PointerEvent, type ReactNode } from "react"
import { cn } from "cn"

import { int, percent } from "@/lib/format"
import { budget, LEAST, moveBorder, phaseColor, type Phase, type PhaseDraft } from "./domain"
import type { Count } from "./stream"

/** What a phase's name is: the first one is never put in. */
const told = (name: string, i: number): string => (i ? name : `${name} (only a name: the model begins in its own words)`)
const tint = (i: number, part: number): string => `color-mix(in oklab, ${phaseColor(i)} ${part}%, var(--surface))`
/** The mark of a phase: its colour and its number, so that the colour is never alone. */
export const PhaseMark = ({ i, className }: { i: number; className?: string }) => <i aria-hidden="true" style={{ "--c": phaseColor(i) } as CSSProperties} className={cn("num inline-grid size-5 shrink-0 place-items-center rounded-sm border border-(--c) bg-[color-mix(in_oklab,var(--c)_22%,var(--surface))] text-xs font-medium text-fg not-italic", className)}>{i + 1}</i>

export function PhaseBar({ phases, className }: { phases: readonly Phase[]; className?: string }) {
  return (
    <div role="img" aria-label={phases.map((p) => `${p.text} ${percent(p.share)}`).join(", ")} className={cn("flex h-2 gap-0.5", className)}>
      {phases.map((p, i) => <div key={i} title={`${p.text} ${percent(p.share)}`} className="h-full min-w-1 rounded-xs" style={{ flex: `${p.share} 0 0`, background: phaseColor(i) }} />)}
    </div>
  )
}

/** The budget shared out: every border can be dragged, or moved with the arrow keys. */
export function ShareBar({ phases, target, onChange }: { phases: PhaseDraft[]; target: number; onChange(phases: PhaseDraft[]): void }) {
  const box = useRef<HTMLDivElement>(null), before = (i: number) => phases.slice(0, i).reduce((n, p) => n + p.share, 0), named = (i: number) => phases[i].text.trim() || `phase ${i + 1}`
  const drag = (i: number) => (e: PointerEvent<HTMLElement>) => {
    if (!e.currentTarget.hasPointerCapture(e.pointerId)) return
    const at = box.current!.getBoundingClientRect(), next = moveBorder(phases, i, (e.clientX - at.left) / at.width - before(i))
    if (next[i].share !== phases[i].share) onChange(next)
  }
  const key = (i: number) => (e: KeyboardEvent) => {
    const step = e.key === "ArrowLeft" || e.key === "ArrowDown" ? -0.01 : e.key === "ArrowRight" || e.key === "ArrowUp" ? 0.01 : e.key === "PageDown" ? -0.05 : e.key === "PageUp" ? 0.05 : 0
    const to = e.key === "Home" ? LEAST : e.key === "End" ? 1 : step ? phases[i].share + step * (e.shiftKey ? 5 : 1) : null
    if (to === null) return
    e.preventDefault()
    onChange(moveBorder(phases, i, to))
  }
  return (
    <div ref={box} className="relative flex h-19 select-none">
      {phases.map((p, i) => (
        <div key={p.id} title={told(named(i), i)} style={{ flex: `${p.share} 0 0`, "--c": phaseColor(i), background: tint(i, 16) } as CSSProperties}
          className="@container relative min-w-0 overflow-hidden border-t-3 border-(--c) transition-[flex-grow] duration-150 not-first:ml-0.5 has-[~_[data-drag]:active]:transition-none">
          <div className="px-2.5 py-2 @max-[3.5rem]:px-1.5">
            <p className="truncate text-sm font-medium @max-[4.5rem]:hidden">{p.text.trim() || <span className="font-normal text-fg-3">No heading yet</span>}</p>
            <p className="num mt-0.5 hidden text-sm font-medium @max-[4.5rem]:block">{i + 1}</p>
            <p className="num truncate text-sm text-fg-2 @max-[2.5rem]:hidden">{int(budget(target, p.share))}<span className="text-fg-3 @max-[8rem]:hidden"> tokens, {percent(p.share)}</span></p>
          </div>
        </div>
      ))}
      {phases.slice(1).map((p, i) => (
        <button key={p.id} type="button" role="slider" data-drag aria-label={`Border between ${named(i)} and ${named(i + 1)}`} aria-orientation="horizontal" aria-valuemin={Math.round(LEAST * 100)}
          aria-valuemax={Math.round((phases[i].share + p.share - LEAST) * 100)} aria-valuenow={Math.round(phases[i].share * 100)} aria-valuetext={`${percent(phases[i].share)} and ${percent(p.share)}`}
          onPointerDown={(e) => { e.currentTarget.setPointerCapture(e.pointerId); e.currentTarget.focus() }} onPointerMove={drag(i)} onKeyDown={key(i)}
          style={{ left: `${before(i + 1) * 100}%` }} className="group/drag absolute inset-y-0 z-1 grid w-7 -translate-x-1/2 cursor-col-resize touch-none place-items-center rounded-sm">
          <i aria-hidden="true" className="h-8 w-1.5 rounded-full border border-line-strong bg-fg-2 shadow-float transition-transform group-hover/drag:scale-y-125 group-hover/drag:bg-fg group-active/drag:scale-y-150 group-active/drag:bg-fg" />
        </button>
      ))}
    </div>
  )
}

/** What each phase used of its budget, all on one scale. The frame is the budget; what goes past it stands outside. */
export function PhaseUse({ phases, now = -1, over = false, className }: { phases: readonly { text: string; budget: number; used: Count }[]; /** The one that is being thought through. */ now?: number; /** Nothing more comes, so a phase without tokens was not reached. */ over?: boolean; className?: string }) {
  const most = Math.max(1, ...phases.map((p) => Math.max(p.budget, p.used.tokens))), part = (n: number) => `${(n / most) * 100}%`
  return (
    <ul className={cn("flex flex-col gap-2", className)}>
      {phases.map((p, i) => (
        <li key={i} className="grid grid-cols-[1.25rem_minmax(0,1fr)] gap-x-2">
          <PhaseMark i={i} />
          <div className="min-w-0">
            <p className="flex items-baseline justify-between gap-3 text-sm"><span className={cn("min-w-0 truncate", now === i ? "font-medium" : "text-fg-2")} title={told(p.text, i)}>{p.text}{now === i ? <span className="sr-only">, now</span> : null}</span>
              <span className="num shrink-0 text-fg-3">{over && !p.used.tokens ? `not reached, ${int(p.budget)} planned` : <><span className="text-fg">{p.used.about && p.used.tokens ? "~" : ""}{int(p.used.tokens)}</span> of {int(p.budget)}</>}</span></p>
            <div aria-hidden="true" className="relative mt-1 h-2">
              <i className="absolute inset-y-0 left-0 rounded-xs bg-raised shadow-[inset_0_0_0_1px_var(--line-strong)]" style={{ width: part(p.budget) }} />
              <i className="absolute inset-y-0.5 left-0 rounded-xs transition-[width] duration-200" style={{ width: part(p.used.tokens), background: phaseColor(i) }} />
              {p.used.tokens > p.budget ? <i className="absolute -inset-y-0.5 w-0.5 bg-fg" style={{ left: part(p.budget) }} /> : null}
            </div>
          </div>
        </li>
      ))}
    </ul>
  )
}

/** A length in tokens in parts, on a scale shared with the bars beside it. */
export function LengthBar({ label, parts, most }: { label: string; parts: { key: string; value: number; color: string }[]; most: number }): ReactNode {
  return (
    <div role="img" aria-label={label} className="flex h-3 gap-0.5">
      {parts.map((p) => (p.value > 0 ? <i key={p.key} className="h-full min-w-px rounded-xs transition-[width] duration-200" style={{ width: `${(p.value / Math.max(1, most)) * 100}%`, background: p.color }} /> : null))}
    </div>
  )
}
