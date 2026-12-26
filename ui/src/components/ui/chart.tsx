import { useId, useLayoutEffect, useRef, useState } from "react"
import { cn } from "cn"

import { shifted, still } from "@/components/motion/clock"

export interface Series {
  label: string; values: (number | null)[]; color: string
  /** Drawn thinner, as the background to the others. */
  faint?: boolean
  /** Measured now and then: the line goes over the gaps, and unless it is `faint` each reading has a dot. */
  connect?: boolean
  /** The line the chart is about, drawn thicker. */
  bold?: boolean
}

const W = 600
export const niceTop = (v: number) => {
  if (v <= 0) return 10
  const p = 10 ** Math.floor(Math.log10(v))
  return (([1, 1.5, 2, 3, 4, 5, 8, 10].find((s) => s * p >= v * 1.05) ?? 10) * p)
}

/** Lets the lines glide by the places their readings moved on, so that a live chart flows instead of jumping once a second. */
function useGliding(series: Series[], n: number, stepSeconds: number, on: boolean) {
  const plane = useRef<SVGSVGElement>(null), before = useRef<(number | null)[][]>([]), going = useRef<{ run: Animation; from: number } | null>(null)
  useLayoutEffect(() => {
    const was = before.current, now = before.current = series.map((s) => s.values)
    if (!on || was.length !== now.length || still()) return
    const k = Math.max(0, ...now.map((v, i) => (v === was[i] ? 0 : shifted(was[i], v))))
    if (!k) return
    const g = going.current, left = g && g.run.playState === "running" ? g.from * (1 - (g.run.effect?.getComputedTiming().progress ?? 1)) : 0
    const from = Math.min(left + k, 4)
    g?.run.cancel()
    going.current = { from, run: plane.current!.animate({ transform: [`translateX(${(from / (n - 1)) * 100}%)`, "none"] }, { duration: Math.min(k * stepSeconds, 2) * 1000, easing: "linear" }) }
  })
  return plane
}

/**
 * Lines over the last seconds, newest at the right. One unit per chart: measures with different scales get a chart each.
 * It is drawn once from the oldest to the newest; after that, when every reading moved on by a place, the lines glide there.
 * `top` fixes the axis (100 for a percentage), `base` where it begins (0). With `xLabel` the points are not seconds: it names each of them.
 */
export function TimeChart({ series, format, height = 132, top, base = 0, area = true, label, stepSeconds = 1, xLabel }: {
  series: Series[]; format(v: number): string; height?: number; top?: number; base?: number; area?: boolean; label: string; stepSeconds?: number; xLabel?(i: number): string
}) {
  const id = useId(), [at, setAt] = useState<number | null>(null)
  const n = Math.max(2, ...series.map((s) => s.values.length))
  const max = top ?? niceTop(Math.max(0, ...series.flatMap((s) => s.values.map((v) => v ?? 0))))
  const x = (i: number, len: number) => ((i + n - len) / (n - 1)) * W, y = (v: number) => height - (Math.max(0, Math.min(v, max) - base) / (max - base)) * (height - 2) - 1, mid = (base + max) / 2
  const path = (s: Series) => {
    let d = "", pen = false
    s.values.forEach((v, i) => { if (v == null) { pen = pen && !!s.connect; return } d += `${pen ? "L" : "M"}${x(i, s.values.length).toFixed(1)} ${y(v).toFixed(1)}`; pen = true })
    return d
  }
  const plane = useGliding(series, n, stepSeconds, !xLabel)
  const ago = at === null ? 0 : (n - 1 - at) * stepSeconds
  const dots = (s: Series) => s.values.map((v, i) => (v == null ? "" : `M${x(i, s.values.length).toFixed(1)} ${y(v).toFixed(1)}h0`)).join("")
  return (
    <figure className="min-w-0">
      <div className="flex gap-2">
        <div className="relative min-w-0 flex-1" style={{ height }}
          onPointerMove={(e) => { const r = e.currentTarget.getBoundingClientRect(); setAt(Math.max(0, Math.min(n - 1, Math.round(((e.clientX - r.left) / r.width) * (n - 1))))) }}
          onPointerLeave={() => setAt(null)}>
          <svg role="img" aria-label={label} viewBox={`0 0 ${W} ${height}`} preserveAspectRatio="none" className="absolute inset-0 size-full overflow-visible">
            {[base, mid, max].map((g) => <line key={g} x1="0" x2={W} y1={y(g)} y2={y(g)} stroke="var(--line)" vectorEffect="non-scaling-stroke" />)}
            {at !== null ? <line x1={x(at, n)} x2={x(at, n)} y1="0" y2={height} stroke="var(--fg-3)" strokeDasharray="3 3" vectorEffect="non-scaling-stroke" /> : null}
          </svg>
          <div aria-hidden="true" className="draw absolute inset-x-0 -inset-y-2 overflow-clip">
          {/* a layer that lasts: with one made anew for each second of gliding, the panel around it was painted again as well */}
          <svg ref={plane} viewBox={`0 0 ${W} ${height}`} preserveAspectRatio="none" className="absolute inset-x-0 top-2 w-full overflow-visible will-change-transform" style={{ height }}>
            {series.map((s, i) => {
              const d = path(s)
              return (
                <g key={s.label}>
                  {area && d && !s.values.includes(null) ? (
                    <>
                      <linearGradient id={`${id}${i}`} x1="0" x2="0" y1="0" y2="1"><stop offset="0" stopColor={s.color} stopOpacity="0.22" /><stop offset="1" stopColor={s.color} stopOpacity="0" /></linearGradient>
                      <path d={`${d}L${W} ${height}L${x(0, s.values.length)} ${height}Z`} fill={`url(#${id}${i})`} />
                    </>
                  ) : null}
                  <path d={d} fill="none" stroke={s.color} strokeWidth={s.faint ? 1 : s.bold ? 2.5 : 1.75} strokeLinejoin="round" vectorEffect="non-scaling-stroke" />
                  {s.connect && !s.faint ? <path d={dots(s)} fill="none" stroke={s.color} strokeWidth="6" strokeLinecap="round" vectorEffect="non-scaling-stroke" /> : null}
                </g>
              )
            })}
          </svg>
          </div>
          {at !== null ? (
            <div className={cn("pointer-events-none absolute top-1 z-10 rounded-md border border-line-strong bg-surface px-2.5 py-1.5 text-xs whitespace-nowrap shadow-float", at > n / 2 ? "-translate-x-full" : "")} style={{ left: `calc(${(at / (n - 1)) * 100}% + ${at > n / 2 ? -8 : 8}px)` }}>
              <p className="text-fg-3">{xLabel ? xLabel(at) : ago === 0 ? "Now" : `${ago} s ago`}</p>
              {series.map((s) => { const v = s.values[at - (n - s.values.length)]; return s.connect && v == null ? null : <p key={s.label} className="num flex items-center gap-1.5"><i className="size-2 rounded-xs" style={{ background: s.color }} />{series.length > 1 ? `${s.label} ` : ""}{v == null ? "No reading" : format(v)}</p> })}
            </div>
          ) : null}
        </div>
        <div aria-hidden="true" className="num flex w-9 flex-col justify-between text-xs leading-none text-fg-3"><span>{format(max).replace(/ .*/, "")}</span><span>{format(mid).replace(/ .*/, "")}</span><span>{base ? format(base).replace(/ .*/, "") : "0"}</span></div>
      </div>
      {xLabel ? <figcaption className="num mt-1 flex justify-between pr-11 text-xs text-fg-3"><span>{xLabel(0)}</span><span>{xLabel(n - 1)}</span></figcaption> : null}
    </figure>
  )
}
