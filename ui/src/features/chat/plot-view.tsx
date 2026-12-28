// A chart of a reply (plot.ts reads it). One axis, thin marks, a legend from two series on, every value under the pointer, and all of them in the table.
import { useEffect, useId, useLayoutEffect, useMemo, useRef, useState, type KeyboardEvent, type PointerEvent, type ReactNode } from "react"
import { cn } from "cn"

import { figure, HUES, readPlot, short, slices, ticks, type Plot } from "./plot"

const hue = (i: number) => `var(--p${i})`
/** About how wide words of 12 px are. */
const wide = (t: string) => t.length * 6.6

function useWidth() {
  const box = useRef<HTMLDivElement>(null), [width, setWidth] = useState(0)
  useLayoutEffect(() => {
    const seen = new ResizeObserver(([e]) => { if (e) setWidth(Math.floor(e.contentRect.width)) })
    seen.observe(box.current!)
    setWidth(Math.floor(box.current!.clientWidth))
    return () => seen.disconnect()
  }, [])
  return [box, width] as const
}

/** What stands at the pointer: values first, their names after them. */
function Note({ x, y, room, title, rows }: { x: number; y: number; room: number; title: string; rows: { color?: string; value: string; name: string }[] }) {
  const left = x > room / 2
  return (
    <div className={cn("pointer-events-none absolute z-10 max-w-64 rounded-md border border-line-strong bg-surface px-2.5 py-1.5 text-xs shadow-float", left && "-translate-x-full")} style={{ left: x + (left ? -10 : 10), top: Math.max(0, y) }}>
      {title ? <p className="mb-0.5 text-fg-3">{title}</p> : null}
      {rows.map((r, i) => (
        <p key={i} className="flex items-center gap-1.5">
          {r.color ? <i aria-hidden="true" className="h-0.5 w-2.5 shrink-0 rounded-full" style={{ background: r.color }} /> : null}
          <span className="num font-medium text-fg">{r.value}</span><span className="truncate text-fg-3">{r.name}</span>
        </p>
      ))}
    </div>
  )
}

const Legend = ({ names, line, more }: { names: string[]; line: boolean; more: number }) => (
  <ul className="mt-3 flex flex-wrap gap-x-4 gap-y-1 text-xs text-fg-2">
    {names.map((n, i) => <li key={i} className="flex items-center gap-1.5"><i aria-hidden="true" className={cn("w-2.5 rounded-xs", line ? "h-0.5" : "h-2.5")} style={{ background: hue(i) }} />{n}</li>)}
    {more ? <li className="text-fg-3">{more} more in the table</li> : null}
  </ul>
)

/** A bar with a round end away from the zero line. */
function bar(x: number, y: number, w: number, h: number, end: "top" | "bottom" | "right" | "left" | ""): string {
  const r = Math.min(4, w / 2, h / 2), [a, b, c, d] = [end === "top" || end === "left", end === "top" || end === "right", end === "bottom" || end === "right", end === "bottom" || end === "left"].map((on) => (on ? r : 0))
  return `M${x + a} ${y}H${x + w - b}${b ? `q${b} 0 ${b} ${b}` : ""}V${y + h - c}${c ? `q0 ${c} ${-c} ${c}` : ""}H${x + d}${d ? `q${-d} 0 ${-d} ${-d}` : ""}V${y + a}${a ? `q0 ${-a} ${a} ${-a}` : ""}Z`
}

/** Bars, lines and areas over named places. */
function Cartesian({ plot, width, tall }: { plot: Plot; width: number; tall: boolean }) {
  const [on, setOn] = useState<number | null>(null), shown = plot.series.slice(0, HUES), n = plot.labels.length, bars = plot.kind === "bar"
  const longest = Math.max(...plot.labels.map(wide)), stacked = plot.stacked && shown.length > 1 && plot.kind !== "line"
  // long names have no room under columns: they stand beside bars that lie
  const lying = bars && (plot.horizontal || (n <= 24 && n > 1 && longest > Math.max(60, (width - 50) / n) * 1.15))
  const sums = plot.labels.map((_, i) => shown.reduce((s, r) => { const v = r.values[i] ?? 0; return v < 0 ? { ...s, lo: s.lo + v } : { ...s, hi: s.hi + v } }, { lo: 0, hi: 0 }))
  const all = stacked ? sums.flatMap((s) => [s.lo, s.hi]) : shown.flatMap((s) => s.values.filter((v): v is number => v !== null))
  // a line may begin above zero, where the change is what it shows; a filled mark may not
  const lo = Math.min(...all), hi = Math.max(...all), zero = plot.kind !== "line" || lo <= 0 || lo < (hi - lo) * 1.5
  const marks = ticks(zero ? Math.min(0, lo) : lo, zero ? Math.max(0, hi) : hi, lying ? Math.max(2, Math.min(5, Math.floor(width / 110))) : 4), first = marks[0], last = marks.at(-1)!
  const names = lying ? Math.min(longest + 10, width * 0.38) : 0, left = lying ? names : Math.max(...marks.map((m) => wide(short(m)))) + 10
  const row = lying ? Math.max(24, shown.length > 1 && !stacked ? shown.length * 14 + 12 : 30) : 0, foot = 22 + (plot.xTitle ? 18 : 0), head = 14
  const height = lying ? head + row * n + foot : tall ? 420 : 260, w = width - left - (lying ? 44 : 8), h = height - head - foot
  const band = (lying ? h : w) / (bars ? n : Math.max(1, n - 1)), spot = (i: number) => (bars ? (i + 0.5) * band : n === 1 ? w / 2 : i * band)
  const to = (v: number) => (lying ? left + ((v - first) / (last - first)) * w : head + h - ((v - first) / (last - first)) * h)
  const every = Math.max(1, Math.ceil((Math.min(longest, 110) + 12) / band)), base = to(Math.max(first, Math.min(last, 0)))
  const thick = Math.min(24, Math.max(2, stacked || shown.length === 1 ? band * 0.66 : (band * 0.76) / shown.length - 2)), group = stacked || shown.length === 1 ? thick : (thick + 2) * shown.length - 2
  const point = (e: PointerEvent<SVGSVGElement>) => {
    const r = e.currentTarget.getBoundingClientRect(), p = lying ? e.clientY - r.top - head : e.clientX - r.left - left
    setOn(Math.max(0, Math.min(n - 1, bars ? Math.floor(p / band) : Math.round(p / band))))
  }
  const key = (e: KeyboardEvent) => {
    const by = e.key === "ArrowRight" || e.key === "ArrowDown" ? 1 : e.key === "ArrowLeft" || e.key === "ArrowUp" ? -1 : 0
    if (by) { e.preventDefault(); setOn(Math.max(0, Math.min(n - 1, on === null ? 0 : on + by))) } else if (e.key === "Escape" && on !== null) { e.stopPropagation(); setOn(null) }
  }
  const tips = bars && shown.length === 1 && (lying || (n <= 14 && band > Math.max(...shown[0].values.map((v) => wide(short(v ?? 0)))) + 4))
  const cut = (t: string, room: number) => (wide(t) <= room ? t : `${t.slice(0, Math.max(1, Math.floor(room / 6.6) - 1))}…`)
  return (
    <div className="relative">
      <svg width={width} height={height} role="img" tabIndex={0} aria-label={`${plot.title || plot.kind} chart: ${shown.map((s) => s.name).join(", ")}. Arrow keys read its values; the table has all of them.`}
        onPointerMove={point} onPointerLeave={() => setOn(null)} onKeyDown={key} onBlur={() => setOn(null)} className="block text-xs">
        {marks.map((m) => lying ? <line key={m} x1={to(m)} x2={to(m)} y1={head} y2={head + h} stroke="var(--line)" /> : <line key={m} x1={left} x2={left + w} y1={to(m)} y2={to(m)} stroke="var(--line)" />)}
        {marks.map((m) => lying ? <text key={m} x={to(m)} y={head + h + 15} textAnchor="middle" className="num fill-fg-3">{short(m)}</text> : <text key={m} x={left - 8} y={to(m) + 4} textAnchor="end" className="num fill-fg-3">{short(m)}</text>)}
        {plot.labels.map((l, i) => lying ? <text key={i} x={left - 8} y={head + spot(i) + 4} textAnchor="end" className="fill-fg-2">{cut(l, names - 10)}</text>
          : i % every ? null : <text key={i} x={left + spot(i)} y={head + h + 16} textAnchor={bars ? "middle" : i === 0 ? "start" : i >= n - every && spot(i) + Math.min(longest, 110) / 2 > w ? "end" : "middle"} className="fill-fg-3">{cut(l, Math.max(band * every - 6, 40))}</text>)}
        {on !== null ? bars ? (lying ? <rect x={left} y={head + on * band} width={w} height={band} fill="var(--fg)" opacity="0.05" /> : <rect x={left + on * band} y={head} width={band} height={h} fill="var(--fg)" opacity="0.05" />)
          : <line x1={left + spot(on)} x2={left + spot(on)} y1={head} y2={head + h} stroke="var(--fg-3)" /> : null}
        {bars ? plot.labels.map((_, i) => {
          let up = 0, down = 0
          const top = shown.findLastIndex((s) => (s.values[i] ?? 0) > 0), low = shown.findLastIndex((s) => (s.values[i] ?? 0) < 0)
          return shown.map((s, k) => {
            const v = s.values[i]
            if (!v) return null
            const from = stacked ? (v > 0 ? up : down) : Math.max(first, Math.min(last, 0)), till = stacked ? from + v : v
            if (v > 0) up += v; else down += v
            const a = Math.min(to(from), to(till)), size = Math.max(1, Math.abs(to(till) - to(from)) - (stacked && from ? 2 : 0)), side = spot(i) - group / 2 + (stacked ? 0 : k * (thick + 2)), ends = !stacked || k === (v > 0 ? top : low)
            return <path key={`${i}.${k}`} fill={hue(k)} d={lying ? bar(v > 0 ? a + (stacked && from ? 2 : 0) : a, head + side, size, thick, ends ? (v > 0 ? "right" : "left") : "") : bar(left + side, v > 0 ? a : a + (stacked && from ? 2 : 0), thick, size, ends ? (v > 0 ? "top" : "bottom") : "")} />
          })
        }) : shown.map((s, k) => {
          let d = "", pen = false, under = 0
          const below = (i: number) => (plot.kind === "area" && stacked ? shown.slice(0, k).reduce((sum, r) => sum + (r.values[i] ?? 0), 0) : 0)
          const runs: [number, number][][] = [[]]
          s.values.forEach((v, i) => {
            if (v === null) { if (runs.at(-1)!.length) runs.push([]); pen = false; return }
            under = v + below(i)
            d += `${pen ? "L" : "M"}${(left + spot(i)).toFixed(1)} ${to(under).toFixed(1)}`
            pen = true
            runs.at(-1)!.push([i, under])
          })
          return (
            <g key={k}>
              {plot.kind === "area" ? runs.filter((r) => r.length > 1).map((r, q) => <path key={q} fill={hue(k)} opacity={stacked ? 0.28 : 0.12} d={`${r.map(([i, v], z) => `${z ? "L" : "M"}${left + spot(i)} ${to(v)}`).join("")}${stacked && k ? r.toReversed().map(([i]) => `L${left + spot(i)} ${to(below(i))}`).join("") : `L${left + spot(r.at(-1)![0])} ${base}L${left + spot(r[0][0])} ${base}`}Z`} />) : null}
              <path d={d} fill="none" stroke={hue(k)} strokeWidth="2" strokeLinejoin="round" strokeLinecap="round" />
              {s.values.map((v, i) => (v !== null && (i === on || n <= 12 || (s.values[i - 1] == null && s.values[i + 1] == null)) ? <circle key={i} cx={left + spot(i)} cy={to(v + below(i))} r={i === on ? 5 : 4} fill={hue(k)} stroke="var(--surface)" strokeWidth="2" /> : null))}
            </g>
          )
        })}
        {bars && (first < 0 || lying) ? (lying ? <line x1={base} x2={base} y1={head} y2={head + h} stroke="var(--line-strong)" /> : <line x1={left} x2={left + w} y1={base} y2={base} stroke="var(--line-strong)" />) : null}
        {tips ? shown[0].values.map((v, i) => (v === null ? null : lying ? <text key={i} x={to(v) + (v < 0 ? -6 : 6)} y={head + spot(i) + 4} textAnchor={v < 0 ? "end" : "start"} className="num fill-fg-2">{short(v)}</text>
          : <text key={i} x={left + spot(i)} y={to(v) + (v < 0 ? 14 : -5)} textAnchor="middle" className="num fill-fg-2">{short(v)}</text>)) : null}
        {plot.xTitle ? <text x={left + w / 2} y={height - 2} textAnchor="middle" className="fill-fg-3">{plot.xTitle}</text> : null}
      </svg>
      {on !== null ? <Note room={width} title={plot.labels[on]} x={lying ? left + w / 2 : left + spot(on)} y={lying ? head + spot(on) + band / 2 : head}
        rows={shown.map((s, k) => ({ color: hue(k), value: s.values[on] === null ? "No value" : figure(s.values[on]!), name: s.name }))} /> : null}
    </div>
  )
}

function Scatter({ plot, width, tall }: { plot: Plot; width: number; tall: boolean }) {
  const [on, setOn] = useState<{ s: number; i: number } | null>(null), shown = plot.points.slice(0, HUES), all = shown.flat()
  const span = (k: "x" | "y") => { const v = all.map((p) => p[k]), lo = Math.min(...v), hi = Math.max(...v); return ticks(lo > 0 && lo < (hi - lo) ? 0 : lo, hi, k === "x" ? Math.max(2, Math.min(6, Math.floor(width / 100))) : 4) }
  const xs = span("x"), ys = span("y"), left = Math.max(...ys.map((m) => wide(short(m)))) + 10, head = 10, foot = 22 + (plot.xTitle ? 18 : 0), height = tall ? 440 : 280, w = width - left - 14, h = height - head - foot
  const px = (v: number) => left + ((v - xs[0]) / (xs.at(-1)! - xs[0])) * w, py = (v: number) => head + h - ((v - ys[0]) / (ys.at(-1)! - ys[0])) * h
  const near = (e: PointerEvent<SVGSVGElement>) => {
    const r = e.currentTarget.getBoundingClientRect(), x = e.clientX - r.left, y = e.clientY - r.top
    let best: { s: number; i: number } | null = null, far = 40 * 40
    shown.forEach((list, s) => list.forEach((p, i) => { const d = (px(p.x) - x) ** 2 + (py(p.y) - y) ** 2; if (d < far) { far = d; best = { s, i } } }))
    setOn(best)
  }
  const p = on ? shown[on.s][on.i] : null
  return (
    <div className="relative">
      <svg width={width} height={height} role="img" aria-label={`${plot.title || "Scatter"} chart, ${all.length} points; the table has all of them.`} onPointerMove={near} onPointerLeave={() => setOn(null)} className="block text-xs">
        {ys.map((m) => <g key={m}><line x1={left} x2={left + w} y1={py(m)} y2={py(m)} stroke="var(--line)" /><text x={left - 8} y={py(m) + 4} textAnchor="end" className="num fill-fg-3">{short(m)}</text></g>)}
        {xs.map((m) => <text key={m} x={px(m)} y={head + h + 16} textAnchor="middle" className="num fill-fg-3">{short(m)}</text>)}
        {shown.map((list, s) => list.map((q, i) => <circle key={`${s}.${i}`} cx={px(q.x)} cy={py(q.y)} r={on?.s === s && on.i === i ? 6 : 4.5} fill={hue(s)} stroke="var(--surface)" strokeWidth={all.length > 300 ? 0.5 : 1.5} />))}
        {plot.xTitle ? <text x={left + w / 2} y={height - 2} textAnchor="middle" className="fill-fg-3">{plot.xTitle}</text> : null}
      </svg>
      {p && on ? <Note room={width} x={px(p.x)} y={py(p.y) - 12} title={[plot.series.length > 1 ? plot.series[on.s].name : "", p.name].filter(Boolean).join(", ")} rows={[{ value: figure(p.x), name: plot.xTitle || "x" }, { value: figure(p.y), name: plot.yTitle || "y" }]} /> : null}
    </div>
  )
}

function Pie({ plot, width }: { plot: Plot; width: number }) {
  const parts = slices(plot), [on, setOn] = useState<number | null>(null), side = Math.min(200, width), r = side / 2, hole = r * 0.6, now = on === null ? null : parts[on]
  const turns = parts.map((_, i) => parts.slice(0, i).reduce((n, p) => n + p.share, 0) * Math.PI * 2 - Math.PI / 2)
  return (
    <div className="flex flex-wrap items-center justify-center gap-x-8 gap-y-4">
      <div className="relative shrink-0" style={{ width: side, height: side }}>
        <svg width={side} height={side} role="img" aria-label={`${plot.title || "Shares"}: ${parts.map((p) => `${p.name} ${Math.round(p.share * 100)}%`).join(", ")}`} onPointerLeave={() => setOn(null)}>
          {parts.map((p, i) => {
            const a = turns[i], b = a + p.share * Math.PI * 2, at = (q: number, t: number) => `${r + q * Math.cos(t)} ${r + q * Math.sin(t)}`, big = b - a > Math.PI ? 1 : 0
            const d = parts.length === 1 ? `M${r} 1A${r - 1} ${r - 1} 0 1 1 ${r - 0.01} 1ZM${r} ${r - hole}A${hole} ${hole} 0 1 0 ${r + 0.01} ${r - hole}Z` : `M${at(r - 1, a)}A${r - 1} ${r - 1} 0 ${big} 1 ${at(r - 1, b)}L${at(hole, b)}A${hole} ${hole} 0 ${big} 0 ${at(hole, a)}Z`
            return <path key={i} d={d} fillRule="evenodd" fill={hue(i)} stroke="var(--surface)" strokeWidth="2" opacity={on === null || on === i ? 1 : 0.45} onPointerEnter={() => setOn(i)} />
          })}
        </svg>
        {now ? <p className="pointer-events-none absolute inset-0 grid place-content-center text-center"><span className="num text-xl font-semibold">{Math.round(now.share * 1000) / 10}%</span><span className="num text-xs text-fg-3">{figure(now.value)}</span></p> : null}
      </div>
      <ul className="grid max-w-full min-w-40 gap-1 text-sm">
        {parts.map((p, i) => (
          <li key={i} onPointerEnter={() => setOn(i)} onPointerLeave={() => setOn(null)} className={cn("flex items-center gap-2 rounded-sm px-1.5 py-0.5", on === i && "bg-raised")}>
            <i aria-hidden="true" className="size-2.5 shrink-0 rounded-xs" style={{ background: hue(i) }} /><span className="min-w-0 flex-1 text-fg-2 [overflow-wrap:anywhere]">{p.name}</span><span className="num pl-4 font-medium">{figure(p.value)}</span><span className="num w-11 text-right text-fg-3">{Math.round(p.share * 100)}%</span>
          </li>
        ))}
      </ul>
    </div>
  )
}

function Table({ plot }: { plot: Plot }) {
  const cell = (v: ReactNode, i: number) => <td key={i} data-align="right">{v}</td>
  return (
    <div className="md-table max-h-96 overflow-auto">
      <table>
        {plot.kind === "scatter" ? (
          <>
            <thead><tr><th>Series</th><th data-align="right">{plot.xTitle || "x"}</th><th data-align="right">{plot.yTitle || "y"}</th></tr></thead>
            <tbody>{plot.points.flatMap((list, s) => list.map((p, i) => <tr key={`${s}.${i}`}><td>{p.name || plot.series[s].name}</td>{[p.x, p.y].map(figure).map(cell)}</tr>))}</tbody>
          </>
        ) : (
          <>
            <thead><tr><th>{plot.xTitle || "Name"}</th>{plot.series.map((s, i) => <th key={i} data-align="right">{s.name}</th>)}</tr></thead>
            <tbody>{plot.labels.map((l, i) => <tr key={i}><td>{l}</td>{plot.series.map((s) => (s.values[i] === null ? "–" : figure(s.values[i]!))).map(cell)}</tr>)}</tbody>
          </>
        )}
      </table>
    </div>
  )
}

export default function PlotView({ source, table, full, onFail }: { source: string; table: boolean; full: boolean; onFail(why: string): void }) {
  const [box, width] = useWidth(), id = useId()
  const read = useMemo(() => { try { return { plots: readPlot(source), why: "" } } catch (e) { return { plots: [], why: (e as Error).message } } }, [source])
  useEffect(() => { if (read.why) onFail(read.why) }, [read]) // oxlint-disable-line react-hooks/exhaustive-deps
  return (
    <div className={cn("px-4 pt-3.5 pb-4", full && "flex min-h-0 flex-1 flex-col justify-center overflow-auto md:px-16")}>
      <div ref={box} className="grid gap-6">
        {width ? read.plots.map((p, i) => (
          <figure key={i} aria-labelledby={p.title ? `${id}${i}` : undefined} className="min-w-0">
            {p.title ? <figcaption id={`${id}${i}`} className="mb-2 text-base font-medium">{p.title}</figcaption> : null}
            {!table && p.yTitle && p.kind !== "pie" ? <p className="mb-1 text-xs text-fg-3">{p.yTitle}</p> : null}
            {table ? <Table plot={p} /> : p.kind === "pie" ? <Pie plot={p} width={width} /> : p.kind === "scatter" ? <Scatter plot={p} width={width} tall={full} /> : <Cartesian plot={p} width={width} tall={full} />}
            {!table && p.kind !== "pie" && p.series.length > 1 ? <Legend names={p.series.slice(0, HUES).map((s) => s.name)} line={p.kind === "line"} more={p.series.length - Math.min(HUES, p.series.length)} /> : null}
          </figure>
        )) : null}
      </div>
    </div>
  )
}
