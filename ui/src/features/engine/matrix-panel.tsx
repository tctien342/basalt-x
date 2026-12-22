/** Where every routed expert is: a canvas cell each, layers as rows. Read every 2 s while the panel is on screen. */
import { useEffect, useLayoutEffect, useMemo, useRef, useState, type KeyboardEvent, type PointerEvent } from "react"
import { cn } from "cn"

import { api, ApiError } from "@/api/client"
import { Button } from "@/components/ui/button"
import { Empty, ErrorNote, Panel, Skeleton } from "@/components/ui/panel"
import { Segmented } from "@/components/ui/segmented"
import { int, percent } from "@/lib/format"
import { useTheme } from "@/lib/theme"
import { useMediaQuery } from "@/lib/useMediaQuery"
import { usePoll } from "@/lib/usePoll"
import { message } from "./copy"
import { columns, decode, describe, moved, PLACES, summary, tally, type Matrix } from "./matrix"

const ROW = 8, BAR = 48, FLASH_MS = 500
const NONE_MOVED = new Set<number>()

export function ExpertMatrix() {
  const box = useRef<HTMLDivElement>(null)
  const [seen, setSeen] = useState(true)
  const gone = useRef(false)        // an older server is asked once a minute, not every 2 s
  useEffect(() => {
    if (typeof IntersectionObserver === "undefined" || !box.current) return
    const watch = new IntersectionObserver((entries) => setSeen(entries[entries.length - 1].isIntersecting))
    watch.observe(box.current)
    return () => watch.disconnect()
  }, [])
  const feed = usePoll("engine-experts", async () => {
    try {
      const r = await api.control.experts()
      gone.current = false
      return r
    } catch (e) {
      gone.current = e instanceof ApiError && e.status === 404
      throw e
    }
  }, { intervalMs: () => (gone.current ? 60_000 : 2000), active: seen })
  const missing = feed.error instanceof ApiError && feed.error.status === 404
  const matrix = useMemo(() => (feed.data ? decode(feed.data) : null), [feed.data])

  return (
    <div ref={box}>
      {missing ? (
        <Panel title="Experts"><Empty title="No picture of the experts">This engine server is an older one, or the model has no routed experts.</Empty></Panel>
      ) : matrix ? <Picture m={matrix} stale={feed.stale} /> : (
        <Panel title="Experts">
          {feed.error || feed.data ? (
            <ErrorNote action={<Button size="sm" onClick={feed.refresh}>Retry</Button>}>The experts could not be read{feed.error ? `: ${message(feed.error)}` : ": the answer does not fit its own shape."}</ErrorNote>
          ) : <Skeleton className="h-96" />}
        </Panel>
      )}
    </div>
  )
}

function Picture({ m, stale }: { m: Matrix; stale: boolean }) {
  const [look, setLook] = useState<"place" | "use">("use"), [order, setOrder] = useState<"number" | "place">("number")
  const [only, setOnly] = useState<number | null>(null), [at, setAt] = useState<{ layer: number; expert: number } | null>(null)
  const cols = useMemo(() => columns(m, order === "place"), [m, order])
  const totals = useMemo(() => tally(m), [m])
  const scroller = useRef<HTMLDivElement>(null), cells = useRef<HTMLCanvasElement>(null), bars = useRef<HTMLCanvasElement>(null)
  const [room, setRoom] = useState(1024)
  const { resolved: theme } = useTheme()

  useLayoutEffect(() => {
    const el = scroller.current
    if (!el) return
    const measure = () => { if (el.clientWidth) setRoom(el.clientWidth) }
    measure()
    if (typeof ResizeObserver === "undefined") return
    const watch = new ResizeObserver(measure)
    watch.observe(el)
    return () => watch.disconnect()
  }, [])
  // never narrower than a cell can be seen: a small screen scrolls the cells inside the panel
  const width = Math.max(room, m.experts * (room < 600 ? 3 : 2)), height = m.layers * ROW, cell = width / m.experts

  // experts that changed place light up for a moment
  const still = useMediaQuery("(prefers-reduced-motion: reduce)")
  const before = useRef<Matrix | null>(null)
  const [flash, setFlash] = useState<{ of?: Matrix; cells: Set<number> }>({ cells: NONE_MOVED })
  const lit = flash.of === m ? flash.cells : NONE_MOVED
  useEffect(() => {
    const was = before.current
    before.current = m
    const changed = was && !still ? moved(was, m) : []
    if (!changed.length) return
    const on = setTimeout(() => setFlash({ of: m, cells: new Set(changed) })), off = setTimeout(() => setFlash({ cells: NONE_MOVED }), FLASH_MS)
    return () => { clearTimeout(on); clearTimeout(off) }
  }, [m, still])

  useLayoutEffect(() => {
    const css = getComputedStyle(document.documentElement), colour = (token: string) => css.getPropertyValue(token).trim()
    const tones: string[] = []
    for (const p of PLACES) tones[p.home] = colour(p.token)
    const dim = (home: number) => only !== null && only !== home

    const paint = (canvas: HTMLCanvasElement | null, w: number) => {
      const ctx = canvas?.getContext("2d")
      if (!canvas || !ctx) return null
      const dpr = window.devicePixelRatio || 1
      canvas.width = Math.round(w * dpr); canvas.height = Math.round(height * dpr)
      return { ctx, dpr }
    }
    const grid = paint(cells.current, width)
    if (grid) {
      const { ctx, dpr } = grid, light = colour("--fg"), h = Math.round((ROW - 1) * dpr), gap = cell * dpr >= 4 ? 1 : 0       // one rule for every column, or some get lines
      for (let l = 0; l < m.layers; l++) {
        const y = Math.round(l * ROW * dpr)
        for (let c = 0; c < m.experts; c++) {
          const i = l * m.experts + cols[l * m.experts + c], home = m.home[i]
          const x = Math.round(c * cell * dpr), w = Math.round((c + 1) * cell * dpr) - x
          ctx.fillStyle = lit.has(i) ? light : tones[home]
          ctx.globalAlpha = lit.has(i) ? 1 : dim(home) ? 0.08 : look === "use" ? 0.3 + (0.7 * m.heat[i]) / 255 : 1
          ctx.fillRect(x, y, w - gap, h)
        }
      }
    }
    const bar = paint(bars.current, BAR)
    if (bar) {
      const { ctx, dpr } = bar
      for (let l = 0; l < m.layers; l++) {
        const n = tally(m, l)
        let from = 0
        for (const p of PLACES) {
          const x = Math.round((from / m.experts) * BAR * dpr), to = Math.round(((from += n[p.home]) / m.experts) * BAR * dpr)
          ctx.fillStyle = tones[p.home]
          ctx.globalAlpha = dim(p.home) ? 0.12 : 1
          ctx.fillRect(x, Math.round(l * ROW * dpr), to - x, Math.round((ROW - 1) * dpr))
        }
      }
    }
  }, [m, cols, look, only, lit, width, height, cell, theme])

  const row = at ? cols.subarray(at.layer * m.experts, (at.layer + 1) * m.experts) : null
  const column = at && row ? row.indexOf(at.expert) : -1
  const pick = (layer: number, c: number) => setAt({ layer, expert: cols[layer * m.experts + c] })
  const point = (e: PointerEvent<HTMLDivElement>) => {
    const r = e.currentTarget.getBoundingClientRect()
    const c = Math.floor((e.clientX - r.left) / cell), layer = Math.floor((e.clientY - r.top) / ROW)
    if (c >= 0 && c < m.experts && layer >= 0 && layer < m.layers) pick(layer, c)
  }
  const key = (e: KeyboardEvent) => {
    const step: Record<string, [number, number]> = { ArrowLeft: [0, -1], ArrowRight: [0, 1], ArrowUp: [-1, 0], ArrowDown: [1, 0], Home: [0, -m.experts], End: [0, m.experts] }
    if (!step[e.key]) return
    e.preventDefault()
    const [down, along] = step[e.key]
    const layer = at ? Math.min(m.layers - 1, Math.max(0, at.layer + down)) : 0
    const c = at ? Math.min(m.experts - 1, Math.max(0, column + along)) : 0
    pick(layer, c)
    const el = scroller.current, x = c * cell
    if (el && (x < el.scrollLeft || x > el.scrollLeft + el.clientWidth - cell)) el.scrollLeft = x - el.clientWidth / 2
  }

  return (
    <Panel title="Experts" note={`Where each of ${int(m.home.length)} experts is${stale ? " (last reading)" : ""}`}
      actions={<div className="flex flex-wrap justify-end gap-1.5">
        <Segmented<"place" | "use"> label="Colour shows" value={look} onChange={setLook} options={[{ value: "place", label: "Place" }, { value: "use", label: "Place + use" }]} />
        <Segmented<"number" | "place"> label="Columns" value={order} onChange={setOrder} options={[{ value: "number", label: "By number" }, { value: "place", label: "By place" }]} />
      </div>}>
      <div role="group" aria-label="Places; press one to show it alone" className="mb-3 flex flex-wrap gap-x-2 gap-y-1">
        {PLACES.filter((p) => totals[p.home] || only === p.home).map((p) => (
          <button key={p.home} type="button" aria-pressed={only === p.home} onClick={() => setOnly(only === p.home ? null : p.home)}
            className={cn("flex min-h-7 items-center gap-1.5 rounded-md px-2 text-sm hover:bg-raised", only === p.home && "bg-raised shadow-[0_0_0_1px_var(--line-strong)]")}>
            <i aria-hidden="true" className="size-2.5 shrink-0 rounded-xs" style={{ background: `var(${p.token})` }} />
            {p.label}
            <span className="num font-medium">{int(totals[p.home])}</span>
            <span className="num text-fg-3">{percent(totals[p.home], m.home.length)}</span>
          </button>
        ))}
      </div>
      <div className="flex gap-2">
        <div aria-hidden="true" className="relative w-5 shrink-0 text-right text-xs text-fg-3" style={{ height }}>
          {Array.from({ length: Math.ceil(m.layers / 4) }, (_, i) => <span key={i} className="num absolute right-0 -translate-y-1" style={{ top: i * 4 * ROW }}>{i * 4}</span>)}
        </div>
        <div ref={scroller} className="min-w-0 flex-1 overflow-x-auto">
          <div tabIndex={0} role="application" aria-label={`Expert matrix, ${m.layers} layers by ${m.experts} experts. Arrow keys move between experts.`}
            className="relative -outline-offset-2" style={{ width, height }} onKeyDown={key} onPointerMove={point} onPointerDown={point}
            onPointerLeave={(e) => { if (e.pointerType === "mouse" && document.activeElement !== e.currentTarget) setAt(null) }}>
            <canvas ref={cells} aria-hidden="true" className="block" style={{ width, height }} />
            {at && column >= 0 ? <i aria-hidden="true" className="pointer-events-none absolute border border-fg" style={{ left: column * cell - 2, top: at.layer * ROW - 2, width: Math.max(cell, 2) + 4, height: ROW + 3 }} /> : null}
          </div>
        </div>
        <canvas ref={bars} role="img" aria-label="Share of each place, layer by layer" className="block shrink-0 max-sm:w-8!" style={{ width: BAR, height }} />
      </div>
      <p role="status" className="num mt-2 min-h-10 text-sm text-fg-2 sm:min-h-5">{at ? describe(m, at.layer, at.expert) : "Point at a cell, or focus the picture and use the arrow keys. Rows are layers."}</p>
      <p className="sr-only">{summary(m)}</p>
    </Panel>
  )
}
