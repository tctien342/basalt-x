/** One real window as a time line: a line for each lane and each of its steps, and a playhead that runs through it, slowed down. */
import { useEffect, useLayoutEffect, useMemo, useRef, useState, type KeyboardEvent, type PointerEvent } from "react"
import { IconChevronLeft, IconChevronRight, IconPlayerPauseFilled, IconPlayerPlayFilled } from "@tabler/icons-react"
import { cn } from "cn"

import type { ProfileResult, ProfileSample } from "@/api/types"
import { run, stop } from "@/components/motion/clock"
import { Button, IconButton } from "@/components/ui/button"
import { Panel } from "@/components/ui/panel"
import { Segmented } from "@/components/ui/segmented"
import { fixed, int } from "@/lib/format"
import { useTheme } from "@/lib/theme"
import { useMediaQuery } from "@/lib/useMediaQuery"
import { useVisibility } from "@/lib/useVisibility"
import { advance, CROSS_MS, kindWord, laneName, laneToken, layerAt, layerStarts, rowsOf, spanAt, spanNear, stageWords, stepLayer, ticks, toMs, toX, viewAt, viewsOf, waits, type Row, type Span } from "./profile-data"
import { paintAll, paintNow, tones, type Tones } from "./profile-draw"

/** Waiting, wherever it is shown: striped and without a hue. */
export const STRIPES = "bg-[repeating-linear-gradient(135deg,var(--fg-3)_0_1.5px,color-mix(in_oklab,var(--fg-3)_30%,transparent)_1.5px_4px)]"
/** How often the words follow the playhead: a reader cannot follow every step. */
const WORDS_MS = 200
const ZOOMS = [{ value: "0", label: "Window" }, { value: "8", label: "8 layers" }, { value: "2", label: "2 layers" }] as const
type Zoom = (typeof ZOOMS)[number]["value"]

/** `jump`: go to this layer; a new object each time it is asked for. */
export function Timeline({ result, sample, jump }: { result: ProfileResult; sample: ProfileSample; jump: { layer: number } | null }) {
  const still = useMediaQuery("(prefers-reduced-motion: reduce)"), visible = useVisibility(), { resolved: theme } = useTheme()
  const [playing, setPlaying] = useState(!still), [seen, setSeen] = useState(true), [zoom, setZoom] = useState<Zoom>("0")
  const [size, setSize] = useState({ width: 800, dpr: 1 }), [now, setNow] = useState(0), [at, setAt] = useState<{ row: number; span: Span; keys?: boolean } | null>(null)
  const plot = useRef<HTMLDivElement>(null), canvas = useRef<HTMLCanvasElement>(null), marks = useRef(new Map<string, HTMLElement>())
  const clock = useRef(0), said = useRef({ at: 0, view: 0 }), picture = useRef<HTMLCanvasElement | null>(null), look = useRef<Tones | null>(null), pressed = useRef(false)

  const { rows, height } = useMemo(() => rowsOf(sample, result.lanes), [sample, result.lanes]), layers = useMemo(() => layerStarts(sample), [sample])
  const views = useMemo(() => viewsOf(sample.ms, layers, Number(zoom)), [sample.ms, layers, zoom]), view = views[viewAt(views, now)], { width, dpr } = size
  // all layer lines would be a grid of their own where 48 of them share the width
  const lines = useMemo(() => layers.starts.filter((s, i) => (zoom === "0" ? i % 8 === 0 : true) && s.from >= view[0] && s.from < view[1]), [layers, view, zoom])

  useLayoutEffect(() => {
    const el = plot.current
    if (!el) return
    const measure = () => setSize((was) => { const next = { width: el.clientWidth || was.width, dpr: window.devicePixelRatio || 1 }; return next.width === was.width && next.dpr === was.dpr ? was : next })
    measure()
    if (typeof ResizeObserver === "undefined") return
    const watch = new ResizeObserver(measure)
    watch.observe(el)
    return () => watch.disconnect()
  }, [])
  useEffect(() => {
    if (typeof IntersectionObserver === "undefined" || !plot.current) return
    const watch = new IntersectionObserver((e) => setSeen(e[e.length - 1].isIntersecting))
    watch.observe(plot.current)
    return () => watch.disconnect()
  }, [])

  /** The playhead and the lamps at `clock`, without React: this runs in every frame. */
  const draw = () => {
    const t = clock.current, ctx = canvas.current?.getContext("2d")
    for (const r of rows) marks.current.get(r.key)?.toggleAttribute("data-lit", !!spanAt(r.spans, t))
    if (!ctx || !picture.current || !look.current) return
    ctx.setTransform(dpr, 0, 0, dpr, 0, 0)
    paintNow(ctx, picture.current, rows, view, t, playing, width, height, look.current, dpr)
  }
  const latest = useRef(draw)
  useLayoutEffect(() => { latest.current = draw })

  useLayoutEffect(() => {
    const el = canvas.current, still = (picture.current ??= document.createElement("canvas")), ctx = still.getContext("2d")
    if (!el || !ctx) return
    for (const c of [el, still]) { c.width = Math.round(width * dpr); c.height = Math.round(height * dpr) }
    look.current = tones(rows)
    ctx.setTransform(dpr, 0, 0, dpr, 0, 0)
    paintAll(ctx, rows, view, lines.map((l) => l.from), width, height, look.current, dpr)
  }, [rows, view, lines, width, height, dpr, theme])
  useLayoutEffect(() => latest.current())   // whatever changed, the picture shows it

  const go = (t: number) => { clock.current = Math.min(sample.ms - 1e-6, Math.max(0, t)); setNow(clock.current) }
  useEffect(() => {
    if (!playing || !seen || !visible) return
    const key = {}
    let last = 0
    said.current.at = 0
    run(key, (time) => {
      const t = (clock.current = advance(clock.current, last ? time - last : 0, view, sample.ms))
      last = time
      latest.current()
      if (time - said.current.at > WORDS_MS || views[viewAt(views, t)] !== view) { said.current.at = time; setNow(t) }
      return true
    })
    return () => stop(key)
  }, [playing, seen, visible, view, views, sample.ms])

  useEffect(() => {
    const start = jump && layers.starts.find((s) => s.layer === jump.layer)
    if (!start) return
    setPlaying(false); setAt(null)
    setZoom((z) => (z === "0" ? "8" : z))
    clock.current = start.from; setNow(start.from)
    plot.current?.scrollIntoView?.({ block: "center", behavior: still ? "auto" : "smooth" })
    // eslint-disable-next-line react-hooks/exhaustive-deps -- only when it is asked for
  }, [jump])

  const under = (e: PointerEvent<HTMLDivElement>) => {
    const box = e.currentTarget.getBoundingClientRect(), t = toMs(view, width, e.clientX - box.left), y = e.clientY - box.top
    const row = rows.findIndex((r) => y >= r.y - 3 && y < r.y + r.h + 3), span = row < 0 ? undefined : spanNear(rows[row].spans, t, toMs(view, width, 4) - view[0])
    return { t, at: span ? { row, span } : null }
  }
  const point = (e: PointerEvent<HTMLDivElement>) => {
    const found = under(e)
    // it stays in this view while it is dragged: the next one would run away under the finger
    if (pressed.current) go(Math.min(found.t, view[1] - 1e-6))
    setAt((was) => (was?.span === found.at?.span && was?.row === found.at?.row ? was : found.at))
  }
  const press = (e: PointerEvent<HTMLDivElement>) => {
    if (e.button) return
    pressed.current = true
    e.currentTarget.setPointerCapture?.(e.pointerId)
    setPlaying(false)
    point(e)
  }
  const pick = (row: number, span: Span | undefined) => { if (span) { setPlaying(false); go(span.from); setAt({ row, span, keys: true }) } }
  const layerStep = (by: 1 | -1) => { setPlaying(false); setAt(null); go(stepLayer(layers, clock.current, by)) }
  const key = (e: KeyboardEvent) => {
    const row = at?.row ?? 0, spans = rows[row]?.spans ?? [], i = at ? spans.indexOf(at.span) : -1
    const next = (by: number) => { let r = row + by; while (rows[r] && !rows[r].spans.length) r += by; if (rows[r]) pick(r, spanNear(rows[r].spans, clock.current, Infinity)) }
    const moves: Record<string, () => void> = {
      " ": () => setPlaying(!playing), Escape: () => setAt(null),
      ArrowRight: () => pick(row, i < 0 ? spanNear(spans, clock.current, Infinity) : spans[i + 1]), ArrowLeft: () => pick(row, i < 0 ? spanNear(spans, clock.current, Infinity) : spans[i - 1]),
      ArrowDown: () => next(1), ArrowUp: () => next(-1), PageDown: () => layerStep(1), PageUp: () => layerStep(-1), Home: () => pick(row, spans[0]), End: () => pick(row, spans.at(-1)),
    }
    if (!moves[e.key]) return
    e.preventDefault()
    moves[e.key]()
  }

  const layer = layerAt(layers, now), kind = (l: number) => kindWord(result.layers[l]?.kind), hit = at && at.span.to > view[0] && at.span.from < view[1] ? at : null
  const words = (s: Span) => `${stageWords(s.stage).name}, ${s.layer < 0 ? "no layer" : `layer ${s.layer}${kind(s.layer) ? ` (${kind(s.layer)})` : ""}`}, ${fixed(s.to - s.from, 2)} ms, from ${fixed(s.from, 2)} to ${fixed(s.to, 2)} ms`
  return (
    <Panel title="One window, moving" note={`One real window: ${int(sample.rows)} ${sample.rows === 1 ? "row" : "rows"} in, ${int(sample.tokens)} ${sample.tokens === 1 ? "token" : "tokens"} out, ${fixed(sample.ms, 1)} ms`}
      actions={<Segmented<Zoom> label="How much of the window is shown" value={zoom} onChange={(z) => { setZoom(z); setAt(null) }} options={ZOOMS} />}>
      <div className="mb-3 flex flex-wrap items-center gap-x-3 gap-y-2">
        <Button size="sm" className="w-20" onClick={() => setPlaying(!playing)}>{playing ? <IconPlayerPauseFilled /> : <IconPlayerPlayFilled />}{playing ? "Pause" : "Play"}</Button>
        <span className="flex"><IconButton size="sm" label="Layer before" onClick={() => layerStep(-1)}><IconChevronLeft /></IconButton><IconButton size="sm" label="Next layer" onClick={() => layerStep(1)}><IconChevronRight /></IconButton></span>
        <p className="num text-sm text-fg-2"><span className="inline-block w-24">{fixed(now, 2)} ms</span>{layer < 0 ? "Outside the layers" : `Layer ${layer}${kind(layer) ? `, ${kind(layer)}` : ""}`}</p>
        <p className="num ml-auto text-sm text-fg-3 max-sm:hidden">{int(CROSS_MS / (view[1] - view[0]))} times slower than real time</p>
      </div>
      <div className="flex">
        <div aria-hidden="true" className="relative mt-5 w-28 shrink-0 text-xs sm:w-34" style={{ height }}>
          {rows.map((r) => <Label key={r.key} row={r} name={r.stage === null ? laneName(r.lane, result.lanes) : stageWords(r.stage).short} mark={(el) => { if (el) marks.current.set(r.key, el); else marks.current.delete(r.key) }} />)}
        </div>
        <div className="min-w-0 flex-1">
          <div aria-hidden="true" className="num relative h-5 overflow-hidden text-xs text-fg-3">
            {lines.map((l) => { const x = toX(view, width, l.from); return x < width - 22 ? <span key={l.layer} className="absolute" style={{ left: x }}>L{l.layer}</span> : null })}
          </div>
          <div ref={plot} tabIndex={0} role="application" aria-label={`Timeline of one window, ${fixed(sample.ms, 1)} ms. Space plays, left and right go from step to step, up and down from line to line, Page Down to the next layer.`}
            className="relative cursor-ew-resize touch-pan-y select-none" style={{ height }} onKeyDown={key} onPointerDown={press} onPointerMove={point}
            onPointerUp={() => { pressed.current = false }} onPointerCancel={() => { pressed.current = false }} onPointerLeave={() => { if (!pressed.current) setAt(null) }}>
            <canvas ref={canvas} aria-hidden="true" className="absolute inset-0 size-full" />
            {hit ? <Tip row={rows[hit.row]} height={height} left={Math.max(0, toX(view, width, hit.span.from))} right={Math.min(width, toX(view, width, hit.span.to))} width={width} span={hit.span} kind={kind(hit.span.layer)} /> : null}
          </div>
          <div aria-hidden="true" className="num relative h-5 overflow-hidden text-xs text-fg-3">
            {ticks(view, width).map((t) => { const x = toX(view, width, t); return x < width - 36 ? <span key={t} className="absolute top-0.5" style={{ left: x }}>{+t.toFixed(2)} ms</span> : null })}
          </div>
        </div>
      </div>
      <dl className="mt-3 grid grid-cols-2 gap-x-6 gap-y-2 border-t border-line pt-3 sm:grid-cols-4">
        {rows.filter((r) => r.stage === null).map((r) => {
          const s = spanAt(r.spans, now), wait = !!s && waits(s.stage)
          return (
            <div key={r.key} className="min-w-0 text-sm">
              <dt className="flex items-center gap-2 text-fg-3"><i aria-hidden="true" className={cn("size-2.5 shrink-0", wait && STRIPES, !s && "border border-line-strong")} style={s && !wait ? { background: `var(${laneToken(r.lane)})` } : undefined} />{laneName(r.lane, result.lanes)}</dt>
              <dd className={cn("truncate font-medium", !s ? "text-fg-3" : wait ? "text-fg-2" : "text-fg")}>{!s ? "Idle" : stageWords(s.stage).short}</dd>
            </div>
          )
        })}
      </dl>
      <p className="mt-3 text-sm text-pretty text-fg-3">A full bar is work, a thin striped one is waiting, an empty place is idle. Drag the line to any moment; point at a bar for its time.</p>
      <p role="status" className="sr-only">{hit?.keys ? words(hit.span) : ""}</p>
    </Panel>
  )
}

/** The name of a line with a lamp that is lit while it works, and goes out slowly so that the eye can follow. */
function Label({ row, name, mark }: { row: Row; name: string; mark(el: HTMLElement | null): void }) {
  const wait = row.stage !== null && waits(row.stage)
  return (
    <span className={cn("absolute inset-x-0 flex h-4 items-center gap-1.5 pr-2 leading-4", row.stage === null ? "text-sm font-medium text-fg" : "pl-2 text-fg-2")} style={{ top: row.y + row.h / 2 - 8 }}>
      <i ref={mark} className={cn("size-2 shrink-0 opacity-20 transition-opacity duration-500 data-lit:opacity-100 data-lit:duration-0", wait && STRIPES)} style={wait ? undefined : { background: `var(${laneToken(row.lane)})` }} />
      <span className="truncate">{name}</span>
    </span>
  )
}

/** An outline around a span, and its words above or below it. */
function Tip({ row, left, right, width, height, span, kind }: { row: Row; left: number; right: number; width: number; height: number; span: Span; kind: string }) {
  const middle = (left + right) / 2, below = row.y + row.h + 72 < height || row.y < 72
  return (
    <div aria-hidden="true" className="pointer-events-none">
      <i className="absolute border border-fg" style={{ left: left - 2, top: row.y - 2, width: Math.max(3, right - left) + 4, height: row.h + 4 }} />
      <div data-tip className="num absolute z-10 w-max max-w-56 rounded-md border border-line-strong bg-surface px-2.5 py-1.5 text-xs shadow-float"
        style={{ ...(middle < width / 2 ? { left: Math.max(0, middle - 12) } : { right: Math.max(0, width - middle - 12) }), ...(below ? { top: row.y + row.h + 8 } : { bottom: height - row.y + 8 }) }}>
        <p className="font-medium">{stageWords(span.stage).name}</p>
        <p>{fixed(span.to - span.from, 2)} ms{span.layer < 0 ? "" : ` · layer ${span.layer}${kind ? `, ${kind}` : ""}`}</p>
        <p className="text-fg-3">{fixed(span.from, 2)} to {fixed(span.to, 2)} ms</p>
      </div>
    </div>
  )
}
