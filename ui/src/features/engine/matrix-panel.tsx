/** Where the routed experts are: one wide grid for the whole model, and a layer enlarged. Read every 2 s while the panel is on screen. */
import { useEffect, useLayoutEffect, useMemo, useRef, useState, type CSSProperties, type KeyboardEvent, type MouseEvent, type PointerEvent, type ReactNode } from "react"
import { cn } from "cn"

import { api, ApiError } from "@/api/client"
import { Button } from "@/components/ui/button"
import { Empty, ErrorNote, Panel, Skeleton } from "@/components/ui/panel"
import { Segmented } from "@/components/ui/segmented"
import { int, percent } from "@/lib/format"
import { useTheme } from "@/lib/theme"
import { useMediaQuery } from "@/lib/useMediaQuery"
import { usePoll } from "@/lib/usePoll"
import { AsOf } from "./as-of"
import { message } from "./copy"
import { cellsOf, cornersOf, decode, describe, describeLayer, hit, layerGrid, layerOf, layerSquares, modelGrid, modelSquares, squaresWith, moved, numbered, PLACES, square, summary, swept, tally, tokenOf, type Matrix } from "./matrix"
import { colours, paint } from "./matrix-draw"

// a new reading is drawn from left to right; a square with experts that moved glows like an ember as the line passes, and cools down. Both end before the next reading.
// The light goes by how many moved: while the engine works, half of all squares have one, and only a quarter of a square's experts is worth all of it
const SWEEP_MS = 1000, FADE_MS = 700, ALL_LIGHT = 1 / 4
const DARK = new Map<number, number>()

/** `main`: the number of the main card. */
export function ExpertMatrix({ main = 0 }: { main?: number }) {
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
      ) : matrix ? <Picture m={matrix} main={main} stale={feed.stale} /> : (
        <Panel title="Experts">
          {feed.error || feed.data ? (
            <ErrorNote action={<Button size="sm" onClick={feed.refresh}>Retry</Button>}>The experts could not be read{feed.error ? `: ${message(feed.error)}` : ": the answer does not fit its own shape."}</ErrorNote>
          ) : <Skeleton className="h-56" />}
        </Panel>
      )}
      {matrix ? <AsOf s={feed.data?.as_of_s} className="mt-2" /> : null}
    </div>
  )
}

function Picture({ m, main, stale }: { m: Matrix; main: number; stale: boolean }) {
  const [look, setLook] = useState<"place" | "use">("use"), [only, setOnly] = useState<number | null>(null)
  const [open, setOpen] = useState<number | null>(null), zoom = open !== null && open < m.layers ? open : null
  // what the pointer or the keys are at: a layer, in an enlarged one also an expert
  const [at, setAt] = useState<{ layer: number; expert?: number } | null>(null)
  const totals = useMemo(() => tally(m), [m]), words = useMemo(() => summary(m), [m])
  const frame = useRef<HTMLDivElement>(null), canvas = useRef<HTMLCanvasElement>(null), mark = useRef<HTMLElement>(null), line = useRef<HTMLElement>(null)
  const pointer = useRef("mouse"), byKey = useRef(false), image = useRef<ImageData | null>(null)
  const [room, setRoom] = useState({ width: 1024, screen: 900, dpr: 1 })
  const { resolved: theme } = useTheme()

  useLayoutEffect(() => {
    const el = frame.current
    if (!el) return
    const measure = () => setRoom((was) => {
      // less the padding the squares' back lies in
      const now = { width: el.clientWidth ? el.clientWidth - 8 : was.width, screen: window.innerHeight || was.screen, dpr: window.devicePixelRatio || 1 }
      return now.width === was.width && now.screen === was.screen && now.dpr === was.dpr ? was : now
    })
    measure()
    window.addEventListener("resize", measure)
    const watch = typeof ResizeObserver === "undefined" ? null : new ResizeObserver(measure)
    watch?.observe(el)
    return () => { window.removeEventListener("resize", measure); watch?.disconnect() }
  }, [])

  const whole = zoom === null
  const g = useMemo(() => (whole ? modelGrid(m.layers, m.experts, room.width, room.dpr) : layerGrid(m.experts, room.width, room.screen, room.dpr)), [whole, m.layers, m.experts, room])
  const cells = useMemo(() => (zoom === null ? modelSquares(m, g) : layerSquares(m, zoom)), [m, g, zoom])
  const css = (v: number) => v / room.dpr

  const still = useMediaQuery("(prefers-reduced-motion: reduce)")
  const reading = useRef(m), sweep = useRef<{ was: Matrix; since: number } | null>(null)
  const palette = useRef<ReturnType<typeof colours> & { theme: string; main: number }>(null)
  useLayoutEffect(() => {
    // only ever written whole from memory: a canvas kept on the processor takes that fastest
    const el = canvas.current, ctx = el?.getContext("2d", { willReadFrequently: true }), front = line.current
    if (!el || !ctx) return
    if (el.width !== g.width || el.height !== g.height) { el.width = g.width; el.height = g.height; image.current = null }
    const picture = (image.current ??= ctx.createImageData(g.width, g.height)), out = new Uint32Array(picture.data.buffer)
    if (palette.current?.theme !== theme || palette.current.main !== main) palette.current = { theme, main, ...colours(main) }
    const tones = palette.current
    const draw = (squares: typeof cells, lit: ReadonlyMap<number, number>) => {
      paint(out, g, squares, { use: look === "use", only, lit, ...tones, dark: theme === "dark" })
      ctx.putImageData(picture, 0, 0)
    }

    const last = reading.current
    if (last !== m) {
      const same = last.home.length === m.home.length && last.home.every((v, i) => v === m.home[i] && last.heat[i] === m.heat[i])
      sweep.current = still || same || last.home.length !== m.home.length ? null : { was: last, since: performance.now() }
      reading.current = m
    }
    const run = sweep.current
    if (!run || still) { draw(cells, DARK); return }

    const old = zoom === null ? modelSquares(run.was, g) : layerSquares(run.was, zoom), experts = moved(run.was, m)
    const changed = zoom === null ? squaresWith(m, g, experts) : new Map(experts.filter((e) => Math.floor(e / m.experts) === zoom).map((e) => [e, 1]))
    const enough = zoom === null ? Math.max(1, (m.experts / cellsOf(m.experts)) * ALL_LIGHT) : 1
    let next = 0
    const step = () => {
      const age = performance.now() - run.since, col = (age / SWEEP_MS) * g.cols
      if (age >= SWEEP_MS + FADE_MS) {
        sweep.current = null
        draw(cells, DARK)
        return
      }
      const lit = new Map<number, number>()
      for (const [at, count] of changed) {
        const left = 1 - (age - (((at - cells.first) % g.cols) / g.cols) * SWEEP_MS) / FADE_MS
        if (left > 0 && left <= 1) lit.set(at, 0.9 * Math.min(1, count / enough) * left * left)
      }
      draw(swept(old, cells, g.cols, col), lit)
      if (front) {
        front.style.opacity = age < SWEEP_MS ? "1" : "0"
        front.style.transform = `translateX(${(Math.min(1, age / SWEEP_MS) * g.width) / room.dpr}px)`
      }
      next = requestAnimationFrame(step)
    }
    step()
    return () => { cancelAnimationFrame(next); if (front) front.style.opacity = "0" }
  }, [m, g, cells, zoom, look, only, theme, main, still, room.dpr])

  // the outline and the tooltip: around a layer, or around an expert of the enlarged one
  const frameOf = (a: { x: number; y: number }, b: { x: number; y: number; w: number; h: number }) => ({ x: a.x, y: a.y, w: b.x + b.w - a.x, h: b.y + b.h - a.y })
  const spot = (slot: number) => square(g, slot % g.cols, Math.floor(slot / g.cols))
  const [from, to] = at && zoom === null ? cornersOf(g, at.layer) : []
  const here = from && to ? frameOf(square(g, from.col, from.row), square(g, to.col, to.row)) : at?.expert !== undefined && at.layer === zoom ? spot(at.expert) : null

  useEffect(() => {
    if (byKey.current) mark.current?.scrollIntoView?.({ block: "nearest", inline: "nearest" })
    byKey.current = false
  }, [at, g])

  const under = (e: MouseEvent<HTMLDivElement>) => {
    const r = e.currentTarget.getBoundingClientRect(), found = hit(g, (e.clientX - r.left) * room.dpr, (e.clientY - r.top) * room.dpr)
    if (!found) return null
    if (zoom === null) return layerOf(g, found) < m.layers ? { layer: layerOf(g, found) } : null
    const expert = found.row * g.cols + found.col
    return expert < m.experts ? { layer: zoom, expert } : null
  }
  const point = (e: PointerEvent<HTMLDivElement>) => {
    const found = under(e)
    if (found) setAt((was) => (was?.layer === found.layer && was.expert === found.expert ? was : found))
    else if (e.pointerType === "mouse") setAt(null)
  }
  const press = (e: MouseEvent<HTMLDivElement>) => {
    const found = under(e)
    if (!found) return
    if (zoom === null) setOpen(found.layer)
    else if (pointer.current === "mouse") setOpen(null)       // a finger reads a square instead; the button goes back
  }
  const key = (e: KeyboardEvent) => {
    if (e.key === "Escape") {
      if (zoom !== null) setOpen(null)
      else setAt(null)
      return
    }
    if (e.key === "Enter" || e.key === " ") {
      e.preventDefault()
      setOpen(zoom === null ? (at?.layer ?? 0) : null)
      return
    }
    const step: Record<string, [number, number]> = { ArrowLeft: [-1, 0], ArrowRight: [1, 0], ArrowUp: [0, -1], ArrowDown: [0, 1], PageUp: [-g.cols, 0], PageDown: [g.cols, 0] }
    if (!step[e.key]) return
    e.preventDefault()
    byKey.current = true
    const [dx, dy] = step[e.key]
    if (zoom === null) {
      const layer = at ? at.layer + (Math.sign(dx) || dy * layerOf(g, { col: 0, row: g.lineRows })) : 0
      if (layer >= 0 && layer < m.layers) setAt({ layer })
      return
    }
    if (at?.expert === undefined) return setAt({ layer: zoom, expert: 0 })
    // past an edge is the neighbouring layer
    let layer = zoom, x = (at.expert % g.cols) + dx, y = Math.floor(at.expert / g.cols) + dy
    if (x < 0) { if (layer > 0) { layer--; x = dx < -1 ? at.expert % g.cols : g.cols - 1 } else x = 0 }
    else if (x >= g.cols) { if (layer < m.layers - 1) { layer++; x = dx > 1 ? at.expert % g.cols : 0 } else x = g.cols - 1 }
    if (y < 0) { if (layer > 0) { layer--; y = g.rows - 1 } else y = 0 }
    else if (y >= g.rows) { if (layer < m.layers - 1) { layer++; y = 0 } else y = g.rows - 1 }
    setOpen(layer)
    setAt({ layer, expert: Math.min(m.experts - 1, y * g.cols + x) })
  }

  const index = at?.expert !== undefined ? at.layer * m.experts + at.expert : null
  const place = index !== null ? PLACES.find((p) => p.home === m.home[index]) : undefined, heat = index !== null ? m.heat[index] : 0
  const count = at && zoom === null ? tally(m, at.layer) : null
  const each = m.experts / cellsOf(m.experts), lines = g.rows / g.lineRows

  return (
    <Panel title="Experts" note={`Where each of ${int(m.home.length)} experts is${stale ? " (last reading)" : ""}`}
      actions={<Segmented<"place" | "use"> label="Colour shows" value={look} onChange={setLook} options={[{ value: "place", label: "Place" }, { value: "use", label: "Place + use" }]} />}>
      <div className="mb-2 flex flex-wrap items-center gap-x-3 gap-y-1">
        <div role="group" aria-label="Places; press one to show it alone" className="flex flex-wrap gap-x-2 gap-y-1">
          {PLACES.filter((p) => totals[p.home] || only === p.home).map((p) => (
            <button key={p.home} type="button" aria-pressed={only === p.home} onClick={() => setOnly(only === p.home ? null : p.home)}
              className={cn("flex min-h-7 items-center gap-1.5 rounded-md px-2 text-sm hover:bg-raised", only === p.home && "bg-raised shadow-[0_0_0_1px_var(--line-strong)]")}>
              <i aria-hidden="true" className="size-2.5 shrink-0" style={{ background: `var(${tokenOf(p, main)})` }} />
              {p.label}
              <span className="num font-medium">{int(totals[p.home])}</span>
              <span className="num text-fg-3">{percent(totals[p.home], m.home.length)}</span>
            </button>
          ))}
        </div>
        {zoom !== null ? <Button size="sm" className="ml-auto" onClick={() => setOpen(null)}>All layers</Button> : null}
      </div>
      <div ref={frame} className="overflow-auto p-1">
        <div tabIndex={0} role="application" aria-label={`Expert matrix, ${m.layers} layers of ${m.experts} experts. Arrow keys move, Enter enlarges a layer, Escape goes back.`}
          className={cn("relative mx-auto select-none", zoom === null && "cursor-zoom-in")} style={{ width: css(g.width), height: css(g.height) }}
          onKeyDown={key} onPointerMove={point} onPointerDown={(e) => { pointer.current = e.pointerType || "mouse"; point(e) }} onClick={press}
          onPointerLeave={(e) => { if (e.pointerType === "mouse") setAt(null) }}>
          {/* the squares' back stays put; only what lies over it is painted again */}
          {Array.from({ length: lines }, (_, line) => {
            const all = frameOf(square(g, 0, line * g.lineRows), square(g, g.cols - 1, (line + 1) * g.lineRows - 1))
            return <i key={line} aria-hidden="true" className="pointer-events-none absolute bg-fg/[0.035]" style={{ left: -3, top: css(all.y) - 3, width: css(all.w) + 6, height: css(all.h) + 6 }} />
          })}
          <canvas ref={canvas} aria-hidden="true" className="draw relative block" style={{ width: css(g.width), height: css(g.height) }} />
          <span aria-hidden="true" className="pointer-events-none absolute inset-0 overflow-hidden">
            <i ref={line} className="absolute -left-10 w-10 border-r border-fg/60 bg-linear-to-r from-transparent to-fg/15 opacity-0"
              style={{ top: css(square(g, 0, 0).y), height: css(square(g, 0, g.rows - 1).y + square(g, 0, g.rows - 1).h - square(g, 0, 0).y) }} />
          </span>
          {zoom !== null ? <LayerName layer={zoom} style={{ left: 0, top: 0 }} /> : numbered(m.layers).map((layer) => {
            const [first, last] = cornersOf(g, layer), a = square(g, first.col, first.row), b = square(g, last.col, last.row)
            return <LayerName key={layer} layer={layer} style={{ top: css(b.y + b.h) + 7, ...(layer === m.layers - 1 ? { right: css(g.width - b.x - b.w) } : { left: css(a.x) }) }} />
          })}
          {here ? (
            <>
              <i ref={mark} aria-hidden="true" className="pointer-events-none absolute border border-fg"
                style={{ left: css(here.x) - 2, top: css(here.y) - 2, width: css(here.w) + 4, height: css(here.h) + 4 }} />
              <Tip x={css(here.x)} y={css(here.y)} size={css(here.w)} width={css(g.width)} height={css(g.height)}>
                {count ? (
                  <>
                    <p className="font-medium">L{at!.layer}</p>
                    {PLACES.filter((p) => count[p.home]).map((p) => (
                      <p key={p.home} className="flex items-center gap-1.5"><i className="size-2 shrink-0" style={{ background: `var(${tokenOf(p, main)})` }} />{p.label}<span className="ml-auto pl-3">{int(count[p.home])}</span></p>
                    ))}
                  </>
                ) : (
                  <>
                    <p className="font-medium">L{at!.layer} · expert {at!.expert}</p>
                    <p className="flex items-center gap-1.5"><i className="size-2 shrink-0" style={{ background: `var(${place && tokenOf(place, main)})` }} />{place?.label}</p>
                    <p className="text-fg-3">{heat ? `Use level ${Math.max(1, Math.round((heat / 255) * 100))} of 100` : "Not used"}, last {int(m.window)} s</p>
                  </>
                )}
              </Tip>
            </>
          ) : null}
        </div>
      </div>
      <p className="mt-1.5 text-sm text-fg-3">{zoom !== null ? "Click the layer or press Escape to see all layers."
        : `One cell is ${Number.isInteger(each) ? "" : "about "}${Math.round(each)} expert${Math.round(each) === 1 ? "" : "s"}`}</p>
      <p role="status" className="sr-only">{!at ? "" : at.expert === undefined || zoom === null ? describeLayer(m, at.layer) : describe(m, at.layer, at.expert)}</p>
      <p className="sr-only">{words}</p>
    </Panel>
  )
}

const LayerName = ({ layer, style }: { layer: number; style: CSSProperties }) => (
  <span aria-hidden="true" className="num pointer-events-none absolute text-xs leading-none text-fg-3" style={style}>L{layer}</span>
)

/** Beside its square or layer, on the side with more room. The words are also said by the status line. */
function Tip({ x, y, size, width, height, children }: { x: number; y: number; size: number; width: number; height: number; children: ReactNode }) {
  return (
    <div aria-hidden="true" data-tip className="num pointer-events-none absolute z-10 w-max rounded-md border border-line-strong bg-surface px-2.5 py-1.5 text-xs shadow-float"
      style={{ ...(x < width / 2 ? { left: x + size + 8 } : { right: width - x + 8 }), top: Math.max(0, Math.min(y - 12, height - 64)) }}>
      {children}
    </div>
  )
}
