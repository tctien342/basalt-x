/** Where every routed expert is: a tile a layer, a small square each. Read every 2 s while the panel is on screen. */
import { useEffect, useLayoutEffect, useMemo, useRef, useState, type KeyboardEvent, type MouseEvent, type PointerEvent, type ReactNode } from "react"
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
import { columns, decode, describe, hit, moved, PLACES, spot, summary, tally, tiles, type Matrix } from "./matrix"
import { colours, paint } from "./matrix-draw"

const FLASH_MS = 500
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
  const [zoom, setZoom] = useState<number | null>(null)
  const cols = useMemo(() => columns(m, order === "place"), [m, order])
  const totals = useMemo(() => tally(m), [m]), words = useMemo(() => summary(m), [m])
  const frame = useRef<HTMLDivElement>(null), canvas = useRef<HTMLCanvasElement>(null), mark = useRef<HTMLElement>(null)
  const pointer = useRef("mouse"), byKey = useRef(false), image = useRef<ImageData | null>(null)
  const [room, setRoom] = useState({ width: 1024, screen: 900, dpr: 1 })
  const { resolved: theme } = useTheme()

  useLayoutEffect(() => {
    const el = frame.current
    if (!el) return
    const measure = () => setRoom((was) => {
      // less the padding the tiles' backs lie in
      const now = { width: el.clientWidth ? el.clientWidth - 8 : was.width, screen: window.innerHeight || was.screen, dpr: window.devicePixelRatio || 1 }
      return now.width === was.width && now.screen === was.screen && now.dpr === was.dpr ? was : now
    })
    measure()
    window.addEventListener("resize", measure)
    const watch = typeof ResizeObserver === "undefined" ? null : new ResizeObserver(measure)
    watch?.observe(el)
    return () => { window.removeEventListener("resize", measure); watch?.disconnect() }
  }, [])

  const layers = useMemo(() => (zoom === null || zoom >= m.layers ? Array.from({ length: m.layers }, (_, i) => i) : [zoom]), [m.layers, zoom])
  const t = useMemo(() => tiles(layers.length, m.experts, room.width, room.screen, room.dpr), [layers.length, m.experts, room])
  const css = (v: number) => v / room.dpr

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

  const palette = useRef<ReturnType<typeof colours> & { theme: string }>(null)
  useLayoutEffect(() => {
    // only ever written whole from memory: a canvas kept on the processor takes that fastest
    const el = canvas.current, ctx = el?.getContext("2d", { willReadFrequently: true })
    if (!el || !ctx) return
    if (el.width !== t.width || el.height !== t.height) { el.width = t.width; el.height = t.height; image.current = null }
    image.current ??= ctx.createImageData(t.width, t.height)
    if (palette.current?.theme !== theme) palette.current = { theme, ...colours() }
    paint(new Uint32Array(image.current.data.buffer), t.width, m, t, { layers, order: cols, use: look === "use", only, lit, ...palette.current, dark: theme === "dark" })
    ctx.putImageData(image.current, 0, 0)
  }, [m, t, layers, cols, look, only, lit, theme])

  // the square the tooltip and the outline are at
  const tile = at ? layers.indexOf(at.layer) : -1
  const slot = at && tile >= 0 ? cols.subarray(at.layer * m.experts, (at.layer + 1) * m.experts).indexOf(at.expert) : -1
  const here = slot >= 0 ? spot(t, tile, slot) : null
  const pick = (layer: number, s: number) => setAt({ layer, expert: cols[layer * m.experts + s] })

  useEffect(() => {
    if (byKey.current) mark.current?.scrollIntoView?.({ block: "nearest", inline: "nearest" })
    byKey.current = false
  }, [at, t])

  const under = (e: MouseEvent<HTMLDivElement>) => {
    const r = e.currentTarget.getBoundingClientRect()
    return hit(t, (e.clientX - r.left) * room.dpr, (e.clientY - r.top) * room.dpr, m.experts)
  }
  const point = (e: PointerEvent<HTMLDivElement>) => {
    const found = under(e)
    if (found && found.slot !== null) pick(layers[found.tile], found.slot)
    else if (e.pointerType === "mouse") setAt(null)
  }
  const press = (e: MouseEvent<HTMLDivElement>) => {
    const found = under(e)
    if (!found) return
    if (zoom === null) setZoom(layers[found.tile])
    else if (pointer.current === "mouse") setZoom(null)       // a finger reads a square instead; the button goes back
  }
  const key = (e: KeyboardEvent) => {
    if (e.key === "Escape") {
      if (zoom !== null) setZoom(null)
      else setAt(null)
      return
    }
    if (e.key === "Enter" || e.key === " ") {
      e.preventDefault()
      setZoom(zoom === null ? (at?.layer ?? 0) : null)
      return
    }
    const step: Record<string, [number, number]> = { ArrowLeft: [-1, 0], ArrowRight: [1, 0], ArrowUp: [0, -1], ArrowDown: [0, 1], PageUp: [-t.cols, 0], PageDown: [t.cols, 0] }
    if (!step[e.key]) return
    e.preventDefault()
    byKey.current = true
    const [dx, dy] = step[e.key]
    let layer = at?.layer ?? zoom ?? 0
    if (!at) return pick(layer, 0)
    const s = cols.subarray(layer * m.experts, (layer + 1) * m.experts).indexOf(at.expert)
    let x = (s % t.cols) + dx, y = Math.floor(s / t.cols) + dy
    // past an edge is the neighbouring tile; an enlarged layer has its neighbours in number order
    const across = zoom === null ? t.perRow : 1
    if (x < 0) { if (layer > 0) { layer--; x = dx < -1 ? s % t.cols : t.cols - 1 } else x = 0 }
    else if (x >= t.cols) { if (layer < m.layers - 1) { layer++; x = dx > 1 ? s % t.cols : 0 } else x = t.cols - 1 }
    if (y < 0) { if (layer >= across) { layer -= across; y = t.rows - 1 } else y = 0 }
    else if (y >= t.rows) { if (layer + across < m.layers) { layer += across; y = 0 } else y = t.rows - 1 }
    if (zoom !== null) setZoom(layer)
    pick(layer, Math.min(m.experts - 1, y * t.cols + x))
  }

  const place = at ? PLACES.find((p) => p.home === m.home[at.layer * m.experts + at.expert]) : undefined
  const heat = at ? m.heat[at.layer * m.experts + at.expert] : 0

  return (
    <Panel title="Experts" note={`Where each of ${int(m.home.length)} experts is${stale ? " (last reading)" : ""}`}
      actions={<div className="flex flex-wrap justify-end gap-1.5">
        <Segmented<"place" | "use"> label="Colour shows" value={look} onChange={setLook} options={[{ value: "place", label: "Place" }, { value: "use", label: "Place + use" }]} />
        <Segmented<"number" | "place"> label="Order in a layer" value={order} onChange={setOrder} options={[{ value: "number", label: "By number" }, { value: "place", label: "By place" }]} />
      </div>}>
      <div className="mb-2 flex flex-wrap items-center gap-x-3 gap-y-1">
        <div role="group" aria-label="Places; press one to show it alone" className="flex flex-wrap gap-x-2 gap-y-1">
          {PLACES.filter((p) => totals[p.home] || only === p.home).map((p) => (
            <button key={p.home} type="button" aria-pressed={only === p.home} onClick={() => setOnly(only === p.home ? null : p.home)}
              className={cn("flex min-h-7 items-center gap-1.5 rounded-md px-2 text-sm hover:bg-raised", only === p.home && "bg-raised shadow-[0_0_0_1px_var(--line-strong)]")}>
              <i aria-hidden="true" className="size-2.5 shrink-0" style={{ background: `var(${p.token})` }} />
              {p.label}
              <span className="num font-medium">{int(totals[p.home])}</span>
              <span className="num text-fg-3">{percent(totals[p.home], m.home.length)}</span>
            </button>
          ))}
        </div>
        {zoom !== null ? <Button size="sm" className="ml-auto" onClick={() => setZoom(null)}>All layers</Button> : null}
      </div>
      {/* a phone has two tiles a row, so they scroll inside the panel */}
      <div ref={frame} className={cn("overflow-auto p-1", room.width < 600 && zoom === null && "max-h-[70dvh]")}>
        <div tabIndex={0} role="application" aria-label={`Expert matrix, ${m.layers} layers of ${m.experts} experts. Arrow keys move between experts, Enter enlarges a layer, Escape goes back.`}
          className={cn("relative mx-auto select-none", zoom === null && "cursor-zoom-in")} style={{ width: css(t.width), height: css(t.height) }}
          onKeyDown={key} onPointerMove={point} onPointerDown={(e) => { pointer.current = e.pointerType || "mouse"; point(e) }} onClick={press}
          onPointerLeave={(e) => { if (e.pointerType === "mouse") setAt(null) }}>
          {/* the tiles' backs stay put; only the squares over them are painted again */}
          {layers.map((layer, i) => (
            <i key={layer} aria-hidden="true" className="pointer-events-none absolute bg-fg/[0.035]"
              style={{ left: css((i % t.perRow) * t.stepX) - 3, top: css(Math.floor(i / t.perRow) * t.stepY + t.label) - 3, width: css(t.tileW) + 6, height: css(t.tileH) + 6 }} />
          ))}
          <canvas ref={canvas} aria-hidden="true" className="relative block" style={{ width: css(t.width), height: css(t.height) }} />
          {layers.map((layer, i) => (
            <span key={layer} aria-hidden="true" className={cn("num pointer-events-none absolute text-xs leading-none", at?.layer === layer ? "font-semibold text-fg" : "text-fg-3")}
              style={{ left: css((i % t.perRow) * t.stepX), top: css(Math.floor(i / t.perRow) * t.stepY) }}>L{layer}</span>
          ))}
          {here ? (
            <>
              <i ref={mark} aria-hidden="true" className="pointer-events-none absolute border border-fg"
                style={{ left: css(here.x) - 2, top: css(here.y) - 2, width: css(t.size) + 4, height: css(t.size) + 4 }} />
              <Tip x={css(here.x)} y={css(here.y)} size={css(t.size)} width={css(t.width)} height={css(t.height)}>
                <p className="font-medium">L{at!.layer} · expert {at!.expert}</p>
                <p className="flex items-center gap-1.5"><i className="size-2 shrink-0" style={{ background: `var(${place?.token})` }} />{place?.label}</p>
                <p className="text-fg-3">{heat ? `Use level ${Math.max(1, Math.round((heat / 255) * 100))} of 100` : "Not used"}, last {int(m.window)} s</p>
              </Tip>
            </>
          ) : null}
        </div>
      </div>
      <p className="mt-1.5 text-sm text-fg-3">{zoom === null ? "Click a layer to see it larger." : "Click the layer or press Escape to see all layers."}</p>
      <p role="status" className="sr-only">{at ? describe(m, at.layer, at.expert) : ""}</p>
      <p className="sr-only">{words}</p>
    </Panel>
  )
}

/** Beside its square, on the side with more room. The words are also said by the status line. */
function Tip({ x, y, size, width, height, children }: { x: number; y: number; size: number; width: number; height: number; children: ReactNode }) {
  return (
    <div aria-hidden="true" data-tip className="num pointer-events-none absolute z-10 w-max rounded-md border border-line-strong bg-surface px-2.5 py-1.5 text-xs shadow-float"
      style={{ ...(x < width / 2 ? { left: x + size + 8 } : { right: width - x + 8 }), top: Math.max(0, Math.min(y - 12, height - 64)) }}>
      {children}
    </div>
  )
}
