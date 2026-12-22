/**
 * ExpertCube — the residency sample as BASALT-X's rotating lattice (plan Task
 * 3 step 3), ported from serve/web/basalt-x.js (drawExperts/drawWaves/
 * paintCube/animateCube/syncCube). Each sampled expert is a cell coloured by
 * its home tier and lit by its recent lookups; while slots work, one wave per
 * active model variant sweeps the cube (decode falls, prefill rises in amber).
 *
 * Motion contract (§8): ~30 fps while waves run, ~10 fps idle, stops while the
 * tab is hidden or the view is off-screen, paused under reduced motion plus a
 * manual toggle. The canvas gets an accessible summary; the tier counts, wave
 * chips and sample caption are text beside it (never colour alone).
 */
import { useCallback, useEffect, useMemo, useRef, useState } from "react"

import type { ExpertsMap, SlotRow } from "@/api/types"
import { useTheme } from "@/lib/theme"
import { useVisibility } from "@/lib/useVisibility"
import { variantLabel, variantParts } from "@/lib/variants"
import { t } from "@/lib/strings"

import { Tag } from "./Frame"

/* ---------- palettes (vanilla PAL; CSS tokens cannot reach a canvas) ---------- */

const rgbOf = (h: string) => [1, 3, 5].map((i) => parseInt(h.slice(i, i + 2), 16)).join(",")

const PAL = {
  dark: {
    tier: ["#79f2d6", "#8fbeca", "#a4b1ad", "#ffb66c"],
    idle: "112,247,220",
    prefill: "255,182,102",
    ring: "105,218,205",
    empty: "83,105,100",
    wave: ["#a0ceff", "#ff94a2", "#abd481", "#e3cb76", "#d69ff3", "#ffb66c", "#82bfcc", "#f2f2a0"],
  },
  light: {
    tier: ["#0b7a65", "#22708a", "#71807c", "#b0650a"],
    idle: "11,122,101",
    prefill: "176,101,10",
    ring: "11,122,101",
    empty: "150,165,160",
    wave: ["#2f6fd0", "#c43a5a", "#4f8a1f", "#9a7a00", "#8a4fc0", "#c0600a", "#1f7d93", "#7a7a10"],
  },
} as const

type Palette = (typeof PAL)[keyof typeof PAL]

const TIER_KEYS = ["ov.engine.tier.local", "ov.engine.tier.otherGpu", "ov.engine.tier.hostRam", "ov.engine.tier.ssd"] as const

/* ---------- pure derivations (exported for tests) ---------- */

export interface CubeCell {
  x: number
  y: number
  z: number
  t: number
  glow: number
}

/** Vanilla drawExperts cell geometry: k×k cells a layer, stacked top to bottom. */
export function buildCells(
  map: ExpertsMap | null | undefined,
): { cells: CubeCell[]; tierCounts: number[]; sampled: number; cellR: number } {
  const tiers = map?.tier ?? []
  const tierCounts = [0, 0, 0, 0]
  for (const tier of tiers) if (tier in tierCounts) tierCounts[tier]++
  const n = tiers.length
  const k = Math.max(2, Math.ceil(Math.cbrt(n)))
  const layers = Math.max(2, Math.ceil(n / (k * k)))
  const at = (i: number, m: number) => ((i - (m - 1) / 2) * 1.8) / m
  const cells: CubeCell[] = tiers.map((tier, i) => ({
    x: at(i % k, k),
    z: at(Math.floor(i / k) % k, k),
    y: at(Math.floor(i / (k * k)), layers),
    t: tier,
    glow: 1 - Math.exp(-((map?.recent?.[i]) ?? 0) / 8),
  }))
  return { cells, tierCounts, sampled: n, cellR: (0.3 * 1.8) / Math.max(k, layers) }
}

export interface Wave {
  model: string
  prefill: boolean
  slots: number
  looped: boolean
  rgb: string
  label: string
}

/** Vanilla drawWaves: one wave per model the working slots named; a variant with any slot in prefill sweeps as prefill. */
export function buildWaves(slots: SlotRow[], variants: string[], palette: Palette, base?: string): Wave[] {
  const by = new Map<string, { model: string; prefill: boolean; slots: number }>()
  for (const s of slots) {
    if (!s.model || (s.state !== "decoding" && s.state !== "prefill")) continue
    const w = by.get(s.model) ?? { model: s.model, prefill: false, slots: 0 }
    w.prefill = w.prefill || s.state === "prefill"
    w.slots++
    by.set(s.model, w)
  }
  const names = [...new Set(variants.map((id) => variantParts(id, base).name))]
  return [...by.values()]
    .sort((a, b) => (a.model < b.model ? -1 : 1))
    .map((w) => {
      const v = variantParts(w.model, base)
      let i = names.indexOf(v.name)
      if (i < 0) i = [...v.name].reduce((h, ch) => ((h * 31 + ch.charCodeAt(0)) >>> 0), 7)
      return {
        ...w,
        looped: v.tag === "looped",
        rgb: rgbOf(palette.wave[i % palette.wave.length]),
        label: variantLabel(w.model, base) || w.model,
      }
    })
}

/* ---------- component ---------- */

export interface ExpertCubeProps {
  /** The /metrics experts_map residency sample. */
  expertsMap: ExpertsMap | null | undefined
  /** Served model ids (/v1/models order) — wave colours follow the variant order. */
  variants: string[]
  /** The engine model — the wave-label stem base (vanilla variantParts base). */
  base?: string
  /** Working slots; each distinct model sweeps one wave. */
  activeSlots: SlotRow[]
  /** prefers-reduced-motion: pauses the sweep (the toggle can still resume). */
  reducedMotion: boolean
  /** Engine reading a prompt → the lattice tints amber (vanilla tuner data-mode). */
  prefillMode?: boolean
  className?: string
}

const LATTICE = Array.from({ length: 9 }, (_, i) => (i - 4) / 4)

export function ExpertCube({ expertsMap, variants, base, activeSlots, reducedMotion, prefillMode = false, className }: ExpertCubeProps) {
  const { resolved } = useTheme()
  const palette = resolved === "light" ? PAL.light : PAL.dark

  const canvasRef = useRef<HTMLCanvasElement>(null)
  const wrapRef = useRef<HTMLDivElement>(null)
  const [paused, setPaused] = useState(reducedMotion)
  const [cubeVisible, setCubeVisible] = useState(true)
  const visible = useVisibility()

  const cellsRef = useRef<CubeCell[]>([])
  const cellRRef = useRef(0.06)
  const wavesRef = useRef<Wave[]>([])
  const angleRef = useRef(-0.5)
  const scanRef = useRef(0)
  const frameRef = useRef(0)
  const lastFrameRef = useRef(0)

  /* Rebuild cells + waves when the data or palette changes (vanilla draw()). */
  const { cells, tierCounts, sampled, cellR } = useMemo(() => buildCells(expertsMap), [expertsMap])
  const waves = useMemo(() => buildWaves(activeSlots, variants, palette, base), [activeSlots, variants, palette, base])
  useEffect(() => {
    cellsRef.current = cells
    cellRRef.current = cellR
    wavesRef.current = waves
  }, [cells, cellR, waves])
  useEffect(() => setPaused(reducedMotion), [reducedMotion])

  const sampleLabel = sampled
    ? t("ov.engine.sampled", { n: sampled.toLocaleString("en-US"), total: (expertsMap?.total ?? 0).toLocaleString("en-US") })
    : t("ov.engine.noSample")

  /* The vanilla paintCube, on the canvas ref. */
  const paint = useCallback(() => {
    const canvas = canvasRef.current
    const ctx = canvas?.getContext("2d")
    if (!canvas || !ctx) return
    const w = canvas.clientWidth
    const h = canvas.clientHeight
    if (!w || !h || document.hidden) return
    const dpr = Math.min(2, window.devicePixelRatio || 1)
    if (canvas.width !== Math.round(w * dpr) || canvas.height !== Math.round(h * dpr)) {
      canvas.width = Math.round(w * dpr)
      canvas.height = Math.round(h * dpr)
    }
    ctx.setTransform(dpr, 0, 0, dpr, 0, 0)
    ctx.clearRect(0, 0, w, h)

    const scale = Math.min(w * 0.237, h * 0.235)
    const cx = w * 0.56
    const cy = h * 0.47
    const angle = angleRef.current
    const scan = scanRef.current
    const c = Math.cos(angle)
    const s = Math.sin(angle)
    const tilt = 0.47
    const P = palette
    const tierRgb = P.tier.map(rgbOf)
    const rgb = prefillMode ? P.prefill : P.idle
    const point = ([x, y, z]: number[]): [number, number] => {
      const u = x * c - z * s
      const v = x * s + z * c
      const depth = y * Math.sin(tilt) + v * Math.cos(tilt)
      const p = (scale * 5) / (5 + depth)
      return [cx + u * p, cy + (y * Math.cos(tilt) - v * Math.sin(tilt)) * p]
    }
    const path = (vertices: number[][]) => {
      ctx.beginPath()
      vertices.map(point).forEach(([x, y], i) => (i ? ctx.lineTo(x, y) : ctx.moveTo(x, y)))
    }
    const line = (vertices: number[][], alpha: number, width = 1, color: string = rgb) => {
      path(vertices)
      ctx.strokeStyle = `rgba(${color},${alpha})`
      ctx.lineWidth = width
      ctx.stroke()
    }
    const square = (y: number) => [
      [-1, y, -1],
      [1, y, -1],
      [1, y, 1],
      [-1, y, 1],
      [-1, y, -1],
    ]

    // the base rings under the lattice
    ctx.save()
    ctx.translate(cx, cy + scale * 0.59)
    ctx.scale(1, 0.32)
    for (const r of [1.36, 1.59, 1.84]) {
      ctx.beginPath()
      ctx.arc(0, 0, scale * r, 0, Math.PI * 2)
      ctx.strokeStyle = `rgba(${P.ring},.19)`
      ctx.setLineDash(r === 1.59 ? [2, 5] : [])
      ctx.stroke()
    }
    ctx.restore()

    // the lattice itself
    for (const y of LATTICE) {
      const rim = Math.abs(y) === 1
      line(square(y), rim ? 0.65 : 0.2, rim ? 1.3 : 0.75)
      for (const k of LATTICE) {
        line(
          [
            [k, y, -1],
            [k, y, 1],
          ],
          rim ? 0.24 : 0.065,
          0.7,
        )
        line(
          [
            [-1, y, k],
            [1, y, k],
          ],
          rim ? 0.24 : 0.065,
          0.7,
        )
      }
    }
    for (const x of LATTICE)
      for (const z of LATTICE) {
        const surface = Math.abs(x) === 1 || Math.abs(z) === 1
        line(
          [
            [x, -1, z],
            [x, 1, z],
          ],
          surface ? 0.23 : 0.05,
          0.75,
        )
      }

    // every sampled expert: a dot in its tier colour, brighter with recent lookups
    const dot = Math.max(1.2, scale * cellRRef.current * 0.45)
    for (const cell of cellsRef.current) {
      const [px, py] = point([cell.x, cell.y, cell.z])
      ctx.fillStyle = `rgba(${tierRgb[cell.t] || P.empty},${0.16 + 0.7 * cell.glow})`
      ctx.fillRect(px - dot / 2, py - dot / 2, dot, dot)
    }

    // waves: a decode wave falls through the cube, a prefill wave rises faster with a longer trail
    const face = (vertices: number[][], color: string, alpha: number) => {
      path(vertices)
      ctx.closePath()
      ctx.fillStyle = `rgba(${color},${alpha})`
      ctx.fill()
    }
    const waveList = wavesRef.current
    waveList.forEach((wave, i) => {
      const phase = paused
        ? 0.58 + (i / (waveList.length + 1)) * 0.3
        : (scan * (wave.prefill ? 1.6 : 1) + i / Math.max(1, waveList.length)) % 1
      const front = (wave.prefill ? -1 : 1) * (phase * 2.24 - 1.12)
      const dir = wave.prefill ? -1 : 1
      const trail = wave.prefill ? 0.8 : 0.5
      const cellR = cellRRef.current
      const lit = cellsRef.current
        .filter((cell) => {
          const d = (front - cell.y) * dir
          return d >= -0.14 && d < trail && cell.glow > 0.04
        })
        .sort((a, b) => (b.x - a.x) * s + (b.z - a.z) * c)
      for (const cell of lit) {
        const { x, y: level, z } = cell
        const r = cellR
        const a = Math.sign(s) * r
        const b = Math.sign(c) * r
        const opacity = (0.25 + 0.7 * cell.glow) * (1 - Math.abs(front - level) / (trail + 0.14))
        face(
          [
            [x - a, level - r, z - r],
            [x - a, level - r, z + r],
            [x - a, level + r, z + r],
            [x - a, level + r, z - r],
          ],
          wave.rgb,
          opacity * 0.55,
        )
        face(
          [
            [x - r, level - r, z - b],
            [x + r, level - r, z - b],
            [x + r, level + r, z - b],
            [x - r, level + r, z - b],
          ],
          wave.rgb,
          opacity * 0.74,
        )
        face(
          [
            [x - r, level - r, z - r],
            [x + r, level - r, z - r],
            [x + r, level - r, z + r],
            [x - r, level - r, z + r],
          ],
          wave.rgb,
          opacity,
        )
      }
      if (Math.abs(front) <= 1) {
        ctx.shadowColor = `rgba(${wave.rgb},.85)`
        ctx.shadowBlur = wave.looped ? 16 : 10
        ctx.setLineDash(wave.looped ? [6, 4] : [])
        line(square(front), wave.looped ? 1 : 0.8, wave.prefill ? 2 : 1.45, wave.rgb)
        ctx.setLineDash([])
        ctx.shadowBlur = 0
      }
    })
  }, [palette, prefillMode, paused])

  /* The vanilla animateCube/syncCube loop: ~30 fps busy, ~10 fps idle, stopped
     while hidden / off-screen / paused; one static paint when stopped. */
  const running = cubeVisible && visible && !paused
  useEffect(() => {
    if (!running) {
      if (frameRef.current) {
        cancelAnimationFrame(frameRef.current)
        frameRef.current = 0
      }
      paint()
      return
    }
    let cancelled = false
    const animate = (now: number) => {
      if (cancelled) return
      const busy = wavesRef.current.length > 0
      if (now - lastFrameRef.current >= (busy ? 33 : 100)) {
        const step = Math.min(120, now - lastFrameRef.current)
        lastFrameRef.current = now
        angleRef.current += step * (busy ? 0.00023 : 0.00006)
        scanRef.current += step * 0.00048
        paint()
      }
      frameRef.current = requestAnimationFrame(animate)
    }
    frameRef.current = requestAnimationFrame(animate)
    return () => {
      cancelled = true
      if (frameRef.current) {
        cancelAnimationFrame(frameRef.current)
        frameRef.current = 0
      }
    }
  }, [running, paint])

  /* Hidden tab → the loop stops (vanilla visibilitychange → syncCube); the
     visibility gate above already re-paints the static frame on resume. */

  /* Off-screen → stop (vanilla IntersectionObserver on the tuner). */
  useEffect(() => {
    const el = wrapRef.current
    if (!el || typeof IntersectionObserver === "undefined") return
    const observer = new IntersectionObserver(([entry]) => setCubeVisible(entry.isIntersecting))
    observer.observe(el)
    return () => observer.disconnect()
  }, [])

  /* Resize → repaint the static frame (vanilla ResizeObserver). */
  useEffect(() => {
    const el = wrapRef.current
    if (!el || typeof ResizeObserver === "undefined") return
    const observer = new ResizeObserver(() => {
      if (!frameRef.current) paint()
    })
    observer.observe(el)
    return () => observer.disconnect()
  }, [paint])

  const ariaSummary = [
    sampleLabel,
    ...tierCounts.map((n, i) => (n ? `${t(TIER_KEYS[i])} ${n}` : "")),
    ...waves.map((w) => `${w.label} ${w.prefill ? t("ov.engine.wavePrefill") : t("ov.engine.waveActive")}`),
  ]
    .filter(Boolean)
    .join("; ")

  return (
    <div ref={wrapRef} className={className} data-mode={prefillMode ? "prefill" : "idle"}>
      <div className="relative min-h-[300px] overflow-hidden rounded-lg border border-border-line bg-surface">
        <canvas
          ref={canvasRef}
          role="img"
          aria-label={`${t("ov.engine.residency")} — ${ariaSummary}`}
          className="absolute inset-0 h-full w-full"
        />
        <div className="pointer-events-none absolute inset-x-3 top-3 flex items-start justify-between gap-2">
          <div>
            <div className="text-[11px] font-semibold text-fg-2">{t("ov.engine.residency")}</div>
            <p className={prefillMode ? "mt-0.5 font-mono text-[10px] text-warn" : "mt-0.5 font-mono text-[10px] text-fg-3"}>
              {t("ov.engine.sampleNote")}
            </p>
          </div>
          <button
            type="button"
            aria-pressed={paused}
            aria-label={paused ? t("ov.engine.playMotion") : t("ov.engine.pauseMotion")}
            title={paused ? t("ov.engine.playMotion") : t("ov.engine.pauseMotion")}
            onClick={() => setPaused((p) => !p)}
            className="pointer-events-auto grid h-[30px] w-[30px] flex-none place-items-center rounded-md border border-border-line bg-surface font-mono text-[13px] text-fg-2 hover:border-accent/45 hover:text-accent"
          >
            {paused ? "▷" : "Ⅱ"}
          </button>
        </div>
        {/* wave chips + text inspection (vanilla cube-waves / expert-hud) */}
        <div className="pointer-events-none absolute inset-x-3 bottom-3 flex flex-wrap items-end justify-between gap-2">
          {waves.length > 0 && (
            <div className="flex w-full flex-wrap gap-1" aria-label={t("ov.engine.waveActive")}>
              {waves.map((w) => (
                <span
                  key={w.model}
                  title={`${w.model} · ${w.slots} slot${w.slots > 1 ? "s" : ""} · ${w.prefill ? "prefill" : "decode"}`}
                  className="flex max-w-full items-center gap-1.5 overflow-hidden rounded-md border border-border-line bg-surface px-1.5 py-0.5 font-mono text-[10px] whitespace-nowrap text-ellipsis text-fg"
                >
                  <i
                    className={w.looped ? "w-3.5 border-t-2 border-dashed" : "w-3.5 border-t-2"}
                    style={{ borderColor: `rgb(${w.rgb})` }}
                  />
                  {w.label}
                </span>
              ))}
            </div>
          )}
          <div className="pointer-events-auto max-w-full rounded-md border border-border-line bg-surface/90 p-2 font-mono text-[10px]">
            <div className="flex items-baseline justify-between gap-2">
              <b className="text-[11px] font-semibold text-fg">Experts</b>
              <span className="text-fg-3">{sampleLabel}</span>
            </div>
            {tierCounts.some((n) => n > 0) && (
              <div className="mt-1.5 grid auto-cols-max grid-flow-col gap-3.5">
                {tierCounts.map((n, i) =>
                  n ? (
                    <div key={i} className="grid gap-0.5">
                      <span className="flex items-center gap-1.5 font-sans text-[10px] text-fg-3">
                        <i className="h-[7px] w-[7px] rounded-[1px]" style={{ background: palette.tier[i] }} />
                        {t(TIER_KEYS[i])}
                      </span>
                      <b className="font-medium text-fg tnum">{n.toLocaleString("en-US")}</b>
                    </div>
                  ) : null,
                )}
              </div>
            )}
          </div>
        </div>
      </div>
      {/* legend: colour + word, never colour alone (§9) */}
      <div className="mt-2.5 flex flex-wrap gap-3 font-mono text-[9px] text-fg-3">
        {(
          [
            [palette.tier[0], t("ov.engine.waveActive")],
            [palette.tier[1], t("ov.engine.waveRecent")],
            [palette.tier[3], t("ov.engine.wavePrefill")],
            ["var(--surface-3)", t("ov.engine.waveIdle")],
          ] as const
        ).map(([color, label]) => (
          <span key={label} className="flex items-center gap-1.5">
            <i className="h-2 w-2 rounded-[2px]" style={{ background: color }} />
            {label}
          </span>
        ))}
        {sampled > 0 && <Tag tone="muted">{t("ov.engine.gaps")}</Tag>}
      </div>
    </div>
  )
}
