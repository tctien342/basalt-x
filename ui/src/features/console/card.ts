/**
 * The Share card canvases (port of serve/web/share.js's draw half): the
 * "Best this session" card, the Bench card and Salty's trading-card look.
 * 1200x630, always English — it is an image to post, and the canvas fonts are
 * Geist's Latin subset. Pure canvas code: the DOM controls live in
 * ShareCard.tsx so the exported PNG stays clean.
 */
import type { BenchFixture, BenchResult } from "./bench"
import { benchFmt } from "./bench"
import { cardTerrain, mulberry } from "./terrain"

export interface BestCardData {
  kind: "best"
  model: string
  dec: number | null
  pre: number | null
  gpu?: string
  cpu?: string
  build?: string
}

export interface BenchCardData {
  kind: "bench"
  bench: BenchResult
  model: string
  gpu?: string
  cpu?: string
  build?: string
}

export type ShareCardData = BestCardData | BenchCardData

export interface CardFigure {
  bench?: BenchResult
  dec?: number | null
  pre?: number | null
  model: string
  gpu?: string
  cpu?: string
  build?: string
  date: string
  markImg?: HTMLImageElement | null
  pose?: string | null
  saltyImg?: HTMLImageElement | null
}

export const BENCH_FIGURE_LABELS: [BenchFixture, string][] = [
  ["conv", "Conversation"],
  ["struct", "Structured JSON"],
  ["prose", "Prose"],
  ["prefill", "Prefill (16K)"],
]

const n = (v: number | null | undefined, dp: number): string => benchFmt(v, dp)

/** The date line: en-GB "21 Dec 2026". */
export const cardDate = (at: number): string =>
  new Date(at).toLocaleDateString("en-GB", { day: "numeric", month: "short", year: "numeric" })

/** basalt-<model-slug>.png, plus "-salty" for the trading-card look. */
export const cardFileName = (model: string, pose?: string | null): string =>
  "basalt-" + (model || "card").toLowerCase().replace(/[^a-z0-9]+/g, "-").replace(/^-|-$/g, "") + (pose ? "-salty" : "")

export function drawBest(c: HTMLCanvasElement, d: CardFigure): void {
  const W = 1200
  const H = 630
  const x = c.getContext("2d")
  if (!x) return
  cardTerrain(c)
  const L = 72
  if (d.markImg) x.drawImage(d.markImg, L, 63, 65, 62)
  x.fillStyle = "#E9ECEE"
  x.textBaseline = "alphabetic"
  x.font = "700 66px Geist"
  x.fillText("Basalt", L + 92, 118)
  x.font = "500 40px Geist"
  x.fillStyle = "#E9ECEE"
  x.fillText(d.model, L, 214)
  const stat = (sx: number, label: string, val: string) => {
    x.font = '500 13px "Geist Mono"'
    x.fillStyle = "#7E8993"
    x.fillText(label.toUpperCase().split("").join(String.fromCharCode(8202)), sx, 318)
    x.font = '500 84px "Geist Mono"'
    x.fillStyle = "#E9ECEE"
    x.fillText(val, sx, 398)
    const w = x.measureText(val).width
    x.font = '400 18px "Geist Mono"'
    x.fillStyle = "#7E8993"
    x.fillText("tok/s", sx + w + 12, 398)
  }
  stat(L, "Best decode", d.dec == null ? "-" : d.dec.toLocaleString("en-US"))
  stat(L + 450, "Best prefill", d.pre == null ? "-" : (d.pre as number).toLocaleString("en-US"))
  x.font = "500 24px Geist"
  x.fillStyle = "#A7B0B8"
  if (d.gpu) x.fillText(d.gpu, L, 488)
  x.font = '400 18px "Geist Mono"'
  x.fillStyle = "#7E8993"
  if (d.cpu) x.fillText(d.cpu, L, 522)
  x.fillStyle = "rgba(46,56,66,.9)"
  x.fillRect(L, 560, W - 2 * L, 1)
  x.font = '400 16px "Geist Mono"'
  x.fillStyle = "#7E8993"
  x.fillText(d.build ? `${d.date}  ·  ${d.build}` : d.date, L, 592)
  x.textAlign = "right"
  x.fillText("basaltllm.com", W - L, 592)
  x.textAlign = "left"
}

export function drawBench(c: HTMLCanvasElement, d: CardFigure): void {
  const W = 1200
  const x = c.getContext("2d")
  if (!x) return
  cardTerrain(c)
  const L = 72
  if (d.markImg) x.drawImage(d.markImg, L, 63, 65, 62)
  x.fillStyle = "#E9ECEE"
  x.textBaseline = "alphabetic"
  x.font = "700 66px Geist"
  x.fillText("Basalt", L + 92, 118)
  x.font = "500 36px Geist"
  x.fillStyle = "#E9ECEE"
  x.fillText(d.model, L, 196)
  x.font = "500 22px Geist"
  x.fillStyle = "#A7B0B8"
  if (d.gpu) x.fillText(d.gpu, L, 232)
  BENCH_FIGURE_LABELS.forEach(([id, label], i) => {
    const r = d.bench?.rows[id]
    const y = 318 + i * 56
    if (!r) return
    // one size per row: label, the number right-aligned in one column, the unit
    x.font = "500 24px Geist"
    x.fillStyle = "#A7B0B8"
    x.fillText(label, L, y)
    x.font = '500 24px "Geist Mono"'
    x.fillStyle = "#E9ECEE"
    x.textAlign = "right"
    x.fillText(n(r.tps, id === "prefill" ? 0 : 1), L + 390, y)
    x.textAlign = "left"
    x.font = '400 24px "Geist Mono"'
    x.fillStyle = "#7E8993"
    x.fillText("tok/s", L + 404, y)
  })
  x.fillStyle = "rgba(46,56,66,.9)"
  x.fillRect(L, 560, 1200 - 2 * L, 1)
  x.font = '400 16px "Geist Mono"'
  x.fillStyle = "#7E8993"
  x.fillText(d.build ? `${d.date}  ·  ${d.build}` : d.date, L, 592)
  x.textAlign = "right"
  x.fillText("basaltllm.com", 1200 - L, 592)
  x.textAlign = "left"
}

/* ---- Salty: the playful Bench card, one of six poses at random ---- */

export const POSES: Record<string, { name: string; at: [number, number, number, number]; flavor: string }> = {
  wave: { name: "Spark Wave", at: [12, 25, 389, 392], flavor: "Waves hello, then answers before you finish typing." },
  hex: { name: "Hex Conjurer", at: [24, 81, 369, 341], flavor: "Conjures a token from every hexagon of basalt." },
  focus: { name: "Deep Focus", at: [54, 67, 313, 362], flavor: "Breathes in. Reads 16K tokens. Breathes out." },
  rune: { name: "Rune Reader", at: [21, 64, 352, 408], flavor: "Reads a whole novel's worth of prompt before your coffee cools." },
  orbs: { name: "Orb Juggler", at: [13, 74, 373, 349], flavor: "Juggles JSON braces without dropping a single one." },
  overcharge: { name: "Overcharge", at: [44, 0, 326, 477], flavor: "Every lava crack running at full power." },
}

const ICONS: Record<BenchFixture, string> = {
  conv: "M4 5h16v11H9l-5 4z",
  struct: "M9 4c-3 0-3 2-3 4s-2 4-2 4 2 2 2 4 0 4 3 4M15 4c3 0 3 2 3 4s2 4 2 4-2 2-2 4 0 4-3 4",
  prose: "M20 4C10 4 6 10 5 19M20 4c0 6-4 10-10 11M5 19l3-3",
  prefill: "M13 2 4 14h7l-1 8 9-12h-7z",
}

/** Spaced capitals: hair spaces between the letters, as the Best card's labels do. */
const spaced = (s: string): string => s.toUpperCase().split("").join(String.fromCharCode(8202))

/** The largest size up to px at which text fits in w. */
function fit(x: CanvasRenderingContext2D, text: string, weight: number, px: number, family: string, w: number): void {
  for (; px > 12; px--) {
    x.font = `${weight} ${px}px ${family}`
    if (x.measureText(text).width <= w) break
  }
}

function roundRectPath(x: CanvasRenderingContext2D, rx: number, ry: number, rw: number, rh: number, r: number): void {
  if (typeof x.roundRect === "function") {
    x.beginPath()
    x.roundRect(rx, ry, rw, rh, r)
    return
  }
  x.beginPath()
  x.rect(rx, ry, rw, rh)
}

export function drawSalty(c: HTMLCanvasElement, d: CardFigure): void {
  const W = 1200
  const H = 630
  const x = c.getContext("2d")
  const pose = POSES[d.pose ?? "wave"] ?? POSES.wave
  if (!x) return
  x.fillStyle = "#12161A"
  x.fillRect(0, 0, W, H)
  // one seamless ground: an ember glow behind Salty that fades out toward the text, faint rays from the same place
  const cx = 970
  const cy = 285
  let g = x.createRadialGradient(cx, cy, 0, cx, cy, 640)
  const stops: [number, string][] = [
    [0, "rgba(242,102,43,.95)"],
    [0.22, "rgba(184,64,26,.75)"],
    [0.5, "rgba(58,26,16,.55)"],
    [1, "rgba(18,22,26,0)"],
  ]
  for (const [o, col] of stops) g.addColorStop(o, col)
  x.fillStyle = g
  x.fillRect(0, 0, W, H)
  g = x.createRadialGradient(cx, cy, 0, cx, cy, 700)
  g.addColorStop(0, "rgba(255,241,214,.10)")
  g.addColorStop(1, "rgba(255,241,214,0)")
  x.fillStyle = g
  for (let a = 0; a < 360; a += 15) {
    const r0 = (a * Math.PI) / 180
    const r1 = r0 + Math.PI / 36
    x.beginPath()
    x.moveTo(cx, cy)
    x.lineTo(cx + 1400 * Math.cos(r0), cy + 1400 * Math.sin(r0))
    x.lineTo(cx + 1400 * Math.cos(r1), cy + 1400 * Math.sin(r1))
    x.fill()
  }
  // sparks scattered over the card, brighter near Salty
  x.save()
  const rnd = mulberry(0x5a17 + (d.pose ?? "").length * 977)
  const star = (sx: number, sy: number, r: number, col: string) => {
    x.fillStyle = col
    x.beginPath()
    x.moveTo(sx, sy - r)
    x.quadraticCurveTo(sx, sy, sx + r, sy)
    x.quadraticCurveTo(sx, sy, sx, sy + r)
    x.quadraticCurveTo(sx, sy, sx - r, sy)
    x.quadraticCurveTo(sx, sy, sx, sy - r)
    x.fill()
  }
  for (let i = 0; i < 26; i++) {
    const sx = 20 + rnd() * 1160
    const sy = 20 + rnd() * 590
    const near = Math.max(0, 1 - Math.hypot(sx - cx, sy - cy) / 700)
    if (rnd() < 0.4 && sx > 700) star(sx, sy, 4 + rnd() * 6, `rgba(255,197,102,${0.22 + 0.45 * near})`)
    else {
      x.fillStyle = `rgba(255,181,71,${0.2 + 0.4 * near})`
      x.beginPath()
      x.arc(sx, sy, 1 + rnd() * 1.8, 0, Math.PI * 2)
      x.fill()
    }
  }
  x.restore()
  // Salty: a pose's place is given in a 406 x 494 window, scaled by S about its middle
  const S = 1.15
  const ox = cx - 203 * S
  const oy = 286 - 247 * S
  if (d.saltyImg) x.drawImage(d.saltyImg, ox + pose.at[0] * S, oy + pose.at[1] * S, pose.at[2] * S, pose.at[3] * S)
  // the pose's name, a badge in the corner
  x.font = "700 13px Geist"
  const nm = spaced(pose.name)
  const nw = x.measureText(nm).width
  x.fillStyle = "rgba(9,11,13,.7)"
  roundRectPath(x, W - 24 - nw - 18, 24, nw + 18, 25, 6)
  x.fill()
  x.fillStyle = "#FFF1D6"
  x.textBaseline = "alphabetic"
  x.fillText(nm, W - 24 - nw - 9, 41)
  // the side: hardware over the model; a divider; the four results; a flavour line; the footer
  const L = 72
  const R = 684
  const hwText = [d.gpu, d.bench ? "" : d.cpu].filter(Boolean).join("  ·  ")
  if (hwText) {
    const hw = hwText.split("").join(String.fromCharCode(8202))
    fit(x, hw, 600, 17, "Geist", R - L)
    x.fillStyle = "#A7B0B8"
    x.fillText(hw, L, 84)
  }
  fit(x, d.model, 700, 46, "Geist", R - L)
  x.fillStyle = "#E9ECEE"
  x.fillText(d.model, L, 138)
  x.font = "400 19px Geist"
  x.fillStyle = "#A7B0B8"
  x.fillText(d.date, L, 172)
  // the divider, a spell's trail: a spark, then a glowing line that tapers out, with embers along it
  const DY = 204
  x.save()
  x.shadowColor = "#F2662B"
  x.shadowBlur = 10
  g = x.createLinearGradient(L + 14, 0, R, 0)
  g.addColorStop(0, "#FFC566")
  g.addColorStop(0.35, "#F2662B")
  g.addColorStop(1, "rgba(242,102,43,0)")
  x.fillStyle = g
  x.beginPath()
  x.moveTo(L + 14, DY - 1.5)
  x.lineTo(R, DY)
  x.lineTo(L + 14, DY + 1.5)
  x.closePath()
  x.fill()
  x.fillStyle = "#FFE3A3"
  x.beginPath()
  x.moveTo(L + 6, DY - 9)
  x.quadraticCurveTo(L + 6, DY, L + 15, DY)
  x.quadraticCurveTo(L + 6, DY, L + 6, DY + 9)
  x.quadraticCurveTo(L + 6, DY, L - 3, DY)
  x.quadraticCurveTo(L + 6, DY, L + 6, DY - 9)
  x.fill()
  const embers: [number, number, number, number][] = [
    [L + 120, DY - 6, 1.6, 0.9],
    [L + 230, DY + 5, 1.2, 0.7],
    [L + 360, DY - 5, 1.1, 0.5],
    [L + 470, DY + 4, 0.9, 0.35],
  ]
  for (const [ex, ey, er, ea] of embers) {
    x.fillStyle = `rgba(255,197,102,${ea})`
    x.beginPath()
    x.arc(ex, ey, er, 0, Math.PI * 2)
    x.fill()
  }
  x.restore()
  if (d.bench) {
    BENCH_FIGURE_LABELS.forEach(([id, label], i) => {
      const cyy = 256 + i * 66
      const r = d.bench?.rows[id]
      x.fillStyle = "#1E252B"
      roundRectPath(x, L, cyy - 22, 44, 44, 11)
      x.fill()
      x.save()
      x.translate(L + 10, cyy - 12)
      x.strokeStyle = "#FFB547"
      x.lineWidth = 2
      x.lineCap = "round"
      x.lineJoin = "round"
      if (typeof Path2D !== "undefined") x.stroke(new Path2D(ICONS[id]))
      x.restore()
      x.font = "600 22px Geist"
      x.fillStyle = "#E9ECEE"
      x.fillText(label, L + 60, cyy + 8)
      x.font = '500 15px "Geist Mono"'
      x.fillStyle = "#7E8993"
      x.textAlign = "right"
      x.fillText("tok/s", R, cyy + 10)
      const uw = x.measureText("tok/s").width
      x.font = '700 34px "Geist Mono"'
      x.fillStyle = "#FFF1D6"
      x.fillText(n(r?.tps, id === "prefill" ? 0 : 1), R - uw - 8, cyy + 10)
      x.textAlign = "left"
      x.strokeStyle = "#2a3138"
      x.lineWidth = 1
      x.setLineDash([4, 4])
      x.beginPath()
      x.moveTo(L, cyy + 33.5)
      x.lineTo(R, cyy + 33.5)
      x.stroke()
      x.setLineDash([])
    })
  } else {
    // the Best card: best decode and best prefill, each a big figure under a small label
    const entries: [string, number | null | undefined][] = [
      ["Best decode", d.dec],
      ["Best prefill", d.pre],
    ]
    entries.forEach(([label, v], i) => {
      const y = 262 + i * 128
      x.font = "600 14px Geist"
      x.fillStyle = "#7E8993"
      x.fillText(spaced(label), L, y)
      const val = v == null ? "-" : v.toLocaleString("en-US")
      x.font = '700 68px "Geist Mono"'
      x.fillStyle = "#FFF1D6"
      x.fillText(val, L, y + 72)
      const w = x.measureText(val).width
      x.font = '500 20px "Geist Mono"'
      x.fillStyle = "#7E8993"
      x.fillText("tok/s", L + w + 14, y + 72)
      if (!i) {
        x.strokeStyle = "#2a3138"
        x.lineWidth = 1
        x.setLineDash([4, 4])
        x.beginPath()
        x.moveTo(L, y + 98.5)
        x.lineTo(R, y + 98.5)
        x.stroke()
        x.setLineDash([])
      }
    })
  }
  x.font = "italic 400 16px Geist"
  x.fillStyle = "#A7B0B8"
  x.fillText(`“${pose.flavor}”`, L, 534, R - L)
  if (d.markImg) x.drawImage(d.markImg, L, 560, 32, 31)
  x.font = "700 30px Geist"
  x.fillStyle = "#E9ECEE"
  x.fillText("Basalt", L + 44, 587)
  // the build beside the wordmark, small and dim, on its baseline
  if (d.build) {
    const vx = L + 44 + x.measureText("Basalt").width + 14
    x.font = '400 13px "Geist Mono"'
    x.fillStyle = "#6B7682"
    x.fillText(d.build, vx, 587)
  }
  // the site in the bottom-right corner, over the glow
  x.save()
  x.textAlign = "right"
  x.shadowColor = "rgba(0,0,0,.85)"
  x.shadowBlur = 6
  x.font = '400 15px "Geist Mono"'
  x.fillStyle = "#E9ECEE"
  x.fillText("basaltllm.com", W - 40, 587)
  x.restore()
}

export function drawCard(c: HTMLCanvasElement, d: CardFigure): void {
  if (d.pose) drawSalty(c, d)
  else if (d.bench) drawBench(c, d)
  else drawBest(c, d)
}