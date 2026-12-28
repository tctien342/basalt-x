// The expert matrix's data (GET /v1/engine/experts) and its picture's geometry, without React. A byte is one routed expert: a layer a row.
import type { ExpertsResponse } from "@/api/types"
import { int } from "@/lib/format"

/** The `home` bytes in the order the console lists them; `token` is the colour. A card's byte is its number in the machine. */
export const PLACES = [
  { home: 0, label: "Card 0", token: "--gpu0" },
  { home: 1, label: "Card 1", token: "--matrix-gpu1" },
  { home: 2, label: "CPU", token: "--ram" },
  { home: 4, label: "In the file", token: "--matrix-file" },
]
/** Its colour. The main card, whichever number it has, is `--gpu0` here as on every other page. */
export const tokenOf = (p: { home: number; token: string }, main: number): string => (p.home > 1 ? p.token : PLACES[p.home === main ? 0 : 1].token)
const placeOf = (home: number) => PLACES.find((p) => p.home === home)

export interface Matrix { layers: number; experts: number; home: Uint8Array; heat: Uint8Array; window: number }

function unpack(text: string): Uint8Array {
  const raw = atob(text), out = new Uint8Array(raw.length)
  for (let i = 0; i < raw.length; i++) out[i] = raw.charCodeAt(i)       // many times faster than Uint8Array.from
  return out
}

/** null when the bytes do not fit the shape. */
export function decode(r: ExpertsResponse): Matrix | null {
  try {
    const home = unpack(r.home), heat = unpack(r.heat), cells = r.layers * r.experts
    // a byte that is none of the places (the contract once had 3, a decoded copy) is an expert the CPU computes
    for (let i = 0; i < home.length; i++) if (home[i] !== 0 && home[i] !== 1 && home[i] !== 4) home[i] = 2
    return cells > 0 && home.length === cells && heat.length === cells ? { layers: r.layers, experts: r.experts, home, heat, window: r.window_s } : null
  } catch {
    return null
  }
}

/** How many experts are in each place (indexed by the home byte), in one layer or in all. */
export function tally(m: Matrix, layer?: number): number[] {
  const n = [0, 0, 0, 0, 0]
  const from = layer === undefined ? 0 : layer * m.experts, to = layer === undefined ? m.home.length : from + m.experts
  for (let i = from; i < to; i++) n[m.home[i]]++
  return n
}

/** The cells whose place changed between two readings. */
export function moved(was: Matrix, now: Matrix): number[] {
  const out: number[] = []
  if (was.home.length === now.home.length) for (let i = 0; i < now.home.length; i++) if (was.home[i] !== now.home[i]) out.push(i)
  return out
}

export function describe(m: Matrix, layer: number, expert: number): string {
  const i = layer * m.experts + expert, heat = m.heat[i]
  // the byte is a log scale, so it is said as a level and not as a count
  const use = heat ? `use level ${Math.max(1, Math.round((heat / 255) * 100))} of 100` : "not used"
  return `Layer ${layer}, expert ${expert}: ${placeOf(m.home[i])?.label ?? "unknown place"}, ${use} in the last ${int(m.window)} s`
}

const shares = (m: Matrix, layer?: number) => {
  const n = tally(m, layer), all = layer === undefined ? m.home.length : m.experts
  return PLACES.filter((p) => n[p.home]).map((p) => `${p.label} ${int(n[p.home])} (${Math.round((n[p.home] / all) * 100)}%)`).join(", ")
}

export const describeLayer = (m: Matrix, layer: number) => `Layer ${layer}: ${shares(m, layer)}`

/** The picture in words, for a screen reader. */
export function summary(m: Matrix): string {
  const used = m.heat.reduce((sum, h) => sum + (h ? 1 : 0), 0)
  return `${int(m.home.length)} experts in ${m.layers} layers. ${shares(m)}. ${int(used)} used in the last ${int(m.window)} s.`
}

/* ---- the picture's geometry: a grid of squares, for the whole model or for one layer. All sizes are whole device pixels ---- */

export interface Grid {
  cols: number; rows: number
  /** From one square to the next, the gap included. Not whole in the model's grid, which fills the width: its squares differ by a pixel. */
  step: number; gap: number
  /** The rows of a line (a narrow screen has the model's layers in several lines) and the space under it. */
  lineRows: number; between: number
  /** Above the squares; below them, the space before the bar of shares and the bar. */
  top: number; under: number; bar: number
  width: number; height: number
}

const lineHeight = (g: Grid) => Math.round(g.lineRows * g.step) + g.between

/** A square, in device pixels. */
export function square(g: Grid, col: number, row: number) {
  const x = Math.round(col * g.step), r = row % g.lineRows, y = Math.round(r * g.step)
  return { x, y: g.top + Math.floor(row / g.lineRows) * lineHeight(g) + y, w: Math.round((col + 1) * g.step) - g.gap - x, h: Math.round((r + 1) * g.step) - g.gap - y }
}

/** The square at a point; a gap belongs to the square before it. */
export function hit(g: Grid, x: number, y: number): { col: number; row: number } | null {
  const line = Math.floor((y - g.top) / lineHeight(g)), r = Math.floor((y - g.top - line * lineHeight(g) + 0.5) / g.step)
  const col = Math.floor((x + 0.5) / g.step), row = line * g.lineRows + r
  return x < 0 || y < g.top || col >= g.cols || r >= g.lineRows || row >= g.rows ? null : { col, row }
}

/** One layer enlarged: a square an expert, in number order, in `room` CSS pixels of width on a screen `screen` high. */
export function layerGrid(experts: number, room: number, screen: number, dpr: number): Grid {
  const cols = 1 << Math.ceil(Math.log2(Math.sqrt(experts))), rows = Math.ceil(experts / cols)
  const px = (css: number) => Math.max(1, Math.round(css * dpr))
  const gap = px(2), top = px(18), under = px(3), bar = px(3), between = px(10)
  const wide = Math.floor((Math.floor(room * dpr) - (cols - 1) * gap) / cols)
  const high = Math.floor((Math.floor(screen * dpr * 0.6) - top - under - bar - between - (rows - 1) * gap) / rows)
  const step = Math.max(Math.min(wide, Math.max(high, px(3))), px(2)) + gap
  return { cols, rows, step, gap, lineRows: rows, between: 0, top, under, bar, width: cols * step - gap, height: top + rows * step - gap + under + bar }
}

/** The model's grid: two columns a layer, twelve rows (fewer when a layer has fewer experts than that makes squares). */
const ACROSS = 2, DOWN = 12
export const cellsOf = (experts: number) => Math.min(experts, ACROSS * DOWN)

/** The whole model over the full width, its layers from left to right; in as many lines as keep a square at 4 CSS pixels. */
export function modelGrid(layers: number, experts: number, room: number, dpr: number): Grid {
  const px = (css: number) => Math.max(1, Math.round(css * dpr)), wide = Math.floor(room * dpr), gap = px(1)
  let lines = 1
  while (lines < layers && wide / (ACROSS * Math.ceil(layers / lines)) - gap < px(4)) lines++
  const cols = ACROSS * Math.ceil(layers / lines), lineRows = Math.ceil(cellsOf(experts) / ACROSS), step = (wide + gap) / cols, between = px(22)
  return { cols, rows: lines * lineRows, step, gap, lineRows, between, top: 0, under: 0, bar: 0, width: wide, height: lines * (Math.round(lineRows * step) + between) }
}

/** The layer a square of the model's grid belongs to, and the other way round: a layer's top left and bottom right square. */
export const layerOf = (g: Grid, at: { col: number; row: number }) => Math.floor(at.row / g.lineRows) * (g.cols / ACROSS) + Math.floor(at.col / ACROSS)
export function cornersOf(g: Grid, layer: number) {
  const perLine = g.cols / ACROSS, col = (layer % perLine) * ACROSS, row = Math.floor(layer / perLine) * g.lineRows
  return [{ col, row }, { col: col + ACROSS - 1, row: row + g.lineRows - 1 }]
}

/** The layers whose number stands under the grid: every eighth, and the last one. */
export const numbered = (layers: number) => Array.from({ length: layers }, (_, l) => l).filter((l) => l === 0 || l === layers - 1 || (l % 8 === 0 && layers - 1 - l > 2))

/** What each square of a grid shows, row by row: a home byte (NONE: nothing) and a heat byte. `first`: the matrix index of the first one. */
export interface Squares { home: Uint8Array; heat: Uint8Array; first: number }
export const NONE = 255

/** How many of `cells` squares each place gets: its share by largest remainder, and one at least when any expert is there. */
export function divide(counts: number[], cells: number): number[] {
  const all = counts.reduce((a, b) => a + b, 0), due = counts.map((n) => (n * cells) / all), got = counts.map((n, i) => (n ? Math.max(1, Math.floor(due[i])) : 0))
  const pick = (from: number[], miss: (i: number) => number) => from.reduce((a, b) => (miss(b) > miss(a) ? b : a))
  const places = counts.flatMap((n, i) => (n ? [i] : []))
  for (let left = cells - got.reduce((a, b) => a + b, 0); left !== 0; left -= Math.sign(left)) {
    if (left > 0) got[pick(places, (i) => due[i] - got[i])]++
    else {
      const spare = places.filter((i) => got[i] > 1)
      if (!spare.length) break                                          // fewer squares than places
      got[pick(spare, (i) => got[i] - due[i])]--
    }
  }
  return got
}

/** The model's squares: each layer filled from the bottom, place by place, the busiest experts of a place first; the heat is a square's mean. */
export function modelSquares(m: Matrix, g: Grid): Squares {
  const home = new Uint8Array(g.cols * g.rows).fill(NONE), heat = new Uint8Array(home.length), cells = cellsOf(m.experts)
  const use = PLACES.map(() => new Uint8Array(m.experts))
  for (let l = 0; l < m.layers; l++) {
    const n = tally(m, l), counts = PLACES.map((p) => n[p.home]), share = divide(counts, cells), fill = PLACES.map(() => 0)
    for (let i = l * m.experts; i < (l + 1) * m.experts; i++) {
      const p = m.home[i] === 4 ? 3 : m.home[i]
      use[p][fill[p]++] = m.heat[i]
    }
    const [{ col }, { row }] = cornersOf(g, l)
    let cell = 0
    PLACES.forEach((place, p) => {
      const sorted = use[p].subarray(0, counts[p]).sort()               // ascending, so read from its end
      for (let k = 0; k < share[p] && cell < cells; k++, cell++) {
        const from = Math.floor((k * counts[p]) / share[p]), to = Math.max(from + 1, Math.floor(((k + 1) * counts[p]) / share[p]))
        let sum = 0
        for (let e = from; e < to; e++) sum += sorted[counts[p] - 1 - e]
        const at = (row - Math.floor(cell / ACROSS)) * g.cols + col + (cell % ACROSS)
        home[at] = place.home
        heat[at] = Math.round(sum / (to - from))
      }
    })
  }
  return { home, heat, first: 0 }
}

/** The model's squares that some experts lie in now, each by its rank within its place, where `modelSquares` counted it; and how many of them. */
export function squaresWith(m: Matrix, g: Grid, experts: readonly number[]): Map<number, number> {
  const cells = cellsOf(m.experts), out = new Map<number, number>(), as = (home: number) => PLACES.findIndex((p) => p.home === home)
  const layers = new Map<number, { n: number[]; share: number[] }>()
  for (const e of experts) {
    const l = Math.floor(e / m.experts), p = as(m.home[e])
    if (p < 0) continue
    let of = layers.get(l)
    if (!of) { const all = tally(m, l), n = PLACES.map((q) => all[q.home]); layers.set(l, of = { n, share: divide(n, cells) }) }
    if (!of.share[p]) continue
    let rank = 0
    for (let i = l * m.experts; i < (l + 1) * m.experts; i++) if (m.home[i] === m.home[e] && (m.heat[i] > m.heat[e] || (m.heat[i] === m.heat[e] && i < e))) rank++
    const cell = of.share.slice(0, p).reduce((a, b) => a + b, 0) + Math.min(of.share[p] - 1, Math.floor((rank * of.share[p]) / of.n[p]))
    const [{ col }, { row }] = cornersOf(g, l)
    const at = (row - Math.floor(cell / ACROSS)) * g.cols + col + (cell % ACROSS)
    out.set(at, (out.get(at) ?? 0) + 1)
  }
  return out
}

/** Halfway through a sweep from left to right: the new squares in the columns before `front`, the old ones from there on. */
export function swept(was: Squares, now: Squares, cols: number, front: number): Squares {
  if (front >= cols || was.home.length !== now.home.length) return now
  const home = now.home.slice(), heat = now.heat.slice()
  for (let i = 0; i < home.length; i++) if (i % cols >= front) { home[i] = was.home[i]; heat[i] = was.heat[i] }
  return { home, heat, first: now.first }
}

/** One layer's squares: its experts by number. */
export const layerSquares = (m: Matrix, layer: number): Squares => {
  const first = layer * m.experts
  return { home: m.home.subarray(first, first + m.experts), heat: m.heat.subarray(first, first + m.experts), first }
}
