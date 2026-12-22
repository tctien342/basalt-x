// The expert matrix's data (GET /v1/engine/experts), without React. A cell is one routed expert: a layer a row.
import type { ExpertsResponse } from "@/api/types"
import { int } from "@/lib/format"

/** The `home` bytes in the order the console lists them; `token` is the colour. */
export const PLACES = [
  { home: 0, label: "Card 0", token: "--gpu0" },
  { home: 1, label: "Card 1", token: "--matrix-gpu1" },
  { home: 2, label: "CPU", token: "--ram" },
  { home: 4, label: "In the file", token: "--matrix-file" },
]
const placeOf = (home: number) => PLACES.find((p) => p.home === home)
const rank = (home: number) => PLACES.findIndex((p) => p.home === home)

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

/** Which expert stands in each column, row by row: by number, or each layer grouped by place. */
export function columns(m: Matrix, byPlace: boolean): Uint16Array {
  const out = new Uint16Array(m.home.length)
  for (let l = 0; l < m.layers; l++) {
    const row = out.subarray(l * m.experts, (l + 1) * m.experts)
    for (let e = 0; e < m.experts; e++) row[e] = e
    if (byPlace) row.sort((a, b) => rank(m.home[l * m.experts + a]) - rank(m.home[l * m.experts + b]) || a - b)
  }
  return out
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

/** The picture in words, for a screen reader. */
export function summary(m: Matrix): string {
  const n = tally(m), cells = m.home.length
  const places = PLACES.filter((p) => n[p.home]).map((p) => `${p.label} ${int(n[p.home])} (${Math.round((n[p.home] / cells) * 100)}%)`)
  const used = m.heat.reduce((sum, h) => sum + (h ? 1 : 0), 0)
  return `${int(cells)} experts in ${m.layers} layers. ${places.join(", ")}. ${int(used)} used in the last ${int(m.window)} s.`
}

/* ---- the picture's geometry: a tile a layer, its experts as small squares. All sizes are whole device pixels ---- */

export interface Tiles {
  count: number; perRow: number; cols: number; rows: number
  size: number; gap: number; tileW: number; tileH: number; stepX: number; stepY: number
  /** Above a tile (its name) and, below it, the space before the share bar and the bar. */
  label: number; under: number; bar: number
  width: number; height: number
}

/**
 * `count` tiles in `room` CSS pixels of width on a screen `screen` high: the tiles a row that give the largest squares while
 * the whole stays under three quarters of the screen; a phone has two a row, a single tile fills the width.
 */
export function tiles(count: number, experts: number, room: number, screen: number, dpr: number): Tiles {
  const cols = 1 << Math.ceil(Math.log2(Math.sqrt(experts))), rows = Math.ceil(experts / cols)
  const px = (css: number) => Math.max(1, Math.round(css * dpr)), wide = Math.floor(room * dpr)
  const gap = px(count === 1 ? 2 : 1), label = px(18), under = px(3), bar = px(3), between = px(10), smallest = px(3)
  const fitW = (n: number) => Math.floor((Math.floor((wide - (n - 1) * between) / n) - (cols - 1) * gap) / cols)
  const fitH = (n: number, share: number) => Math.floor((Math.floor((screen * dpr * share) / Math.ceil(count / n)) - label - under - bar - between - (rows - 1) * gap) / rows)
  let perRow = 2, size = fitW(2)
  if (count === 1) {
    perRow = 1
    size = Math.min(fitW(1), Math.max(fitH(1, 0.6), smallest))
  } else if (room >= 600) {
    const options = [4, 6, 8, 12, 16]
    size = 0
    for (const n of options) {
      const s = Math.min(fitW(n), fitH(n, 0.75))
      if (s >= size) { size = s; perRow = n }
    }
    if (size < smallest) {      // a low window: as many a row as still show, and let the page scroll
      perRow = options.filter((n) => fitW(n) >= smallest).at(-1) ?? 4
      size = fitW(perRow)
    }
  }
  size = Math.max(size, px(2))
  const tileW = cols * size + (cols - 1) * gap, tileH = rows * size + (rows - 1) * gap
  // what the squares leave of the width goes between the tiles, up to a point
  const spread = perRow > 1 ? Math.max(between, Math.min(px(28), Math.floor((wide - perRow * tileW) / (perRow - 1)))) : 0
  const stepY = label + tileH + under + bar + between
  return { count, perRow, cols, rows, size, gap, tileW, tileH, stepX: tileW + spread, stepY, label, under, bar,
    width: perRow * tileW + (perRow - 1) * spread, height: Math.ceil(count / perRow) * stepY - between }
}

/** The top left corner of a square: `tile` counts from the first one shown, `slot` is its place inside, row by row. */
export const spot = (t: Tiles, tile: number, slot: number) => ({
  x: (tile % t.perRow) * t.stepX + (slot % t.cols) * (t.size + t.gap),
  y: Math.floor(tile / t.perRow) * t.stepY + t.label + Math.floor(slot / t.cols) * (t.size + t.gap),
})

/** What is at a point: a tile, and the square in it (a gap belongs to the square before it; null: the tile's name). */
export function hit(t: Tiles, x: number, y: number, experts: number): { tile: number; slot: number | null } | null {
  const col = Math.floor(x / t.stepX), tile = Math.floor(y / t.stepY) * t.perRow + col
  const inX = x - col * t.stepX, inY = (y % t.stepY) - t.label
  if (x < 0 || y < 0 || col >= t.perRow || tile >= t.count || inX >= t.tileW || inY >= t.tileH) return null
  if (inY < 0) return { tile, slot: null }
  const slot = Math.floor(inY / (t.size + t.gap)) * t.cols + Math.floor(inX / (t.size + t.gap))
  return slot < experts ? { tile, slot } : null
}
