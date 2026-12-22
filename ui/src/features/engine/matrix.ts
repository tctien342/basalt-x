// The expert matrix's data (GET /v1/engine/experts), without React. A cell is one routed expert: a layer a row.
import type { ExpertsResponse } from "@/api/types"
import { int } from "@/lib/format"

/** The `home` bytes in the order the console lists them; `token` is the colour. */
export const PLACES = [
  { home: 0, label: "Card 0", token: "--gpu0" },
  { home: 1, label: "Card 1", token: "--matrix-gpu1" },
  { home: 3, label: "CPU, cached", token: "--matrix-cached" },
  { home: 2, label: "CPU", token: "--ram" },
  { home: 4, label: "In the file", token: "--matrix-file" },
]
const placeOf = (home: number) => PLACES.find((p) => p.home === home)
const rank = (home: number) => PLACES.findIndex((p) => p.home === home)

export interface Matrix { layers: number; experts: number; home: Uint8Array; heat: Uint8Array; window: number }

const unpack = (text: string) => Uint8Array.from(atob(text), (c) => c.charCodeAt(0))

/** null when the bytes do not fit the shape. */
export function decode(r: ExpertsResponse): Matrix | null {
  try {
    const home = unpack(r.home), heat = unpack(r.heat), cells = r.layers * r.experts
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
