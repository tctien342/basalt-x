// Paints the expert grid straight into the canvas's pixels: far faster than a drawing call for each square.
import { NONE, PLACES, square, type Grid, type Squares } from "./matrix"

export type RGB = readonly number[]

export interface Look {
  /** Show use as brightness, or only the place. */
  use: boolean
  /** Show one place alone (its home byte). */
  only: number | null
  /** The squares (`first` + place in the grid) with an expert that has just moved, and how bright each still is, 1 to 0. */
  lit: ReadonlyMap<number, number>
  /** The colour of each home byte, the text colour, and whether the page is dark. */
  tones: RGB[]; fg: RGB; dark: boolean
}

const LEVELS = 16, HOT = 11
/** For a heat byte: 0 unused, 1..15 more and more used. */
const LEVEL = Uint8Array.from({ length: 256 }, (_, heat) => (heat ? 1 + Math.floor(((heat - 1) * (LEVELS - 1)) / 255) : 0))

/** One pixel of an ImageData seen as 32-bit words (little-endian, as every browser here is). */
export const pixel = ([r, g, b]: RGB, alpha: number) => ((Math.round(alpha * 255) << 24) | (b << 16) | (g << 8) | r) >>> 0

/** Between two pixels, the alpha too. */
const between = (a: number, b: number, k: number) => {
  let out = 0
  for (const at of [0, 8, 16, 24]) { const from = (a >>> at) & 255; out |= Math.round(from + (((b >>> at) & 255) - from) * k) << at }
  return out >>> 0
}

export function paint(out: Uint32Array, g: Grid, cells: Squares, look: Look): void {
  const { width, gap } = g
  const box = (x: number, y: number, w: number, h: number, value: number) => {
    const left = Math.max(0, x), right = Math.min(width, x + w)         // (a glow at the edge is cut)
    for (let row = Math.max(0, y); row < Math.min(g.height, y + h); row++) {
      const from = row * width + left, to = row * width + right
      // fill() is many times faster on a long run, a plain loop on the few pixels of a square or a gap
      if (w > 32) out.fill(value, from, to)
      else for (let i = from; i < to; i++) out[i] = value
    }
  }
  const dim = (home: number) => look.only !== null && look.only !== home

  // the few colours there are, made once: a place at a level of use
  const squares = new Uint32Array(5 * LEVELS), glows = new Uint32Array(5 * LEVELS), rims = new Uint32Array(5 * LEVELS)
  for (const p of PLACES) {
    const tone = look.tones[p.home]
    for (let lv = 0; lv < LEVELS; lv++) {
      // the little used stay quiet, so that the busy ones are what the eye finds
      const alpha = !look.use ? 0.88 : lv ? 0.24 + 0.76 * (lv / (LEVELS - 1)) ** 1.7 : look.dark ? 0.13 : 0.15
      // the busiest burn towards white on a dark page (deepen on a light one), and glow into the gaps around them
      const hot = look.use && lv >= HOT && !dim(p.home) ? lv - HOT + 1 : 0
      const colour = hot ? tone.map((c) => Math.round(look.dark ? c + (255 - c) * 0.09 * hot : c * (1 - 0.06 * hot))) : tone
      squares[p.home * LEVELS + lv] = pixel(colour, dim(p.home) ? 0.07 : hot ? 1 : alpha)
      glows[p.home * LEVELS + lv] = hot ? pixel(tone, 0.14 + 0.1 * hot) : 0
      rims[p.home * LEVELS + lv] = pixel(colour, dim(p.home) ? 0.14 : hot ? 1 : Math.min(1, alpha + 0.2))
    }
  }
  // an enlarged layer's squares get an edge a little brighter than their face, like a block seen from the front
  const size = g.step - gap, rim = g.bar && size >= 8 ? Math.max(1, Math.round(size / 20)) : 0
  const lamp = pixel(look.fg, 1), hot: number[] = [], bright: [number, number][] = [], count = [0, 0, 0, 0, 0]

  out.fill(0)
  for (let slot = 0; slot < cells.home.length; slot++) {
    const home = cells.home[slot]
    if (home === NONE) continue
    const { x, y, w, h } = square(g, slot % g.cols, Math.floor(slot / g.cols)), key = home * LEVELS + LEVEL[cells.heat[slot]]
    const light = look.lit.get(cells.first + slot) ?? 0
    count[home]++
    const lamplit = (value: number) => (light > 0 ? between(value, lamp, light) : value)
    if (rim) box(x, y, w, h, lamplit(rims[key]))
    box(x + rim, y + rim, w - 2 * rim, h - 2 * rim, lamplit(squares[key]))
    if (light > 0) bright.push([slot, light])
    else if (glows[key]) hot.push(slot)
  }
  // the glows last: they lie in the gaps only, a frame around the square
  const frame = (slot: number, value: number) => {
    const { x, y, w, h } = square(g, slot % g.cols, Math.floor(slot / g.cols))
    box(x - gap, y - gap, w + 2 * gap, gap, value)
    box(x - gap, y + h, w + 2 * gap, gap, value)
    box(x - gap, y, gap, h, value)
    box(x + w, y, gap, h, value)
  }
  for (const slot of hot) frame(slot, glows[cells.home[slot] * LEVELS + LEVEL[cells.heat[slot]]])
  for (const [slot, light] of bright) frame(slot, pixel(look.fg, 0.6 * light))
  // under an enlarged layer, how its experts are shared among the places
  if (g.bar) {
    let from = 0
    for (const p of PLACES) {
      const left = Math.round((from / cells.home.length) * width), right = Math.round(((from += count[p.home]) / cells.home.length) * width)
      box(left, g.height - g.bar, right - left, g.bar, pixel(look.tones[p.home], dim(p.home) ? 0.12 : 0.8))
    }
  }
}

/** The tokens' colours as sRGB bytes, read off a canvas because it understands every way CSS writes a colour. */
export function colours(): { tones: RGB[]; fg: RGB } {
  const ctx = document.createElement("canvas").getContext("2d", { willReadFrequently: true })
  const style = getComputedStyle(document.documentElement)
  const read = (token: string): RGB => {
    if (!ctx) return [128, 128, 128]
    ctx.clearRect(0, 0, 1, 1)
    ctx.fillStyle = style.getPropertyValue(token).trim()
    ctx.fillRect(0, 0, 1, 1)
    return [...ctx.getImageData(0, 0, 1, 1).data.slice(0, 3)]
  }
  const tones: RGB[] = []
  for (const p of PLACES) tones[p.home] = read(p.token)
  return { tones, fg: read("--fg") }
}
