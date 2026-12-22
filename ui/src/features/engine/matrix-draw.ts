// Paints the expert tiles straight into the canvas's pixels: 24,576 squares are far too many to draw one call each.
import { PLACES, spot, type Matrix, type Tiles } from "./matrix"

export type RGB = readonly number[]

export interface Look {
  /** The layer of each tile, in order. */
  layers: number[]
  /** Which expert stands in each slot (see `columns`). */
  order: Uint16Array
  /** Show use as brightness, or only the place. */
  use: boolean
  /** Show one place alone (its home byte). */
  only: number | null
  /** Cells that have just moved. */
  lit: Set<number>
  /** The colour of each home byte, the text colour, and whether the page is dark. */
  tones: RGB[]; fg: RGB; dark: boolean
}

const LEVELS = 16, HOT = 11
/** For a heat byte: 0 unused, 1..15 more and more used. */
const LEVEL = Uint8Array.from({ length: 256 }, (_, heat) => (heat ? 1 + Math.floor(((heat - 1) * (LEVELS - 1)) / 255) : 0))

/** One pixel of an ImageData seen as 32-bit words (little-endian, as every browser here is). */
export const pixel = ([r, g, b]: RGB, alpha: number) => ((Math.round(alpha * 255) << 24) | (b << 16) | (g << 8) | r) >>> 0

export function paint(out: Uint32Array, width: number, m: Matrix, t: Tiles, look: Look): void {
  const { size, gap, cols, rows } = t, step = size + gap
  const box = (x: number, y: number, w: number, h: number, value: number) => {
    for (let row = y; row < y + h; row++) {
      const from = row * width + x, to = from + w
      // fill() is many times faster on a long run, a plain loop on the few pixels of a square or a gap
      if (w > 32) out.fill(value, from, to)
      else for (let i = from; i < to; i++) out[i] = value
    }
  }
  const dim = (home: number) => look.only !== null && look.only !== home

  // the few colours there are, made once: a place at a level of use
  const squares = new Uint32Array(5 * LEVELS), glows = new Uint32Array(5 * LEVELS), rims = new Uint32Array(5 * LEVELS)
  // squares large enough (one layer, enlarged) get an edge a little brighter than their face, like a block seen from the front
  const rim = t.count === 1 && size >= 8 ? Math.max(1, Math.round(size / 20)) : 0
  const rimX: number[] = [], rimY: number[] = [], rimValue: number[] = []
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
  const moving = pixel(look.fg, 1), lit = look.lit.size ? look.lit : null
  const hotX: number[] = [], hotY: number[] = [], hotGlow: number[] = []

  out.fill(0)
  for (let tile = 0; tile < look.layers.length; tile++) {
    const base = look.layers[tile] * m.experts, { x, y } = spot(t, tile, 0), count = [0, 0, 0, 0, 0]
    // one line of pixels for each row of squares, copied down to the squares' height
    for (let r = 0, slot = 0; r < rows; r++) {
      const cy = y + r * step, line = cy * width + x
      for (let c = 0; c < cols && slot < m.experts; c++, slot++) {
        const i = base + look.order[base + slot], home = m.home[i], key = home * LEVELS + LEVEL[m.heat[i]]
        const moved = lit !== null && lit.has(i), value = moved ? moving : squares[key]
        for (let p = line + c * step, end = p + size; p < end; p++) out[p] = value
        count[home]++
        if (glows[key] && !moved) { hotX.push(x + c * step); hotY.push(cy); hotGlow.push(glows[key]) }
        if (rim && !moved) { rimX.push(x + c * step); rimY.push(cy); rimValue.push(rims[key]) }
      }
      for (let k = 1; k < size; k++) out.copyWithin(line + k * width, line, line + t.tileW)
    }
    // under the tile, how its experts are shared among the places
    let from = 0
    for (const p of PLACES) {
      const left = Math.round((from / m.experts) * t.tileW), right = Math.round(((from += count[p.home]) / m.experts) * t.tileW)
      box(x + left, y + t.tileH + t.under, right - left, t.bar, pixel(look.tones[p.home], dim(p.home) ? 0.12 : 0.8))
    }
  }
  for (let n = 0; n < rimValue.length; n++) {
    const x = rimX[n], y = rimY[n], value = rimValue[n]
    box(x, y, size, rim, value); box(x, y + size - rim, size, rim, value)
    box(x, y, rim, size, value); box(x + size - rim, y, rim, size, value)
  }
  // the glows last: they lie in the gaps only, a frame around the square (cut at the picture's edge)
  for (let n = 0; n < hotGlow.length; n++) {
    const x = hotX[n], y = hotY[n], value = hotGlow[n], left = Math.max(0, x - gap), wide = Math.min(width, x + size + gap) - left
    box(left, y - gap, wide, gap, value)
    if ((y + size + gap) * width <= out.length) box(left, y + size, wide, gap, value)
    box(left, y, x - left, size, value)
    box(x + size, y, left + wide - x - size, size, value)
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
