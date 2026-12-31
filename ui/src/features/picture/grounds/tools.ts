// What several grounds need.
import type { At, Ctx } from "../ground"

export const tint = (hex: string, a: number): string => `${hex}${Math.round(Math.min(1, Math.max(0, a)) * 255).toString(16).padStart(2, "0")}`
export const mix = (a: number, b: number, k: number): number => a + (b - a) * k
export const smooth = (from: number, to: number, v: number): number => { const k = Math.min(1, Math.max(0, (v - from) / (to - from))); return k * k * (3 - 2 * k) }
/** How loud a ground may be at a point: 0 where words stand, 1 from `far` on; without cards the way there is long, so that no edge is seen. */
export const loud = (at: At, x: number, y: number, far = 130): number => smooth(14, at.cards.length ? far : Math.max(far, 290), at.away(x, y))
/** Smooth chance over the plane, -1..1, about one hill in each unit; `bumps` layers of finer ones. */
export function noise(random: () => number): (x: number, y: number, bumps?: number) => number {
  const p = Array.from({ length: 256 }, (_, i) => i)
  for (let i = 255; i > 0; i--) { const j = Math.floor(random() * (i + 1)); [p[i], p[j]] = [p[j], p[i]] }
  const g = (ix: number, iy: number, x: number, y: number) => { const a = (p[(p[ix & 255] + iy) & 255] / 256) * Math.PI * 2; return Math.cos(a) * (x - ix) + Math.sin(a) * (y - iy) }, ease = (t: number) => t * t * t * (t * (t * 6 - 15) + 10)
  const one = (x: number, y: number) => { const ix = Math.floor(x), iy = Math.floor(y), u = ease(x - ix), v = ease(y - iy); return 1.5 * mix(mix(g(ix, iy, x, y), g(ix + 1, iy, x, y), u), mix(g(ix, iy + 1, x, y), g(ix + 1, iy + 1, x, y), u), v) }
  return (x, y, bumps = 1) => { let sum = 0, high = 1, all = 0; for (let i = 0; i < bumps; i++) { sum += one(x, y) * high; all += high; x = x * 2 + 17.3; y = y * 2 + 9.1; high /= 2 } return sum / all }
}
/** The whole size in one colour, or in several from the top (`to` "right": from the left). */
export function wash(x: Ctx, { w, h }: At, colours: string[], to: "down" | "right" | "corner" = "down"): void {
  const g = x.createLinearGradient(0, 0, to === "down" ? 0 : w, to === "right" ? 0 : h)
  colours.forEach((c, i) => g.addColorStop(colours.length > 1 ? i / (colours.length - 1) : 0, c))
  x.fillStyle = g; x.fillRect(0, 0, w, h)
}
export function glow(x: Ctx, px: number, py: number, r: number, hex: string, a: number): void {
  const g = x.createRadialGradient(px, py, 0, px, py, r)
  for (const [k, v] of [[0, 1], [0.25, 0.72], [0.5, 0.36], [0.75, 0.1], [1, 0]]) g.addColorStop(k, tint(hex, a * v))
  x.fillStyle = g; x.fillRect(px - r, py - r, 2 * r, 2 * r)
}
/** Lines at the levels of a field, by marching squares; one path for each level. */
export function contours(field: (x: number, y: number) => number, w: number, h: number, step: number, levels: number[]): Path2D[] {
  const cols = Math.ceil(w / step) + 1, rows = Math.ceil(h / step) + 1, v = new Float32Array(cols * rows), out = levels.map(() => new Path2D())
  for (let r = 0; r < rows; r++) for (let c = 0; c < cols; c++) v[r * cols + c] = field(c * step, r * step)
  for (let r = 0; r + 1 < rows; r++) for (let c = 0; c + 1 < cols; c++) {
    const a = v[r * cols + c], b = v[r * cols + c + 1], d = v[(r + 1) * cols + c], e = v[(r + 1) * cols + c + 1], low = Math.min(a, b, d, e), high = Math.max(a, b, d, e), X = c * step, Y = r * step
    levels.forEach((l, i) => {
      if (l < low || l >= high) return
      const cut: [number, number][] = [], on = (p: number, q: number, x0: number, y0: number, x1: number, y1: number) => { if ((p <= l) !== (q <= l)) { const k = (l - p) / (q - p); cut.push([X + mix(x0, x1, k) * step, Y + mix(y0, y1, k) * step]) } }
      on(a, b, 0, 0, 1, 0); on(b, e, 1, 0, 1, 1); on(d, e, 0, 1, 1, 1); on(a, d, 0, 0, 0, 1)
      for (let k = 0; k + 1 < cut.length; k += 2) { out[i].moveTo(...cut[k]); out[i].lineTo(...cut[k + 1]) }
    })
  }
  return out
}
/** Lays the ground's own colour softly over the places where words stand, for patterns that go on under them. */
export function veil(x: Ctx, at: At, hex: string, a = 0.9, places = [at.title, ...at.foot]): void {
  const [r, g, b] = rgb(hex)
  for (const p of places) {
    const far = at.cards.length ? 90 : 290, X = p.x - far, Y = p.y - far, W = p.w + 2 * far, H = p.h + 2 * far, k = 80 / Math.max(W, H), w = Math.ceil(W * k), h = Math.ceil(H * k), c = new OffscreenCanvas(w, h), y = c.getContext("2d")!, d = y.createImageData(w, h)
    for (let q = 0, i = 0; q < h; q++) for (let c = 0; c < w; c++, i += 4) { const px = X + ((c + 0.5) / w) * W, py = Y + ((q + 0.5) / h) * H, away = Math.hypot(Math.max(p.x - px, 0, px - p.x - p.w), Math.max(p.y - py, 0, py - p.y - p.h)); d.data[i] = r; d.data[i + 1] = g; d.data[i + 2] = b; d.data[i + 3] = 255 * a * (1 - smooth(far * 0.12, far * 0.92, away)) }
    y.putImageData(d, 0, 0); x.imageSmoothingEnabled = true; x.imageSmoothingQuality = "high"; x.drawImage(c, X, Y, W, H)
  }
}
/** A place for something that should be seen: in none of the cards and not near words. */
export function clear(at: At, of: () => [number, number], r: number): [number, number] {
  let p = of()
  for (let i = 0; i < 60 && (at.near(...p).far < r || at.away(...p) < r + 90); i++) p = of()
  return p
}
/** The whole size from a colour at each point; coarser than the pixels, for what is soft or would cost too much. */
export function raster(x: Ctx, at: At, most: number, colour: (x: number, y: number) => readonly [number, number, number]): void {
  const k = Math.min(at.scale, Math.sqrt(most / (at.w * at.h))), w = Math.ceil(at.w * k), h = Math.ceil(at.h * k), c = new OffscreenCanvas(w, h), y = c.getContext("2d")!, d = y.createImageData(w, h)
  for (let r = 0, i = 0; r < h; r++) for (let q = 0; q < w; q++, i += 4) { const v = colour(((q + 0.5) / w) * at.w, ((r + 0.5) / h) * at.h); d.data[i] = v[0]; d.data[i + 1] = v[1]; d.data[i + 2] = v[2]; d.data[i + 3] = 255 }
  y.putImageData(d, 0, 0)
  x.imageSmoothingEnabled = true; x.imageSmoothingQuality = "high"; x.drawImage(c, 0, 0, at.w, at.h)
}
export const rgb = (hex: string): [number, number, number] => [parseInt(hex.slice(1, 3), 16), parseInt(hex.slice(3, 5), 16), parseInt(hex.slice(5, 7), 16)]
/** A colour between several, `v` 0..1. */
export function ramp(hexes: string[]): (v: number) => [number, number, number] {
  const all = hexes.map(rgb), n = all.length - 1
  return (v) => { const p = Math.min(1, Math.max(0, v)) * n, i = Math.min(n - 1, Math.floor(p)), k = p - i, a = all[i], b = all[i + 1]; return [mix(a[0], b[0], k), mix(a[1], b[1], k), mix(a[2], b[2], k)] }
}
export const css = (c: readonly number[], a = 1): string => `rgb(${c[0].toFixed(0)} ${c[1].toFixed(0)} ${c[2].toFixed(0)} / ${a})`
