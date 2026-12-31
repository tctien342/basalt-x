// The ground of the picture: basalt columns seen from above, as cooling stone cracks into them. The same seed gives the same field.

export type Point = [x: number, y: number]
export interface Box { x: number; y: number; w: number; h: number }
/** `high`: 0..1, how far it stands up. `luck`: 0..1, its own for whatever should differ from one to the next. */
export interface Stone { at: Point; edge: Point[]; high: number; luck: number }

/** mulberry32 */
export function dice(seed: number): () => number {
  let a = seed >>> 0
  return () => { a = (a + 0x6d2b79f5) | 0; let t = Math.imul(a ^ (a >>> 15), 1 | a); t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t; return ((t ^ (t >>> 14)) >>> 0) / 4294967296 }
}

/** What of a shape lies nearer to `a` than to `b`. */
function nearer(edge: Point[], a: Point, b: Point): Point[] {
  const mx = (a[0] + b[0]) / 2, my = (a[1] + b[1]) / 2, dx = b[0] - a[0], dy = b[1] - a[1], side = (p: Point) => (p[0] - mx) * dx + (p[1] - my) * dy, out: Point[] = []
  edge.forEach((p, i) => {
    const q = edge[(i + 1) % edge.length], s = side(p), t = side(q)
    if (s <= 0) out.push(p)
    if ((s < 0 && t > 0) || (s > 0 && t < 0)) { const k = s / (s - t); out.push([p[0] + (q[0] - p[0]) * k, p[1] + (q[1] - p[1]) * k]) }
  })
  return out
}

/** Columns of about `size` over the whole of `w` x `h`. `loose`: 0 is a honeycomb, 1 is wild. */
export function stones(w: number, h: number, size: number, seed: number, loose = 0.55): Stone[] {
  const roll = dice(seed), rowH = size * 0.866, cols = Math.ceil(w / size) + 3, rows = Math.ceil(h / rowH) + 3, at: Point[][] = []
  for (let r = 0; r < rows; r++) at.push(Array.from({ length: cols }, (_, c): Point => [(c - 1 + (r % 2) / 2) * size + (roll() - 0.5) * size * loose, (r - 1) * rowH + (roll() - 0.5) * size * loose]))
  // steps in the field: a few long waves, cut into terraces
  const waves = Array.from({ length: 4 }, () => ({ x: (roll() - 0.5) * 0.011, y: (roll() - 0.5) * 0.011, p: roll() * 7 }))
  const out: Stone[] = []
  for (let r = 0; r < rows; r++) for (let c = 0; c < cols; c++) {
    const p = at[r][c], s = size * 2
    let edge: Point[] = [[p[0] - s, p[1] - s], [p[0] + s, p[1] - s], [p[0] + s, p[1] + s], [p[0] - s, p[1] + s]]
    for (let i = r - 2; i <= r + 2; i++) for (let j = c - 2; j <= c + 2; j++) if ((i !== r || j !== c) && at[i]?.[j]) edge = nearer(edge, p, at[i][j])
    const sum = waves.reduce((a, v) => a + Math.sin(p[0] * v.x + p[1] * v.y + v.p), 0) / 4, luck = roll()
    out.push({ at: p, edge, high: Math.min(1, Math.max(0, Math.round((0.5 + sum * 0.6 + (luck - 0.5) * 0.35) * 6) / 6)), luck })
  }
  return out
}

/** The shape made smaller by `by` on every side. */
export function inset(edge: Point[], by: number): Point[] {
  let out = edge
  edge.forEach((p, i) => {
    const q = edge[(i + 1) % edge.length], dx = q[0] - p[0], dy = q[1] - p[1], l = Math.hypot(dx, dy)
    if (l < 0.01 || !out.length) return
    // the edges run clockwise on the canvas: inside is to their right
    const nx = -dy / l, ny = dx / l, on: Point = [p[0] + nx * by, p[1] + ny * by]
    out = nearer(out, [on[0] + nx, on[1] + ny], [on[0] - nx, on[1] - ny])
  })
  return out
}
/** With its corners taken off a little: stone, not glass. */
export function trace(x: CanvasPath & { beginPath(): void }, edge: Point[], round = 0): void {
  x.beginPath()
  if (edge.length < 3) return
  if (!round) { edge.forEach((p, i) => (i ? x.lineTo(...p) : x.moveTo(...p))); x.closePath(); return }
  const last = edge[edge.length - 1]
  x.moveTo((last[0] + edge[0][0]) / 2, (last[1] + edge[0][1]) / 2)
  edge.forEach((p, i) => { const q = edge[(i + 1) % edge.length]; x.arcTo(p[0], p[1], (p[0] + q[0]) / 2, (p[1] + q[1]) / 2, round) })
  x.closePath()
}
export const away = (p: Point, b: Box): number => Math.hypot(Math.max(b.x - p[0], 0, p[0] - b.x - b.w), Math.max(b.y - p[1], 0, p[1] - b.y - b.h))
