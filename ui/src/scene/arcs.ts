/**
 * The lightning of a token that uses as many experts as it needs, without WebGL: it jumps from expert to expert inside one layer, always to the nearest that is
 * still dark, and forks where that is shorter. How many experts there are is measured, which they are is made up. For the 3D picture, the flat one and the drawing that explains it.
 */

/** Seconds a jump takes, how long it glows after it, and how often a second its way changes. */
export const JUMP = 0.045, GLOW = 0.65, SHAPES = 11
/** A jump between two of the places, by their numbers; `wait`: so many jumps come before it. */
export interface Arc { from: number; to: number; wait: number }

/** The jumps that join all places, from the first one on. */
export function arcs(places: readonly (readonly number[])[]): Arc[] {
  const wait = [0], out: Arc[] = [], open = new Set(places.map((_, i) => i).slice(1)), far = (a: number, b: number) => places[a].reduce((sum, v, n) => sum + (v - places[b][n]) ** 2, 0)
  while (open.size) {
    let best: Arc | null = null, least = Infinity
    for (const to of open) for (let from = 0; from < places.length; from++) if (wait[from] !== undefined && far(from, to) < least) { least = far(from, to); best = { from, to, wait: wait[from] } }
    if (!best) break
    out.push(best); wait[best.to] = best.wait + 1; open.delete(best.to)
  }
  return out
}
/** How bright a jump is, by its age in seconds: 0 before it sets off. */
export const glare = (age: number): number => (age <= 0 || age >= GLOW ? 0 : (1 - age / GLOW) ** 1.4)
/** The way of a jump on a flat drawing: a line that breaks off to the sides. The same for the same `seed`. */
export function zigzag(a: readonly [number, number], b: readonly [number, number], seed: number, breaks = 4): [number, number][] {
  const chance = (n: number) => { const v = Math.sin((seed + n) * 12.9898) * 43758.5453; return v - Math.floor(v) }
  return Array.from({ length: breaks + 1 }, (_, i): [number, number] => { const u = i / breaks, off = i && i < breaks ? (chance(i) - 0.5) * 0.55 : 0; return [a[0] + (b[0] - a[0]) * u - (b[1] - a[1]) * off, a[1] + (b[1] - a[1]) * u + (b[0] - a[0]) * off] })
}
