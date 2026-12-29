/**
 * The sandboxes around the engine in the 3D picture, without WebGL: a cube of glass for every conversation in which the engine ran tools of its own in the last five minutes.
 *
 * Measured (`sandboxes` of the server's status): how many there are, which of them run a tool this moment, which belong to a chat that still goes on, how long the others have rested.
 * Made up: the place of a cube, the small cubes in it, which slide into free cells while a tool runs, and the experts that its wind reaches.
 */
import { SIDE } from "./training"

/** `slot`: whose colour it has while its chat goes on, null when that is not known. `rest`: 0..1 of the time it still stays without use. `ran`: how many calls so far. */
export interface Bench { id: string; running: boolean; busy: boolean; slot: number | null; rest: number; ran: number }
type V3 = readonly number[]

export const FLOOR = -SIDE / 2 - 1.9
/** How the camera of the large picture stands: turned, tilted, how near, the height it looks at; and how far away it is. */
export const STAND = [-0.62, 0.36, 0.86, -1.25] as const, AWAY = 20
/** A place as it is seen from there, in the world: right and up from the middle, in units of the middle's distance, and how far away. */
export function seen(x: number, y: number, far: number): V3 {
  const [turn, tilt, , high] = STAND, s = Math.sin(turn), c = Math.cos(turn), t = Math.sin(tilt), k = Math.cos(tilt), a = (x * far) / AWAY, b = (y * far) / AWAY, d = AWAY - far
  return [c * a - s * t * b + s * k * d, k * b + t * d + high, -s * a - c * t * b + c * k * d]
}
/** Around the outline of blocks, shell and table, so that no cube stands before them; the free corner at the upper right belongs to the log lines. The best seen first. */
export const PLACES: readonly V3[] = ([
  [-6.6, -4.9, 17], [6.75, -4, 19], [-6.3, 5, 20], [4.1, -5.35, 16.5], [-3.7, -5.45, 16.5], [7, -1.6, 22], [-3.9, 5.7, 21], [-7.2, -2.9, 18], [7, 0.9, 24], [0.2, -5.9, 16], [2.15, -5.8, 16], [-7.6, 3.1, 20],
] as const).map(([x, y, far]) => seen(x, y, far))
/** Half of a cube's edge. */
export const HALF = 0.5

/** Numbers of a cube, large or small: its middle (3), half its edge; its colour (3), its light; how much it works. */
export const CUBE = 9
/** The small cubes stand in `SIDES` cells each way, and most cells are free. `CELL`: from one cell to the next, `PART`: half of a small cube's edge, both in halves of the large one. */
export const SIDES = 3, SMALL = 12, CELL = 0.57, PART = 0.235
/** Numbers of a strand of the wind: from (3), its own number; to (3), how far its head is; its colour (3), its breadth. */
export const GUST = 12, LONG = 0.42
const CELLS = SIDES ** 3, SWAP = 0.5, MOST = 90, FLIGHT = 1.5, A_SECOND = 9, ease = (u: number) => u * u * (3 - 2 * u)
/** The cells that touch this one with a side. */
export function beside(cell: number): number[] {
  const at = [cell % SIDES, Math.floor(cell / SIDES) % SIDES, Math.floor(cell / SIDES ** 2)]
  return at.flatMap((v, axis) => [-1, 1].filter((d) => v + d >= 0 && v + d < SIDES).map((d) => cell + d * SIDES ** axis))
}
/** Where a strand is, `u` of its way from one end to the other: in a bow, and turning about it. As GUST_VS in glsl.ts. */
export function gustAt(from: ArrayLike<number>, to: ArrayLike<number>, own: number, u: number, time: number): [number, number, number] {
  const d = [0, 1, 2].map((n) => to[n] - from[n]), far = Math.hypot(d[0], d[1], d[2]) || 1, flat = Math.hypot(d[0], d[2]) || 1e-3
  const s = [-d[2] / flat, 0, d[0] / flat], t = [(d[1] * s[2]) / far, (d[2] * s[0] - d[0] * s[2]) / far, (-d[1] * s[0]) / far], g = own * 6.283, bow = Math.sin(Math.PI * u), turn = u * 8 + g * 3 - time * 1.4
  const a = bow * (Math.cos(g) * 0.16 * far + Math.cos(turn) * 0.16), b = bow * (Math.sin(g) * 0.16 * far + Math.sin(turn) * 0.16)
  return [0, 1, 2].map((n) => from[n] + d[n] * u + s[n] * a + t[n] * b) as [number, number, number]
}

const hash = (id: string) => { let h = 2166136261; for (const c of id) h = Math.imul(h ^ c.charCodeAt(0), 16777619); return h >>> 0 }
/** How bright a cube is that does not work: full while its chat goes on, then less and less until it goes. */
export const glows = (b: Bench) => (b.busy || b.running ? 1 : 0.28 + 0.5 * Math.min(1, Math.max(0, b.rest)))

interface Part { /** Its cell, or the one it goes to. */ to: number; from: number; /** 0..1 of its way. */ u: number; light: number }
interface Gust { from: V3; to: V3; own: number; head: number; pace: number; hue: number[]; wide: number; /** The block it blows to, -1 when it comes from there. */ block: number }
interface Cube { id: string; place: number; there: number; work: number; flash: number; hue: number[]; ran: number; parts: Part[]; wait: number; due: number; inward: boolean }

/** `places`: where cubes may stand; a small drawing has its own. */
export function createBenches(still: boolean, random: () => number = Math.random, places: readonly V3[] = PLACES, half = HALF) {
  const large = new Float32Array(places.length * CUBE), small = new Float32Array(places.length * SMALL * CUBE), wind = new Float32Array(MOST * GUST)
  let cubes: Cube[] = [], gusts: Gust[] = []
  const works = (c: Cube) => Math.max(c.work, c.flash * 0.8), middle = (SIDES - 1) / 2
  /** A strand between a cube and one of the experts that are near to it, by turns there and back. */
  const blow = (c: Cube, blocks: readonly V3[], head: number) => {
    if (!blocks.length || gusts.length >= MOST) return
    const at = places[c.place], far = (b: number) => Math.hypot(...blocks[b].map((v, n) => v - at[n]))
    const block = Array.from({ length: 7 }, () => Math.min(blocks.length - 1, Math.floor(random() * blocks.length))).reduce((a, b) => (far(b) < far(a) ? b : a))
    const own = at.map((v) => v + (random() - 0.5) * half * 1.3), g = random()
    c.inward = !c.inward
    gusts.push({ from: c.inward ? own : blocks[block], to: c.inward ? blocks[block] : own, own: random(), head, pace: (0.8 + 0.4 * random()) / FLIGHT, hue: [...c.hue], wide: 0.65 + 0.9 * g * g, block: c.inward ? block : -1 })
  }
  return {
    get working() { return gusts.length > 0 || cubes.some((c) => c.work > 0.02 || c.parts.some((p) => p.u < 1)) },
    /** `hues`: three numbers a slot. `rest`: the colour of a cube whose chat is over. `dim`: 0..1, the engine sleeps. `blocks`: where the experts stand. `hit`: a strand has reached one. */
    step(dt: number, all: readonly Bench[], hues: readonly number[], rest: V3, dim: number, blocks: readonly V3[] = [], hit?: (block: number, hue: readonly number[]) => void) {
      const toward = (speed: number) => (still ? 1 : 1 - Math.exp(-dt * speed))
      for (const b of all) if (!cubes.some((c) => c.id === b.id)) {
        // the first ones stand where they are seen best
        const place = places.findIndex((_, i) => cubes.every((c) => c.place !== i)), seed = hash(b.id), any = (i: number) => (Math.imul(seed + i * 7919, 2654435761) >>> 8) % 1000
        if (place < 0) continue
        const cells = Array.from({ length: CELLS }, (_, i) => i).sort((p, q) => any(p) - any(q) || p - q).slice(0, SMALL)
        cubes.push({ id: b.id, place, wait: 0, due: 0, inward: false, parts: cells.map((to, i) => ({ to, from: to, u: 1, light: any(i + 50) < 400 ? 1 : 0.35 })), there: 0, work: 0, flash: 0, hue: [...rest], ran: b.ran })
      }
      if (still) gusts = []
      cubes = cubes.filter((c) => {
        const b = all.find((x) => x.id === c.id), to = b ? glows(b) * (1 - 0.6 * dim) : 0, hue = b?.busy && b.slot !== null ? hues.slice(b.slot * 3, b.slot * 3 + 3) : rest
        c.there += (to - c.there) * toward(2.2); c.work += ((b?.running ? 1 : 0) - c.work) * toward(b?.running ? 6 : 1.6)
        // a call shorter than the time between two looks is seen as well
        if (b && b.ran > c.ran) c.flash = 1
        if (b) c.ran = b.ran
        c.flash *= still ? 0 : Math.exp(-dt * 1.3)
        c.hue = c.hue.map((v, n) => v + ((hue[n] ?? v) - v) * toward(3))
        for (const p of c.parts) p.u = Math.min(1, p.u + dt / SWAP)
        const much = works(c)
        if (still) { for (let n = 0; n < 4 && b?.running; n++) blow(c, blocks, 0.75 + 0.1 * n) }
        else if (much > 0.3) {
          if ((c.wait -= dt) <= 0) {
            const p = c.parts[Math.floor(random() * SMALL) % SMALL], free = beside(p.to).filter((cell) => c.parts.every((q) => q.to !== cell && (q.u >= 1 || q.from !== cell)))
            if (p.u >= 1 && free.length) { p.from = p.to; p.to = free[Math.floor(random() * free.length) % free.length]; p.u = 0 }
            c.wait = 0.05 + 0.09 * random()
          }
          for (c.due += dt * A_SECOND * much; c.due >= 1; c.due--) blow(c, blocks, 0)
        }
        return b || c.there > 0.01
      })
      gusts = gusts.filter((g) => {
        const was = g.head
        g.head += dt * g.pace * (1 + LONG)
        if (g.block >= 0 && was < 1 && g.head >= 1) hit?.(g.block, g.hue)
        return g.head < 1 + LONG
      })
    },
    /** The large cubes, by where they stand; `keep` picks some of them by their middle. */
    large(keep: (at: V3) => boolean = () => true): Float32Array {
      const some = cubes.filter((c) => keep(places[c.place]))
      some.forEach((c, i) => large.set([...places[c.place], half, ...c.hue, c.there, works(c)], i * CUBE))
      return large.subarray(0, some.length * CUBE)
    },
    /** The small cubes of the same ones, `SMALL` each. `depth`: how far away a place is; the farthest come first, so that nearer glass covers them. */
    small(keep: (at: V3) => boolean = () => true, depth?: (at: V3) => number): Float32Array {
      const rows: { far: number; row: number[] }[] = []
      for (const c of cubes) if (keep(places[c.place])) for (const p of c.parts) {
        const u = ease(p.u), at = [0, 1, 2].map((axis) => { const cell = (n: number) => (Math.floor(n / SIDES ** axis) % SIDES) - middle; return places[c.place][axis] + (cell(p.from) + (cell(p.to) - cell(p.from)) * u) * CELL * half })
        const go = works(c)
        rows.push({ far: depth ? depth(at) : 0, row: [...at, PART * half, ...c.hue, c.there * Math.min(1, p.light * (0.55 + 0.45 * go) + 0.4 * go * Math.sin(Math.PI * p.u)), go] })
      }
      if (depth) rows.sort((a, b) => b.far - a.far)
      rows.forEach(({ row }, i) => small.set(row, i * CUBE))
      return small.subarray(0, rows.length * CUBE)
    },
    /** The strands under way. */
    wind(): Float32Array {
      gusts.forEach((g, i) => wind.set([...g.from, g.own, ...g.to, g.head, ...g.hue, g.wide], i * GUST))
      return wind.subarray(0, gusts.length * GUST)
    },
  }
}
