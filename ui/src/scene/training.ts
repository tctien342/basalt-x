/** The training in the 3D picture, without WebGL: how its light moves, where a name stands in the table, where lent blocks go. */
export type V3 = [number, number, number]

/** `start`: the trainer is loading. `learn`: it computes. `test`: the result is tried, forward only. `rest`: paused. The last three are how it ended. */
export type TrainingMode = "start" | "learn" | "test" | "rest" | "done" | "failed" | "stopped"
/** One name a knowledge pack teaches: a cell of the table. */
export interface Name { key: string; learnt: boolean }
export interface Training {
  /** A LoRA is the coil around the pipe, a pack the table under it. */
  kind: "lora" | "pack"
  mode: TrainingMode
  /** 0..1, how many of the steps are made. */
  done: number
  /** Steps of a LoRA, rounds of a pack. Each new one is a flash. */
  step: number
  names: readonly Name[]
}

export const LAYERS = 16, LENGTH = 10.5, SIDE = 4.4, CELL = 0.5
/** How far beyond the last layer a wave runs. */
const FAR = LENGTH / 2 + 2.5
const FORWARD = 2.2, BACK = 2.8, REST = 0.9   // seconds of a pass of the coil
const RISE = 1.1, UP = 0.9, DOWN = 1.1, FALL = 1.2, CALM = 0.7   // and of the table

const layerX = (i: number) => (i / (LAYERS - 1) - 0.5) * LENGTH

/** Places for n samples: square slabs, filled row by row. */
export function blocks(n: number): { side: number; at: V3[] } {
  const side = Math.max(1, Math.ceil(Math.sqrt(n / LAYERS))), step = SIDE / side, mid = (side - 1) / 2
  return { side, at: Array.from({ length: n }, (_, i): V3 => [layerX(Math.min(LAYERS - 1, Math.floor(i / (side * side)))), (mid - (Math.floor(i / side) % side)) * step, ((i % side) - mid) * step]) }
}

/** Where the blocks of the lent card go: out of the pipe, onto a deck of their own below it, in their layer. `by` is the way there. */
export function deck(at: readonly V3[], lent: readonly boolean[], side: number): { by: V3[]; top: number; bottom: number } {
  const step = SIDE / side, wide = side + 3, top = -SIDE / 2 - 1.5, taken = new Map<number, number>()
  let rows = 1
  const by = at.map((p, i): V3 => {
    if (!lent[i]) return [0, 0, 0]
    const n = taken.get(p[0]) ?? 0, row = Math.floor(n / wide)
    taken.set(p[0], n + 1); rows = Math.max(rows, row + 1)
    return [0, top - (row + 0.5) * step - p[1], ((n % wide) - (wide - 1) / 2) * step - p[2]]
  })
  return { by, top, bottom: top - rows * step }
}

/** A cell of the table for every name: always the same for the same name, never two in one, and apart while there is room. */
export function cells(keys: readonly string[]): [x: number, z: number][] {
  const big = keys.length > 150, cols = big ? 40 : 30, rows = big ? 28 : 20, all = cols * rows, taken = new Set<number>()
  const near = keys.length > 60 ? 0 : 1
  const free = (c: number, r: number) => {
    for (let i = -near; i <= near; i++) for (let j = -near; j <= near; j++) if (taken.has((r + j) * cols + c + i)) return false
    return true
  }
  return keys.map((key) => {
    let h = 2166136261
    for (let i = 0; i < key.length; i++) h = Math.imul(h ^ key.charCodeAt(i), 16777619)
    h = Math.imul(h ^ (h >>> 15), 2246822507) >>> 0
    let at = h % all
    for (let n = 0; n < all && !free(at % cols, Math.floor(at / cols)); n++) at = (at + 211) % all
    taken.add(at)
    return [((at % cols) - cols / 2 + 0.5) * CELL, (Math.floor(at / cols) - rows / 2 + 0.5) * CELL]
  })
}

/** The n-gram table (PLE) while nothing is trained: plates in rings on a shallow bowl under the pipe, open in the middle. */
export const BOWL = { x: 6.8, z: 5, bottom: -SIDE / 2 - 3.3, deep: 1.6, rings: 12, hole: 0.25 } as const
// each ring: its share of the radius, how many plates, and the angle at equal pieces of the way around (an ellipse has no equal angles)
const RINGS = Array.from({ length: BOWL.rings }, (_, ring) => {
  const r = BOWL.hole + ((1 - BOWL.hole) * ring) / (BOWL.rings - 1), steps = 720, way = [0]
  for (let i = 1; i <= steps; i++) { const p = ((i - 0.5) / steps) * Math.PI * 2; way.push(way[i - 1] + Math.hypot(BOWL.x * r * Math.sin(p), BOWL.z * r * Math.cos(p)) * ((Math.PI * 2) / steps)) }
  const angles = [0]
  for (let k = 1, i = 1; k <= 360; k++) { const to = (way[steps] * k) / 360; while (i < steps && way[i] < to) i++; angles.push(((i - (way[i] - to) / (way[i] - way[i - 1])) / steps) * Math.PI * 2) }
  return { r, angles, many: Math.round(way[steps] / 0.43) }
})
/** The plates that stand for the rows held in RAM, from the hole outwards. The last ring stays the SSD's: the table is always larger than its cache. */
export const heldPlates = (filled: number) => Math.round(Math.min(1, Math.max(0, filled)) * RINGS.slice(0, -1).reduce((n, ring) => n + ring.many, 0))
export type Plate = { id: number; at: V3; up: V3; r: number; arm: number; near: number }
/** Where each plate is at a time in seconds, which way it looks (up and towards the middle) and how much it lies in an arm of the galaxy, 0..1.
 * The rings go round slowly, the inner ones faster. From far to near for the place the camera stands at; `id` stays with the plate. */
export function plates(time = 0): Plate[] {
  const out: Plate[] = []
  RINGS.forEach(({ r, angles, many }, ring) => {
    const y = BOWL.bottom + BOWL.deep * r * r
    for (let n = 0; n < many; n++) {
      const k = ((((n + (ring % 2) / 2) / many + time / (40 + 130 * r)) % 1) + 1) % 1 * 360, i = Math.floor(k), p = angles[i] + (angles[i + 1] - angles[i]) * (k - i)
      const x = BOWL.x * r * Math.cos(p), z = BOWL.z * r * Math.sin(p), sx = (-2 * BOWL.deep * x) / BOWL.x ** 2, sz = (-2 * BOWL.deep * z) / BOWL.z ** 2, long = Math.hypot(sx, 1, sz)
      out.push({ id: out.length, at: [x, y, z], up: [sx / long, 1 / long, sz / long], r, arm: (0.5 + 0.5 * Math.cos(2 * p + 7 * r - time * 0.07)) ** 2, near: -0.54 * x + 0.35 * y + 0.76 * z })
    }
  })
  return out.sort((p, q) => p.near - q.near)
}
/** The waves that run through the bowl from its hole to its rim: the more is looked up, the faster they are and the closer they follow. At rest a faint one now and then. */
export const waves = (asked: number) => { const busy = Math.min(1, asked / 45); return { every: 1 / (0.14 + 1.5 * busy), speed: 0.16 + 0.5 * busy, strong: 0.22 + 0.45 * busy } }
/** Lookups a second to show for a slot: their pace follows its speed, their number does not (every token makes several). */
export const lookups = (mode: "off" | "read" | "write" | "hold", rate: number): number => (mode === "read" ? 12 + 16 * rate : mode === "write" ? 5 + 9 * rate : 0)

/** Where the light is: along the pipe for a LoRA; for a pack `lift` is its height, 0 in the table, 1 where it enters the pipe, 2 at its top. */
export interface Pass { at: number; strength: number; way: 1 | -1; lift: number }
const NONE: Pass = { at: FAR, strength: 0, way: 1, lift: 0 }

/** The light of a training step at a time: there, back and stronger, then a short rest. */
export function pass(kind: Training["kind"], mode: TrainingMode, seconds: number): Pass {
  if (mode !== "learn" && mode !== "test") return NONE
  const back = mode === "learn"
  if (kind === "lora") {
    const at = seconds % (FORWARD + (back ? BACK : 0) + REST)
    if (at < FORWARD) return { at: FAR * (2 * at / FORWARD - 1), strength: back ? 0.5 : 0.7, way: 1, lift: 0 }
    if (back && at < FORWARD + BACK) return { at: FAR * (1 - 2 * (at - FORWARD) / BACK), strength: 1, way: -1, lift: 0 }
    return NONE
  }
  const at = seconds % (RISE + UP + (back ? DOWN + FALL : 0) + CALM), top = RISE + UP
  const lift = at < RISE ? at / RISE : at < top ? 1 + (at - RISE) / UP : !back ? 3 : at < top + DOWN ? 2 - (at - top) / DOWN : at < top + DOWN + FALL ? 1 - (at - top - DOWN) / FALL : -1
  if (lift < 0 || lift > 2) return NONE
  const way = at < top ? 1 : -1
  return { at: FAR * (2 * (lift - 1) - 1), strength: way > 0 ? 0.55 : 1, way, lift }
}
