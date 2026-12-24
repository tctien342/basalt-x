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

/** The n-gram table (PLE) while nothing is trained: plates in rings on a shallow bowl under the pipe. */
export const BOWL = { x: 6.8, z: 5, bottom: -SIDE / 2 - 3.3, deep: 1.6, rings: 12 } as const
/** Where each plate is and which way it looks, up and towards the middle; from far to near for the place the camera stands at. */
export function plates(): { at: V3; up: V3 }[] {
  const out: { at: V3; up: V3 }[] = []
  for (let ring = 0; ring < BOWL.rings; ring++) {
    const r = (ring + 0.55) / (BOWL.rings - 0.45), a = BOWL.x * r, b = BOWL.z * r, steps = 720, way = [0]
    // along the ring in equal pieces: an ellipse has no equal angles
    for (let i = 1; i <= steps; i++) { const p = ((i - 0.5) / steps) * Math.PI * 2; way.push(way[i - 1] + Math.hypot(a * Math.sin(p), b * Math.cos(p)) * ((Math.PI * 2) / steps)) }
    const many = Math.max(5, Math.round(way[steps] / 0.46))
    for (let n = 0, i = 0; n < many; n++) {
      while (way[i] < (way[steps] * (n + (ring % 2) / 2)) / many) i++
      const p = (i / steps) * Math.PI * 2, x = a * Math.cos(p), z = b * Math.sin(p), slope: V3 = [(-2 * BOWL.deep * x) / BOWL.x ** 2, 1, (-2 * BOWL.deep * z) / BOWL.z ** 2], long = Math.hypot(...slope)
      out.push({ at: [x, BOWL.bottom + BOWL.deep * r * r, z], up: slope.map((v) => v / long) as V3 })
    }
  }
  const near = ({ at: [x, y, z] }: { at: V3 }) => -0.54 * x + 0.35 * y + 0.76 * z
  return out.sort((p, q) => near(p) - near(q))
}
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
