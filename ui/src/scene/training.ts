/** The training in the 3D picture, without WebGL: how its light moves, which plate of the bowl a name has. */
export type V3 = [number, number, number]

/** `start`: the trainer is loading. `learn`: it computes. `test`: the result is tried, forward only. `rest`: paused. The last three are how it ended. */
export type TrainingMode = "start" | "learn" | "test" | "rest" | "done" | "failed" | "stopped"
/** One name a knowledge pack teaches: a plate of the bowl. */
export interface Name { key: string; learnt: boolean }
export interface Training {
  /** A LoRA is the coil around the pipe, a pack lives in the bowl under it. */
  kind: "lora" | "pack"
  mode: TrainingMode
  /** 0..1, how many of the steps are made. */
  done: number
  /** Steps of a LoRA, rounds of a pack. Each new one is a flash. */
  step: number
  names: readonly Name[]
}

export const LAYERS = 16, LENGTH = 10.5, SIDE = 4.4
/** How far beyond the last layer a wave runs. */
const FAR = LENGTH / 2 + 2.5
const FORWARD = 2.2, BACK = 2.8, REST = 0.9   // seconds of a pass of the coil
const RISE = 1.3, UP = 1.3, DOWN = 1.2, FALL = 2, CALM = 0.4   // and of the bowl: rays, the wave up, its echo down, rays

const layerX = (i: number) => (i / (LAYERS - 1) - 0.5) * LENGTH

/** Places for n samples: square slabs, filled row by row. */
export function blocks(n: number): { side: number; at: V3[] } {
  const side = Math.max(1, Math.ceil(Math.sqrt(n / LAYERS))), step = SIDE / side, mid = (side - 1) / 2
  return { side, at: Array.from({ length: n }, (_, i): V3 => [layerX(Math.min(LAYERS - 1, Math.floor(i / (side * side)))), (mid - (Math.floor(i / side) % side)) * step, ((i % side) - mid) * step]) }
}

/** Each block's turn, 0..1, spread evenly over the blocks of its layer in an order that looks like none: a share `k` of a layer is those below `k`. */
export function spread(n: number, each: number): number[] {
  const key = (i: number) => { const v = Math.sin(i * 127.1 + 11.7) * 43758.5453; return v - Math.floor(v) }
  const out = new Array<number>(n)
  for (let from = 0; from < n; from += each) Array.from({ length: Math.min(each, n - from) }, (_, i) => from + i).sort((a, b) => key(a) - key(b)).forEach((b, i, all) => { out[b] = (i + 0.5) / all.length })
  return out
}

/** The n-gram table (PLE): plates in rings on a shallow bowl under the pipe, open in the middle. */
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
/** A plate for every name: always the same for the same name, and one of its own while there are plates left. */
export function seats(keys: readonly string[], many: number): number[] {
  const taken = new Set<number>()
  return keys.map((key) => {
    let h = 2166136261
    for (let i = 0; i < key.length; i++) h = Math.imul(h ^ key.charCodeAt(i), 16777619)
    let at = (Math.imul(h ^ (h >>> 15), 2246822507) >>> 0) % many
    for (let n = 0; n < many && taken.has(at); n++) at = (at + 211) % many
    taken.add(at)
    return at
  })
}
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

/** The 2-bit copies of experts: four piles of thin sheets in the hole of the bowl. All sheets together stand for all experts of the model. */
export const PILE = { sheets: 64, bottom: BOWL.bottom + 0.1, gap: 0.14, apart: 0.32 } as const
// the piles from far to near for the place the camera stands at
const PILES = [[1, -1], [-1, -1], [1, 1], [-1, 1]] as const
/** The sheets there are when `many` of them stand (also a part of one: it is just sliding out of the one under it), from far to near. `n` counts them from below. */
export function copySheets(many: number): { n: number; at: V3 }[] {
  const out: { n: number; at: V3 }[] = []
  PILES.forEach(([x, z], p) => { for (let n = p; n < Math.min(PILE.sheets, many); n += PILES.length) out.push({ n, at: [x * PILE.apart, PILE.bottom + (Math.floor(n / PILES.length) - 1 + Math.min(1, many - n)) * PILE.gap, z * PILE.apart] }) })
  return out
}
/** Sheets a second that fly from the piles to the blocks, for so many copies used a second: thousands are used, so it is their magnitude that shows. */
export const flights = (used: number): number => (used > 0 ? 2 + 16 * Math.min(1, Math.sqrt(used / 6000)) : 0)

/** How far the last ray runs behind the first, of its way. */
export const LATE = 0.6
/** Where the light is: along the pipe for a LoRA; for a pack `lift` is its height, 0 in the bowl, 1 where it enters the pipe, 2 at its top; on its last way down a little below 0, for the rays that are late. */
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
  const lift = at < RISE ? at / RISE : at < top ? 1 + (at - RISE) / UP : !back ? 3 : at < top + DOWN ? 2 - (at - top) / DOWN : at < top + DOWN + FALL ? 1 - (1 + LATE) * (at - top - DOWN) / FALL : 3
  if (lift > 2) return NONE
  const way = at < top ? 1 : -1
  return { at: FAR * (2 * (lift - 1) - 1), strength: way > 0 ? 0.55 : 1, way, lift }
}
