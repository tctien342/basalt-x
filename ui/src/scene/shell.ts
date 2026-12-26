/**
 * The 2-bit copies of experts in the 3D picture, without WebGL: a thin shell of small tiles that turns around the blocks, a few rings of it to a layer,
 * and the waves that leave it for the blocks while copies are used. `scene.ts` draws what `paint`, `fronts` and `light` work out.
 *
 * Measured by the engine: how large the store is, how much of it is filled, how many copies are used a second. Derived: which layers they serve (`copyLayers`).
 * Made up: the place on a ring a wave leaves from.
 */
import { LAYERS, layerX, LENGTH, SIDE, type V3 } from "./training"

export const SHELL = { round: 3.72, around: 72, fine: 2, twist: 0.3, ragged: 5 } as const
const RINGS = LAYERS * SHELL.fine, STEP = LENGTH / (LAYERS - 1) / SHELL.fine, HALF = STEP * 0.4, TURN = Math.PI * 2
/** All tiles together stand for all experts of the model. */
export const TILES = RINGS * SHELL.around

export interface Tile { x: number; layer: number; /** Around the pipe. */ angle: number; /** 0..1: it stands once the share of the shell that is filled is larger. */ order: number }
/** The tiles, ring by ring. The shell fills along a long spiral, so that every layer has its share of it at any size; the edge is a little ragged, as if it dissolved. */
export function shellTiles(): Tile[] {
  const chance = (n: number) => { const v = Math.sin(n) * 43758.5453; return v - Math.floor(v) }
  const all = Array.from({ length: TILES }, (_, i) => {
    const ring = Math.floor(i / SHELL.around), k = i % SHELL.around, layer = Math.floor(ring / SHELL.fine)
    return { x: layerX(layer) + ((ring % SHELL.fine) - (SHELL.fine - 1) / 2) * STEP, layer, angle: ((k + (ring % 2) / 2) / SHELL.around) * TURN + layer * SHELL.twist, order: 0, key: k + chance(ring * 91.7 + k * 47.3) * SHELL.ragged }
  })
  all.map((_, i) => i).sort((a, b) => all[a].key - all[b].key).forEach((i, n) => { all[i].order = n / TILES })
  return all.map(({ key: _, ...t }) => t)
}

/** Waves a second that leave the shell, and how strong they are, for so many copies used a second: thousands are used, so it is their magnitude that shows. */
export function copyWaves(used: number): { many: number; strong: number } {
  if (!(used > 0)) return { many: 0, strong: 0 }
  const much = Math.min(1, Math.sqrt(used / 6000))
  return { many: 0.7 + 6.3 * much, strong: 0.5 + 0.5 * much }
}
/**
 * How the use of the copies is spread over the layers, together 1. The engine counts them for the whole model only, so this is derived: a copy stands in
 * for an expert that lives in RAM, and a layer weighs as much as its sampled experts there (tier 2) were used lately. Without such a reading all weigh the same.
 */
export function copyLayers(tier: readonly number[], recent: readonly number[] | undefined): number[] {
  const each = Math.max(1, Math.ceil(Math.sqrt(tier.length / LAYERS))) ** 2, sum = new Array<number>(LAYERS).fill(0)
  tier.forEach((t, i) => { if (t === 2) sum[Math.min(LAYERS - 1, Math.floor(i / each))] += Math.max(0, recent?.[i] ?? 0) })
  const all = sum.reduce((a, b) => a + b, 0)
  return sum.map((v) => (all > 0 ? v / all : 1 / LAYERS))
}

/** The parts of all experts there is room for and that are held, how many are used a second, and the share of each layer in that use (together 1). */
export interface Copies { room: number; held: number; used: number; layers: readonly number[] }
/** How the rest of the picture is: the eye, colours, sleep (0..1), how much of the model is in place, the light that goes along (place, strength, sharpness), and 0..1 for the connection and for being shown. */
export interface Look { eye: V3; ram: V3; rest: V3; front: V3; day: boolean; dim: number; full: number; sweep: V3; live: number; show: number }

/** Waves under way at most; when one reaches the blocks, and when it has run out, in seconds. */
const WAVES = 18, ARRIVES = 0.75, LASTS = 2.1, REACH = 2.6
interface Wave { layer: number; angle: number; age: number; strong: number }
/** Numbers of a front: place along the pipe, angle, how far it is (1: at the blocks), strength. */
export const FRONT = 4

export function createShell(random: () => number, still: boolean) {
  const tiles = shellTiles(), cos = tiles.map((t) => Math.cos(t.angle)), sin = tiles.map((t) => Math.sin(t.angle)), tone = tiles.map(() => 0.55 + 0.9 * random())
  const glow = new Float32Array(TILES), dent = new Float32Array(TILES)
  // a corner is its place (3 floats) and its colour (4 bytes, premultiplied). The far tiles are written from the start, the near ones from the end
  const corners = new Float32Array(TILES * 16), inks = new Uint32Array(corners.buffer), front = new Float32Array(WAVES * FRONT)
  const use = new Float32Array(LAYERS), due = new Float32Array(LAYERS).map(() => random())
  let stock = 0, stored = 0, turn = 0, waves: Wave[] = []
  let size: number | null = null, moves = 0, growth = 0   // the last size, for how long it still counts as changing, and how much the edge shines for it

  return {
    corners,
    /** On its way to what the data says. `works`: the engine is there and awake. */
    step(dt: number, c: Copies | null, works: boolean, dim: number, toward: (speed: number) => number) {
      const slow = toward(1.6), wave = copyWaves(c && works ? c.used : 0), top = Math.max(1e-6, ...(c?.layers ?? []))
      stock += ((c?.room ?? 0) - stock) * slow; stored += (Math.min(c?.held ?? 0, c?.room ?? 0) - stored) * slow
      if (!c && stock < 0.0005) stock = stored = 0
      // the engine tells a new size about once a second while it changes; a page that has just been opened only fills
      moves = c && size !== null && c.room !== size ? 1.6 : Math.max(0, moves - dt); size = c?.room ?? null
      growth += ((moves && !still ? 1 : 0) - growth) * toward(2)
      for (let l = 0; l < LAYERS; l++) use[l] += (((c?.layers[l] ?? 0) / top) * wave.strong - use[l]) * slow
      if (still) return
      turn = (turn + dt * 0.07 * (1 - 0.7 * dim)) % TURN
      waves = waves.filter((w) => (w.age += dt) < LASTS)
      if (!wave.many || stored < 0.002) return
      // of three places the one that is seen best, above the blocks or before them
      const seen = (a: number) => Math.cos(a + turn) + 0.35 * Math.sin(a + turn)
      for (let l = 0; l < LAYERS; l++) {
        due[l] += dt * wave.many * c!.layers[l] * (0.5 + random())
        if (due[l] < 1) continue
        due[l] = Math.min(1, due[l] - 1)
        // from the part of the ring that holds copies
        if (waves.length < WAVES) waves.push({ layer: l, angle: [0, 0, 0].map(() => random() * stored * TURN + l * SHELL.twist).reduce((a, b) => (seen(b) > seen(a) ? b : a)), age: 0, strong: wave.strong * (0.75 + 0.25 * random()) })
      }
    },
    /** Writes the tiles that stand into `corners`: how many are behind the blocks, from the start, and how many before them, up to the end. */
    paint({ eye, ram, rest, front: ahead, day, dim, full, sweep, live, show }: Look): { far: number; near: number } {
      if (stock < 0.0005 || show <= 0) return { far: 0, near: 0 }
      glow.fill(0); dent.fill(0)
      for (const w of waves) {
        // the place it leaves lights up and gives way; a ripple runs from there over the skin
        const t = w.age, spot = Math.min(1, t / 0.2) * Math.exp(-Math.max(0, t - 0.2) * 2.4) * w.strong, ripple = Math.exp(-t * 1.5) * Math.min(1, Math.max(0, (t - 0.1) / 0.2)) * w.strong
        const mid = (w.layer + 0.5) * SHELL.fine - 0.5, rings = Math.ceil(REACH / STEP), wide = Math.ceil((REACH / SHELL.round / TURN) * SHELL.around)
        for (let ring = Math.max(0, Math.ceil(mid - rings)); ring <= Math.min(RINGS - 1, mid + rings); ring++) {
          const first = ring * SHELL.around, dx = (ring - mid) * STEP, at = Math.round(((w.angle - tiles[first].angle) / TURN) * SHELL.around)
          for (let n = at - wide; n <= at + wide; n++) {
            const i = first + (((n % SHELL.around) + SHELL.around) % SHELL.around), da = ((n / SHELL.around) * TURN + tiles[first].angle - w.angle) * SHELL.round, d = Math.hypot(dx, da)
            if (d > REACH) continue
            const s = Math.exp(-d * d * 3) * spot, k = (d - 1.7 * t) * 4, r = Math.exp(-k * k) * ripple * Math.min(1, (REACH - d) * 2)
            glow[i] += 1.3 * s + 0.9 * r; dent[i] += 0.3 * r - 0.34 * s
          }
        }
      }
      const ct = Math.cos(turn), st = Math.sin(turn), pale = (.2 + .8 * live) * (1 - .6 * dim), white = day ? 0 : 0.3
      let far = 0, near = 0
      for (let i = 0; i < TILES; i++) {
        const t = tiles[i], x = t.x / LENGTH + 0.5, comes = full > 0.995 ? 1 : Math.min(1, Math.max(0, (full * 1.14 - x - 0.03) / 0.08))   // as the model is loaded it comes with its layer
        const there = Math.min(1, (stock - t.order) * 260) * comes
        if (there <= 0) continue
        const ny = cos[i] * ct - sin[i] * st, nz = sin[i] * ct + cos[i] * st, ex = eye[0] - t.x, ey = eye[1] - ny * SHELL.round, ez = eye[2] - nz * SHELL.round
        const face = (ny * ey + nz * ez) / Math.sqrt(ex * ex + ey * ey + ez * ez), before = face > 0, lit = glow[i]
        const held = Math.min(1, Math.max(0, (stored - t.order) * 260)), edge = Math.exp(-Math.max(0, stock - t.order) * 28) * growth, along = Math.exp(-Math.abs(sweep[0] - x) * sweep[2]) * sweep[1]
        // a skin of glass: clear where one looks through it, denser towards its outline, fainter where the bowl is behind it
        const rim = (1 - Math.abs(face)) ** 2, skin = (before ? 0.06 + 0.42 * rim : 0.22 + 0.3 * rim) * (0.4 + 0.6 * Math.min(1, Math.max(0, ny + 0.9))) * tone[i]
        const alpha = Math.min(1, skin * (0.3 + (0.7 + 0.9 * use[t.layer]) * held) * (1 - 0.6 * dim) + (before ? 0.3 : 0.75) * Math.min(1.4, lit) + 0.7 * edge + 0.5 * along) * show * (0.35 + 0.65 * live)
        if (alpha < 0.002) continue   // less than one step of a colour
        const shine = Math.min(1, lit + 0.6 * edge), go = Math.min(1, along), round = SHELL.round * (1 + dent[i] * 0.1), size = HALF * there * (1 + 0.25 * Math.min(1, lit))
        const grey = (rest[0] + rest[1] + rest[2] + (ram[0] + ram[1] + ram[2] - rest[0] - rest[1] - rest[2]) * held) * 0.33, at = (before ? TILES - ++near : far++) * 16
        let ink = Math.round(alpha * 255) << 24
        for (let n = 0; n < 3; n++) {
          let v = grey + (rest[n] + (ram[n] - rest[n]) * held - grey) * pale
          v += (ram[n] + (1 - ram[n]) * white - v) * shine; v += (ahead[n] - v) * go
          ink |= Math.round(Math.min(1, v) * alpha * 255) << (n * 8)
        }
        for (let q = 0; q < 4; q++) {
          const side = q & 1 ? size : -size, up = q & 2 ? size : -size, k = at + q * 4
          corners[k] = t.x + side; corners[k + 1] = ny * round - nz * up; corners[k + 2] = nz * round + ny * up; inks[k + 3] = ink
        }
      }
      return { far, near }
    },
    /** The fronts that cross the gap behind the blocks or before them, FRONT numbers each. */
    fronts(eye: V3, before: boolean): Float32Array {
      let many = 0
      for (const w of waves) {
        const a = w.angle + turn, y = Math.cos(a), z = Math.sin(a), t = w.age / ARRIVES
        if (t < 1.4 && y * (eye[1] - y * SHELL.round) + z * (eye[2] - z * SHELL.round) > 0 === before) front.set([layerX(w.layer), a, t, w.strong], many++ * FRONT)
      }
      return front.subarray(0, many * FRONT)
    },
    /** The light of the waves that have reached the blocks: it runs through their layer from the side they came from. `add` gets a block and how much of the light it has, 0..1. */
    light(at: readonly V3[], each: number, add: (block: number, much: number) => void) {
      for (const w of waves) {
        const t = w.age - ARRIVES * 0.85
        if (t <= 0) continue
        const y = Math.cos(w.angle + turn), z = Math.sin(w.angle + turn), wall = SIDE / 2 / Math.max(Math.abs(y), Math.abs(z)), fade = Math.min(1, t * 8) * Math.exp(-t * 1.6) * w.strong * 1.25
        for (let b = w.layer * each; b < Math.min(at.length, (w.layer + 1) * each); b++) {
          const near = (Math.hypot(at[b][1] - y * wall, at[b][2] - z * wall) - t * 3.6) / 0.95, much = Math.min(1, Math.exp(-near * near) * fade)
          if (much > 0.02) add(b, much)
        }
      }
    },
  }
}
