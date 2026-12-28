/**
 * The search vectors that are made while nobody asks, in the 3D picture, without WebGL: a passage is a ray of light that shoots straight through all layers, EACH of
 * them in a volley as in a call of the engine. At the ring where answers come out it bursts into motes, which float there for a while and go out.
 *
 * Measured: how many passages get their vector a second (how often a volley comes), up to which layer the engine computes (which blocks light up as the ray goes
 * through). Made up: the lane of a ray and the way of its motes. The shaders (`DART_VS`, `MOTE_VS` in glsl.ts) work out both from its age.
 */
import { LAYERS, layerX, LENGTH, SIDE, type V3 } from "./training"

/** Where a ray starts and the ring it ends at, along the pipe; units a second; seconds a mote lives; motes a ray; how far apart in seconds the rays of a volley may be; the ring's radius. */
export const DARTS = { each: 8, from: -LENGTH / 2 - 7, gate: LENGTH / 2 + 1.1, speed: 36, life: 5.5, motes: 3, apart: 0.55, ring: SIDE * 0.78 } as const
/** Seconds from the start to the ring. */
export const FLIGHT = (DARTS.gate - DARTS.from) / DARTS.speed
const MOST = 12, MOST_A_SECOND = 1.5, LASTS = DARTS.apart + FLIGHT + DARTS.life, FADE = 4.5
/** Numbers of a ray: its age in seconds, its height and depth in the pipe, a chance of its own. */
export const DART = 4

/** `done`: 0..1 of the passages have their vector; `pace`: volleys a second; `depth`: the part of the layers that is computed. */
export interface Indexed { done: number; pace: number; depth: number }

/** The last place along the pipe that is computed. */
export const endX = (depth: number): number => (Math.min(1, Math.max(0.05, depth)) - 0.5) * LENGTH
/** The light a ray leaves at a place along its way: full as its head goes through, then it fades. 0 before. */
export function afterglow(age: number, x: number): number {
  const since = age - (x - DARTS.from) / DARTS.speed
  return since < 0 ? 0 : Math.exp(-since * FADE)
}

interface Dart { late: number; y: number; z: number; own: number }
export function createDarts(random: () => number, still: boolean) {
  const data = new Float32Array(MOST * DARTS.each * DART)
  let volleys: { age: number; darts: Dart[] }[] = [], due = 1, show = 0, end = endX(1)
  const volley = (age: number) => ({
    age,
    // spread over the whole face of the pipe: each has its own eighth of the circle
    darts: Array.from({ length: DARTS.each }, (_, k): Dart => { const a = ((k + random() * 0.8) / DARTS.each) * Math.PI * 2, r = SIDE * 0.47 * Math.sqrt(0.08 + 0.92 * random()); return { late: random() * DARTS.apart, y: Math.cos(a) * r, z: Math.sin(a) * r, own: random() } }),
  })
  return {
    /** How visible it is. */
    get show() { return show },
    /** `now`: null when nothing is indexed, or a request goes before it. `quick`: a request is there, and all of this leaves at once. */
    step(dt: number, now: Indexed | null, quick: boolean, toward: (speed: number) => number) {
      show += ((now ? 1 : 0) - show) * toward(now ? 2.5 : quick ? 9 : 0.9)
      if (!now && show < 0.01) { show = 0; volleys = []; due = 1; return }
      if (now) end = endX(now.depth)
      if (still) { volleys = now || volleys.length ? [FLIGHT * 0.8, FLIGHT + 1.4, FLIGHT + 2.8].map((age) => volleys.length === 3 ? volleys.shift()! : volley(age + DARTS.apart / 2)) : []; return }
      for (const v of volleys) v.age += dt
      volleys = volleys.filter((v) => v.age < LASTS)
      due = Math.min(1, due + dt * Math.min(MOST_A_SECOND, now?.pace ?? 0))
      if (due >= 1 && now && volleys.length < MOST) { due -= 1; volleys.push(volley(0)) }
    },
    /** The rays that have set off, DART numbers each, also those that are only motes by now. */
    darts(): Float32Array {
      let n = 0
      for (const v of volleys) for (const d of v.darts) if (v.age > d.late) data.set([v.age - d.late, d.y, d.z, d.own], n++ * DART)
      return data.subarray(0, n * DART)
    },
    /** The light of the rays in the blocks they go through, most in those next to them; only in layers that are computed. `add` gets a block and how much, 0..1. */
    light(at: readonly V3[], each: number, add: (block: number, much: number) => void) {
      if (show < 0.01) return
      const all = this.darts()
      for (let l = 0; l < LAYERS && layerX(l) <= end + 0.05; l++) {
        const near: [number, number, number][] = []
        for (let i = 0; i < all.length; i += DART) { const glow = afterglow(all[i], layerX(l)); if (glow > 0.03) near.push([glow, all[i + 1], all[i + 2]]) }
        if (near.length) for (let b = l * each; b < Math.min(at.length, (l + 1) * each); b++) {
          let much = 0
          for (const [glow, y, z] of near) much = Math.max(much, glow * (0.16 + 0.84 * Math.exp(-((at[b][1] - y) ** 2 + (at[b][2] - z) ** 2) * 2.2)))
          if (much > 0.02) add(b, much * show)
        }
      }
    },
  }
}
