/**
 * The device guard in the picture, for 3D and 2D: nothing at rest. As it begins to hold the engine back, a web of hexagons
 * spreads from the rims of the two rings at the ends of the pipe inwards, the further the more it holds, and in full force it closes them. Measured: that it does, and how much. Made up: where a strand strikes a web.
 */
export const SHIELD = { hits: 8, life: 1.1, /** where a strand comes to the two rings, as parts of its way (`path` in glsl.ts), and how long before them it is braked */ at: [0.373, 0.627], before: 0.07, cells: 5.2 }

/** How wide the web leaves its middle open, of the radius: all of it at rest, nothing (below 0) in full force. */
export const opening = (show: number): number => 1 - 1.2 * Math.min(1, show)
/** The hexagons of a web for a drawing without WebGL: middles from the centre outwards, in a disc of radius 1, and how wide one is. */
export const HEX = 1 / 3.6
export const HEXES: [number, number][] = Array.from({ length: 11 }, (_, r) => Array.from({ length: 11 }, (_, c): [number, number] => [(c - 5 + (r % 2 ? 0.5 : 0)) * HEX, (r - 5) * HEX * 0.866]))
  .flat().filter(([x, y]) => Math.hypot(x, y) < 0.92).sort((a, b) => Math.hypot(...a) - Math.hypot(...b))
/** The corners of a hexagon around the middle, a little apart from its neighbours. */
export const CORNERS: [number, number][] = Array.from({ length: 7 }, (_, i) => [Math.sin((i * Math.PI) / 3) * HEX * 0.53, Math.cos((i * Math.PI) / 3) * HEX * 0.53])

export interface Hit { y: number; z: number; age: number; slot: number; /** 0: where prompts go in, 1: where answers come out */ end: number }
export function createShield(still: boolean) {
  let show = 0, hits: Hit[] = []
  return {
    /** 0..1: how far it is closed, and how strongly it holds. */
    get show() { return show },
    get hits(): readonly Hit[] { return hits },
    step(dt: number, to: number) {
      show = still ? to : show + (to - show) * (1 - Math.exp(-dt * (to > show ? 0.9 : 0.7)))
      if (show < 0.004 && !to) show = 0
      hits = show ? hits.filter((h) => (h.age += dt) < SHIELD.life) : []
    },
    hit(y: number, z: number, slot: number, end: number) { if (show > 0.05) { if (hits.length >= SHIELD.hits) hits.shift(); hits.push({ y, z, age: 0, slot, end }) } },
    /** How fast a strand goes on whose head is at `u` of its way: slower everywhere, and slowest before a ring. */
    brake(u: number) { return 1 - show * (SHIELD.at.some((at) => u > at - SHIELD.before && u < at) ? 0.8 : 0.4) },
  }
}
