/**
 * The device guard in the picture, for 3D and 2D: a wall of hexagons that closes across the pipe, half way between what goes in and what comes out, while the
 * guard holds the engine back. Measured: that it does, and how much. Made up: where a strand strikes it.
 */
export const SHIELD = { hits: 8, life: 1.1, /** where a strand's head begins to be braked, and the wall itself, as parts of its way */ from: 0.43, at: 0.5, cells: 5.2 }

/** The hexagons of the wall for a drawing without WebGL: middles from the centre outwards, in a disc of radius 1, and how wide one is. */
export const HEX = 1 / 3.6
export const HEXES: [number, number][] = Array.from({ length: 11 }, (_, r) => Array.from({ length: 11 }, (_, c): [number, number] => [(c - 5 + (r % 2 ? 0.5 : 0)) * HEX, (r - 5) * HEX * 0.866]))
  .flat().filter(([x, y]) => Math.hypot(x, y) < 0.92).sort((a, b) => Math.hypot(...a) - Math.hypot(...b))
/** The corners of a hexagon around the middle, a little apart from its neighbours. */
export const CORNERS: [number, number][] = Array.from({ length: 7 }, (_, i) => [Math.sin((i * Math.PI) / 3) * HEX * 0.53, Math.cos((i * Math.PI) / 3) * HEX * 0.53])

export interface Hit { y: number; z: number; age: number; slot: number }
export function createShield(still: boolean) {
  let show = 0, hits: Hit[] = []
  return {
    /** 0..1: how far it is closed, and how strongly it holds. */
    get show() { return show },
    get hits(): readonly Hit[] { return hits },
    step(dt: number, to: number) {
      show = still ? to : show + (to - show) * (1 - Math.exp(-dt * (to > show ? 2.2 : 1.1)))
      if (show < 0.004 && !to) show = 0
      hits = show ? hits.filter((h) => (h.age += dt) < SHIELD.life) : []
    },
    hit(y: number, z: number, slot: number) { if (show > 0.05) { if (hits.length >= SHIELD.hits) hits.shift(); hits.push({ y, z, age: 0, slot }) } },
    /** How fast a strand goes on whose head is at `u` of its way: slower everywhere, and slowest before the wall. */
    brake(u: number) { return 1 - show * (u > SHIELD.from && u < SHIELD.at ? 0.8 : 0.4) },
  }
}
