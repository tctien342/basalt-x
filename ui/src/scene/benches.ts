/**
 * The sandboxes on the floor of the 3D picture, without WebGL: a tile for every conversation in which the engine ran tools of its own in the last five minutes.
 *
 * Measured (`sandboxes` of the server's status): how many there are, which of them run a tool this moment, which belong to a chat that still goes on, how long the others have rested.
 * Made up: the place of a tile on the floor, and the lines on it.
 */
import { SIDE } from "./training"

/** `slot`: whose colour it has while its chat goes on, null when that is not known. `rest`: 0..1 of the time it still stays without use. `ran`: how many calls so far. */
export interface Bench { id: string; running: boolean; busy: boolean; slot: number | null; rest: number; ran: number }

export const FLOOR = -SIDE / 2 - 1.9
/** The squares of the floor grid, two units each, from the one that is seen best: before the bowl, beside it, then under the panels of the page. */
export const PLACES: readonly (readonly [number, number])[] = [
  [-3, 5], [1, 7], [-5, 3], [-1, 7], [-7, 3], [3, 7], [-1, 5], [-5, 5], [5, 5], [-7, 1], [-3, 7], [7, 3], [-9, 1], [5, 7], [1, 9], [-7, 5], [-9, 3], [3, 9], [7, 5], [-5, 7], [-1, 9], [9, 3], [7, 7], [-9, -1],
]
/** Numbers of a tile: its place (2), how much of it is there, how much it works; its colour (3), its own number; the light of a call that has just begun. */
export const BENCH = 9

const hash = (id: string) => { let h = 2166136261; for (const c of id) h = Math.imul(h ^ c.charCodeAt(0), 16777619); return h >>> 0 }
/** How bright a tile is that does not work: full while its chat goes on, then less and less until it goes. */
export const glows = (b: Bench) => (b.busy || b.running ? 1 : 0.28 + 0.5 * Math.min(1, Math.max(0, b.rest)))

type V3 = readonly number[]
export function createBenches(still: boolean) {
  const data = new Float32Array(PLACES.length * BENCH)
  let tiles: { id: string; place: number; own: number; there: number; work: number; flash: number; hue: number[]; ran: number }[] = []
  return {
    get working() { return tiles.some((t) => t.work > 0.02) },
    /** `hues`: three numbers a slot. `rest`: the colour of a tile whose chat is over. `dim`: 0..1, the engine sleeps. */
    step(dt: number, all: readonly Bench[], hues: readonly number[], rest: V3, dim: number) {
      const toward = (speed: number) => (still ? 1 : 1 - Math.exp(-dt * speed))
      for (const b of all) if (!tiles.some((t) => t.id === b.id)) {
        // the first ones stand where they are seen best
        const place = PLACES.findIndex((_, i) => tiles.every((t) => t.place !== i))
        if (place >= 0) tiles.push({ id: b.id, place, own: (hash(b.id) % 997) / 997, there: 0, work: 0, flash: 0, hue: [...rest], ran: b.ran })
      }
      tiles = tiles.filter((t) => {
        const b = all.find((x) => x.id === t.id), to = b ? glows(b) * (1 - 0.6 * dim) : 0, hue = b?.busy && b.slot !== null ? hues.slice(b.slot * 3, b.slot * 3 + 3) : rest
        t.there += (to - t.there) * toward(2.2); t.work += ((b?.running ? 1 : 0) - t.work) * toward(b?.running ? 6 : 1.6)
        // a call shorter than the time between two looks is seen as well
        if (b && b.ran > t.ran) t.flash = 1
        if (b) t.ran = b.ran
        t.flash *= still ? 0 : Math.exp(-dt * 1.3)
        t.hue = t.hue.map((c, n) => c + ((hue[n] ?? c) - c) * toward(3))
        return b || t.there > 0.01
      })
    },
    /** What the card gets. */
    tiles(): Float32Array {
      tiles.forEach((t, i) => data.set([...PLACES[t.place], t.there, Math.max(t.work, t.flash * 0.8), ...t.hue, t.own, t.flash], i * BENCH))
      return data.subarray(0, tiles.length * BENCH)
    },
  }
}
