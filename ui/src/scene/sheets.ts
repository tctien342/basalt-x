/**
 * The search vectors that are made while nobody asks, in the 3D picture, without WebGL: sheets of text come in from the side, EACH of them together as in a call of
 * the engine, pass the layers that are computed for a vector and no others, and leave as points, which settle in a slowly turning ring around the bowl.
 *
 * Measured: how many passages have their vector (how far the ring is filled), how many get one a second (how often a group comes), up to which layer the engine
 * computes. Made up: the way a sheet flies, and its place in the ring. The shaders (`SHEET_VS`, `RING_VS` in glsl.ts) work out where a sheet is from its age.
 */
import { BOWL, LAYERS, layerX, LENGTH, type V3 } from "./training"

/** Seconds from the side to the pipe, units a second in it, seconds from the last layer into the ring; where the pipe begins for them; the ring: how far beyond the rim of the bowl, how wide, how high. */
export const SHEETS = { each: 8, come: 3.2, speed: 1.9, leave: 2.6, mouth: -LENGTH / 2 - 1, out: 0.85, band: 0.42, y: BOWL.bottom + BOWL.deep + 0.05 } as const
const MOST = 14, MOST_A_SECOND = 1.5, TURN = Math.PI * 2
/** Numbers of a sheet: its age in seconds, its place in the group, a chance of its own, the angle of its place in the ring. */
export const SHEET = 4
export const POINTS = 1100

/** 0..1: `done` of the passages have their vector; `pace`: groups a second; `depth`: the part of the layers that is computed. */
export interface Indexed { done: number; pace: number; depth: number }

/** The points of the ring, four numbers each: angle, how far out from the middle of the ring, a chance of its own, and its turn: it is lit once the ring is filled further. The edge is ragged, as if they still settled. */
export function ringPoints(random: () => number): Float32Array {
  const out = new Float32Array(POINTS * 4)
  for (let i = 0; i < POINTS; i++) {
    // denser in the middle of the band
    const a = i / POINTS, r = (random() + random() - 1) * SHEETS.band
    out.set([a * TURN, r, random(), Math.min(0.999, Math.max(0, a + (random() - 0.5) * 0.02))], i * 4)
  }
  return out
}

/** Where the vectors are taken, along the pipe. */
export const endX = (depth: number): number => (Math.min(1, Math.max(0.05, depth)) - 0.5) * LENGTH
/** Where a group is along the pipe while it is in it; null before and after. */
export function groupX(age: number, end: number): number | null {
  const x = SHEETS.mouth + (age - SHEETS.come) * SHEETS.speed
  return age < SHEETS.come || x > end + 0.6 ? null : x
}

export function createSheets(random: () => number, still: boolean) {
  const data = new Float32Array(MOST * SHEETS.each * SHEET)
  let groups: { age: number; own: number[] }[] = [], due = 1, show = 0, fill = 0, turn = 0, end = endX(1 / 3)
  const lasts = () => SHEETS.come + (end - SHEETS.mouth) / SHEETS.speed + SHEETS.leave
  const group = (age: number) => ({ age, own: Array.from({ length: SHEETS.each }, random) })
  return {
    /** How visible it is, how far the ring is filled and turned, where the vectors are taken. */
    get show() { return show }, get fill() { return fill }, get turn() { return turn }, get end() { return end },
    /** `now`: null when nothing is indexed, or a request goes before it. `quick`: a request is there, and all of this leaves at once. */
    step(dt: number, now: Indexed | null, quick: boolean, toward: (speed: number) => number) {
      show += ((now ? 1 : 0) - show) * toward(now ? 1.4 : quick ? 9 : 1.1)
      if (!now && show < 0.01) { show = 0; groups = []; due = 1; return }
      if (now) {
        const fresh = show < 0.05 || still
        fill = fresh ? now.done : fill + (now.done - fill) * toward(0.9)
        if (fresh) end = endX(now.depth)
        // it has gone on for a while: groups are under way everywhere
        if (fresh && !groups.length && now.pace > 0) for (let age = 0; age < lasts() && groups.length < MOST; age += 1 / Math.min(MOST_A_SECOND, now.pace)) groups.push(group(age))
      }
      if (still) { groups = [SHEETS.come * 0.72, SHEETS.come + 1, lasts() - SHEETS.leave * 0.45].map(group); return }
      turn = (turn + dt * 0.045) % TURN
      for (const g of groups) g.age += dt
      const all = lasts()
      groups = groups.filter((g) => g.age < all)
      due = Math.min(1, due + dt * Math.min(MOST_A_SECOND, now?.pace ?? 0))
      if (due >= 1 && now && groups.length < MOST) { due -= 1; groups.push(group(0)) }
    },
    /** The sheets under way, SHEET numbers each. A new point takes its place at the end of what is filled. */
    sheets(): Float32Array {
      groups.forEach((g, i) => g.own.forEach((own, k) => data.set([g.age, k, own, (fill + (own - 0.5) * 0.012) * TURN], (i * SHEETS.each + k) * SHEET)))
      return data.subarray(0, groups.length * SHEETS.each * SHEET)
    },
    /** The light of the groups in the blocks of the layers they pass: a layer is computed as a whole, on whichever card a block lives. `add` gets a block and how much, 0..1. */
    light(at: readonly V3[], each: number, add: (block: number, much: number) => void) {
      if (show < 0.01) return
      for (let l = 0; l < LAYERS && layerX(l) <= end + 0.05; l++) {
        let much = 0
        for (const g of groups) {
          const x = groupX(g.age, end)
          if (x === null) continue
          const d = x - layerX(l)
          much = Math.max(much, Math.exp(-d * d * (d > 0 ? 3 : 9)))      // it comes up as they arrive and goes out slowly behind them
        }
        if (much > 0.02) for (let b = l * each; b < Math.min(at.length, (l + 1) * each); b++) add(b, much * show)
      }
    },
    /** How much of its own light a block keeps: the layers behind the last one that is computed rest. */
    rests: (x: number) => (x > end + 0.05 ? 1 - 0.72 * show : 1),
  }
}
