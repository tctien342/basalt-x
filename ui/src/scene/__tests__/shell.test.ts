import { expect, test } from "bun:test"

import type { Frame } from "@/app/engine"
import { copies } from "../feed"
import { copyLayers, copyWaves, createShell, shellTiles, TILES, type Copies, type Look } from "../shell"
import { blocks, LAYERS } from "../training"

const EVEN = Array<number>(LAYERS).fill(1 / LAYERS), only = (layer: number) => EVEN.map((_, l) => (l === layer ? 1 : 0))
const look: Look = { eye: [-10, 6, 15], ram: [0.8, 0.7, 0.3], rest: [0.5, 0.5, 0.5], front: [0, 0, 1], day: false, dim: 0, full: 1, sweep: [0, 0, 26], live: 1, show: 1 }
const random = () => { let n = 7; return () => (n = (n * 16807) % 2147483647) / 2147483647 }
/** The shell after some seconds with these copies. */
function after(c: Copies | null, seconds: number, { still = false, works = true } = {}) {
  const shell = createShell(random(), still)
  for (let t = 0; t < seconds; t += 0.05) shell.step(0.05, c, works, 0, (speed) => (still ? 1 : 1 - Math.exp(-0.05 * speed)))
  return shell
}
const standing = (c: Copies | null, more: Partial<Look> = {}) => { const { far, near } = after(c, 0.05, { still: true }).paint({ ...look, ...more }); return far + near }

test("as much of the shell stands as there is room for of all experts, and every layer has its share of it", () => {
  const of = (room: number) => standing({ room, held: room / 2, used: 0, layers: EVEN })
  expect([0, 0.25, 0.5, 1].map(of)).toEqual([0, TILES / 4, TILES / 2, TILES])
  expect(standing(null)).toBe(0)
  const tiles = shellTiles(), each = TILES / LAYERS
  for (const share of [0.2, 0.6]) for (let l = 0; l < LAYERS; l++) expect(Math.abs(tiles.filter((t) => t.layer === l && t.order < share).length / each - share)).toBeLessThan(0.03)
})
test("the tiles that hold a copy are the denser ones; a store that has grown keeps those it had", () => {
  const weight = (held: number) => { const s = after({ room: 0.5, held, used: 0, layers: EVEN }, 0.05, { still: true }), { far, near } = s.paint(look), ink = new Uint8Array(s.corners.buffer); let sum = 0; for (let i = 0; i < TILES; i++) if (i < far || i >= TILES - near) sum += ink[i * 64 + 15]; return sum }
  expect(weight(0.5)).toBeGreaterThan(weight(0.2) * 1.3)
  expect(weight(0.2)).toBeGreaterThan(weight(0) * 1.3)
  const slow = after({ room: 1, held: 1, used: 0, layers: EVEN }, 0.5).paint(look)
  expect([slow.far + slow.near > 0, slow.far + slow.near < TILES]).toEqual([true, true])       // it fills, it does not appear
})
test("the edge shines while the size changes, and not because the page was just opened", () => {
  const s = createShell(random(), false), go = (room: number, seconds: number) => { for (let t = 0; t < seconds; t += 0.05) s.step(0.05, { room, held: 0, used: 0, layers: EVEN }, true, 0, (speed) => 1 - Math.exp(-0.05 * speed)) }
  const brightest = () => { const { far, near } = s.paint(look), ink = new Uint8Array(s.corners.buffer); let top = 0; for (let i = 0; i < TILES; i++) if (i < far || i >= TILES - near) top = Math.max(top, ink[i * 64 + 15]); return top }
  go(0.5, 1); const opened = brightest()
  go(0.5, 8); const rests = brightest()
  go(0.52, 1); const grows = brightest()
  go(0.52, 9)
  expect([Math.abs(opened - rests) < 15, grows > rests + 80, Math.abs(brightest() - rests) < 15]).toEqual([true, true, true])
})
test("while the model is loaded the shell comes with its layers, and it makes room for the coil of a LoRA", () => {
  const all = { room: 1, held: 1, used: 0, layers: EVEN }, half = standing(all, { full: 0.5 })
  expect([half > TILES * 0.4, half < TILES * 0.65, standing(all, { full: 0 }), standing(all, { show: 0 })]).toEqual([true, true, 0, 0])
})
test("waves only leave while copies are used, more with more use, and none with reduced motion or without the engine", () => {
  const lit = (used: number, more = {}) => { const s = after({ room: 0.8, held: 0.7, used, layers: EVEN }, 6, more), { at, side } = blocks(576); let blocksLit = 0; s.light(at, side * side, () => { blocksLit++ }); return blocksLit + s.fronts(look.eye, true).length + s.fronts(look.eye, false).length }
  expect([lit(0), lit(6000, { still: true }), lit(6000, { works: false })]).toEqual([0, 0, 0])
  expect(lit(6000)).toBeGreaterThan(0)
  expect([copyWaves(0), copyWaves(Number.NaN)]).toEqual([{ many: 0, strong: 0 }, { many: 0, strong: 0 }])
  expect([copyWaves(3000).many > copyWaves(300).many, copyWaves(3000).strong > copyWaves(300).strong, copyWaves(1e7).many]).toEqual([true, true, 7])
})
test("a wave lights blocks of the layer it was sent to and no others", () => {
  const { at, side } = blocks(576), seen = new Set<number>(), s = createShell(random(), false)
  for (let i = 0; i < 200; i++) { s.step(0.05, { room: 0.8, held: 0.8, used: 3000, layers: only(5) }, true, 0, () => 0.1); s.light(at, side * side, (b, much) => { expect(much).toBeLessThanOrEqual(1); seen.add(Math.floor(b / 36)) }) }
  expect([...seen]).toEqual([5])
})
test("the layers weigh as much as their experts in RAM were used lately; without that reading all weigh the same", () => {
  const tier = Array<number>(576).fill(0), recent = Array<number>(576).fill(9)
  expect(copyLayers(tier, recent)).toEqual(EVEN)                       // nothing lives in RAM
  tier[40] = tier[41] = tier[575] = 2; recent[40] = 2; recent[41] = 4; recent[575] = 2
  const w = copyLayers(tier, recent)
  expect([w[0], w[1], w[15]]).toEqual([0, 0.75, 0.25])
  expect([copyLayers(tier, undefined), copyLayers([], [])]).toEqual([EVEN, EVEN])
  tier[0] = 3; expect(copyLayers(tier, recent)[0]).toBe(0)             // neither a card nor RAM
})
test("the copies of a frame: parts of all experts, use a second, and the layers", () => {
  const f = (expert_copies: object | null, copies_lately: object | null = null) => copies({ live: {}, expert_copies, copies_lately, experts_map: { recent: [3] } } as unknown as Frame, [2]), c = { room: 500, held: 250, experts: 1000, bytes: 1 }
  expect([f(null), f({ ...c, experts: 0 })]).toEqual([null, null])
  expect(f(c)).toEqual({ room: 0.5, held: 0.25, used: 0, layers: only(0) })
  expect(f(c, { used: 300, read_used: 100, seconds: 4 })?.used).toBe(100)
})
