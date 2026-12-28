import { expect, test } from "bun:test"

import type { SceneData } from "../scene"
import { createSketch, held, picks, PLACES, squares } from "../sketch"
import { BOWL, heldPlates, LAYERS, lookups, plates, SIDE, waves } from "../training"

test("a square of the flat picture has the place of most of its experts and their use", () => {
  const tier = Array.from({ length: 576 }, (_, i) => (i < 36 ? 2 : i % 6 === 0 ? 1 : 0)), all = squares(tier, tier.map(() => 0.5))
  expect(all).toHaveLength(LAYERS * 6)
  expect(all.slice(0, 6).every((c) => c.tier === 2)).toBe(true)
  expect(all.slice(6).every((c) => c.tier === 0 && c.heat === 0.5)).toBe(true)
  expect(squares([], []).every((c) => c.tier === -1 && c.heat === 0)).toBe(true)
})
test("only a slot at work looks something up, and a faster one more", () => {
  expect([lookups("off", 1), lookups("hold", 1)]).toEqual([0, 0])
  expect(lookups("read", 1)).toBeGreaterThan(lookups("read", 0))
  expect(lookups("write", 0)).toBeGreaterThan(0)
})
test("more lookups make more and faster waves, and there is one at rest too", () => {
  const rest = waves(0), some = waves(15), many = waves(500)
  expect(rest.every).toBeLessThan(10)
  expect(some.every).toBeLessThan(rest.every); expect(many.every).toBeLessThan(some.every)
  expect(some.speed).toBeGreaterThan(rest.speed); expect(many.speed).toBeGreaterThan(some.speed)
})
test("the plates stand apart on a bowl under the pipe, look to its middle and come from far to near, also after a while", () => {
  for (const all of [plates(), plates(1234.5)]) {
  for (const [i, { at: [x, y, z], up }] of all.entries()) {
    expect(y).toBeLessThan(-SIDE / 2); expect(y).toBeGreaterThanOrEqual(BOWL.bottom)
    expect(Math.hypot(...up)).toBeCloseTo(1); expect(up[0] * x + up[2] * z).toBeLessThanOrEqual(0)
    for (const other of all.slice(i + 1)) expect(Math.hypot(other.at[0] - x, other.at[2] - z)).toBeGreaterThan(0.3)
  }
  expect(all[0].at[0]).toBeGreaterThan(all.at(-1)!.at[0])
  expect(all.every(({ at: [x, , z] }) => Math.hypot(x / BOWL.x, z / BOWL.z) > BOWL.hole - 0.01)).toBe(true)
  expect(new Set(all.map((p) => p.id)).size).toBe(all.length)
  }
})
test("the plates held in RAM grow with the row cache and leave the last ring to the SSD", () => {
  const all = plates(), rim = Math.max(...all.map((p) => p.r))
  expect([heldPlates(0), heldPlates(-1)]).toEqual([0, 0])
  expect(heldPlates(0.5)).toBeGreaterThan(0); expect(heldPlates(5)).toBe(heldPlates(1))
  expect(all.filter((p) => p.r === rim).every((p) => p.id >= heldPlates(1))).toBe(true)
})

/** A canvas that notes what is drawn, with the name of a colour as its value. */
function paper() {
  const drawn: { hue: string; alpha: number; x: number }[] = [], note = (hue: unknown, x = 0) => drawn.push({ hue: String(hue), alpha: c.globalAlpha, x })
  const c = { globalAlpha: 1, strokeStyle: "", fillStyle: "", lineWidth: 1, lineCap: "", lineDashOffset: 0, setTransform() {}, clearRect() {}, beginPath() {}, moveTo() {}, lineTo() {}, ellipse() {}, arc() {}, setLineDash() {}, stroke() { note(c.strokeStyle) }, fill() { note(c.fillStyle) }, fillRect(x: number) { note(c.fillStyle, x) } }
  return { drawn, canvas: { clientWidth: 288, clientHeight: 152, width: 0, height: 0, getContext: () => c } as unknown as HTMLCanvasElement }
}
const tier = Array.from({ length: 576 }, (_, i) => i % 3), quiet: SceneData = { tier, heat: tier.map(() => 1), streams: [{ mode: "off", rate: 0 }], live: true, training: null, asleep: false, filled: 1, waking: false, table: null, copies: null, index: null }
const names = Array.from({ length: 80 }, (_, i) => ({ key: `#${i}`, learnt: i < 40 }))
/** The colours of the last frame after some seconds, and how strong each was at most. */
function look(data: Partial<SceneData>, still = false, then?: Partial<SceneData>, after = 0.6) {
  const old = [globalThis.getComputedStyle, globalThis.document, globalThis.devicePixelRatio]
  Object.assign(globalThis, { getComputedStyle: () => ({ getPropertyValue: (n: string) => n }), document: { documentElement: { dataset: { theme: "dark" } } }, devicePixelRatio: 1 })
  try {
    const { drawn, canvas } = paper(), s = createSketch(canvas, still), out = new Map<string, number>()
    let now = 0
    const run = (d: Partial<SceneData>, seconds: number) => { s.update({ ...quiet, ...d }); for (let i = 0; i < (still ? 1 : seconds * 30); i++) { drawn.length = 0; s.draw(now += 33) } }
    run(data, 6); if (then) run(then, after)
    for (const d of drawn) { expect(Number.isFinite(d.alpha) && d.alpha >= 0 && d.alpha <= 1 && d.hue.startsWith("--")).toBe(true); out.set(d.hue, Math.max(out.get(d.hue) ?? 0, d.alpha)) }
    return { much: (hue: string) => out.get(`--${hue}`) ?? 0, drawn: [...drawn], busy: s.busy }
  } finally { Object.assign(globalThis, { getComputedStyle: old[0], document: old[1], devicePixelRatio: old[2] }) }
}
test("a slot at work, a ring and the lookups have their colours, and none of them at rest", () => {
  const rest = look({}), reads = look({ streams: [{ mode: "read", rate: 1 }], table: { filled: 0.5, ssd: 1 } }), writes = look({ streams: [{ mode: "write", rate: 1 }] })
  expect([rest.much("read"), rest.much("ember"), rest.much("ok")]).toEqual([0, 0, 0])
  expect(reads.much("read")).toBeGreaterThan(0.8); expect(reads.much("fg")).toBeGreaterThan(0.5)   // the SSD's lookups are white
  expect(writes.much("ember")).toBeGreaterThan(0.8); expect(writes.much("read")).toBe(0)
})
test("search vectors shine at the ring, and a request takes them away", () => {
  const index = { done: 0.4, pace: 1.5, depth: 1 / 3 }
  expect(look({ index }).drawn.length).toBeGreaterThan(look({}).drawn.length + 20)
  expect(look({ index }, true).drawn.length).toBeGreaterThan(look({}, true).drawn.length + 20)
  expect(look({ index }, false, { index: null, streams: [{ mode: "hold", rate: 0 }] }).much("fg")).toBeLessThan(0.02)
})
test("a training is green, a failed one is not, and it leaves again", () => {
  for (const kind of ["lora", "pack"] as const) for (const still of [false, true]) {
    const job = { kind, mode: "learn", done: 0.5, step: 4, names: kind === "pack" ? names : [] } as const
    expect(look({ asleep: true, training: job }, still).much("ok")).toBeGreaterThan(0.4)
    const failed = look({ training: { ...job, mode: "failed" } }, still)
    expect([failed.much("ok"), failed.much("err") > 0.4]).toEqual([0, true])
    expect(look({ training: job }, still, {}, 4).much("ok")).toBeLessThan(0.05)
  }
})
test("copies stand as far as there is room, and are gone without", () => {
  const some = (room: number) => look({ tier: tier.map(() => 0), copies: { room, held: room, used: 0, layers: [] } }).drawn.filter((d) => d.hue === "--ram").length
  expect([some(0), some(0.5), some(1)]).toEqual([0, 32, 64])
  expect(look({ copies: { room: 1, held: 1, used: 6000, layers: Array(LAYERS).fill(1 / LAYERS) } }).much("ram")).toBeGreaterThan(0.6)
})
test("the blocks fill up as the model loads, and what no slot may pick goes dark", () => {
  const strong = (d: Partial<SceneData>) => look(d, true).drawn.filter((x) => /gpu|ram/.test(x.hue) && x.alpha > 0.5).length
  expect(strong({})).toBeGreaterThan(90)
  expect(strong({ filled: 0.5 })).toBeLessThan(strong({}) * 0.6); expect(strong({ filled: 0 })).toBe(0); expect(strong({ asleep: true })).toBe(0)
  expect(strong({ streams: [{ mode: "write", rate: 1, keep: 0.5 }] })).toBeLessThan(75)
  expect(look({ filled: 0, waking: true }).drawn.length).toBeGreaterThan(90)
})
test("a slot picks its share of each layer, and the last plates stay the SSD's", () => {
  for (let l = 0; l < LAYERS; l++) expect(Array.from({ length: 6 }, (_, r) => picks(l * 6 + r, 0, 0.5)).filter(Boolean)).toHaveLength(3)
  expect(picks(5, 3, 1)).toBe(true)
  expect([held(0), held(1) < PLACES.length]).toEqual([0, true])
  expect(PLACES.at(-1)!.r).toBeGreaterThan(0.9)
})
test("it says when it hardly moves, so that it can be drawn less often", () => {
  expect(look({}).busy).toBe(false); expect(look({ asleep: true }).busy).toBe(false)
  for (const d of [{ streams: [{ mode: "write", rate: 1 }] }, { index: { done: 0, pace: 1, depth: 1 } }, { waking: true }, { filled: 0.5 }] as Partial<SceneData>[]) expect(look(d).busy).toBe(true)
  expect(look({ streams: [{ mode: "write", rate: 1 }] }, false, {}, 4).busy).toBe(false)
})
