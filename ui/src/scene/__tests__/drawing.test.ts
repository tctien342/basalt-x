import { expect, test } from "bun:test"

import * as glsl from "../glsl"
import { createScene, type SceneData } from "../scene"
import type { Training } from "../training"

/** A WebGL that draws nothing but notes which drawing target every clear and draw goes to: `null` is the screen. */
function fakeGl(more: Record<string, (...a: unknown[]) => unknown> = {}) {
  const drawn: unknown[] = []
  let target: unknown = null
  const does: Record<string, (...a: unknown[]) => unknown> = {
    bindFramebuffer: (_, to) => { target = to },
    clear: () => { drawn.push(target) }, drawArraysInstanced: () => { drawn.push(target) }, drawElements: () => { drawn.push(target) }, drawElementsInstanced: () => { drawn.push(target) }, drawArrays: () => { drawn.push(target) },
    isContextLost: () => false, getExtension: () => null, ...more,
  }
  const gl = new Proxy({}, { get: (_, name: string) => does[name] ?? (/^[A-Z_0-9]+$/.test(name) ? name : () => ({})) })
  return { gl, drawn }
}
function show(training: Training | null, more = {}) {
  const { gl, drawn } = fakeGl(more), canvas = document.createElement("canvas"), make = document.createElement
  let wide = 1200
  Object.defineProperties(canvas, { clientWidth: { get: () => wide }, clientHeight: { value: 800 }, getContext: { value: () => gl } })
  const ink = { canvas: {}, fillRect() {}, getImageData: () => ({ data: [90, 90, 90, 255] }) }
  document.createElement = (() => ({ getContext: () => ink })) as never
  try {
    const data: SceneData = { tier: [0, 1, 1, 2], heat: [1, 0, 0, 1], streams: [{ mode: "write", rate: 1 }], live: true, training, asleep: false, filled: 1, waking: false, table: null, copies: null, index: null }
    const scene = createScene(canvas, () => ({ x: 0, y: 0, w: 800, h: 600, calm: false, dim: false, off: false, snap: false }), true)!   // still: every update draws at once
    const frame = (d: SceneData) => { drawn.length = 0; scene.update(d); return [...drawn] }
    const first = frame(data)
    wide = 1000
    return { first, resized: frame(data), after: frame({ ...data, training: null }) }
  } finally { document.createElement = make }
}

test("no shader names a constant of the script: it would not compile, and the page would be gone", () => {
  for (const src of Object.values(glsl)) if (typeof src === "string") expect(src).not.toMatch(/\b(LENGTH|LAYERS|SIDE|LATE|TURN|ROUND)\b/)
})
test("without a training the whole picture goes to the screen, also after a change of size", () => {
  const { first, resized } = show(null)
  for (const frame of [first, resized]) { expect(frame.length).toBeGreaterThan(2); expect(frame.every((to) => to === null)).toBe(true) }
})
test("a training draws its haze aside first and the picture on the screen last", () => {
  const { first, resized, after } = show({ kind: "lora", mode: "learn", done: 0.5, step: 3, names: [] })
  for (const frame of [first, resized]) { expect(frame[0]).not.toBeNull(); expect(frame.at(-1)).toBeNull(); expect(frame.filter((to) => to === null).length).toBeGreaterThan(2) }
  expect(after.at(-1)).toBeNull()
})
test("nothing is drawn before the programs are ready, and a broken one leaves the page without the picture", () => {
  const ext = { getExtension: () => ({ COMPLETION_STATUS_KHR: "DONE" }) }, asked: unknown[] = []
  const waits = show(null, { ...ext, getProgramParameter: (_: unknown, what: unknown) => { asked.push(what); return false } })
  expect([waits.first, waits.resized]).toEqual([[], []])
  expect(asked).not.toContain("LINK_STATUS")                         // asking for it would hold the page
  expect(show(null, { ...ext, getProgramParameter: () => true }).first.length).toBeGreaterThan(2)
  const said = console.error; let errors = 0
  console.error = () => { errors++ }
  try { expect(show(null, { getProgramParameter: () => false }).after).toEqual([]) } finally { console.error = said }
  expect(errors).toBe(1)
})
test("the lightning of a slot whose words use what they need is drawn on top, and only while it writes", () => {
  const { gl, drawn } = fakeGl(), canvas = document.createElement("canvas"), make = document.createElement
  Object.defineProperties(canvas, { clientWidth: { value: 1200 }, clientHeight: { value: 800 }, getContext: { value: () => gl } })
  document.createElement = (() => ({ getContext: () => ({ canvas: {}, fillRect() {}, getImageData: () => ({ data: [90, 90, 90, 255] }) }) })) as never
  try {
    const scene = createScene(canvas, () => ({ x: 0, y: 0, w: 800, h: 600, calm: false, dim: false, off: false, snap: false }), true)!
    const count = (stream: SceneData["streams"][number]) => { drawn.length = 0; scene.update({ tier: Array(576).fill(0), heat: [], streams: [stream], live: true, training: null, asleep: false, filled: 1, waking: false, table: null, copies: null, index: null }); return drawn.length }
    const plain = count({ mode: "write", rate: 1 }), k = { least: 7, most: 16 }
    expect(count({ mode: "write", rate: 1, keep: 0.25, k })).toBe(plain + 1)
    expect(count({ mode: "read", rate: 1, k })).toBeLessThanOrEqual(plain)
  } finally { document.createElement = make }
})
test("the shell of 2-bit copies is drawn once behind the blocks and once before them; with reduced motion use sends no waves", () => {
  const { gl, drawn } = fakeGl(), canvas = document.createElement("canvas"), make = document.createElement
  Object.defineProperties(canvas, { clientWidth: { value: 1200 }, clientHeight: { value: 800 }, getContext: { value: () => gl } })
  document.createElement = (() => ({ getContext: () => ({ canvas: {}, fillRect() {}, getImageData: () => ({ data: [90, 90, 90, 255] }) }) })) as never
  try {
    const scene = createScene(canvas, () => ({ x: 0, y: 0, w: 800, h: 600, calm: false, dim: false, off: false, snap: false }), true)!
    const count = (copies: SceneData["copies"], live = true) => { drawn.length = 0; scene.update({ tier: Array(576).fill(0), heat: [], streams: [{ mode: "write", rate: 1 }], live, training: null, asleep: false, filled: 1, waking: false, table: null, copies, index: null }); return drawn.length }
    const none = count(null), layers = Array(16).fill(1 / 16)
    expect([count({ room: 0.9, held: 0.4, used: 0, layers }), count({ room: 0.9, held: 0.4, used: 3000, layers }), count({ room: 0, held: 0, used: 0, layers }), count(null)]).toEqual([none + 2, none + 2, none, none])
    expect(count({ room: 0.9, held: 0.4, used: 3000, layers }, false)).toBeLessThanOrEqual(none + 2)
  } finally { document.createElement = make }
})
test("behind a page it is drawn a third as often, at rest half as often, unseen not at all, a page that opens is drawn before it goes on, and frames never queue up", () => {
  let done = "SIGNALED"
  const { gl, drawn } = fakeGl({ getSyncParameter: () => done }), canvas = document.createElement("canvas"), make = document.createElement, was = { raf: globalThis.requestAnimationFrame, stop: globalThis.cancelAnimationFrame, set: globalThis.setTimeout, clear: globalThis.clearTimeout, now: performance.now }
  Object.defineProperties(canvas, { clientWidth: { value: 1200 }, clientHeight: { value: 800 }, getContext: { value: () => gl } })
  document.createElement = (() => ({ getContext: () => ({ canvas: {}, fillRect() {}, getImageData: () => ({ data: [90, 90, 90, 255] }) }) })) as never
  // a clock of our own: 60 frames a second, and timers in between
  let now = 1000, id = 0, due: { id: number; at: number; run: () => void }[] = []
  const later = (at: number, run: () => void) => { due.push({ id: ++id, at, run }); return id }, drop = (n: number) => { due = due.filter((d) => d.id !== n) }
  Object.assign(globalThis, { requestAnimationFrame: (f: (t: number) => void) => later((Math.floor(now * 0.06) + 1) / 0.06, () => f(now)), cancelAnimationFrame: drop, setTimeout: (f: () => void, ms: number) => later(now + ms, f), clearTimeout: drop })
  performance.now = () => now
  const pass = (ms: number) => { const end = now + ms; let frames = 0; for (;;) { const next = due.filter((d) => d.at <= end).sort((a, b) => a.at - b.at)[0]; if (!next) break; drop(next.id); now = next.at; drawn.length = 0; next.run(); if (drawn.length) frames++ } now = end; return frames }
  try {
    const at = { x: 0, y: 0, w: 800, h: 600, calm: false, dim: false, off: false, snap: false }, scene = createScene(canvas, () => ({ ...at }), false)!
    const show = (streams: SceneData["streams"]) => scene.update({ tier: Array(576).fill(0), heat: [], streams, live: true, training: null, asleep: false, filled: 1, waking: false, table: null, copies: null, index: null })
    show([{ mode: "write", rate: 1 }])
    expect(pass(1000)).toBeGreaterThan(55)
    at.dim = true
    pass(1000)                                                       // the change itself is drawn in full
    const dim = pass(1000); expect(dim).toBeGreaterThan(16); expect(dim).toBeLessThan(22)
    show([]); pass(3000)                                             // nobody asks any more
    const rest = pass(1000); expect(rest).toBeGreaterThan(7); expect(rest).toBeLessThan(12)
    at.dim = false; pass(200); const calm = pass(1000); expect(calm).toBeGreaterThan(26); expect(calm).toBeLessThan(32)
    show([{ mode: "write", rate: 1 }]); pass(100); expect(pass(500)).toBeGreaterThan(26)   // and at once in full again
    at.dim = false; at.off = true; pass(300); expect(pass(1000)).toBe(0)
    at.off = false; scene.yield(); expect(pass(150)).toBe(0); expect(pass(200)).toBeGreaterThan(8)
    done = "UNSIGNALED"; pass(100); expect(pass(500)).toBe(0)        // a card that is not done with the last one gets no more
    done = "SIGNALED"; expect(pass(200)).toBeGreaterThan(8)
    scene.destroy(); expect(due).toEqual([])
  } finally { document.createElement = make; performance.now = was.now; Object.assign(globalThis, { requestAnimationFrame: was.raf, cancelAnimationFrame: was.stop, setTimeout: was.set, clearTimeout: was.clear }) }
})
