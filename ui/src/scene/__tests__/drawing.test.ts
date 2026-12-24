import { expect, test } from "bun:test"

import * as glsl from "../glsl"
import { createScene, type SceneData } from "../scene"
import type { Training } from "../training"

/** A WebGL that draws nothing but notes which drawing target every clear and draw goes to: `null` is the screen. */
function fakeGl() {
  const drawn: unknown[] = []
  let target: unknown = null
  const does: Record<string, (...a: unknown[]) => unknown> = {
    bindFramebuffer: (_, to) => { target = to },
    clear: () => { drawn.push(target) }, drawArraysInstanced: () => { drawn.push(target) }, drawArrays: () => { drawn.push(target) },
    getShaderParameter: () => true, isContextLost: () => false, getExtension: () => null,
  }
  const gl = new Proxy({}, { get: (_, name: string) => does[name] ?? (/^[A-Z_0-9]+$/.test(name) ? name : () => ({})) })
  return { gl, drawn }
}
function show(training: Training | null) {
  const { gl, drawn } = fakeGl(), canvas = document.createElement("canvas"), make = document.createElement
  let wide = 1200
  Object.defineProperties(canvas, { clientWidth: { get: () => wide }, clientHeight: { value: 800 }, getContext: { value: () => gl } })
  const ink = { canvas: {}, fillRect() {}, getImageData: () => ({ data: [90, 90, 90, 255] }) }
  document.createElement = (() => ({ getContext: () => ink })) as never
  try {
    const data: SceneData = { tier: [0, 1, 1, 2], heat: [1, 0, 0, 1], streams: [{ mode: "write", rate: 1 }], live: true, training, asleep: false, filled: 1, waking: false, lent: null, table: null }
    const scene = createScene(canvas, () => ({ x: 0, y: 0, w: 800, h: 600, calm: false, snap: false }), true)!   // still: every update draws at once
    const frame = (d: SceneData) => { drawn.length = 0; scene.update(d); return [...drawn] }
    const first = frame(data)
    wide = 1000
    return { first, resized: frame(data), after: frame({ ...data, training: null }) }
  } finally { document.createElement = make }
}

test("no shader names a constant of the script: it would not compile, and the page would be gone", () => {
  for (const src of Object.values(glsl)) if (typeof src === "string") expect(src).not.toMatch(/\b(LENGTH|LAYERS|SIDE|CELL|TURN|ROUND)\b/)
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
