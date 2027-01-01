// When a page with a canvas is ready for its picture: what counts as drawn. The looking itself needs a browser (features/compare/README.md).
import { expect, test } from "bun:test"

import { EMPTY, makesCanvas, marksOf } from "../settles"
import { pageStill } from "../still"

const W = 160, H = 100
const paint = (f: (x: number, y: number) => [number, number, number]) => { const d = new Uint8ClampedArray(W * H * 4); for (let y = 0; y < H; y++) for (let x = 0; x < W; x++) d.set([...f(x, y), 255], (y * W + x) * 4); return d }
const marks = (f: Parameters<typeof paint>[0]) => marksOf(paint(f), W, H)

test("one colour and a soft gradient are an empty canvas, a few small things on it are not", () => {
  const sky = (x: number, y: number): [number, number, number] => [120 + y * 0.6, 180 + x * 0.3, 200 + Math.hypot(x - 80, y - 50) * 0.5]
  expect([marks(() => [20, 30, 40]).marks, marks(sky).marks]).toEqual([0, 0])
  expect(marks((x, y) => (x % 40 === 9 && y % 40 === 9 ? [255, 255, 255] : sky(x, y))).marks).toBeGreaterThan(EMPTY)
})
test("more things, and the same ones standing out more, are more; where they are is not", () => {
  const blocks = (n: number, by: number, from = 0) => marks((x, y) => (Math.floor((x - from) / 10) < n && x >= from && (x - from) % 10 < 5 && y > 40 && y < 60 ? [100 + by, 100, 100] : [100, 100, 100])).strength
  expect(blocks(8, 60)).toBeGreaterThan(blocks(4, 60) * 1.5)
  expect(blocks(8, 60)).toBeGreaterThan(blocks(8, 15) * 2)
  expect(blocks(4, 60, 30)).toBeCloseTo(blocks(4, 60, 20), 5)
})
test("a page without a canvas is looked for one only when a script of it makes one", () => {
  expect(["<canvas id=a></canvas><script>document.createElement('canvas')</script>", "<p>x", "<script>const c = document.createElement( \"canvas\")</script>", "<script>new THREE.WebGLRenderer()</script>"].map(makesCanvas)).toEqual([false, false, true, true])
})
test("what runs in the frame is whole by itself: it ends no script and can be read there", () => {
  let doc = ""
  const made = document.createElement.bind(document)
  document.createElement = ((tag: string) => { const el = made(tag); if (tag === "iframe") Object.defineProperty(el, "srcdoc", { set(v: string) { doc = v } }); return el }) as typeof document.createElement
  const stop = new AbortController()
  return (async () => {
    try {
      const p = pageStill("<p>x", { picture: false, width: 100, height: 80, whole: false }, stop.signal).catch(() => {})
      for (let i = 0; i < 50 && !doc; i++) await new Promise((r) => setTimeout(r, 5))
      stop.abort(new Error("enough")); await p
    } finally { document.createElement = made }
    expect(doc.match(/<\/script>/g)!.length).toBe(1)
    expect(() => new Function(/<script>([^]*)<\/script>/.exec(doc)![1])).not.toThrow()
  })()
})
