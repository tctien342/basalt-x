import { expect, test } from "bun:test"

import { gridOf, plan, type Plan, type Shape } from "../poster/poster"
import { away, inset, stones, type Box, type Point } from "../poster/stone"

const pen = { font: "", letterSpacing: "", measureText: (t: string) => ({ width: t.length * parseFloat(/ ([\d.]+)px/.exec(pen.font)![1]) * 0.55 }) }, x = pen as unknown as CanvasRenderingContext2D
const area = (e: Point[]) => Math.abs(e.reduce((a, p, i) => { const q = e[(i + 1) % e.length]; return a + p[0] * q[1] - q[0] * p[1] }, 0)) / 2
const meet = (a: Box, b: Box) => a.x < b.x + b.w && b.x < a.x + a.w && a.y < b.y + b.h && b.y < a.y + a.h

test("the same prompt always grows the same field, another one another; the columns fill it without a gap", () => {
  const one = stones(600, 400, 80, 7), inside = one.reduce((a, s) => a + area(s.edge), 0)
  expect(stones(600, 400, 80, 7)).toEqual(one)
  expect(stones(600, 400, 80, 8)).not.toEqual(one)
  expect(inside).toBeGreaterThan(600 * 400)
  for (const s of one) expect(area(inset(s.edge, 3))).toBeLessThan(area(s.edge))
  expect([away([5, 5], { x: 0, y: 0, w: 10, h: 10 }), away([13, 14], { x: 0, y: 0, w: 10, h: 10 })]).toEqual([0, 5])
})
test("two to six aliases, one to three answers, every kind and shape: all inside, none over another, over the prompt or over the signature", async () => {
  const long = "Trang giới thiệu một quán cà phê nhỏ ở Đà Lạt, có thực đơn và giờ mở cửa. ".repeat(12)
  for (const prompt of ["A cat.", long]) for (const kind of ["text", "html", "svg"] as const) for (const shape of ["wide", "tall", "full"] as Shape[]) for (let n = 2; n <= 6; n++) for (const times of [1, 2, 3]) for (const ratio of [0.5, 0.75, 2.4]) {
    // one of them has nothing to show, and one answer was left out
    const counts = Array.from({ length: n }, (_, i) => (i === 0 && times > 1 ? times - 1 : times)), say = `${kind} ${shape} ${n}x${times} ${ratio}`
    const p: Plan = await plan(x, { prompt, kind, scale: 900, checked: kind !== "text", measured: n % 2 ? "Speed measured alone at the engine" : "" }, counts, shape, kind === "html" ? 0.64 : kind === "svg" ? ratio : 0.9, async (i, _, w) => (i === 1 ? 0 : w * ratio)), faults: string[] = []
    const outs = p.places.flatMap((q) => q.outs)
    if (p.places.map((q) => q.outs.length).join() !== counts.join()) faults.push("not all of them")
    p.places.forEach(({ slab: s, outs: own }, i) => {
      if (!(s.x >= 0 && s.y >= 0 && s.x + s.w <= p.w && s.y + s.h <= p.foot - 20)) faults.push("outside")
      if (meet(s, { ...p.head, h: p.head.h - 8 })) faults.push("over the prompt")
      if (p.places.slice(i + 1).some((q) => meet(s, q.slab))) faults.push("over another")
      if (own.some((o) => o.x < s.x || o.x + o.w > s.x + s.w + 0.01 || o.y < s.y || o.y + o.h + (kind === "text" ? 26 : 46) + (n % 2 ? 24 : 0) > s.y + s.h - 40)) faults.push("out of its slab")
    })
    if (outs.some((o, i) => outs.slice(i + 1).some((q) => meet(o, q)))) faults.push("answers over each other")
    if (outs.some((o) => o.w < 150 || o.h < 60)) faults.push("too small")
    if (shape !== "full" && (times === 1 && n < 4 && kind !== "svg") && p.w / p.h !== (shape === "wide" ? 16 / 9 : 0.8)) faults.push("another shape")
    if (prompt === long && shape === "wide" && !p.lines.at(-1)!.endsWith("…")) faults.push("the prompt is not cut")
    expect([say, faults]).toEqual([say, []])
  }
})
test("eighteen texts make the picture taller than its shape; in the whole shape aliases stand beside each other", async () => {
  expect((await plan(x, { prompt: "A cat.", kind: "text", scale: 900, checked: false, measured: "" }, [3, 3, 3, 3, 3, 3], "wide", 0.9, async (_, __, w) => w * 2)).h).toBeGreaterThan(900)
  expect([2, 3, 4, 5, 6].map((n) => gridOf(n, 3, "full", 1, { x: 0, y: 0, w: 1400, h: 600 }, 30).cols)).toEqual([2, 3, 2, 3, 3])
})
