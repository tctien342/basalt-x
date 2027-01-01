import { expect, test } from "bun:test"

import type { Kind } from "../domain"
import type { Shape } from "@/features/picture/PictureDialog"
import { away, inset, stones, type Box, type Point } from "@/features/picture/stone"
import { ALONE, gridOf, plan, type Out, type Plan, type Plate } from "../poster/poster"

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
const plates = (counts: number[], text: boolean): Plate[] => counts.map((n, i) => ({ name: `alias-${i}`, colour: "", note: "Low thinking, temperature 0.6", apart: "", figures: [{ big: "2,090", labels: ["tokens: 26 thinking, 2,064 answer", "tokens"], best: false }], outs: Array.from({ length: n }, (): Out => ({ shown: null, why: "", size: "", tokens: null, verdict: text ? null : { said: "Sound at once", end: "once" }, line: n > 1 ? ["2,090 tokens"] : [] })) }))
const of = (prompt: string, kind: Kind, counts: number[], measured = "") => ({ title: "", about: `HTML, ${counts.length} aliases`, prompt, same: ["high thinking"], measured, kind, scale: 900, plates: plates(counts, kind === "text"), model: "flash-next", at: 0 })
test("one to six aliases, one to three answers, every kind and shape: all inside, none over another, over the label or over the signature; the prompt is small", async () => {
  const models = ["flash-next", "flash-next and agnes-3.1-pro", "a-model-with-a-rather-long-name-48b-instruct, another-of-that-kind-120b-a12b and one-more-that-nobody-could-shorten"]
  const long = "Trang giới thiệu một quán cà phê nhỏ ở Đà Lạt, có thực đơn và giờ mở cửa. ".repeat(40)
  for (const prompt of ["A cat.", long]) for (const kind of ["text", "html", "svg"] as const) for (const shape of ["wide", "tall", "full"] as Shape[]) for (let n = 1; n <= 6; n++) for (const times of [1, 2, 3]) for (const ratio of prompt === long ? [0.75] : [0.5, 0.75, 2.4]) {
    // one of them has nothing to show, and one answer was left out
    const counts = Array.from({ length: n }, (_, i) => (i === 0 && times > 1 ? times - 1 : times)), say = `${kind} ${shape} ${n}x${times} ${ratio} ${prompt.length}`
    const p: Plan = await plan(x, { ...of(prompt, kind, counts, n % 2 ? "Speed measured alone at the engine" : ""), model: models[(n + times) % 3] }, shape, kind === "html" ? 0.625 : kind === "svg" ? ratio : 0.9, async (i, _, w) => (i === 1 ? 0 : w * ratio)), faults: string[] = []
    const outs = p.places.flatMap((q) => q.outs), under = p.under.bar + p.under.line
    if (p.places.map((q) => q.outs.length).join() !== counts.join()) faults.push("not all of them")
    p.places.forEach(({ slab: s, outs: own }, i) => {
      if (!(s.x >= 0 && s.y >= 0 && s.x + s.w <= p.w && s.y + s.h <= p.foot - 22 * p.u)) faults.push("outside")
      if (meet(s, p.label)) faults.push("over the label")
      if (p.places.slice(i + 1).some((q) => meet(s, q.slab))) faults.push("over another")
      if (own.some((o) => o.x < s.x || o.x + o.w > s.x + s.w + 0.01 || o.y < s.y || o.y + o.h + under > s.y + s.h - p.under.head + 0.01)) faults.push("out of its slab")
    })
    if (outs.some((o, i) => outs.slice(i + 1).some((q) => meet(o, q)))) faults.push("answers over each other")
    if (outs.some((o) => o.w < 150 || o.h < 60)) faults.push("too small")
    // the bottom line: who made it with the address, what the bars are, and the model with the day
    const [, ...foot] = p.calm
    if (foot.length < 3 || foot.some((a, i) => a.x < p.margin - 0.01 || a.x + a.w > p.w - p.margin + 0.01 || foot.slice(i + 1).some((b) => meet(a, b)) || meet(a, p.label) || p.places.some((q) => meet(a, q.slab)))) faults.push("the bottom line has no room")
    const l = p.label, asked = p.words.filter((v) => v.of === prompt), large = n === 1 && l.x > p.margin ? ALONE : 1
    if (l.y + l.h > p.foot - 22 * p.u) faults.push("the label is over the signature")
    if (p.words.some((v) => v.x < l.x || v.x + v.t.length * v.size * 0.55 > l.x + l.w || v.y > l.y + l.h || v.y - v.size * 0.92 < l.y - 1)) faults.push("words outside the label")
    if (asked.some((v) => v.size < 15 * p.u * large || v.size > 17 * p.u * large)) faults.push("the prompt is not of its size")
    const lines = new Set(asked.map((v) => v.y)).size, wide = Math.max(...asked.map((v) => v.x + v.t.length * v.size * 0.55)) - asked[0].x
    if (shape !== "full" && lines > 2 && lines * asked[0].size * 1.4 * wide > p.w * p.h * 0.145) faults.push("the prompt takes too much")
    if (prompt === "A cat." && asked.map((v) => v.t).join() !== "A cat.") faults.push("the prompt is not whole")
    if (prompt === long) { const m = /… \(([\d,]+) more words\)$/.exec(asked.at(-1)!.t), left = asked.map((v) => v.t).join(" ").replace(/… \(.*$/, "").split(" ").length; if (Number(m?.[1].replace(",", "")) !== long.trim().split(" ").length - left) faults.push("not the right number of words is missing") }
    expect([say, faults]).toEqual([say, []])
  }
})
test("the answers get the picture; eighteen texts make it higher than its shape; in the whole shape aliases stand beside each other", async () => {
  for (const [shape, n, least] of [["wide", 2, 0.4], ["wide", 4, 0.5], ["wide", 6, 0.35], ["tall", 2, 0.5], ["tall", 4, 0.4]] as const) {
    const p = await plan(x, of("A cat.", "html", Array(n).fill(1)), shape, 0.625, async (_, __, w) => w * 0.625)
    expect(p.places.flatMap((q) => q.outs).reduce((a, o) => a + o.w * o.h, 0) / (p.w * p.h)).toBeGreaterThan(least)
    expect(p.h / p.w).toBeLessThanOrEqual(shape === "wide" ? 0.8 : 5 / 3)
  }
  expect((await plan(x, of("A cat.", "text", [3, 3, 3, 3, 3, 3]), "wide", 0.9, async (_, __, w) => w * 2)).h).toBeGreaterThan(1280)
  expect([2, 3, 4, 5, 6].map((n) => gridOf(n, 3, "full", 1, { w: 1400, h: () => 600 }, 30, () => ({ bar: 0, line: 0, head: 52, rows: 1 })).cols)).toEqual([2, 3, 2, 3, 3])
})
