/** The report of the benchmark as a picture: words, figures and thin bars straight on a ground of features/picture, on one line at the left; the ground is seen beside or above them. What it says comes from report.ts. No React. */
import { fixed, int, isNum } from "@/lib/format"
import type { Box } from "@/features/picture/stone"
import { brightOf, contrast, type Spec } from "@/features/picture/ground"
import { font, short, wrap } from "@/features/picture/letters"
import { sign, type Style } from "@/features/picture/style"
import { atOnceOf, drafted, listed, signed, WRITING, type Entry, type Report } from "./report"

/** `full`: each prompt of each run has a bar of its own. */
export type Shape = "wide" | "tall" | "full"
export interface Face { colour: string; avatar?: CanvasImageSource }
type Ctx = CanvasRenderingContext2D

/** Everything that stands on the ground. `y` of a word is its baseline; `of` is the run whose colour or face it has. */
interface Word { kind: "word"; t: string; x: number; y: number; w: number; size: number; weight: number; tight: number; ink: "ink" | "quiet" }
type Mark = { kind: "bar" | "face"; x: number; y: number; w: number; h: number; of: number } | { kind: "zero" | "rule" | "mind"; x: number; y: number; w: number; h: number }
export interface Plan { w: number; h: number; left: number; words: Word[]; marks: Mark[]; /** Blocks of words, for the ground to be calm in. */ calm: Box[]; }

const FOOT = 98, NAMES = { conv: "Conversation", prose: "Prose", struct: "JSON" }
const guessed = (e: Entry) => WRITING.some((id) => e.run.rows[id].est), figure = (v: number, digits: number, est = false) => `${est ? "≈ " : ""}${fixed(v, digits)}`
/** Two lines for the machine as in a caption, then what was on, how it was measured, what to mind. */
const facts = (r: Report) => ({ machine: r.machine, rest: [r.on.length ? `On: ${listed(r.on)}` : "", `${r.measured.join("; ")}.`].filter(Boolean), mind: r.mind })

/** Grows with what there is to say. */
export function plan(x: Ctx, r: Report, shape: Shape): Plan {
  const tall = shape === "tall", W = tall ? 1200 : 1600, u = tall ? 1.24 : 1, left = tall ? 72 : 96, wide = tall ? W - 2 * left : shape === "full" ? 1300 : r.entries.length > 1 ? 1110 : 1040, one = r.entries.length === 1
  const words: Word[] = [], marks: Mark[] = [], calm: Box[] = []
  let y = tall ? 72 : 84
  const put = (t: string, px: number, py: number, size: number, weight = 400, ink: Word["ink"] = "ink", most = Infinity, tight = size > 60 ? -0.045 : size > 26 ? -0.015 : 0): number => {
    font(x, t, size, weight, tight)
    const own = most < Infinity ? short(x, t, most) : t, w = x.measureText(own).width
    words.push({ kind: "word", t: own, x: px, y: py, w, size, weight, tight, ink })
    return w
  }
  const lines = (t: string, size: number, most: number, weight = 400) => { font(x, t, size, weight); return wrap(x, t, most) }

  // whose it is, or what they have in common
  const [model, ...sizes] = r.model.split(", "), size = sizes.join(", ")
  if (one && r.entries[0].run.model !== r.base) {
    const e = r.entries[0], face = 62 * u, own = listed([...e.mind, ...e.differs])
    marks.push({ kind: "face", x: left - face * 0.1, y, w: face, h: face, of: 0 })
    put(e.name, left + face + 10 * u, y + face * 0.76, 50 * u, 500, "ink", wide - face - 10 * u)
    y += face
    for (const t of [r.model, ...lines(own, 20 * u, wide).slice(0, 2)].filter(Boolean)) put(t, left, (y += 30 * u), 20 * u, 400, "quiet")
    y += 6 * u
  } else {
    y += 40 * u
    const w = put(model, left, y, 46 * u, 500, "ink", wide - 150 * u)
    if (size) put(size, left + w + 18 * u, y, 22 * u, 400, "quiet")
    if (one && r.entries[0].mind.length) put(listed(r.entries[0].mind), left, (y += 32 * u), 20 * u, 400, "quiet")
  }

  if (one) {
    const e = r.entries[0], read = e.run.rows.prefill, big = 138 * u, half = tall ? 540 : 560
    y += 74 * u
    put("Writing", left, y, 22 * u, 500, "quiet"); put("Prompt reading", left + half, y, 22 * u, 500, "quiet")
    y += big * 0.86
    const units = (t: string, px: number) => { const w = put(t, px - big * 0.028, y, big, 500); put("tok/s", px + w + 2 * u, y, 26 * u, 400, "quiet") }
    units(figure(e.writing, e.writing < 1000 ? 1 : 0, guessed(e)), left); units(figure(read.tps, 0, read.est), left + half)
    put(`${int(read.n)} tokens in ${fixed(read.n / read.tps, 1)} s`, left + half, y + 44 * u, 19 * u, 400, "quiet")
    // its three texts on one scale
    const label = 132 * u, tail = 78 * u, room = half - label - tail - 40 * u, top = Math.max(...WRITING.map((id) => e.run.rows[id].tps)), start = y + 26 * u
    WRITING.forEach((id, i) => {
      const q = e.run.rows[id], at = start + i * 50 * u, w = (q.tps / top) * room
      put(NAMES[id], left, at + 19 * u, 19 * u, 400)
      marks.push({ kind: "bar", x: left + label, y: at + 8 * u, w, h: 9 * u, of: 0 })
      put(figure(q.tps, 1, q.est), left + label + w + 11 * u, at + 19 * u, 21 * u, 600)
      put(drafted(q) || `${int(q.n)} tokens`, left + label + 8 * u, at + 37 * u, 14.5 * u, 400, "quiet")
    })
    marks.push({ kind: "zero", x: left + label - 1, y: start, w: 1, h: 126 * u })
    y = start + 150 * u
  } else {
    const n = r.entries.length, full = shape === "full", names = Math.round(wide * (full ? 0.25 : 0.31)), gap = 34 * u, reads = Math.round(wide * (full ? 0.21 : 0.27)), col = [left + names + gap, left + wide - reads], room = [wide - names - reads - 2 * gap, reads]
    const parts = !full && n <= 4, k = full ? 1 : n === 2 ? 2 : n === 3 ? 1.4 : n === 4 ? 1.2 : 1, small = 15 * u, size = 34 * u * k
    y += 62 * u
    put("Writing", col[0], y, 22 * u, 500, "quiet", room[0]); put("Prompt reading", col[1], y, 22 * u, 500, "quiet", room[1])
    y += 22 * u
    put("tok/s", col[0], y, small, 400, "quiet"); put("tok/s", col[1], y, small, 400, "quiet"); put(`Per cent: against ${r.against}`, left, y, small, 400, "quiet", names)
    y += 20 * u
    const tops = [Math.max(...r.entries.map((e) => (full ? Math.max(...WRITING.map((id) => e.run.rows[id].tps)) : e.writing))), Math.max(...r.entries.map((e) => e.reading))]
    // in columns, so that the eye goes down one prompt
    const widest = WRITING.map((id) => { font(x, "", small * 0.94, 600); return Math.max(...r.entries.map((e) => x.measureText(`${NAMES[id]} ${figure(e.run.rows[id].tps, 0, e.run.rows[id].est)}`).width)) + 6 * u }), between = Math.min(26 * u, (room[0] - widest.reduce((a, v) => a + v, 0)) / 2), parted = widest.map((v) => v + between)
    r.entries.forEach((e, i) => {
      const face = 30 * u * Math.min(k, 1.45), name = 23 * u * Math.min(k, 1.45), text = listed([...e.mind, ...e.differs]), all = text ? lines(text, small, names) : [], most = full ? 9 : n > 4 ? (tall ? 3 : 2) : 4
      marks.push({ kind: "face", x: left - face * 0.1, y: y + 6 * u, w: face, h: face, of: i })
      // a long one gets smaller before it is cut
      font(x, e.name, name, 600)
      const free = names - face * 1.16
      put(e.name, left + face * 1.16, y + 6 * u + face * 0.78, name * Math.max(0.74, Math.min(1, (free / x.measureText(e.name).width) * 0.99)), 600, "ink", free)
      const under = all.length <= most ? all : [...all.slice(0, most - 1), short(x, all.slice(most - 1).join(" "), names)]
      under.forEach((t, j) => put(t, left, y + 12 * u + face + (j + 0.9) * small * 1.32, small, 400, "quiet"))
      let low = y + 12 * u + face + under.length * small * 1.32
      const base = y + size * 0.86
      ;([[figure(e.writing, 1, guessed(e)), e.writing, e.faster?.writing], [figure(e.reading, 0, e.run.rows.prefill.est), e.reading, e.faster?.reading]] as const).forEach(([t, v, more], j) => {
        const w = put(t, col[j], base, size, 500)
        if (isNum(more)) put(signed(more), col[j] + w + 10 * u, base, 19 * u * Math.min(k, 1.25), 400, "quiet")
        if (!full || j) marks.push({ kind: "bar", x: col[j], y: base + 11 * u, w: (v / tops[j]) * room[j], h: 8 * u, of: i })
      })
      low = Math.max(low, base + 19 * u)
      if (parts) {
        let at = col[0]
        WRITING.forEach((id, j) => { const q = e.run.rows[id], own = put(NAMES[id], at, base + 40 * u, small * 0.94, 400, "quiet"); put(figure(q.tps, 0, q.est), at + own + 6 * u, base + 40 * u, small * 0.94, 600); at += parted[j] })
        low = Math.max(low, base + 44 * u)
      }
      if (full) {
        const label = 116 * u, tail = 232 * u
        marks.push({ kind: "zero", x: col[0] + label - 1, y: base + 15 * u, w: 1, h: 72 * u })
        WRITING.forEach((id, j) => {
          const q = e.run.rows[id], at = base + (16 + j * 27) * u, w = (q.tps / tops[0]) * (room[0] - label - tail)
          put(NAMES[id], col[0], at + 12 * u, small, 400, "quiet"); marks.push({ kind: "bar", x: col[0] + label, y: at + 3 * u, w, h: 8 * u, of: i })
          const own = put(figure(q.tps, 1, q.est), col[0] + label + w + 9 * u, at + 12.5 * u, 16.5 * u, 600)
          if (isNum(q.acc) && isNum(q.len)) put(`${fixed(q.acc, 0)} % kept, ${fixed(q.len, 1)} a step`, col[0] + label + w + own + 19 * u, at + 12.5 * u, 14 * u, 400, "quiet")
        })
        low = Math.max(low, base + 100 * u)
      }
      y = low + (n > 4 ? 18 : 26) * u
    })
    y -= 10 * u
  }

  const from = words.length, f = facts(r), most = Math.min(wide, tall ? wide : 1080)
  y += 30 * u
  for (const t of f.machine ? lines(f.machine, 22 * u, most, 500) : []) put(t, left, (y += 29 * u), 22 * u, 500)
  y += 4 * u
  for (const said of f.rest) { for (const t of lines(said, 17 * u, most)) put(t, left, (y += 24 * u), 17 * u, 400, "quiet"); y += 3 * u }
  if (f.mind.length) {
    y += 6 * u
    lines(f.mind.join(" "), 17 * u, most - 26 * u, 500).forEach((t, i) => { y += 24 * u; if (!i) marks.push({ kind: "mind", x: left, y: y - 14 * u, w: 17 * u, h: 15 * u }); put(t, left + 26 * u, y, 17 * u, 500) })
  }

  // a poster has its free room above: all words go down together
  const need = y + 30 * u + FOOT * u, H = Math.round(tall ? Math.max(1500, need + 260) : Math.max(860, need)), down = H - need
  if (down) { for (const q of [...words, ...marks]) q.y += tall ? down : 0; }
  const rule = H - FOOT * u
  if (!tall && down) { for (const q of words.slice(from)) q.y += down; for (const q of marks) if (q.kind === "mind") q.y += down }
  marks.push({ kind: "rule", x: left, y: rule, w: W - 2 * left, h: 1 })
  // one place with straight edges, not a patch for each line
  const top = Math.min(...words.map((q) => q.y - q.size))
  calm.push({ x: left, y: top, w: Math.max(...words.map((q) => q.x + q.w), ...marks.filter((q) => q.kind === "bar").map((q) => q.x + q.w)) - left, h: rule - 12 * u - top }, { x: left, y: rule + 22 * u, w: 150 * u, h: 36 * u }, { x: W - left - 470 * u, y: rule + 22 * u, w: 470 * u, h: 36 * u })
  return { w: W, h: H, left, words, marks, calm }
}
/** What the ground is told: only words, no cards. */
export const specOf = (p: Plan, seed: number, scale: number): Spec => ({ w: p.w, h: p.h, scale, seed, foot: p.calm, cards: [] })

const part = (hex: string) => [1, 3, 5].map((i) => parseInt(hex.slice(i, i + 2), 16))
/** A colour moved toward the ink until it is seen on the tone it stands on (3 to 1). */
export function seen(colour: string, on: string, ink: string): string {
  const from = part(colour), to = part(ink)
  for (let k = 0; k < 1; k += 0.06) {
    const hex = `#${from.map((v, i) => Math.round(v + (to[i] - v) * k).toString(16).padStart(2, "0")).join("")}`
    if (contrast(brightOf(hex), brightOf(on)) >= 3) return hex
  }
  return ink
}

/** Draws all of it at `scale` times its size, on a ground that was drawn for this plan; `tone`: its colour under the words. `faces`: in the order of the entries. */
export function draw(canvas: HTMLCanvasElement, r: Report, p: Plan, faces: Face[], ground: CanvasImageSource, style: Style, tone: string, scale: number): void {
  canvas.width = Math.round(p.w * scale); canvas.height = Math.round(p.h * scale)
  const x = canvas.getContext("2d")!, { ink, quiet } = style, hues = faces.map((f) => seen(f.colour || style.accent, tone, ink))
  x.scale(scale, scale); x.imageSmoothingQuality = "high"
  x.drawImage(ground, 0, 0, p.w, p.h)
  for (const m of p.marks) {
    if (m.kind === "bar") { x.fillStyle = hues[m.of]; x.beginPath(); x.roundRect(m.x, m.y, Math.max(2, m.w), m.h, [0, 4, 4, 0]); x.fill() }
    else if (m.kind === "face") { const f = faces[m.of].avatar; if (f) x.drawImage(f, m.x, m.y, m.w, m.h); else { x.fillStyle = hues[m.of]; x.fillRect(m.x + m.w * 0.15, m.y + m.h * 0.15, m.w * 0.7, m.h * 0.7) } }
    else if (m.kind === "mind") { x.fillStyle = seen(style.warn, tone, ink); x.beginPath(); x.moveTo(m.x + m.w / 2, m.y); x.lineTo(m.x + m.w, m.y + m.h); x.lineTo(m.x, m.y + m.h); x.fill() }
    else { x.fillStyle = quiet; x.globalAlpha = m.kind === "rule" ? 0.45 : 0.7; x.fillRect(m.x, m.y, m.w, m.h); x.globalAlpha = 1 }
  }
  for (const q of p.words) { font(x, q.t, q.size, q.weight, q.tight); x.fillStyle = q.ink === "ink" ? ink : quiet; x.fillText(q.t, q.x, q.y) }
  sign(x, style, { w: p.w, margin: p.left, y: p.h - 42 * (p.w === 1200 ? 1.24 : 1), u: p.w === 1200 ? 1.24 : 1 }, [atOnceOf(r), r.release, r.day].filter(Boolean).join(", "))
}
/** For those who do not see it. */
export const saidAloud = (r: Report): string => `The benchmark as a picture: ${r.entries.map((e) => `${e.name}, writing ${fixed(e.writing, 1)} and reading ${fixed(e.reading, 0)} tokens a second`).join("; ")}`
