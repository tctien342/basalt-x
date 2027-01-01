/** The report of the benchmark as a picture, straight on a ground of features/picture. The bars are built of square blocks like our mark, each a said number of tokens a second. What it says comes from report.ts. No React. */
import { fixed, int, isNum } from "@/lib/format"
import type { Box } from "@/features/picture/stone"
import { brightOf, contrast, type Spec } from "@/features/picture/ground"
import { css, mix, ramp, rgb } from "@/features/picture/grounds/tools"
import { font, short, wrap } from "@/features/picture/letters"
import { sign, signedAt, signedOf, type Style } from "@/features/picture/style"
import { atOnceOf, listed, signed, WRITING, type Entry, type Report } from "./report"

/** `full`: each prompt of each run has a bar of its own. */
export type Shape = "wide" | "tall" | "full"
type Ctx = CanvasRenderingContext2D

/** A run's colour, by its seat in the picture. Neighbours are told apart by the colour-blind too, on dark and on light grounds (the dataviz validator, 2026-12-31); further apart some are alike, so each bar has its name beside it. */
export const HUES = {
  dark: ["#f26829", "#37a6f3", "#59a267", "#a058f7", "#fb459e", "#c39100", "#0bb2b5", "#f12c41"],
  light: ["#cc4104", "#0981f1", "#12833b", "#6832d1", "#d20b80", "#ac7b00", "#009398", "#8f4442"],
} as const
/** One run alone: the hotter, the faster. */
const HEAT = { dark: ["#d0432f", "#f26829", "#fd9330", "#fbc044", "#ffe2a0"], light: ["#8f1d18", "#b8330e", "#d04e05", "#d86a04", "#c97a06"] }
/** Who sits where: those who stay keep their seat and with it their colour, a new one gets the first that is free. */
export function seated(before: readonly string[], now: readonly string[]): string[] {
  const seats = before.map((k) => (now.includes(k) ? k : ""))
  for (const k of now) if (!seats.includes(k)) { const free = seats.indexOf(""); if (free < 0) seats.push(k); else seats[free] = k }
  return seats
}

/** Everything that stands on the ground. `y` of a word is its baseline; `of` is the run whose colour it has. */
interface Word { kind: "word"; t: string; x: number; y: number; w: number; size: number; weight: number; tight: number; ink: "ink" | "quiet" }
/** How a bar is built: `unit` tokens a second to a block, `rows` blocks high, `pitch` from one to the next, `cols` of the longest. */
export interface Blocks { unit: number; rows: number; pitch: number; cols: number }
type Mark = { kind: "blocks"; x: number; y: number; w: number; h: number; v: number; by: Blocks; of: number } | { kind: "thin"; x: number; y: number; w: number; h: number; of: number } | { kind: "rule" | "mind"; x: number; y: number; w: number; h: number }
export interface Plan { w: number; h: number; left: number; words: Word[]; marks: Mark[]; /** Blocks of words, for the ground to be calm in. */ calm: Box[] }

const FOOT = 98, NAMES = { conv: "Conversation", prose: "Prose", struct: "JSON" }
const guessed = (e: Entry) => WRITING.some((id) => e.run.rows[id].est), figure = (v: number, digits: number, est = false) => `${est ? "≈ " : ""}${fixed(v, digits)}`
/** The blocks with which the longest bar fills `room` and is about `high`. */
export function blocksFor(most: number, room: number, high: number): Blocks {
  let best: Blocks | null = null, off = Infinity
  for (const unit of [1, 2, 5, 10, 20, 50, 100]) for (const rows of [2, 3, 4]) {
    const cols = Math.ceil(most / unit / rows), pitch = Math.min(room / cols, (high * 1.35) / rows), miss = Math.abs(pitch * rows - high) + (room - pitch * cols) + (pitch < 9 ? 30 : 0)
    if (miss < off) { off = miss; best = { unit, rows, pitch, cols } }
  }
  return best!
}
/** What a reader needs beside the bars. */
const said = (b: Blocks) => `one block is ${b.unit === 1 ? "one token" : `${b.unit} tokens`} a second`
const long = (v: number, b: Blocks) => Math.ceil(v / b.unit / b.rows) * b.pitch

/** Grows with what there is to say. */
export function plan(x: Ctx, r: Report, shape: Shape): Plan {
  const tall = shape === "tall", full = shape === "full", one = r.entries.length === 1, W = tall ? 1200 : 1600, u = tall ? 1.24 : 1, left = tall ? 72 : 96, wide = tall ? W - 2 * left : one ? 1240 : 1200
  const words: Word[] = [], marks: Mark[] = [], calm: Box[] = []
  let y = tall ? 72 : 60, done = [0, 0], by: Blocks, block = ""
  const put = (t: string, px: number, py: number, size: number, weight = 400, ink: Word["ink"] = "ink", most = Infinity, tight = size > 60 ? -0.05 : size > 26 ? -0.015 : 0): number => {
    font(x, t, size, weight, tight)
    const own = most < Infinity ? short(x, t, most) : t, w = x.measureText(own).width
    words.push({ kind: "word", t: own, x: px, y: py, w, size, weight, tight, ink })
    return w
  }
  const lines = (t: string, size: number, most: number, weight = 400) => { font(x, t, size, weight); return wrap(x, t, most) }
  /** All since the last time is one place with straight edges, not a patch for each line. */
  const settled = () => {
    const w = words.slice(done[0]), m = marks.slice(done[1]), top = Math.min(...w.map((q) => q.y - q.size * 0.86), ...m.map((q) => q.y)), low = Math.max(...w.map((q) => q.y + q.size * 0.24), ...m.map((q) => q.y + q.h))
    calm.push({ x: left, y: top, w: Math.max(...w.map((q) => q.x + q.w), ...m.map((q) => q.x + q.w)) - left, h: low - top }); done = [words.length, marks.length]
  }

  // whose it is, or what they have in common
  const [model, ...sizes] = r.model.split(", "), size = sizes.join(", "), own = one && r.entries[0].run.model !== r.base ? r.entries[0] : null
  y += 40 * u
  const w0 = put(own ? own.name : model, left, y, 38 * u, 500, "ink", (tall ? wide : 760) - 110 * u)
  if (!own && size) put(size, left + w0 + 14 * u, y, 22 * u, 400, "quiet")
  const about = own ? [r.model, listed([...own.mind, ...own.differs])] : one ? [listed(r.entries[0].mind)] : []
  for (const t of about.flatMap((t) => (t ? lines(t, 19 * u, tall ? wide : 760).slice(0, 2) : []))) put(t, left, (y += 28 * u), 19 * u, 400, "quiet")

  if (one) {
    const e = r.entries[0], read = e.run.rows.prefill, big = 236 * u, t = figure(e.writing, e.writing < 1000 ? 1 : 0, guessed(e))
    y += big * 0.84 + 8 * u
    const w = put(t, left - big * 0.045, y, big, 500)
    put("tokens a second", left + w + 4 * u, y - 34 * u, 30 * u); put("writing", left + w + 4 * u, y, 30 * u, 400, "quiet")
    y += 54 * u; settled()
    // its three texts on one scale, from zero
    const from = left + 178 * u, top = Math.max(...WRITING.map((id) => e.run.rows[id].tps)); by = blocksFor(top, left + wide - 118 * u - from, 50 * u); block = said(by)
    const h = by.rows * by.pitch
    for (const id of WRITING) {
      const q = e.run.rows[id], w = long(q.tps, by), small = isNum(q.acc) && isNum(q.len) ? [`${fixed(q.acc, 0)} % of drafts kept`, `${fixed(q.len, 1)} tokens a step`] : [`${int(q.n)} tokens`]
      put(NAMES[id], left, y + 17 * u, 21 * u, 500); small.forEach((t, i) => put(t, left, y + (35 + i * 17) * u, 14.5 * u, 400, "quiet"))
      marks.push({ kind: "blocks", x: from, y, w, h, v: q.tps, by, of: 0 })
      put(figure(q.tps, 1, q.est), from + w + 14 * u, y + h / 2 + 14 * u, 40 * u, 600)
      y += Math.max(h, 54 * u) + 22 * u
    }
    put(`${block[0].toUpperCase()}${block.slice(1)}`, from, y + 4 * u, 14.5 * u, 400, "quiet")
    settled()
    y += 104 * u
    const w2 = put(figure(read.tps, 0, read.est), left - 4 * u, y, 84 * u, 500)
    put("tokens a second", left + w2 + 8 * u, y - 25 * u, 22 * u); put(`reading a prompt; ${int(read.n)} tokens in ${fixed(read.n / read.tps, 1)} s`, left + w2 + 8 * u, y, 22 * u, 400, "quiet")
    y += 30 * u
  } else {
    // the name beside its bar, or over it when the picture is narrow
    const n = r.entries.length, k = n === 2 ? 1.75 : n === 3 ? 1.5 : n === 4 ? 1.28 : 1, small = 15 * u, high = (full ? 22 : 34 * k) * u, size = Math.min(56, 34 * k) * u, names = tall ? wide : 270 * u, reads = tall ? 210 * u : 200
    const label = full ? 112 * u : 0, x1 = (tall ? left : left + names + 30 * u), x2 = left + wide - reads, after = (full ? 236 : 108 + 62 * k) * u, room = x2 - 26 * u - x1 - label - after
    by = blocksFor(Math.max(...r.entries.map((e) => (full ? Math.max(...WRITING.map((id) => e.run.rows[id].tps)) : e.writing))), room, high); block = said(by)
    const h = by.rows * by.pitch, most = Math.max(...r.entries.map((e) => e.reading))
    settled()
    y += 58 * u
    const head = put("Writing", x1, y, 21 * u, 500); put(tall ? block : `${block}; per cent against ${r.against}`, x1 + head + 10 * u, y, small, 400, "quiet", x2 - x1 - head - 30 * u)
    put("Prompt reading", x2, y, 21 * u, 500); if (tall) put(`per cent against ${r.against}`, x1, y + 22 * u, small, 400, "quiet", x2 - x1 - 20 * u)
    y += (tall ? 46 : 24) * u
    // in columns, so that the eye goes down one prompt
    const parted = WRITING.map((id) => { font(x, "", small, 600); return Math.max(...r.entries.map((e) => x.measureText(`${NAMES[id]} ${figure(e.run.rows[id].tps, 0, e.run.rows[id].est)}`).width)) + 28 * u })
    r.entries.forEach((e, i) => {
      const name = 23 * u * Math.min(k, 1.3), text = listed([...e.mind, ...e.differs]), all = text ? lines(text, small, names) : [], room1 = full ? 5 : tall ? 1 : n > 4 ? 3 : 4
      font(x, e.name, name, 600)
      // a long one gets smaller before it is cut
      put(e.name, left, y + name * 0.8, name * Math.max(0.74, Math.min(1, (names / x.measureText(e.name).width) * 0.99)), 600, "ink", names)
      const under = all.length <= room1 ? all : [...all.slice(0, room1 - 1), short(x, all.slice(room1 - 1).join(" "), names)]
      under.forEach((t, j) => put(t, left, y + name * 0.86 + (j + 1) * small * 1.32, small, 400, "quiet"))
      const beside = y + name * 0.9 + under.length * small * 1.32
      if (tall) y = beside + 12 * u
      let low = y + h
      if (full) {
        const w = put(figure(e.writing, 1, guessed(e)), x1, y + 27 * u, 32 * u, 500); if (e.faster) put(signed(e.faster.writing), x1 + w + 9 * u, y + 27 * u, 17 * u, 400, "quiet")
        WRITING.forEach((id, j) => {
          const q = e.run.rows[id], at = y + 42 * u + j * (h + 9 * u), w = long(q.tps, by), mid = at + h / 2 + 6 * u
          put(NAMES[id], x1, mid, small, 400, "quiet"); marks.push({ kind: "blocks", x: x1 + label, y: at, w, h, v: q.tps, by, of: i })
          const own = put(figure(q.tps, 1, q.est), x1 + label + w + 10 * u, mid + u, 19 * u, 600)
          if (isNum(q.acc) && isNum(q.len)) put(`${fixed(q.acc, 0)} % kept, ${fixed(q.len, 1)} a step`, x1 + label + w + own + 20 * u, mid, 14 * u, 400, "quiet")
          low = at + h
        })
      } else {
        const w = long(e.writing, by), base = y + h / 2 + size * 0.36
        marks.push({ kind: "blocks", x: x1, y, w, h, v: e.writing, by, of: i })
        const own = put(figure(e.writing, 1, guessed(e)), x1 + w + 12 * u, base, size, 600); if (e.faster) put(signed(e.faster.writing), x1 + w + own + 22 * u, base, 19 * u * Math.min(k, 1.2), 400, "quiet")
        if (n <= 4) { let at = x1; low = y + h + 24 * u; WRITING.forEach((id, j) => { const q = e.run.rows[id], own = put(NAMES[id], at, low, small, 400, "quiet"); put(figure(q.tps, 0, q.est), at + own + 6 * u, low, small, 600); at += parted[j] }) }
      }
      const base = full ? y + 27 * u : y + Math.min(size, 40 * u) * 0.8, w = put(figure(e.reading, 0, e.run.rows.prefill.est), x2, base, full ? 32 * u : Math.min(size, 40 * u), 500)
      if (e.faster) put(signed(e.faster.reading), x2 + w + 9 * u, base, 17 * u, 400, "quiet")
      marks.push({ kind: "thin", x: x2, y: base + 11 * u, w: (e.reading / most) * reads, h: 7 * u, of: i })
      y = Math.max(low, tall ? 0 : beside, base + 18 * u) + (full ? 30 : n > 4 ? 20 : 30) * u
    })
    y -= 12 * u
    settled()
  }

  const from = [words.length, marks.length], most = Math.min(wide, tall ? wide : 1080), rest = [r.on.length ? `On: ${listed(r.on)}` : "", `${r.measured.join("; ")}.`].filter(Boolean)
  y += (one ? 26 : 28) * u
  for (const t of r.machine ? lines(r.machine, 22 * u, most, 500) : []) put(t, left, (y += 29 * u), 22 * u, 500)
  y += 8 * u
  for (const text of rest) { for (const t of lines(text, 17 * u, most)) put(t, left, (y += 24 * u), 17 * u, 400, "quiet"); y += 6 * u }
  if (r.mind.length) {
    y += 6 * u
    lines(r.mind.join(" "), 17 * u, most - 26 * u, 500).forEach((t, i) => { y += 24 * u; if (!i) marks.push({ kind: "mind", x: left, y: y - 14 * u, w: 17 * u, h: 15 * u }); put(t, left + 26 * u, y, 17 * u, 500) })
  }
  settled()

  // a tall one has its free room above, and all goes down together; in a wide one only the small lines go down to the foot
  const need = y + 30 * u + FOOT * u, H = Math.round(tall ? Math.max(1500, need + 260) : Math.max(860, need)), down = H - need, rule = H - FOOT * u
  for (const q of tall ? [...words, ...marks, ...calm] : [...words.slice(from[0]), ...marks.slice(from[1]), calm.at(-1)!]) q.y += down
  marks.push({ kind: "rule", x: left, y: rule, w: W - 2 * left, h: 1 })
  const foot = { w: W, margin: left, y: H - 42 * u, u }
  calm.push(...signedAt(signedOf(x, foot, saidOf(r)), foot))
  return { w: W, h: H, left, words, marks, calm }
}
const saidOf = (r: Report) => [atOnceOf(r), r.release, r.day]
/** What the ground is told: only words, no cards. */
export const specOf = (p: Plan, seed: number, scale: number): Spec => ({ w: p.w, h: p.h, scale, seed, foot: p.calm, cards: [] })

/** A colour moved toward the ink until it is seen on the tone it stands on (3 to 1). */
export function seen(colour: string, on: string, ink: string, least = 3): string {
  const from = rgb(colour), to = rgb(ink)
  for (let k = 0; k < 1; k += 0.06) {
    const hex = `#${from.map((v, i) => Math.round(v + (to[i] - v) * k).toString(16).padStart(2, "0")).join("")}`
    if (contrast(brightOf(hex), brightOf(on)) >= least) return hex
  }
  return ink
}

/** For bars: a ground is no even tone, and 3 to 1 is wanted at its worst places too. */
const BAR = 3.9
/** The colour of a block, `k` of the way along the scale and `end` for the last of its bar. */
function colours(theme: "dark" | "light", seat: number, alone: boolean, tone: string, ink: string): (k: number, end: boolean) => string {
  const hex = (c: readonly number[]) => `#${c.map((v) => Math.round(v).toString(16).padStart(2, "0")).join("")}`, to = (a: string, b: string, k: number) => { const p = rgb(a), q = rgb(b); return hex(p.map((v, i) => mix(v, q[i], k))) }
  if (alone) { const all = ramp(HEAT[theme].map((c) => seen(c, tone, ink, BAR))); return (k) => css(all(k)) }
  const own = HUES[theme][seat % HUES.dark.length], all = ramp([seen(to(own, tone, 0.2), tone, ink, BAR), seen(own, tone, ink, BAR)]), lit = seen(to(own, ink, 0.28), tone, ink, BAR)
  return (k, end) => (end ? lit : css(all(k)))
}

/** Draws all of it at `scale` times its size, on a ground that was drawn for this plan; `tone`: its colour under the words. `seats`: whose colour each entry has. */
export function draw(canvas: HTMLCanvasElement, r: Report, p: Plan, seats: readonly number[], ground: CanvasImageSource, style: Style, tone: string, scale: number): void {
  canvas.width = Math.round(p.w * scale); canvas.height = Math.round(p.h * scale)
  const x = canvas.getContext("2d")!, { ink, quiet } = style, hues = seats.map((s) => colours(style.theme, s, seats.length === 1, tone, ink)), u = p.w === 1200 ? 1.24 : 1
  x.scale(scale, scale); x.imageSmoothingQuality = "high"
  x.drawImage(ground, 0, 0, p.w, p.h)
  for (const m of p.marks) {
    if (m.kind === "blocks") {
      // column by column; the last block is as wide as what is left
      const { unit, rows, pitch, cols } = m.by, side = pitch - Math.max(1.4, pitch * 0.13), n = m.v / unit, last = Math.ceil(n / rows) - 1
      for (let i = 0; i < n; i++) { const c = Math.floor(i / rows); x.fillStyle = hues[m.of](c / Math.max(1, cols - 1), c === last); x.fillRect(m.x + c * pitch, m.y + (i % rows) * pitch, side * Math.min(1, n - i), side) }
    } else if (m.kind === "thin") { x.fillStyle = hues[m.of](1, false); x.fillRect(m.x, m.y, Math.max(2, m.w), m.h) }
    else if (m.kind === "mind") { x.fillStyle = seen(style.warn, tone, ink); x.beginPath(); x.moveTo(m.x + m.w / 2, m.y); x.lineTo(m.x + m.w, m.y + m.h); x.lineTo(m.x, m.y + m.h); x.fill() }
    else { x.fillStyle = quiet; x.globalAlpha = 0.45; x.fillRect(m.x, m.y, m.w, m.h); x.globalAlpha = 1 }
  }
  for (const q of p.words) { font(x, q.t, q.size, q.weight, q.tight); x.fillStyle = q.ink === "ink" ? ink : quiet; x.fillText(q.t, q.x, q.y) }
  const foot = { w: p.w, margin: p.left, y: p.h - 42 * u, u }
  sign(x, style, foot, signedOf(x, foot, saidOf(r)))
}
/** For those who do not see it. */
export const saidAloud = (r: Report): string => `The benchmark as a picture: ${r.entries.map((e) => `${e.name}, writing ${fixed(e.writing, 1)} and reading ${fixed(e.reading, 0)} tokens a second`).join("; ")}`
