// The picture of a comparison to share: where everything stands, and how it is drawn. No React and no reading of the page: what it shows is given to it.
import { MARK_AT, MARK_BLOCK, MARK_BOX, MARK_TONES } from "@/lib/mark"
import { brightOf, contrast, INKS, type Spec } from "./ground"
import { tint } from "./grounds/tools"
import type { Box } from "./stone"
import type { Card, Told } from "./said"
import type { Kind } from "../domain"

/** `full`: every output from its beginning to its end. */
export type Shape = "wide" | "tall" | "full"

/** An output as an image; `lines`: how many it has, when it is a text. */
export interface Shown { image: CanvasImageSource; w: number; h: number; lines?: number }
export interface Out extends Told { shown: Shown | null; /** Why there is nothing to show. */ why: string; /** Its size in its own units, for the blueprint. */ size: string }
/** An alias with the answers that are shown. */
export interface Plate extends Omit<Card, "outs"> { name: string; /** Empty while names are hidden. */ colour: string; avatar?: CanvasImageSource; outs: Out[] }
/** `scale`: tokens of the longest answer, for all bars; 0 when no figures are shown. */
export interface Poster { seed: number; /** A name that somebody gave it. */ title: string; about: string; prompt: string; kind: Kind; same: string[]; measured: string; model: string; at: number; plates: Plate[]; scale: number }

export interface Place { /** The slab. */ slab: Box; /** The answers in it. */ outs: Box[] }
/** A line of the label. `x`, `y`: where its letters begin, on their line. */
export interface Word { t: string; x: number; y: number; size: number; weight: number; tone: "accent" | "slabInk" | "slabQuiet"; /** Its letters are chosen by this text. */ of: string }
/** `u`: how large letters and their places are drawn: on a picture for the phone larger. */
export interface Plan { w: number; h: number; u: number; places: Place[]; label: Box; words: Word[]; foot: number; margin: number; /** Where words stand on the ground itself: it is calm there. */ calm: Box[]; /** The parts of a slab under its answers. */ under: Under }

const LATIN = /^[\u0000-\u017f\u2010-\u2026\u20ac\u2122\u2190-\u2193\u2212]*$/
/** Our letters have no Vietnamese tones; a word whose letters come from two fonts looks broken, so such a text has one other font for all of it. */
export const sans = (t: string) => (LATIN.test(t) ? "Geist, sans-serif" : '"Helvetica Neue", Helvetica, "Segoe UI", Arial, sans-serif')
type Ctx = CanvasRenderingContext2D
const font = (x: Ctx, t: string, size: number, weight: number, tight = 0) => { x.font = `${weight} ${size}px ${sans(t)}`; x.letterSpacing = `${size * tight}px` }

function wrap(x: Ctx, text: string, width: number): string[] {
  const out: string[] = []
  for (const part of text.split("\n")) {
    let line = ""
    for (let word of part.split(/\s+/).filter(Boolean)) {
      const next = line ? `${line} ${word}` : word
      if (x.measureText(next).width <= width) { line = next; continue }
      if (line) out.push(line)
      // an address or a line of code that is wider than all of it
      while (x.measureText(word).width > width && word.length > 1) { let n = word.length - 1; while (n > 1 && x.measureText(word.slice(0, n)).width > width) n--; out.push(word.slice(0, n)); word = word.slice(n) }
      line = word
    }
    if (line) out.push(line)
  }
  return out
}
function short(x: Ctx, text: string, width: number): string {
  if (x.measureText(text).width <= width) return text
  let t = text
  while (t && x.measureText(`${t}…`).width > width) t = t.slice(0, -1)
  return `${t.trimEnd()}…`
}
const words = (t: string) => t.split(/\s+/).filter(Boolean).length
/** The whole prompt in lines of this width; when it has more than there is room for, cut at a word, and how much is missing. */
function told(x: Ctx, prompt: string, lines: string[], width: number, most: number): string[] {
  if (lines.length <= most) return lines
  const cut = lines.slice(0, Math.max(1, most))
  let last = cut.pop()!
  const all = words(prompt) - words(cut.join(" "))
  for (;;) {
    const left = all - words(last), said = `${last}… (${left.toLocaleString("en-US")} more ${left === 1 ? "word" : "words"})`
    if (x.measureText(said).width <= width || !last.includes(" ")) return [...cut, said]
    last = last.slice(0, last.lastIndexOf(" "))
  }
}

/** Sizes in `u`. The prompt is there to be read and copied, not to be looked at: 34 px of a picture 3200 wide, 30 when it is long; not more than this part of the picture. */
const PROMPT = [17, 16, 15], LINE = 1.4, SHARE = 0.12, BESIDE = 236
export const PAD = 8
/** Between answers beside each other in a slab. */
const BETWEEN = 18
/** From the edge of an answer to its words, on both sides; all that stands under a text keeps to the same edges. */
export const INSET = 7
/** Under each answer: its bar, and a line of its own where an alias has several; then whose it is, in so many rows. */
export interface Under { bar: number; line: number; head: number; rows: number }
const underOf = (p: Pick<Poster, "scale" | "plates">, u: number, slabW: number): Under => {
  const several = p.plates.some((q) => q.outs.length > 1), told = p.plates.some((q) => q.outs.some((o) => o.verdict || o.line.length)), found = !several && p.plates.some((q) => q.outs.some((o) => o.verdict)), note = p.plates.some((q) => q.note), figures = p.plates.some((q) => q.figures.length), rows = (found || note || figures ? 2 : 1) + (note && (found || figures) && slabW < 640 * u ? 1 : 0)
  return { bar: p.scale ? 12 * u : 0, line: several && told ? 25 * u : 0, head: [0, 52, 74, 96][rows] * u, rows }
}
/** How large an answer has to be, so that one can still tell what it is. */
const LEAST: Record<Kind, number> = { text: 285, html: 330, svg: 190 }
/** So much of the first screen of a page is seen at least; a card gets narrower before it is cut lower. */
const SEEN = 0.86
export interface Grid { /** Slabs beside each other. */ cols: number; /** Answers beside each other in a slab. */ across: number; /** How wide an answer is, if all of it is to be seen. */ much: number }
/** The arrangement in which the answers are as large as can be. `want`: how high one is for its width. */
export function gridOf(n: number, times: number, shape: Shape, want: number, room: { w: number; h: (free: boolean) => number }, gap: number, underAt: (slabW: number) => Under): Grid {
  if (shape === "full") return { cols: n < 4 ? n : Math.ceil(n / 2), across: 1, much: Infinity }
  const best = { cols: 1, across: 1, much: 0 }
  for (let cols = 1; cols <= n; cols++) for (const across of new Set([1, times])) {
    const rows = Math.ceil(n / cols), down = Math.ceil(times / across), under = underAt((room.w - gap * (cols - 1)) / cols), w = ((room.w - gap * (cols - 1)) / cols - 2 * PAD - BETWEEN * (across - 1)) / across
    const h = ((room.h(rows * cols > n) - gap * (rows - 1)) / rows - under.head - PAD * down - (under.bar + under.line) * down) / down
    if (h < 90 || w < 150) continue
    // one empty place is the label's; more are wasted
    const much = Math.min(w, h / want) * 0.85 ** Math.max(0, rows * cols - n - 1)
    if (much > best.much * 1.01) Object.assign(best, { cols, across, much })
  }
  return best
}

type Text = Pick<Poster, "title" | "about" | "prompt" | "same" | "measured">
/** The lines of the prompt at a size and a width, each worked out once: a long one is tried at many heights. */
type Lines = (size: number, width: number) => string[]
const linesOf = (x: Ctx, prompt: string): Lines => {
  const had = new Map<string, string[]>()
  return (size, width) => { const key = `${size} ${width}`; font(x, prompt, size, 400); let got = had.get(key); if (!got) had.set(key, got = wrap(x, prompt, width)); return got }
}
/** The label: what was asked, small, with what is the same for all. `most`: how high it may be. Its words are placed from 0,0. */
function labelOf(x: Ctx, p: Text, lines: Lines, w: number, u: number, most: number, area: number): { h: number; words: Word[] } {
  const pad = 14 * u, beside = w > 1000 * u, sideW = beside ? BESIDE * u : w - 2 * pad, left = beside ? pad + sideW + 26 * u : pad, wide = w - pad - left, all: Word[] = []
  let y = pad
  const say = (t: string, size: number, weight: number, tone: Word["tone"], rows = 9) => { font(x, t, size * u, weight); for (const line of wrap(x, t, sideW).slice(0, rows)) { all.push({ t: line, x: pad, y: y + size * u * 0.92, size: size * u, weight, tone, of: t }); y += size * u * 1.32 } }
  if (p.title) say(p.title, 21, 600, "slabInk", 2)
  say(p.about, 15, 500, "accent", 1)
  const same = p.same.length ? `The same for all: ${p.same.join(", ")}` : "", small = () => { if (same) say(same, 13.5, 400, "slabQuiet"); if (p.measured) say(p.measured, 13.5, 400, "slabQuiet") }
  if (beside) { y += 3 * u; small() }
  const from = beside ? pad : y + 5 * u, rest = beside || !(same || p.measured) ? 0 : 5 * u + (font(x, same, 13.5 * u, 400), wrap(x, same, sideW).length + wrap(x, p.measured, sideW).length) * 13.5 * u * 1.32
  for (const [k, of] of PROMPT.entries()) {
    const size = of * u, line = size * LINE, rows = Math.max(2, Math.floor(Math.min(most - from - rest - pad, area / wide) / line))
    // two columns when a line would get too long for the eye; a short one stays in one
    const one = lines(size, Math.min(wide, size * 60)), cols = wide > size * 52 && one.length > 3 ? 2 : 1, gap = 30 * u, colW = cols > 1 ? (wide - gap) / 2 : Math.min(wide, size * 60), rowsOf = cols > 1 ? lines(size, colW) : one
    if (Math.ceil(rowsOf.length / cols) > rows && k < PROMPT.length - 1) continue
    const shown = told(x, p.prompt, rowsOf, colW, rows * cols), high = Math.ceil(shown.length / cols)
    shown.forEach((t, i) => all.push({ t, x: left + Math.floor(i / high) * (colW + gap), y: from + (i % high) * line + size, size, weight: 400, tone: "slabInk", of: p.prompt }))
    y = Math.max(beside ? y : 0, from + high * line)
    break
  }
  if (!beside) { y += rest ? 5 * u : 0; small() }
  return { h: y + pad - 2 * u, words: all }
}

/** Of each shape: its width, the least and the most of its height while the answers are not too small, how large its letters are. */
const SHAPES = { wide: { W: 1600, least: 760, usual: 900, most: 1280, u: 1, margin: 44, gap: 30 }, tall: { W: 1200, least: 1200, usual: 1500, most: 2000, u: 1.36, margin: 40, gap: 30 }, full: { W: 1600, least: 0, usual: 0, most: 0, u: 1.1, margin: 44, gap: 30 } } as const
/**
 * Where everything stands: the answers as large as their number allows, from edge to edge; the label under them, or in the empty place of the last row; then who made it.
 * `high`: how high an answer is at a width, in the picture's own pixels; 0 for one that has nothing to show. The picture is as high as its answers need, within its shape; higher only when they would be too small to tell apart.
 */
export async function plan(x: Ctx, p: Text & Pick<Poster, "kind" | "scale" | "plates" | "model" | "at">, shape: Shape, want: number, high: (i: number, k: number, width: number) => Promise<number>): Promise<Plan> {
  const { W, least, usual, most: most_, u, margin, gap } = SHAPES[shape], counts = p.plates.map((q) => q.outs.length), n = counts.length, times = Math.max(...counts), underAt = (slabW: number) => underOf(p, u, want > 1 && p.kind !== "text" ? 0 : slabW), full = W - 2 * margin, foots = 24 * u + 12
  const lines = linesOf(x, p.prompt), area = (H: number) => SHARE * W * H, label = (H: number) => labelOf(x, p, lines, full, u, H * 0.4, area(H))
  // as high as makes the answers as large as they can be, and no higher
  const at = (H: number) => { const l = label(H).h; return gridOf(n, times, shape, want, { w: full, h: (free) => H - 2 * margin - foots - margin * 0.6 - (free ? 0 : l + gap * 0.8) }, gap, underAt) }
  let H: number = least, grid = at(H)
  if (shape !== "full") {
    for (let h = H + 20; h <= most_ || (grid.much < LEAST[p.kind] && h < W * 3); h += 20) { const g = at(h); if (g.much > grid.much * 1.01) { H = h; grid = g } }
    H = Math.max(H, usual)
  } else H = 3000
  const { cols, across } = grid, rows = Math.ceil(n / cols), down = Math.ceil(times / across), free = rows * cols - n, colW = (full - gap * (cols - 1)) / cols, inner = colW - 2 * PAD
  const strip = free ? null : label(H), room = H - 2 * margin - foots - margin * 0.6 - (strip ? strip.h + gap * 0.8 : 0), sizes = (slabW: number) => {
    const under = underAt(slabW), more = under.bar + under.line, tall = ((room - gap * (rows - 1)) / rows - under.head - (PAD + more) * down) / down
    return { under, more, tall, w: Math.min((inner - BETWEEN * (across - 1)) / across, p.kind === "html" && shape !== "full" ? tall / (want * SEEN) : Infinity) }
  }
  // a card that gets narrower than its column has its words in more rows
  const first = sizes(colW), { under, more, tall, w } = across > 1 ? first : sizes(first.w + 2 * PAD), places: Place[] = []
  let y = margin, words_: Word[] = [], box: Box = { x: 0, y: 0, w: 0, h: 0 }
  for (let r = 0; r < rows; r++) {
    const row = Array.from({ length: Math.min(cols, n - r * cols) }, (_, i) => r * cols + i)
    const told = await Promise.all(row.map((i) => Promise.all(Array.from({ length: counts[i] }, (_, k) => high(i, k, w))))), most = Math.max(...told.flat()) || w * 0.6
    const h = shape === "full" ? Math.max(most, 60) : Math.min(tall, Math.max(most, p.kind === "svg" ? 80 : 160)), slabH = PAD + down * (h + more) + (down - 1) * PAD + under.head
    // a drawing is as wide as it is, and has no empty fields beside it
    const wide = told.map((all) => all.map((v) => (p.kind === "svg" ? Math.min(w, Math.max(Math.min(w, 300 * u), (w * h) / (v || most))) : w)))
    const slabs = wide.map((all) => (across > 1 ? all.reduce((a, v) => a + v + BETWEEN, -BETWEEN) : Math.max(...all)) + 2 * PAD)
    // full rows stand in the middle; with a free place all keep to their columns
    const last = free > 0 && r === rows - 1, sum = slabs.reduce((a, v) => a + v, gap * (row.length - 1))
    let left = margin + (full - sum) / 2
    row.forEach((_, i) => {
      if (free) left = margin + i * (colW + gap) + (colW - slabs[i]) / 2
      let from = left + PAD
      places.push({ slab: { x: left, y, w: slabs[i], h: slabH }, outs: wide[i].map((v, k) => { const o = across > 1 ? { x: from, y: y + PAD, w: v, h } : { x: left + (slabs[i] - v) / 2, y: y + PAD + k * (h + PAD + more), w: v, h }; from += v + BETWEEN; return o }) })
      left += slabs[i] + gap
    })
    if (last) {
      const l = labelOf(x, p, lines, free * colW + (free - 1) * gap, u, shape === "full" ? Infinity : slabH, area(shape === "full" ? 1800 : Math.min(H, y + slabH + margin * 1.6 + foots)))
      box = { x: margin + row.length * (colW + gap), y, w: free * colW + (free - 1) * gap, h: l.h }; words_ = l.words
      // at the foot of its place, where it is looked for in the other pictures too
      if (shape !== "full") box.y += Math.max(0, slabH - l.h)
      y += Math.max(slabH, l.h) + gap
    } else y += slabH + gap
  }
  // answers that need less than there was room for leave a lower picture, and the prompt keeps to its part of that
  const asked = strip && shape !== "full" ? label(Math.max(least, Math.min(H, y + strip.h + margin * 1.6 + foots))) : strip
  if (asked) { y -= gap * 0.2; box = { x: margin, y, w: full, h: asked.h }; words_ = asked.words; y += asked.h + gap }
  const end = y - gap + margin * 0.6 + foots + margin, all = Math.round(shape === "full" ? end : Math.max(least, Math.min(H, end)))
  // what is left over stands above and between
  const spare = Math.max(0, all - end), parts = rows + (strip ? 1 : 0)
  if (spare) { places.forEach((q, i) => { const by = (spare / (parts + 1)) * (Math.floor(i / cols) + 1); q.slab.y += by; for (const o of q.outs) o.y += by }); box.y += (spare / (parts + 1)) * parts }
  const by = all - margin
  font(x, "0", 15 * u, 400)
  const signed = x.measureText(signature(p)).width, legend = p.scale ? legendOf(x, p, u).reduce((a, v) => a + v.w, 0) : 0
  return { w: W, h: all, u, places, label: box, words: words_.map((v) => ({ ...v, x: v.x + box.x, y: v.y + box.y })), foot: by, margin, under,
    calm: [box, { x: margin, y: by - 22 * u, w: 122 * u, h: 24 * u }, { x: W - margin - signed, y: by - 17 * u, w: signed, h: 20 * u }, ...(legend ? [{ x: legendAt(W, margin, signed, legend, u), y: by - 17 * u, w: legend, h: 20 * u }] : [])] }
}
const signature = (p: Pick<Poster, "model" | "at">) => [p.model, new Date(p.at).toLocaleDateString("en-GB", { day: "numeric", month: "long", year: "numeric" })].filter(Boolean).join(", ")
/** What the bars are, with the width each part takes. */
function legendOf(x: Ctx, p: Pick<Poster, "plates">, u: number): { t: string; hue: "" | "accent" | "ink" | "warn"; w: number }[] {
  font(x, "0", 13.5 * u, 400)
  const retries = p.plates.some((q) => q.outs.some((o) => o.tokens?.more))
  return ([["Output tokens:", ""], ["thinking", "accent"], ["answer", "ink"], ...(retries ? [["retries", "warn"]] : [])] as [string, "" | "accent" | "ink" | "warn"][]).map(([t, hue]) => ({ t, hue, w: x.measureText(t).width + (hue ? 34 : 12) * u }))
}
/** In the middle, or further left when the signature needs the room. */
const legendAt = (W: number, margin: number, signed: number, legend: number, u: number) => Math.min(W / 2 - legend / 2, W - margin - signed - 24 * u - legend)

interface Paint { ink: string; quiet: string; slab: string; slabInk: string; slabQuiet: string; edge: string; accent: string; /** Theme of a text in a slab. */ theme: "dark" | "light"; ok: string; warn: string; err: string }
/** How the cards stand on the ground: dark ones lit at their edge, or as a sheet, a print with a second plate, a plan. */
type Slab = "lit" | "sheet" | "print" | "plan"
export interface Style extends Paint { cards: Slab }
const DARK = { slab: "#1b1715", slabInk: "#f1e9df", slabQuiet: "#a2968a", edge: "#3a322c", accent: "#ff8a45", theme: "dark", ok: "#7fc58c", warn: "#e8bd5a", err: "#ff7d6e" } as const
const LIGHT = { slab: "#fffdf9", slabInk: "#1e1a17", slabQuiet: "#756b61", edge: "#1e1a17", accent: "#c4501f", theme: "light", ok: "#2c7a44", warn: "#8a6100", err: "#b3261e" } as const
/** The colours of all that stands on a ground. `dark`: what ground.ts saw. An accent that could not be read on a card is not taken. */
export function styleOf(dark: boolean, cards?: Slab, accent?: string): Style {
  const own = dark ? DARK : LIGHT, fits = accent && contrast(brightOf(accent), brightOf(own.slab)) >= 3 ? accent : own.accent
  if (cards === "plan") return { ink: "#e6eef5", quiet: "#8fa9bf", slab: "#0d2134", slabInk: "#e6eef5", slabQuiet: "#8fa9bf", edge: "#9dbdd6", accent: fits, theme: "dark", ok: "#8fd6a0", warn: "#ecd07a", err: "#ff9a8a", cards }
  // a ground of many colours needs more of an ink than the plain stone
  return { ...own, ink: dark ? INKS.dark : INKS.light, quiet: dark ? (cards ? "#b5a99c" : "#d3c9bd") : cards ? "#6b6259" : "#423a33", accent: fits, cards: cards ?? (dark ? "lit" : "sheet") }
}
/** What the ground is told of a plan. `hues`: the colour of each alias. */
export const specOf = (p: Plan, seed: number, hues: string[], scale: number): Spec => ({ w: p.w, h: p.h, scale, seed, title: p.calm[0], foot: p.calm.slice(1), cards: p.places.map((q, i) => ({ ...q.slab, hue: hues[i] ?? "" })) })

/** The output, as it is: nothing lies over it but the end of a text that goes on. */
function answer(x: Ctx, d: Poster, c: Style, o: Box, q: Out, u: number) {
  x.save()
  x.beginPath(); x.rect(o.x, o.y, o.w, o.h); x.clip()
  if (q.shown) {
    const { image, w, h, lines } = q.shown, picture = d.kind === "svg", k = picture ? Math.min(o.w / w, o.h / h) : o.w / w, dw = w * k, dh = h * k
    if (picture) { x.fillStyle = "#fff"; x.fillRect(o.x, o.y, o.w, o.h) }
    x.drawImage(image, o.x + (o.w - dw) / 2, picture ? o.y + (o.h - dh) / 2 : o.y, dw, dh)
    if (lines && dh > o.h + 4) {
      const from = o.y + o.h - 96 * u, fade = x.createLinearGradient(0, from, 0, o.y + o.h - 24 * u)
      fade.addColorStop(0, tint(c.slab, 0)); fade.addColorStop(1, c.slab)
      x.fillStyle = fade; x.fillRect(o.x, from, o.w, 97 * u)
      const more = Math.max(1, Math.round(lines * (1 - (o.h - 40 * u) / dh))), t = `${more} more ${more === 1 ? "line" : "lines"}`
      font(x, t, 15 * u, 500); x.fillStyle = c.slabQuiet; x.fillText(t, o.x + INSET, o.y + o.h - 6 * u)
    }
  } else {
    x.fillStyle = tint(c.slabQuiet, 0.1); x.fillRect(o.x, o.y, o.w, o.h)
    x.fillStyle = c.slabInk; x.textAlign = "center"
    font(x, "No picture", 20 * u, 600); x.fillText("No picture", o.x + o.w / 2, o.y + o.h / 2 - 8 * u)
    font(x, q.why, 15 * u, 400); x.fillStyle = c.slabQuiet
    wrap(x, q.why, o.w - 40).slice(0, 3).forEach((t, k) => x.fillText(t, o.x + o.w / 2, o.y + o.h / 2 + (17 + k * 20) * u)); x.textAlign = "left"
  }
  x.restore()
  if (c.theme === "light") { x.strokeStyle = "rgb(30 26 23 / 0.2)"; x.lineWidth = 1; x.strokeRect(o.x - 0.5, o.y - 0.5, o.w + 1, o.h + 1) }
}

function hatch(x: Ctx, left: number, top: number, w: number, h: number, hue: string) {
  x.save(); x.beginPath(); x.rect(left, top, w, h); x.clip(); x.strokeStyle = hue; x.lineWidth = 1.6; x.beginPath()
  for (let a = left - h; a < left + w + h; a += 4) { x.moveTo(a, top + h + 1); x.lineTo(a + h - 1, top - 1) }
  x.stroke(); x.restore()
}
/** The bar of an answer on the scale of all, split into thinking and answer. */
function bar(x: Ctx, d: Poster, c: Paint, o: Box, { tokens: t }: Out, u: number) {
  const y = o.y + o.h + 6 * u, k = o.w / d.scale, h = 5 * u
  x.fillStyle = tint(c.slabQuiet, 0.22); x.fillRect(o.x, y, o.w, h)
  let at = o.x
  if (t) for (const [v, hue] of [[t.thought, c.accent], [t.answer, c.slabInk]] as const) { x.fillStyle = hue; x.fillRect(at, y, v * k, h); at += v * k }
  if (t?.more) hatch(x, at, y, t.more * k, h, c.warn)
}
const hueOf = (c: Paint, v: NonNullable<Told["verdict"]>) => ({ once: c.ok, mended: c.warn, partly: c.slabQuiet, faulty: c.err })[v.end]
/** What the check found, from `left`, not wider than `room`. */
function found(x: Ctx, c: Paint, v: NonNullable<Told["verdict"]>, left: number, y: number, room: number, u: number) {
  if (room < 40 * u) return
  x.fillStyle = hueOf(c, v); x.beginPath(); x.arc(left + 5 * u, y - 5 * u, 5 * u, 0, 7); x.fill()
  font(x, "0", 15.5 * u, 500); x.fillStyle = c.slabInk
  const whole = v.because ? `${v.said}: ${v.because}` : v.said
  x.fillText(x.measureText(whole).width <= room - 16 * u ? whole : short(x, v.said, room - 16 * u), left + 16 * u, y)
}
const foundWide = (x: Ctx, v: Told["verdict"], u: number) => { if (!v) return 0; font(x, "0", 15.5 * u, 500); return x.measureText(v.said).width + 16 * u }

/** How the words under the answers are said: the same way in every card, so that the eye can go across. `wide`: the width of each figure's place, from the right. */
interface Way { form: number; wide: number[] }
const NAME = 26, BIG = 27, LABEL = 14, FACE = 42
function wayOf(x: Ctx, d: Poster, p: Plan): Way {
  const u = p.u, several = d.plates.some((q) => q.outs.length > 1), many = Math.max(0, ...d.plates.map((q) => q.figures.length)), forms = Math.max(1, ...d.plates.flatMap((q) => q.figures.map((f) => f.labels.length)))
  let way: Way = { form: 0, wide: [] }
  for (let form = 0; form < forms; form++) {
    const wide = Array.from({ length: many }, (_, k) => Math.max(...d.plates.map((q) => {
      const f = q.figures[k]
      if (!f) return 0
      font(x, "0", BIG * u, 600); const big = x.measureText(f.big).width
      font(x, "0", LABEL * u, 400); return Math.max(big, x.measureText(f.labels[Math.min(form, f.labels.length - 1)]).width)
    })))
    way = { form, wide }
    const right = wide.reduce((a, v) => a + v + 22 * u, 0), fits = d.plates.every((q, i) => {
      font(x, q.name, NAME * u, 600, -0.01); const name = x.measureText(q.name).width
      font(x, q.note, 15.5 * u, 400); const note = q.note ? x.measureText(q.note).width + 14 * u : 0
      const found = several ? 0 : foundWide(x, q.outs[0].verdict, u)
      return Math.max(name, p.under.rows > 2 ? found : note + found) + (FACE + 10) * u + right <= p.places[i].slab.w - 2 * (PAD + INSET)
    })
    if (fits) break
  }
  return way
}

function slab(x: Ctx, d: Poster, p: Plan, c: Style, i: number, way: Way) {
  const { slab: s, outs } = p.places[i], q = d.plates[i], hue = q.colour || c.accent, u = p.u
  if (c.cards === "lit" || c.cards === "sheet") {
    x.save(); x.shadowColor = `rgb(${c.cards === "lit" ? "0 0 0 / 0.55" : "50 34 20 / 0.34"})`; x.shadowBlur = 18; x.shadowOffsetY = 6; x.fillStyle = c.slab; x.beginPath(); x.roundRect(s.x, s.y, s.w, s.h, 5); x.fill(); x.restore()
    x.strokeStyle = tint(hue, 0.8); x.lineWidth = 1.5; x.beginPath(); x.roundRect(s.x, s.y, s.w, s.h, 5); x.stroke()
  } else if (c.cards === "print") {
    x.fillStyle = hue; x.fillRect(s.x + 7, s.y + 7, s.w, s.h)
    x.fillStyle = c.slab; x.fillRect(s.x, s.y, s.w, s.h)
    x.strokeStyle = c.edge; x.lineWidth = 1.6; x.strokeRect(s.x, s.y, s.w, s.h)
  } else {
    x.fillStyle = c.slab; x.fillRect(s.x, s.y, s.w, s.h)
    x.strokeStyle = hue; x.lineWidth = 1.4; x.strokeRect(s.x, s.y, s.w, s.h)
    // corner marks that run past the edge, and its true size on the line above
    x.strokeStyle = c.edge; x.lineWidth = 0.9; x.beginPath()
    for (const [cx, dx] of [[s.x, -1], [s.x + s.w, 1]] as const) for (const [cy, dy] of [[s.y, -1], [s.y + s.h, 1]] as const) { x.moveTo(cx + dx * 4, cy); x.lineTo(cx + dx * 13, cy); x.moveTo(cx, cy + dy * 4); x.lineTo(cx, cy + dy * 13) }
    x.stroke()
    const size = q.outs[0].size
    if (size && q.outs.every((o) => o.size === size)) {
      font(x, size, 12, 500); const w = x.measureText(size).width + 14, mid = s.x + s.w / 2, y = s.y - 11
      x.fillStyle = "#0b1c2d"; x.fillRect(s.x + 1, y - 7, s.w - 2, 14)
      x.beginPath(); x.moveTo(s.x + 3, y); x.lineTo(mid - w / 2, y); x.moveTo(mid + w / 2, y); x.lineTo(s.x + s.w - 3, y)
      for (const [tip, dir] of [[s.x + 2, 1], [s.x + s.w - 2, -1]] as const) { x.moveTo(tip + dir * 6, y - 3); x.lineTo(tip, y); x.lineTo(tip + dir * 6, y + 3) }
      x.stroke(); x.fillStyle = c.quiet; x.textAlign = "center"; x.fillText(size, mid, y + 4); x.textAlign = "left"
    }
  }

  const text = d.kind === "text", inset = text ? INSET : 2, one = q.outs.length === 1 && !p.under.line
  outs.forEach((o, k) => {
    const out = q.outs[k], own = text ? { ...o, x: o.x + INSET, w: o.w - 2 * INSET } : o
    answer(x, d, c, o, out, u)
    if (out.verdict?.end === "faulty") { x.strokeStyle = c.err; x.lineWidth = 2.5; x.strokeRect(o.x, o.y, o.w, o.h) }
    if (d.scale) bar(x, d, c, own, out, u)
    if (p.under.line) {
      const y = o.y + o.h + p.under.bar + 18 * u
      font(x, "0", 15 * u, 500); x.fillStyle = c.slabInk; x.textAlign = "right"
      let room = own.w
      const said = [out.line.join(", "), out.line.join(", ").replace(" tokens", ""), out.line[0] ?? ""].find((t) => x.measureText(t).width <= own.w - Math.min(own.w * 0.4, foundWide(x, out.verdict, u)) - 10 * u) ?? ""
      font(x, "0", 15 * u, 500); x.fillText(said, own.x + own.w, y); x.textAlign = "left"; room -= x.measureText(said).width + 12 * u
      if (out.verdict) found(x, c, out.verdict, own.x, y, room, u)
    }
    // texts under each other have no edge of their own on a dark slab
    if (k && text && c.theme === "dark") { x.fillStyle = tint(c.slabQuiet, 0.4); if (o.y > outs[0].y) x.fillRect(o.x, o.y - PAD / 2 - 0.5, o.w, 1); else x.fillRect(o.x - BETWEEN / 2 - 0.5, o.y, 1, o.h) }
  })

  // whose it is, and how it went: the name first, the figures always at the same place from the right
  const top = s.y + s.h - p.under.head, three = p.under.rows > 2, two = p.under.rows > 1, line = top + (two ? 33 : 35) * u, second = top + 59 * u
  let right = s.x + s.w - PAD - inset, left = s.x + PAD + inset
  for (let k = way.wide.length - 1; k >= 0; k--) {
    const f = q.figures[k]
    if (f) {
      x.textAlign = "right"
      font(x, "0", BIG * u, 600); x.fillStyle = f.best ? c.ok : c.slabInk; x.fillText(f.big, right, line)
      font(x, "0", LABEL * u, f.best ? 600 : 400); x.fillStyle = f.best ? c.ok : c.slabQuiet; x.fillText(f.labels[Math.min(way.form, f.labels.length - 1)], right, second)
      x.textAlign = "left"
    }
    right -= way.wide[k] + 22 * u
  }
  if (q.avatar) { const face = two ? FACE * u : 34 * u; x.drawImage(q.avatar, left, top + ((two ? 74 : 52) * u - face) / 2 - u, face, face); left += face + 10 * u }
  font(x, q.name, NAME * u, 600, -0.01); x.fillStyle = c.slabInk; x.fillText(short(x, q.name, right - left), left, line)
  if (!two) return
  if (three && q.note) { font(x, q.note, 15.5 * u, 400); x.fillStyle = c.slabQuiet; x.fillText(short(x, q.note, s.x + s.w - PAD - inset - left), left, second + 22 * u) }
  if (!three && q.note) { font(x, q.note, 15.5 * u, 400); const said = short(x, q.note, right - left - (one ? Math.min(foundWide(x, q.outs[0].verdict, u) + 14 * u, (right - left) * 0.6) : 0)); x.fillStyle = c.slabQuiet; x.fillText(said, left, second); left += x.measureText(said).width + 14 * u }
  if (one && q.outs[0].verdict) found(x, c, q.outs[0].verdict, left, second, right - left, u)
}

/** Draws all of it at `scale` times its size, on a ground that was drawn for this plan. */
export function draw(canvas: HTMLCanvasElement, d: Poster, p: Plan, ground: CanvasImageSource, c: Style, scale: number): void {
  canvas.width = Math.round(p.w * scale); canvas.height = Math.round(p.h * scale)
  const x = canvas.getContext("2d")!, u = p.u, way = wayOf(x, d, p)
  x.scale(scale, scale)
  x.imageSmoothingQuality = "high"
  x.drawImage(ground, 0, 0, p.w, p.h)
  p.places.forEach((_, i) => slab(x, d, p, c, i, way))

  // what was asked, on a plain label: small letters are read on no pattern
  const b = p.label
  labelled(x, c, b)
  for (const v of p.words) { font(x, v.of, v.size, v.weight); x.fillStyle = c[v.tone]; x.fillText(v.t, v.x, v.y) }

  // signed like a print
  const y = p.foot, tone = MARK_TONES[c.theme], k = (24 * u) / MARK_BOX, said = signature(d)
  font(x, said, 15 * u, 400); const signed = x.measureText(said).width
  x.fillStyle = c.quiet; x.textAlign = "right"; x.fillText(said, p.w - p.margin, y - 3 * u); x.textAlign = "left"
  if (d.scale) {
    const parts = legendOf(x, d, u)
    let at = legendAt(p.w, p.margin, signed, parts.reduce((a, v) => a + v.w, 0), u)
    for (const { t, hue, w } of parts) {
      const from = at + (hue ? 20 * u : 0)
      if (hue === "warn") hatch(x, at, y - 11 * u, 14 * u, 5 * u, c.warn); else if (hue) { x.fillStyle = c[hue]; x.fillRect(at, y - 11 * u, 14 * u, 5 * u) }
      x.fillStyle = c.quiet; x.fillText(t, from, y - 3 * u); at += w
    }
  }
  MARK_AT.forEach((top, r) => MARK_AT.forEach((left, col) => {
    x.fillStyle = r === 1 && col === 1 ? tone.middle : r !== 1 && col !== 1 ? tone.corners[r ? (col ? 2 : 3) : col ? 1 : 0] : tone.empty
    x.fillRect(p.margin + left * k, y - 21 * u + top * k, MARK_BLOCK * k, MARK_BLOCK * k)
  }))
  font(x, "Basalt-X", 19 * u, 600, -0.01); x.fillStyle = c.ink; x.fillText("Basalt-X", p.margin + 34 * u, y - 3 * u)
}
/** The label's own sheet: like the cards, without a colour of anybody. */
export function labelled(x: Ctx | OffscreenCanvasRenderingContext2D, c: Style, b: Box) {
  x.save()
  if (c.cards === "lit" || c.cards === "sheet") { x.shadowColor = `rgb(${c.cards === "lit" ? "0 0 0 / 0.5" : "50 34 20 / 0.28"})`; x.shadowBlur = 14; x.shadowOffsetY = 4 }
  x.fillStyle = c.slab; x.fillRect(b.x, b.y, b.w, b.h); x.restore()
  x.strokeStyle = tint(c.edge, c.cards === "print" ? 1 : 0.7); x.lineWidth = c.cards === "print" ? 1.6 : 1; x.strokeRect(b.x, b.y, b.w, b.h)
}
