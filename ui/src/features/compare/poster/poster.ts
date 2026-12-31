// The picture of a comparison to share: where everything stands, and how it is drawn. No React and no reading of the page: what it shows is given to it.
import { MARK_AT, MARK_BLOCK, MARK_BOX, MARK_TONES } from "@/lib/mark"
import { away, dice, inset, stones, trace, type Box, type Stone } from "./stone"
import type { Kind, Verdict } from "../domain"

export type Look = "ember" | "stone" | "blueprint"
/** `full`: every output from its beginning to its end. */
export type Shape = "wide" | "tall" | "full"

/** An output as an image; `lines`: how many it has, when it is a text. */
export interface Shown { image: CanvasImageSource; w: number; h: number; lines?: number }
export interface Out { shown: Shown | null; /** Why there is nothing to show. */ why: string; /** Its size in its own units, for the blueprint. */ size: string; /** What it put out; null when it is not known. */ tokens: { all: number; thought: number; answer: number; more: number; cut: boolean } | null; /** What its check found; null for a text. */ verdict: Verdict | null; /** "41.3 t/s"; empty when it has none. */ speed: string }
/** An alias with the answers that are shown. `gave`: how many it gave. */
export interface Plate { name: string; /** Empty while names are hidden. */ colour: string; avatar?: CanvasImageSource; level: string; /** Its figures over all its answers, the longest way to say them first. */ figures: string[]; outs: Out[]; gave: number }
export interface Poster { seed: number; prompt: string; kind: Kind; about: string; /** Set by hand for all of them; null: each kept its own. */ temperature: number | null; model: string; at: number; plates: Plate[]; /** Tokens of the longest answer, for all bars; 0 when no figures are shown. */ scale: number; /** Pages and drawings were checked. */ checked: boolean; /** The speed was measured, on this; empty: it was not, and none is shown. */ measured: string }

export interface Place { /** The slab. */ slab: Box; /** The answers in it. */ outs: Box[] }
export interface Plan { w: number; h: number; head: Box; size: number; lines: string[]; places: Place[]; foot: number; margin: number; /** Where words stand on the ground itself: it is calm there. */ calm: Box[] }

const LATIN = /^[\u0000-\u017f\u2010-\u2026\u20ac\u2122\u2190-\u2193\u2212]*$/
/** Our letters have no Vietnamese tones; a word whose letters come from two fonts looks broken, so such a text has one other font for all of it. */
export const sans = (t: string) => (LATIN.test(t) ? "Geist, sans-serif" : '"Helvetica Neue", Helvetica, "Segoe UI", Arial, sans-serif')
type Ctx = CanvasRenderingContext2D
const font = (x: Ctx, t: string, size: number, weight: number, tight = 0) => { x.font = `${weight} ${size}px ${sans(t)}`; x.letterSpacing = `${size * tight}px` }

function wrap(x: Ctx, text: string, width: number): string[] {
  const out: string[] = []
  for (const part of text.split("\n")) {
    let line = ""
    for (const word of part.split(/\s+/).filter(Boolean)) {
      const next = line ? `${line} ${word}` : word
      if (line && x.measureText(next).width > width) { out.push(line); line = word } else line = next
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
/** The prompt as large as its room allows, and cut at its last line when even the smallest is too long. */
function headline(x: Ctx, prompt: string, box: { w: number; h: number }, most: number, least: number, rows: number): { size: number; lines: string[] } {
  for (let size = most; ; size -= 2) {
    font(x, prompt, size, 600, -0.022)
    const lines = wrap(x, prompt, box.w), fits = Math.min(rows, Math.floor(box.h / (size * 1.14)))
    if (lines.length <= fits) return { size, lines }
    if (size <= least) { const cut = lines.slice(0, Math.max(1, fits)); cut[cut.length - 1] = short(x, `${cut[cut.length - 1]} ${lines[cut.length]}`, box.w); return { size, lines: cut } }
  }
}

export const CAPTION = 58, PAD = 12
/** From the edge of an answer to its words, on both sides; all that stands under a text keeps to the same edges. */
export const INSET = 7
const within = (d: Poster, o: Box): Box => (d.kind === "text" ? { ...o, x: o.x + INSET, w: o.w - 2 * INSET } : o)
/** Under each answer: its bar and its tokens, and what its check found. */
export const COUNT = 26, FOUND = 20, SPEED = 24
/** How large an answer has to be, so that one can still tell what it is; `want`: how high one should be for its width. */
const LEAST: Record<Kind, number> = { text: 285, html: 330, svg: 190 }
export interface Grid { /** Slabs beside each other. */ cols: number; /** Answers beside each other in a slab. */ across: number }
/** The arrangement in which the answers are as large as can be, and how large that is. */
export function gridOf(n: number, times: number, shape: Shape, want: number, room: Box, gap: number, count = 0): Grid & { much: number } {
  if (shape === "full") return { cols: n < 4 ? n : Math.ceil(n / 2), across: 1, much: Infinity }
  const best = { cols: 1, across: 1, much: 0 }
  for (let cols = 1; cols <= n; cols++) for (const across of new Set([1, times])) {
    const rows = Math.ceil(n / cols), down = times / across, w = ((room.w - gap * (cols - 1)) / cols - 2 * PAD - PAD * (across - 1)) / across, h = ((room.h - gap * (rows - 1)) / rows - CAPTION - (PAD + count) * down) / down
    if (h < 90 || w < 150) continue
    const much = Math.min(w, h / want) * (1 - (rows * cols - n) * 0.06)            // an empty place at the end costs
    if (much > best.much) Object.assign(best, { cols, across, much })
  }
  return best
}

/**
 * Where everything stands. `counts`: how many answers of each alias are shown. `high`: how high one is at a width, in the picture's own pixels; 0 for one that has nothing to show.
 * A picture in which the answers would be too small to tell apart gets taller than its shape.
 */
export async function plan(x: Ctx, p: Pick<Poster, "prompt" | "kind" | "scale" | "checked" | "measured">, counts: number[], shape: Shape, want: number, high: (i: number, k: number, width: number) => Promise<number>): Promise<Plan> {
  const n = counts.length, times = Math.max(...counts), W = shape === "tall" ? 1200 : 1600, margin = shape === "tall" ? 60 : 64, gap = shape === "tall" ? 34 : 36, foots = 44, count = (p.scale ? COUNT : 0) + (p.checked ? FOUND : 0) + (p.measured ? SPEED : 0)
  const beside = shape === "wide" && times === 1 && (n >= 4 || (n === 2 && want > 0.7))
  let H = shape === "wide" ? 900 : 1500
  const headW = beside ? 372 : W - 2 * margin, headH = beside ? H - 2 * margin - foots - 90 : shape === "tall" ? 230 : 150
  const line = headline(x, p.prompt, { w: beside ? headW : Math.min(headW, 1240), h: headH }, beside ? 50 : shape === "tall" ? 62 : 58, beside ? 25 : 28, beside ? 14 : shape === "tall" ? 5 : 3)
  const head: Box = { x: margin, y: margin, w: headW, h: 34 + line.lines.length * line.size * 1.14 }
  const roomAt = (): Box => (beside ? { x: margin + headW + 52, y: margin, w: W - 2 * margin - headW - 52, h: H - 2 * margin - foots } : { x: margin, y: head.y + head.h + 34, w: W - 2 * margin, h: H - margin - foots - 26 - (head.y + head.h + 34) })
  let room = roomAt(), grid = gridOf(n, times, shape, want, room, gap, count)
  while (grid.much < LEAST[p.kind] && H < W * 3) { H += 50; room = roomAt(); grid = gridOf(n, times, shape, want, room, gap, count) }
  const { cols, across } = grid, rows = Math.ceil(n / cols), down = Math.ceil(times / across), places: Place[] = []
  const inner = (room.w - gap * (cols - 1)) / cols - 2 * PAD, w = (inner - PAD * (across - 1)) / across, tall = ((room.h - gap * (rows - 1)) / rows - CAPTION - (PAD + count) * down) / down
  let y = room.y
  for (let r = 0; r < rows; r++) {
    const row = Array.from({ length: Math.min(cols, n - r * cols) }, (_, i) => r * cols + i)
    const told = await Promise.all(row.map((i) => Promise.all(Array.from({ length: counts[i] }, (_, k) => high(i, k, w))))), most = Math.max(...told.flat()) || w * 0.6
    const h = shape === "full" ? Math.max(most, 60) : Math.min(tall, Math.max(most, p.kind === "svg" ? 80 : 160)), slabH = down * (h + PAD + count) + CAPTION
    // a drawing is as wide as it is, and has no empty fields beside it; a row that is not full stands in the middle
    const wide = told.map((all) => all.map((v) => (p.kind === "svg" ? Math.min(w, Math.max(170, (w * h) / (v || most))) : w)))
    const slabs = wide.map((all) => (across > 1 ? all.reduce((a, v) => a + v + PAD, -PAD) : Math.max(...all)) + 2 * PAD), sum = slabs.reduce((a, v) => a + v, gap * (row.length - 1))
    let at = room.x + (room.w - sum) / 2
    row.forEach((_, i) => {
      const slab: Box = { x: at, y, w: slabs[i], h: slabH }
      let left = at + PAD
      places.push({ slab, outs: wide[i].map((v, k) => { const box = across > 1 ? { x: left, y: y + PAD, w: v, h } : { x: at + (slabs[i] - v) / 2, y: y + PAD + k * (h + PAD + count), w: v, h }; left += v + PAD; return box }) })
      at += slabs[i] + gap
    })
    y += slabH + gap
  }
  const end = y - gap, all = shape === "full" ? Math.round(Math.max(end, head.y + head.h) + 34 + foots + margin - 20) : H
  // what is left over stands above and below in equal parts
  if (shape !== "full") { const spare = Math.max(0, room.y + room.h - end), by = spare / (beside ? 2 : 2.6); for (const q of places) { q.slab.y += by; for (const o of q.outs) o.y += by } if (!beside) head.y += by * 0.6 }
  font(x, p.prompt, line.size, 600, -0.022)
  const said: Box = { ...head, w: Math.max(150, ...line.lines.map((t) => x.measureText(t).width)) }, calm = [said, { x: margin, y: all - margin - 20, w: 120, h: 16 }, { x: W - margin - 250, y: all - margin - 20, w: 250, h: 16 }, ...(p.scale ? [{ x: W / 2 - 190, y: all - margin - 20, w: 400, h: 16 }] : []), ...(p.measured ? [{ x: W - margin - 480, y: all - margin + 2, w: 480, h: 16 }] : [])]
  return { w: W, h: all, head, size: line.size, lines: line.lines, places, foot: all - margin, margin, calm }
}

interface Paint { ink: string; quiet: string; slab: string; slabInk: string; slabQuiet: string; edge: string; accent: string; /** Theme of a text in a slab. */ theme: "dark" | "light"; ok: string; warn: string; err: string }
export const PAINT: Record<Look, Paint> = {
  ember: { ink: "#f4ede4", quiet: "#b5a99c", slab: "#1b1715", slabInk: "#f1e9df", slabQuiet: "#a2968a", edge: "#3a322c", accent: "#ff8a45", theme: "dark", ok: "#7fc58c", warn: "#e8bd5a", err: "#ff7d6e" },
  stone: { ink: "#1e1a17", quiet: "#6b6259", slab: "#fffdf9", slabInk: "#1e1a17", slabQuiet: "#756b61", edge: "#1e1a17", accent: "#c4501f", theme: "light", ok: "#2c7a44", warn: "#8a6100", err: "#b3261e" },
  blueprint: { ink: "#e6eef5", quiet: "#8fa9bf", slab: "#0d2134", slabInk: "#e6eef5", slabQuiet: "#8fa9bf", edge: "#9dbdd6", accent: "#ffb46b", theme: "dark", ok: "#8fd6a0", warn: "#ecd07a", err: "#ff9a8a" },
}
const tint = (hex: string, a: number) => `${hex}${Math.round(Math.min(1, Math.max(0, a)) * 255).toString(16).padStart(2, "0")}`

/** Dark stone, and light that comes up through the cracks from under each output. */
function ember(x: Ctx, d: Poster, p: Plan) {
  x.fillStyle = "#0b0807"
  x.fillRect(0, 0, p.w, p.h)
  // the light below: it is seen only where the columns leave a crack
  const field = stones(p.w, p.h, 82, d.seed), roll = dice(d.seed ^ 77), nearest = (s: Stone) => p.places.reduce((a, q, k) => (away(s.at, q.slab) < away(s.at, p.places[a].slab) ? k : a), 0)
  x.globalCompositeOperation = "lighten"
  const pools = dice(d.seed ^ 9)
  for (let i = 0; i < 4; i++) { const px = pools() * p.w, py = pools() * p.h, r = 170 + pools() * 190, g = x.createRadialGradient(px, py, 0, px, py, r); g.addColorStop(0, "#8a3a14"); g.addColorStop(1, "#8a3a1400"); x.fillStyle = g; x.fillRect(px - r, py - r, 2 * r, 2 * r) }
  p.places.forEach(({ slab: s }, i) => {
    const hue = d.plates[i].colour || "#ff7a35"
    // each light has its own stones, and two meet in a crack: mixed, blue and orange would be violet
    x.save(); x.beginPath()
    for (const t of field) if (nearest(t) === i) t.edge.forEach((q, k) => (k ? x.lineTo(...q) : x.moveTo(...q)))
    x.clip()
    for (const [far, a] of [[190, 0.3], [90, 0.6], [30, 1]] as const) { x.save(); x.filter = `blur(${far * 0.55}px)`; x.fillStyle = tint(hue, a); x.fillRect(s.x - far * 0.4, s.y - far * 0.4, s.w + far * 0.8, s.h + far * 0.8); x.restore() }
    x.restore()
  })
  x.globalCompositeOperation = "source-over"
  for (const s of field) {
    const top = inset(s.edge, 1.1 + (1 - s.high) * 2.4 + s.luck * 1.1), near = Math.min(...p.places.map((q) => away(s.at, q.slab))), v = 17 + s.high * 17 + s.luck * 5
    trace(x, top, 5)
    const g = x.createLinearGradient(s.at[0] - 40, s.at[1] - 46, s.at[0] + 40, s.at[1] + 46)
    g.addColorStop(0, `rgb(${v + 9} ${v + 6} ${v + 4})`); g.addColorStop(1, `rgb(${v - 4} ${v - 6} ${v - 7})`)
    x.fillStyle = g
    x.fill()
    // its upper rim catches a little light
    x.save(); x.clip()
    x.translate(1.2, 1.4); trace(x, top, 5); x.strokeStyle = `rgb(255 240 225 / ${0.05 + s.high * 0.07})`; x.lineWidth = 1.6; x.stroke()
    x.translate(-1.2, -1.4)
    for (let i = 0; i < 7; i++) { x.fillStyle = roll() < 0.6 ? "rgb(0 0 0 / 0.3)" : "rgb(255 235 215 / 0.07)"; x.beginPath(); x.arc(s.at[0] + (roll() - 0.5) * 76, s.at[1] + (roll() - 0.5) * 76, 0.5 + roll() * 1.1, 0, 7); x.fill() }
    if (near < 150) {
      trace(x, top, 5); x.strokeStyle = tint(d.plates[nearest(s)].colour || "#ff7a35", 0.34 * (1 - near / 150)); x.lineWidth = 5; x.stroke()
    }
    x.restore()
  }
}

/** A print: pale stone, joints in ink, and beside each output some columns in its colour, set a hair beside their lines as a second plate would be. */
function stone(x: Ctx, d: Poster, p: Plan) {
  x.fillStyle = "#f1ece3"
  x.fillRect(0, 0, p.w, p.h)
  const field = stones(p.w, p.h, 82, d.seed), quiet = (s: Stone) => p.calm.some((b) => away(s.at, b) < 44)
  for (const s of field) { trace(x, s.edge); x.fillStyle = quiet(s) ? "#f1ece3" : ["#f4f0e8", "#efe9df", "#e9e2d6", "#e2dace"][Math.min(3, Math.floor((1 - s.high) * 4))]; x.fill() }
  p.places.forEach(({ slab }, i) => {
    const hue = d.plates[i].colour || "#c4501f"
    for (const s of field) {
      const far = away(s.at, slab)
      if (far > 66 || quiet(s) || s.luck > 0.42 - far / 260 || p.places.some((q, k) => k !== i && away(s.at, q.slab) < far)) continue
      x.save(); x.translate(3, 2.5); trace(x, inset(s.edge, 1)); x.fillStyle = tint(hue, 0.86); x.fill(); x.restore()
    }
  })
  for (const s of field) {
    // the low ones lie in shade, drawn with the pen
    if (s.high < 0.34 && !quiet(s)) {
      x.save(); trace(x, inset(s.edge, 4)); x.clip(); x.strokeStyle = "rgb(30 26 23 / 0.42)"; x.lineWidth = 0.7
      for (let k = -60; k < 60; k += 4.6) { x.beginPath(); x.moveTo(s.at[0] + k - 50, s.at[1] + 60); x.lineTo(s.at[0] + k + 50, s.at[1] - 60); x.stroke() }
      x.restore()
    }
    trace(x, inset(s.edge, 0.4)); x.strokeStyle = `rgb(30 26 23 / ${quiet(s) ? 0.07 : 0.62})`; x.lineWidth = 0.6 + (1 - s.high) * 1.3; x.stroke()
  }
}

/** The same field as its builder would draw it: each column with its height in contour lines. */
function blueprint(x: Ctx, d: Poster, p: Plan) {
  x.fillStyle = "#0b1c2d"
  x.fillRect(0, 0, p.w, p.h)
  for (const s of stones(p.w, p.h, 82, d.seed, 0.4)) {
    const calm = p.calm.some((b) => away(s.at, b) < 44) ? 0.3 : 1, rings = Math.round(s.high * 5)
    for (let k = 0; k <= rings; k++) { const e = inset(s.edge, 1.5 + k * 6.2); if (e.length < 3) break; trace(x, e); x.strokeStyle = `rgb(150 192 222 / ${(k ? 0.17 : 0.4) * calm})`; x.lineWidth = k ? 0.7 : 1; x.stroke() }
    if (calm === 1 && s.luck < 0.12) { x.strokeStyle = "rgb(150 192 222 / 0.55)"; x.lineWidth = 0.8; x.beginPath(); x.moveTo(s.at[0] - 5, s.at[1]); x.lineTo(s.at[0] + 5, s.at[1]); x.moveTo(s.at[0], s.at[1] - 5); x.lineTo(s.at[0], s.at[1] + 5); x.stroke() }
  }
}

/** The output, as it is: nothing lies over it but the end of a text that goes on. */
function answer(x: Ctx, d: Poster, look: Look, o: Box, q: Out) {
  const c = PAINT[look]
  x.save()
  x.beginPath(); x.rect(o.x, o.y, o.w, o.h); x.clip()
  if (q.shown) {
    const { image, w, h, lines } = q.shown, picture = d.kind === "svg", k = picture ? Math.min(o.w / w, o.h / h) : o.w / w, dw = w * k, dh = h * k
    if (picture) { x.fillStyle = "#fff"; x.fillRect(o.x, o.y, o.w, o.h) }
    x.drawImage(image, o.x + (o.w - dw) / 2, picture ? o.y + (o.h - dh) / 2 : o.y, dw, dh)
    if (lines && dh > o.h + 4) {
      const fade = x.createLinearGradient(0, o.y + o.h - 96, 0, o.y + o.h - 22)
      fade.addColorStop(0, tint(c.slab, 0)); fade.addColorStop(1, c.slab)
      x.fillStyle = fade; x.fillRect(o.x, o.y + o.h - 96, o.w, 97)
      const more = Math.max(1, Math.round(lines * (1 - (o.h - 40) / dh))), t = `${more} more ${more === 1 ? "line" : "lines"}`
      font(x, t, 14, 500); x.fillStyle = c.slabQuiet; x.fillText(t, o.x + INSET, o.y + o.h - 6)
    }
  } else {
    // a stone with a crack through it: nothing to see here, and why
    x.fillStyle = tint(c.slabQuiet, 0.1); x.fillRect(o.x, o.y, o.w, o.h)
    x.fillStyle = c.slabInk; x.textAlign = "center"
    font(x, "No picture", 18, 600); x.fillText("No picture", o.x + o.w / 2, o.y + o.h / 2 - 8)
    font(x, q.why, 14, 400); x.fillStyle = c.slabQuiet
    wrap(x, q.why, o.w - 40).slice(0, 3).forEach((t, k) => x.fillText(t, o.x + o.w / 2, o.y + o.h / 2 + 16 + k * 19)); x.textAlign = "left"
  }
  x.restore()
  if (look === "stone") { x.strokeStyle = "rgb(30 26 23 / 0.2)"; x.lineWidth = 1; x.strokeRect(o.x - 0.5, o.y - 0.5, o.w + 1, o.h + 1) }
}

const int = (n: number) => Math.round(n).toLocaleString("en-US")
function hatch(x: Ctx, left: number, top: number, w: number, hue: string) {
  x.save(); x.beginPath(); x.rect(left, top, w, 4); x.clip(); x.strokeStyle = hue; x.lineWidth = 1.6; x.beginPath()
  for (let a = left - 4; a < left + w + 4; a += 4) { x.moveTo(a, top + 5); x.lineTo(a + 3, top - 1) }
  x.stroke(); x.restore()
}
/** What the check found, on every answer; one that is still faulty has an edge of that colour. */
function found(x: Ctx, c: Paint, o: Box, { verdict: v }: Out) {
  if (!v) return
  const hue = { once: c.ok, mended: c.warn, partly: c.slabQuiet, faulty: c.err }[v.end]
  if (v.end === "faulty") { x.strokeStyle = hue; x.lineWidth = 2.5; x.strokeRect(o.x, o.y, o.w, o.h) }
  x.fillStyle = hue; x.beginPath(); x.arc(o.x + 4, o.y + o.h + 14, 4, 0, 7); x.fill()
  font(x, "0", 13.5, 600); x.fillStyle = c.slabInk; const whole = v.because ? `${v.said}: ${v.because}` : v.said
  x.fillText(x.measureText(whole).width <= o.w - 16 ? whole : short(x, v.said, o.w - 16), o.x + 15, o.y + o.h + 18.5)
}
/** How fast it was written, larger than its other figures: it was asked for. */
function paced(x: Ctx, d: Poster, c: Paint, o: Box, { speed }: Out) {
  const said = speed || "no speed"
  font(x, said, speed ? 17 : 13.5, speed ? 600 : 400); x.fillStyle = speed ? c.slabInk : c.slabQuiet
  x.fillText(said, o.x, o.y + o.h + (d.checked ? FOUND : 0) + 19)
}
/** The bar of an answer on the scale of all, split into thinking and answer, and the numbers under it: as many words as there is room for. */
function counted(x: Ctx, d: Poster, c: Paint, o: Box, { tokens: t }: Out) {
  const y = o.y + o.h + (d.checked ? FOUND : 0) + (d.measured ? SPEED : 0) + 7, k = o.w / d.scale
  x.fillStyle = tint(c.slabQuiet, 0.22); x.fillRect(o.x, y, o.w, 4)
  let at = o.x
  if (t) for (const [v, hue] of [[t.thought, c.accent], [t.answer, c.slabInk]] as const) { x.fillStyle = hue; x.fillRect(at, y, v * k, 4); at += v * k }
  if (t?.more) hatch(x, at, y, t.more * k, c.warn)
  font(x, "0", 12.5, 500)
  const parts = t ? [t.thought, t.answer, ...(t.more ? [t.more] : [])] : [], names = ["thinking", "answer", "retries"], split = parts.map((v, i) => `${int(v)} ${names[i]}`).join(", ")
  const all = t ? [`${int(t.all)} tokens${t.cut ? ", cut at its limit" : ""}: ${split}`, `${int(t.all)}${t.cut ? ", cut" : ""}: ${split}`, `${int(t.all)}${t.cut ? ", cut" : ""}: ${parts.map(int).join(" + ")}`, `${int(t.all)} tokens`] : ["tokens not known"]
  const said = all.find((s) => x.measureText(s).width <= o.w) ?? all[all.length - 1]
  x.fillStyle = c.slabQuiet; x.fillText(said, o.x, y + 17)
}

function slab(x: Ctx, d: Poster, p: Plan, look: Look, i: number) {
  const { slab: s, outs } = p.places[i], c = PAINT[look], q = d.plates[i], hue = q.colour || c.accent
  if (look === "ember") {
    x.save(); x.shadowColor = "rgb(0 0 0 / 0.55)"; x.shadowBlur = 18; x.shadowOffsetY = 6; x.fillStyle = c.slab; x.beginPath(); x.roundRect(s.x, s.y, s.w, s.h, 5); x.fill(); x.restore()
    x.strokeStyle = tint(hue, 0.8); x.lineWidth = 1.5; x.beginPath(); x.roundRect(s.x, s.y, s.w, s.h, 5); x.stroke()
  } else if (look === "stone") {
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

  outs.forEach((o, k) => {
    answer(x, d, look, o, q.outs[k])
    // texts under each other have no edge of their own on a dark slab
    if (d.checked) found(x, c, o, q.outs[k])
    if (d.measured) paced(x, d, c, within(d, o), q.outs[k])
    if (d.scale) counted(x, d, c, within(d, o), q.outs[k])
    if (k && d.kind === "text" && look !== "stone") { x.fillStyle = tint(c.slabQuiet, 0.4); if (o.y > outs[0].y) x.fillRect(o.x, o.y - PAD / 2 - 0.5, o.w, 1); else x.fillRect(o.x - PAD / 2 - 0.5, o.y, 1, o.h) }
  })

  // whose it is
  const mid = s.y + s.h - CAPTION / 2 + 1, text = d.kind === "text", right = s.x + s.w - PAD - (text ? INSET : 4)
  let left = s.x + PAD + (text ? INSET : 2) + (q.avatar ? 40 : 0), room = right
  x.textBaseline = "middle"
  if (q.avatar) x.drawImage(q.avatar, left - 40, mid - 15, 30, 30)
  font(x, q.name, 18.5, 600, -0.01)
  // the name comes first, then the longest way to say the figures that there is room for
  const own = x.measureText(q.name).width
  const loud = d.measured ? 600 : 400          // a median of what was measured is what one looks for
  font(x, "0", 13.5, loud)
  const said = q.figures.find((f) => left + own + 8 + x.measureText(f).width <= right)
  if (said) { x.fillStyle = d.measured ? c.slabInk : c.slabQuiet; x.textAlign = "right"; x.fillText(said, right, mid); x.textAlign = "left"; room -= x.measureText(said).width + 14 }
  font(x, q.name, 18.5, 600, -0.01); x.fillStyle = c.slabInk
  const name = short(x, q.name, room - left); x.fillText(name, left, mid)
  left += x.measureText(name).width + 10
  const more = [q.level, q.outs.length < q.gave ? `${q.outs.length} of ${q.gave} answers` : ""].filter(Boolean).join(", ")
  if (more) { font(x, more, 13.5, 400); if (left + x.measureText(more).width < room) { x.fillStyle = c.slabQuiet; x.fillText(more, left, mid + 1) } }
  x.textBaseline = "alphabetic"
}

/** Draws all of it at `scale` times its size. */
export function draw(canvas: HTMLCanvasElement, d: Poster, p: Plan, look: Look, scale: number): void {
  canvas.width = Math.round(p.w * scale); canvas.height = Math.round(p.h * scale)
  const x = canvas.getContext("2d")!, c = PAINT[look]
  x.scale(scale, scale)
  x.imageSmoothingQuality = "high"
  ;({ ember, stone, blueprint })[look](x, d, p)
  p.places.forEach((_, i) => slab(x, d, p, look, i))

  font(x, d.about, 16, 500); x.fillStyle = c.accent; x.fillText(d.about, p.head.x, p.head.y + 14)
  font(x, d.prompt, p.size, 600, -0.022); x.fillStyle = c.ink
  p.lines.forEach((t, i) => x.fillText(t, p.head.x, p.head.y + 34 + p.size * 0.86 + i * p.size * 1.14))

  // signed like a print
  const y = p.foot, date = new Date(d.at).toLocaleDateString("en-GB", { day: "numeric", month: "long", year: "numeric" }), told = [d.temperature === null ? "" : `temperature ${d.temperature}`, d.model, date].filter(Boolean).join(", ")
  font(x, told, 15, 400)
  const wide = x.measureText(told).width
  if (d.scale) {
    font(x, "0", 14, 400)
    const words = [["Output tokens:", ""], ["thinking", c.accent], ["answer", c.ink], ...(d.plates.some((q) => q.outs.some((o) => o.tokens?.more)) ? [["retries", c.warn]] : []), ["one scale for all", ""]]
    // in the middle, or further left when the signature needs the room
    let at = Math.min(p.w / 2 - 180, p.w - p.margin - wide - 10 - words.reduce((w, [said, hue]) => w + x.measureText(said).width + (hue ? 34 : 14), 0))
    for (const [said, hue] of words) {
      if (hue) { x.fillStyle = hue; if (said === "retries") hatch(x, at, y - 10, 14, hue); else x.fillRect(at, y - 10, 14, 4); at += 20 }
      x.fillStyle = c.quiet; x.fillText(said, at, y - 3); at += x.measureText(said).width + 14
    }
  }
  const tone = MARK_TONES[look === "stone" ? "light" : "dark"], k = 26 / MARK_BOX
  MARK_AT.forEach((top, r) => MARK_AT.forEach((left, col) => {
    x.fillStyle = r === 1 && col === 1 ? tone.middle : r !== 1 && col !== 1 ? tone.corners[r ? (col ? 2 : 3) : col ? 1 : 0] : tone.empty
    x.fillRect(p.margin + left * k, y - 23 + top * k, MARK_BLOCK * k, MARK_BLOCK * k)
  }))
  font(x, "Basalt-X", 19, 600, -0.01); x.fillStyle = c.ink; x.fillText("Basalt-X", p.margin + 38, y - 3)
  font(x, told, 15, 400); x.fillStyle = c.quiet; x.textAlign = "right"; x.fillText(told, p.w - p.margin, y - 3)
  if (d.measured) { font(x, "0", 13, 400); x.fillText(short(x, d.measured, p.w - 2 * p.margin - 140), p.w - p.margin, y + 17) }
  x.textAlign = "left"
}
