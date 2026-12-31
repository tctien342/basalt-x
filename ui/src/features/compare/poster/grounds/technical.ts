// Boards, plans and blocks.
import { MARK_TONES } from "@/lib/mark"
import type { Ground } from "../ground"
import { css, glow, loud, mix, noise, ramp, smooth, tint, veil, wash } from "./tools"

/** The blocks of the mark, as far as one sees; near the outputs some are lit in their colour. */
export const blocks: Ground = (x, at) => {
  const { w, h, random, cards } = at, n = noise(random), size = 50, gap = 8, step = size + gap, tone = MARK_TONES.dark, cols = Math.ceil(w / step) + 1, rows = Math.ceil(h / step) + 1, left = (w - cols * step) / 2, top = (h - rows * step) / 2
  wash(x, at, ["#0b0908", "#0f0c0a"])
  const lit = (c: number, r: number) => { const m = [Math.floor(c / 3), Math.floor(r / 3)], v = n(m[0] * 0.71 + 3, m[1] * 0.71 + 9); return v > 0.22 ? { k: smooth(0.22, 0.5, v), c: ((c % 3) + 3) % 3, r: ((r % 3) + 3) % 3 } : null }
  for (let r = 0; r < rows; r++) for (let c = 0; c < cols; c++) {
    const px = left + c * step, py = top + r * step, mx = px + size / 2, my = py + size / 2, calm = loud(at, mx, my, 150), m = lit(c, r), { far, card } = at.near(mx, my), v = 20 + 11 * n(c / 5, r / 5, 2) + random() * 5
    let fill = css([v + 5, v + 2, v])
    x.fillStyle = fill; x.beginPath(); x.roundRect(px, py, size, size, 6); x.fill()
    const corner = m && m.c !== 1 && m.r !== 1 ? tone.corners[m.r ? (m.c ? 2 : 3) : m.c ? 1 : 0] : m && m.c === 1 && m.r === 1 ? tone.middle : ""
    const hue = far < 90 && random() < 0.34 ? cards[card].hue || "#ff7a35" : ""
    fill = corner || hue
    if (fill && calm > 0.2) { x.globalAlpha = calm * (corner ? mix(0.35, 0.95, m!.k) : 0.75 * (1 - far / 130)); x.fillStyle = fill; x.beginPath(); x.roundRect(px, py, size, size, 6); x.fill(); x.globalAlpha = 1; glow(x, mx, my, 95, fill.length === 7 ? fill : "#ff7a35", 0.12 * calm) }
    // the edge above catches the light, the one below lies in shade
    x.strokeStyle = `rgb(255 240 225 / ${fill ? 0.3 : 0.07})`; x.lineWidth = 1.2; x.beginPath(); x.moveTo(px + 6, py + 0.8); x.lineTo(px + size - 6, py + 0.8); x.stroke()
    x.strokeStyle = "rgb(0 0 0 / 0.45)"; x.beginPath(); x.moveTo(px + 6, py + size - 0.8); x.lineTo(px + size - 6, py + size - 0.8); x.stroke()
  }
}
/** A town of blocks seen from above at a slant, the light from the left. */
export const isometric: Ground = (x, at) => {
  const { w, h, random } = at, n = noise(random), a = 40, b = 20, tall = 21, stone = ramp(["#e9e4d9", "#f4f0e7"]), hues = ["#d9654a", "#3f7f8c", "#e3b04b", "#55608f"]
  x.fillStyle = "#e6e0d4"; x.fillRect(0, 0, w, h)
  for (let r = -2; r < h / b + 14; r++) for (let c = -1; c < w / (2 * a) + 1; c++) {
    const px = c * 2 * a + (r % 2 ? a : 0), py = r * b, k = loud(at, px, py - 30, 170), up = Math.max(0, Math.round((n(px / 260, py / 170, 2) * 6 + 1.6) * k)) * tall, t = py - up, hue = random() < 0.1 * k && up > 0 ? hues[Math.floor(random() * 4)] : "", c1 = hue ? null : stone(random())
    const face = (points: number[], dark: number) => { x.beginPath(); for (let i = 0; i < points.length; i += 2) x.lineTo(points[i], points[i + 1]); x.closePath(); x.fillStyle = hue || css(c1!); x.fill(); if (dark) { x.fillStyle = `rgb(66 52 60 / ${dark})`; x.fill() } }
    if (up) { face([px - a, t, px, t + b, px, py + b + 1, px - a, py + 1], 0.13); face([px + a, t, px, t + b, px, py + b + 1, px + a, py + 1], 0.32) }
    face([px - a, t, px, t - b, px + a, t, px, t + b], 0)
    x.strokeStyle = `rgb(60 50 50 / ${mix(0.05, 0.16, k)})`; x.lineWidth = 0.8; x.stroke()
    if (up > 2 * tall && random() < 0.4) { x.fillStyle = "rgb(66 52 60 / 0.4)"; for (let q = 1; q * tall < up; q++) for (let i = 0; i < 3; i++) { const fx = px + 7 + i * 11, fy = t + b - (fx - px) / 2 + q * tall - 12; x.beginPath(); x.moveTo(fx, fy); x.lineTo(fx + 6, fy - 3); x.lineTo(fx + 6, fy + 5); x.lineTo(fx, fy + 8); x.fill() } }
  }
}
/** The outputs as chips on a board, their pins led away. */
export const circuit: Ground = (x, at) => {
  const { w, h, random, cards } = at, s = 16, cols = Math.ceil(w / s) + 2, rows = Math.ceil(h / s) + 2, used = new Uint8Array(cols * rows), id = (c: number, r: number) => r * cols + c, open = (c: number, r: number) => c > 0 && r > 0 && c < cols - 1 && r < rows - 1 && !used[id(c, r)]
  wash(x, at, ["#06130f", "#08201a", "#06130f"], "corner")
  for (let r = 0; r < rows; r++) for (let c = 0; c < cols; c++) if (at.away(c * s, r * s) < 26 || at.near(c * s, r * s).far < 5) used[id(c, r)] = 1
  const way = [[1, 0], [1, 1], [0, 1], [-1, 1], [-1, 0], [-1, -1], [0, -1], [1, -1]]
  const lead = (c: number, r: number, d: number, most: number, hue: string, wide: number) => {
    const line: [number, number][] = [[c, r]]
    for (let i = 0; i < most; i++) {
      const tries = [d, random() < 0.5 ? d + 1 : d - 1, d + 1, d - 1].map((q) => (q + 8) % 8), next = (i % 7 === 6 ? tries.slice(1) : tries).find((q) => { const [dx, dy] = way[q]; return open(c + dx, r + dy) && (!dx || !dy || !(used[id(c + dx, r)] && used[id(c, r + dy)])) })
      if (next === undefined) break
      if (next !== d && i > 2) d = next
      c += way[next][0]; r += way[next][1]; used[id(c, r)] = 1; line.push([c, r])
    }
    if (line.length < 4) return
    x.strokeStyle = hue; x.lineWidth = wide; x.lineJoin = x.lineCap = "round"; x.beginPath(); for (const [lx, ly] of line) x.lineTo(lx * s, ly * s); x.stroke()
    const [ex, ey] = line[line.length - 1]
    x.fillStyle = "#caa24c"; x.beginPath(); x.arc(ex * s, ey * s, 4.6, 0, 7); x.fill(); x.fillStyle = "#06130f"; x.beginPath(); x.arc(ex * s, ey * s, 2, 0, 7); x.fill()
  }
  for (const b of cards) {
    const pins: [number, number, number][] = []
    for (let px = Math.ceil(b.x / s) + 1; px * s < b.x + b.w - s; px += 2) pins.push([px, Math.floor(b.y / s) - 1, 6], [px, Math.ceil((b.y + b.h) / s) + 1, 2])
    for (let py = Math.ceil(b.y / s) + 1; py * s < b.y + b.h - s; py += 2) pins.push([Math.floor(b.x / s) - 1, py, 4], [Math.ceil((b.x + b.w) / s) + 1, py, 0])
    for (const [c, r, d] of pins) { if (c < 1 || r < 1 || c >= cols || r >= rows || at.away(c * s, r * s) < 24) continue; x.fillStyle = "#caa24c"; const flat = d % 4 === 0; x.fillRect(c * s - (flat ? 14 : 3), r * s - (flat ? 3 : 14), flat ? 28 : 6, flat ? 6 : 28); lead(c, r, d, 14 + Math.floor(random() * 50), tint(random() < 0.16 && b.hue ? b.hue : "#2f8f6a", 0.85), 2.4) }
  }
  for (let i = 0; i < (w * h) / 2600; i++) lead(Math.floor(random() * cols), Math.floor(random() * rows), Math.floor(random() * 4) * 2, 8 + Math.floor(random() * 34), `rgb(38 120 90 / ${0.35 + random() * 0.3})`, random() < 0.12 ? 5 : 1.8)
}
/** A sheet of squared paper with somebody's curves on it. */
export const graph: Ground = (x, at) => {
  const { w, h, random } = at
  x.fillStyle = "#fbfaf4"; x.fillRect(0, 0, w, h)
  x.fillStyle = "rgb(86 152 170 / 0.16)"; for (let r = 0; r * 250 < h; r++) for (let c = r % 2; c * 250 < w; c += 2) x.fillRect(c * 250, r * 250, 250, 250)
  for (const [step, a, wide] of [[10, 0.2, 0.6], [50, 0.42, 0.9], [250, 0.65, 1.4]]) { if (step * at.scale < 3) continue; x.strokeStyle = `rgb(86 152 170 / ${a})`; x.lineWidth = wide; x.beginPath(); for (let px = step; px < w; px += step) { x.moveTo(px, 0); x.lineTo(px, h) } for (let py = step; py < h; py += step) { x.moveTo(0, py); x.lineTo(w, py) } x.stroke() }
  for (let y = 0; y < h; y += 900) {
    const zero = y + 450 + Math.round(random() * 4) * 50
    x.strokeStyle = "rgb(40 50 60 / 0.75)"; x.lineWidth = 1.8; x.beginPath(); x.moveTo(0, zero); x.lineTo(w, zero); x.stroke()
    for (const [hue, i] of [["#d1495b", 0], ["#2e6fb7", 1], ["#e08e1b", 2], ["#3b8f5a", 3]] as const) {
      const high = 130 + random() * 260, f = 0.004 + random() * 0.011, p = random() * 7, falls = random() * 0.0016, kind = i % 3
      const of = (px: number) => zero - (kind === 0 ? high * Math.exp(-px * falls) * Math.sin(px * f + p) : kind === 1 ? high * 1.2 * Math.exp(-(((px - w * (0.3 + p / 14)) / 190) ** 2)) : high * (Math.tanh((px - w * 0.55) / 260) * 0.7 + 0.12 * Math.sin(px * f * 2)))
      x.strokeStyle = hue; x.lineWidth = 3.4; x.lineJoin = "round"; x.beginPath(); for (let px = 0; px <= w; px += 4) x.lineTo(px, of(px) + (random() - 0.5) * 0.7); x.stroke()
      x.fillStyle = `${hue}2b`; x.lineTo(w, zero); x.lineTo(0, zero); x.fill()
      if (i < 2) for (let px = 25; px < w; px += 50) { const py = of(px) + (random() - 0.5) * 26; x.fillStyle = "#fbfaf4"; x.beginPath(); x.arc(px, py, 4.4, 0, 7); x.fill(); x.lineWidth = 1.7; x.stroke() }
    }
  }
  veil(x, at, "#fbfaf4", 0.94)
}
/** Large facets at dusk. */
export const facets: Ground = (x, at) => {
  const { w, h, random } = at, n = noise(random), s = 112, cols = Math.ceil(w / s) + 3, rows = Math.ceil(h / s) + 3, colour = ramp(["#17122c", "#2c1c48", "#54285a", "#86385a", "#a84a4c"]), at_: [number, number][] = []
  x.fillStyle = "#1b1530"; x.fillRect(0, 0, w, h)
  for (let r = 0; r < rows; r++) for (let c = 0; c < cols; c++) at_.push([(c - 1 + (r % 2) / 2) * s + (random() - 0.5) * s * 0.7, (r - 1) * s + (random() - 0.5) * s * 0.7])
  const facet = (a: [number, number], b: [number, number], d: [number, number]) => {
    const mx = (a[0] + b[0] + d[0]) / 3, my = (a[1] + b[1] + d[1]) / 3, k = loud(at, mx, my, 260), v = mix(0.12, 0.1 + 0.62 * (mx / w) * 0.6 + 0.5 * (my / Math.max(h, 1)) * 0.6 + 0.3 * n(mx / 330, my / 330), k), lit = (random() - 0.4) * mix(5, 34, k), c = colour(v)
    x.beginPath(); x.moveTo(...a); x.lineTo(...b); x.lineTo(...d); x.closePath(); x.fillStyle = x.strokeStyle = css(c.map((q) => Math.min(255, Math.max(0, q + lit)))); x.lineWidth = 0.8; x.fill(); x.stroke()
  }
  for (let r = 0; r + 1 < rows; r++) for (let c = 0; c + 1 < cols; c++) { const a = at_[r * cols + c], b = at_[r * cols + c + 1], d = at_[(r + 1) * cols + c], e = at_[(r + 1) * cols + c + 1]; if (r % 2) { facet(a, b, e); facet(a, e, d) } else { facet(a, b, d); facet(b, e, d) } }
}
