// The console's own three: basalt columns seen from above.
import { away, dice, inset, stones, trace, type Stone } from "../stone"
import type { At, Ctx, Ground } from "../ground"
import { tint, veil } from "./tools"

const quiet = (at: At, s: Stone) => at.away(...s.at) < 44
/** Dark stone, and light that comes up through the cracks from under each output. */
export const ember: Ground = (x, at) => {
  const { w, h, cards, seed } = at
  x.fillStyle = "#0b0807"
  x.fillRect(0, 0, w, h)
  // the light below: it is seen only where the columns leave a crack
  const field = stones(w, h, 82, seed), roll = dice(seed ^ 77), nearest = field.map((s) => at.near(...s.at).card)
  x.globalCompositeOperation = "lighten"
  const pools = dice(seed ^ 9)
  for (let i = 0; i < 4; i++) { const px = pools() * w, py = pools() * h, r = 170 + pools() * 190, g = x.createRadialGradient(px, py, 0, px, py, r); g.addColorStop(0, "#8a3a14"); g.addColorStop(1, "#8a3a1400"); x.fillStyle = g; x.fillRect(px - r, py - r, 2 * r, 2 * r) }
  cards.forEach((s, i) => {
    const hue = s.hue || "#ff7a35"
    // each light has its own stones, and two meet in a crack: mixed, blue and orange would be violet
    x.save(); x.beginPath()
    field.forEach((t, n) => { if (nearest[n] === i) t.edge.forEach((q, k) => (k ? x.lineTo(...q) : x.moveTo(...q))) })
    x.clip()
    for (const [far, a] of [[190, 0.3], [90, 0.6], [30, 1]] as const) { x.save(); x.filter = `blur(${far * 0.55 * at.scale}px)`; x.fillStyle = tint(hue, a); x.fillRect(s.x - far * 0.4, s.y - far * 0.4, s.w + far * 0.8, s.h + far * 0.8); x.restore() }
    x.restore()
  })
  x.globalCompositeOperation = "source-over"
  field.forEach((s, n) => {
    const top = inset(s.edge, 1.1 + (1 - s.high) * 2.4 + s.luck * 1.1), near = Math.min(...cards.map((q) => away(s.at, q))), v = 17 + s.high * 17 + s.luck * 5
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
    if (near < 150) { trace(x, top, 5); x.strokeStyle = tint(cards[nearest[n]].hue || "#ff7a35", 0.34 * (1 - near / 150)); x.lineWidth = 5; x.stroke() }
    x.restore()
  })
  veil(x, at, "#15100e", 0.72, at.foot)
}
/** A print: pale stone, joints in ink, and beside each output some columns in its colour, set a hair beside their lines as a second plate would be. */
export const stone: Ground = (x, at) => {
  const { w, h, cards } = at, field = stones(w, h, 82, at.seed)
  x.fillStyle = "#f1ece3"
  x.fillRect(0, 0, w, h)
  for (const s of field) { trace(x, s.edge); x.fillStyle = quiet(at, s) ? "#f1ece3" : ["#f4f0e8", "#efe9df", "#e9e2d6", "#e2dace"][Math.min(3, Math.floor((1 - s.high) * 4))]; x.fill() }
  for (const s of field) {
    const { far, card } = at.near(...s.at)
    if (far > 66 || quiet(at, s) || s.luck > 0.42 - far / 260) continue
    x.save(); x.translate(3, 2.5); trace(x, inset(s.edge, 1)); x.fillStyle = tint(cards[card].hue || "#c4501f", 0.86); x.fill(); x.restore()
  }
  for (const s of field) {
    // the low ones lie in shade, drawn with the pen
    if (s.high < 0.34 && !quiet(at, s)) {
      x.save(); trace(x, inset(s.edge, 4)); x.clip(); x.strokeStyle = "rgb(30 26 23 / 0.42)"; x.lineWidth = 0.7
      for (let k = -60; k < 60; k += 4.6) { x.beginPath(); x.moveTo(s.at[0] + k - 50, s.at[1] + 60); x.lineTo(s.at[0] + k + 50, s.at[1] - 60); x.stroke() }
      x.restore()
    }
    trace(x, inset(s.edge, 0.4)); x.strokeStyle = `rgb(30 26 23 / ${quiet(at, s) ? 0.07 : 0.62})`; x.lineWidth = 0.6 + (1 - s.high) * 1.3; x.stroke()
  }
}
/** The same field as its builder would draw it: each column with its height in contour lines. */
export const blueprint: Ground = (x: Ctx, at) => {
  x.fillStyle = "#0b1c2d"
  x.fillRect(0, 0, at.w, at.h)
  for (const s of stones(at.w, at.h, 82, at.seed, 0.4)) {
    const calm = quiet(at, s) ? 0.3 : 1, rings = Math.round(s.high * 5)
    for (let k = 0; k <= rings; k++) { const e = inset(s.edge, 1.5 + k * 6.2); if (e.length < 3) break; trace(x, e); x.strokeStyle = `rgb(150 192 222 / ${(k ? 0.17 : 0.4) * calm})`; x.lineWidth = k ? 0.7 : 1; x.stroke() }
    if (calm === 1 && s.luck < 0.12) { x.strokeStyle = "rgb(150 192 222 / 0.55)"; x.lineWidth = 0.8; x.beginPath(); x.moveTo(s.at[0] - 5, s.at[1]); x.lineTo(s.at[0] + 5, s.at[1]); x.moveTo(s.at[0], s.at[1] - 5); x.lineTo(s.at[0], s.at[1] + 5); x.stroke() }
  }
}
