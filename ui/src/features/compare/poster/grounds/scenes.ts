// Skies and land.
import type { Ground } from "../ground"
import { clear, contours, css, glow, loud, mix, noise, ramp, raster, smooth, tint, veil, wash } from "./tools"

/** Curtains of light over a dark ridge. */
export const aurora: Ground = (x, at) => {
  const { w, h, random } = at, n = noise(random), floor = Math.min(h, w * 1.1)
  wash(x, at, ["#040811", "#07111f", "#081a24", "#050b12"])
  for (let i = 0; i < (w * h) / 5200; i++) { const px = random() * w, py = random() * h, r = 0.4 + random() ** 4 * 1.5; x.fillStyle = `rgb(225 235 255 / ${(0.15 + random() * 0.6) * mix(0.25, 1, loud(at, px, py))})`; x.beginPath(); x.arc(px, py, r, 0, 7); x.fill() }
  x.globalCompositeOperation = "lighter"
  const step = Math.max(3, 1 / at.scale)
  for (let sky = 0; sky < h; sky += floor * 0.85) for (const [low, high, foot, top, a] of [[0.46, 0.4, "#2fe39a", "#3a7bd8", 0.17], [0.66, 0.5, "#38e0b8", "#8a4fd6", 0.2], [0.86, 0.38, "#6fe87a", "#2f9ad0", 0.13]] as const) {
    const own = random() * 90
    for (let px = 0; px < w; px += step) {
      const y = sky + floor * (low + 0.13 * n(px / 420 + own, own) + 0.03 * n(px / 90, own + 4)), tall = floor * high * (0.55 + 0.6 * Math.abs(n(px / 60 + own, 7 + own, 2))), lit = a * smooth(-0.55, 0.5, n(px / 230, own + 30)) * mix(0.16, 1, loud(at, px, y - tall * 0.4, 190))
      if (lit < 0.004) continue
      const g = x.createLinearGradient(0, y - tall, 0, y + 26)
      g.addColorStop(0, tint(top, 0)); g.addColorStop(0.55, tint(top, lit * 0.7)); g.addColorStop(0.9, tint(foot, lit * 1.5)); g.addColorStop(1, tint(foot, 0))
      x.fillStyle = g; x.fillRect(px, y - tall, step + 0.4, tall + 26)
    }
  }
  x.globalCompositeOperation = "source-over"
  for (const [low, fill] of [[0.9, "#06101a"], [0.945, "#03070c"]] as const) { x.fillStyle = fill; x.beginPath(); x.moveTo(0, h); for (let px = 0; px <= w; px += 6) x.lineTo(px, h - w * (1 - low) * (0.75 + 0.6 * n(px / 210, low * 50, 4))); x.lineTo(w, h); x.fill() }
}
/** Mountains at night, one behind the other, each a little paler with the haze between them. */
export const ridge: Ground = (x, at) => {
  const { w, h, random } = at, n = noise(random), steps = Math.round(6 + h / 500), colour = ramp(["#33405f", "#25304c", "#182138", "#0e1424", "#070a13"])
  wash(x, at, ["#0b1020", "#141c33", "#26304f", "#3a3f62"])
  for (let i = 0; i < w / 5; i++) { const px = random() * w, py = random() ** 2 * h * 0.5; x.fillStyle = `rgb(255 250 235 / ${(0.1 + random() * 0.5) * mix(0.2, 1, loud(at, px, py))})`; x.beginPath(); x.arc(px, py, 0.5 + random() ** 5 * 1.4, 0, 7); x.fill() }
  const [mx, my] = clear(at, () => [w * (0.04 + random() * 0.92), 40 + random() * Math.min(h * 0.4, 420)], 24), k = loud(at, mx, my, 120)
  glow(x, mx, my, 330, "#c9c4e8", 0.2 * k); x.fillStyle = tint("#ece6da", 0.95 * k); x.beginPath(); x.arc(mx, my, 30, 0, 7); x.fill()
  for (let i = 0; i < steps; i++) {
    const v = i / (steps - 1), base = h * mix(0.3, 0.97, v), high = w * mix(0.12, 0.07, v), c = colour(v), line = (px: number) => base - high * (0.5 + 0.9 * n(px / (330 - v * 120) + i * 13, i * 5.3, 5))
    const g = x.createLinearGradient(0, base - high, 0, base + h * 0.16)
    g.addColorStop(0, css(c)); g.addColorStop(1, css(colour(Math.max(0, v - 0.22))))
    x.fillStyle = g; x.beginPath(); x.moveTo(0, h); for (let px = 0; px <= w; px += 4) x.lineTo(px, line(px)); x.lineTo(w, h); x.fill()
  }
}
/** Sand in low light, all of it pale. */
export const dunes: Ground = (x, at) => {
  const { w, h, random } = at, n = noise(random), steps = Math.round(5 + h / 330), colour = ramp(["#f3dcc2", "#eecbab", "#e6b793", "#dba27d", "#d1946f"])
  wash(x, at, ["#fbf3e6", "#f8e6cf", "#f4d9bb"])
  const [sx, sy] = clear(at, () => [w * (0.04 + random() * 0.92), 30 + random() * Math.min(h * 0.3, 330)], 30); glow(x, sx, sy, 380, "#fff6e0", 0.95); x.fillStyle = "#fffaf0"; x.beginPath(); x.arc(sx, sy, 46, 0, 7); x.fill()
  for (let i = 0; i < steps; i++) {
    const v = i / (steps - 1), base = h * mix(0.3, 0.98, v), high = 70 + v * 60, own = random() * 80, c = colour(v), line = (px: number) => base - high * (0.4 + 1.15 * n(px / 640 + own, i * 3.1) + 0.2 * n(px / 210 + own, i))
    x.save(); x.beginPath(); x.moveTo(0, h); for (let px = 0; px <= w; px += 6) x.lineTo(px, line(px)); x.lineTo(w, h); x.closePath()
    const g = x.createLinearGradient(0, base - high, 0, base + 190); g.addColorStop(0, css(c.map((q) => Math.min(255, q + 13)))); g.addColorStop(1, css(c))
    x.fillStyle = g; x.fill(); x.clip()
    // the ripples of the wind, along the back of each one
    x.lineWidth = 1.1
    for (let k = 1; k < 9; k++) { x.beginPath(); for (let px = 0; px <= w; px += 8) x.lineTo(px, line(px) + k * (7 + k * 1.7) + 5 * n(px / 90, k + own)); x.strokeStyle = `rgb(120 66 36 / ${0.16 * (1 - k / 9)})`; x.stroke() }
    x.restore()
  }
  veil(x, at, "#f7e6d0", 0.6, [at.title])
}
/** A map: heights in tints and lines. */
export const contour: Ground = (x, at) => {
  const { w, h, random } = at, n = noise(random), field = (px: number, py: number) => 0.5 + 0.62 * n(px / 430, py / 430, 4), colour = ramp(["#b9d2cc", "#cfdccb", "#e6e6cf", "#f0e6cc", "#ead5b3", "#dfc19b"]), many = 22
  raster(x, at, 260_000, (px, py) => colour(Math.floor(field(px, py) * many) / many))
  const levels = Array.from({ length: many - 1 }, (_, i) => (i + 1) / many)
  contours(field, w, h, Math.max(7, 1.2 / at.scale), levels).forEach((p, i) => { x.strokeStyle = i % 5 === 2 ? "rgb(112 74 40 / 0.7)" : "rgb(128 88 52 / 0.38)"; x.lineWidth = i % 5 === 2 ? 1.6 : 0.8; x.stroke(p) })
  // a path to somewhere, and survey marks
  x.strokeStyle = "#b5452c"; x.lineWidth = 2.6; x.setLineDash([10, 7]); x.beginPath(); const from = random() * h * 0.5 + h * 0.3; for (let px = -10; px <= w + 10; px += 10) x.lineTo(px, from + 150 * n(px / 380, 90) + 24 * n(px / 80, 91)); x.stroke(); x.setLineDash([])
  x.strokeStyle = "rgb(60 60 60 / 0.55)"; x.lineWidth = 1.2
  for (let i = 0; i < (w * h) / 90_000; i++) { const px = random() * w, py = random() * h; x.beginPath(); x.moveTo(px - 6, py + 5); x.lineTo(px, py - 6); x.lineTo(px + 6, py + 5); x.closePath(); x.stroke() }
  veil(x, at, "#ece7d2", 0.93)
}
/** A chart of the sky. */
export const stars: Ground = (x, at) => {
  const { w, h, random } = at, n = noise(random), cx = w * 0.68, cy = Math.min(h * 0.5, 700), r = Math.hypot(w, h)
  wash(x, at, ["#0a1430", "#0c1a3d", "#0a1230"], "corner")
  raster(x, at, 60_000, (px, py) => { const band = Math.exp(-((((px - cx) * 0.6 + (py - cy)) / 190) ** 2)) * (0.5 + 0.7 * n(px / 150, py / 150, 4)); return [10 + band * 34, 19 + band * 40, 48 + band * 52] })
  x.strokeStyle = "rgb(214 200 160 / 0.26)"; x.lineWidth = 0.9
  for (let k = 1; k * 118 < r; k++) { x.beginPath(); x.arc(cx, cy, k * 118, 0, 7); x.stroke() }
  for (let k = 0; k < 24; k++) { const a = (k / 24) * Math.PI * 2; x.beginPath(); x.moveTo(cx + Math.cos(a) * 118, cy + Math.sin(a) * 118); x.lineTo(cx + Math.cos(a) * r, cy + Math.sin(a) * r); x.stroke() }
  x.beginPath(); for (let k = 0; k < 360; k += 2) { const a = (k / 180) * Math.PI, l = k % 10 ? 5 : 11; for (const q of [354, 708]) { x.moveTo(cx + Math.cos(a) * q, cy + Math.sin(a) * q); x.lineTo(cx + Math.cos(a) * (q + l), cy + Math.sin(a) * (q + l)) } } x.stroke()
  for (let i = 0; i < (w * h) / 1500; i++) { const px = random() * w, py = random() * h; x.fillStyle = `rgb(240 236 220 / ${0.15 + random() * 0.5})`; x.beginPath(); x.arc(px, py, 0.4 + random() ** 5 * 1.4, 0, 7); x.fill() }
  // figures of a few bright ones each
  for (let i = 0; i < (w * h) / 52_000; i++) {
    let px = random() * w, py = random() * h, a = random() * 7
    const all = Array.from({ length: 4 + Math.floor(random() * 4) }, () => { const was: [number, number] = [px, py]; a += (random() - 0.5) * 2.1; const l = 34 + random() * 58; px += Math.cos(a) * l; py += Math.sin(a) * l; return was })
    x.strokeStyle = "rgb(232 214 160 / 0.5)"; x.lineWidth = 1; x.beginPath(); all.forEach((p) => x.lineTo(...p)); x.stroke()
    for (const p of all) { const s = 1.8 + random() * 2.4; x.fillStyle = "#0a1430"; x.beginPath(); x.arc(...p, s + 3, 0, 7); x.fill(); x.fillStyle = "#f3e6bd"; x.beginPath(); x.arc(...p, s, 0, 7); x.fill() }
  }
  veil(x, at, "#0a1430", 0.92)
}
