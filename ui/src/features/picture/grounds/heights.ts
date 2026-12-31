// Lines of height at night: a wide quiet land, and one hill that glows like stone from below. It stands on the side that is free of words.
import type { Ground } from "../ground"
import { contours, noise } from "./tools"

const COLD = "#5b6a78", GLOW = ["#7a3a1c", "#a94c1f", "#d2642a", "#ef8a3e", "#f6b45f", "#fbd98f"]
export const heights: Ground = (x, at) => {
  const { w, h } = at, land = noise(at.random)
  x.fillStyle = "#101214"; x.fillRect(0, 0, w, h)
  // the hill stands where there is most room around it
  let top = { x: w * 0.84, y: h * 0.45, far: -1 }
  for (let i = 0; i < 240; i++) { const px = w * (0.06 + 0.88 * at.random()), py = h * (0.1 + 0.8 * at.random()), far = Math.min(at.away(px, py), at.near(px, py).far, 420) - 0.2 * Math.abs(py - h * 0.45); if (far > top.far) top = { x: px, y: py, far } }
  const wide = 330, high = 150, turn = -0.32 + at.random() * 0.3, c = Math.cos(turn), s = Math.sin(turn)
  const hill = (px: number, py: number) => { const a = (px - top.x) * c + (py - top.y) * s, b = (py - top.y) * c - (px - top.x) * s; return Math.exp(-((a / wide) ** 2) - (b / high) ** 2) }
  const field = (px: number, py: number) => land(px / 330, py / 330, 4) * 0.62 + hill(px, py) * 1.75
  const few = at.scale < 0.5, step = few ? 10 : 5, levels = Array.from({ length: few ? 16 : 34 }, (_, i) => -0.6 + (i * 2.5) / (few ? 16 : 34)), lines = contours(field, w, h, step, levels)
  x.lineJoin = "round"
  const paint = (hot: boolean) => levels.forEach((v, i) => {
    const k = (v - 0.62) / 1.2, own = k >= 0
    if (own !== hot) return
    x.strokeStyle = own ? GLOW[Math.min(GLOW.length - 1, Math.floor(k * GLOW.length))] : COLD; x.globalAlpha = own ? 0.95 : 0.2 + 0.32 * Math.max(0, (v + 0.6) / 1.2); x.lineWidth = few ? 2.4 : own ? 1.7 : 1.15; x.stroke(lines[i])
  })
  paint(false); paint(true); x.globalAlpha = 1
  // near words the lines sink into the night
  const cell = 16
  x.fillStyle = "#101214"
  for (let py = 0; py < h; py += cell) for (let px = 0; px < w; px += cell) { const far = at.away(px + cell / 2, py + cell / 2); if (far < 150) { x.globalAlpha = 0.86 * (1 - far / 150) ** 0.7; x.fillRect(px, py, cell, cell) } }
  x.globalAlpha = 1
  return { accent: "#ff8a45" }
}
