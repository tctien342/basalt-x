// Grounds from our own mark: square blocks of stone, and one white core that heats what is around it.
import { MARK_TONES } from "@/lib/mark"
import type { At, Ground } from "../ground"
import { css, glow, loud, mix, noise, ramp, smooth } from "./tools"

const { corners, middle } = MARK_TONES.dark
const heat = ramp(["#231e1b", "#4a1d17", "#8f2a22", corners[2], corners[3], corners[1], corners[0]]), NIGHT = [17, 14, 13]
const near = (a: readonly number[], b: readonly number[], k: number) => [mix(a[0], b[0], k), mix(a[1], b[1], k), mix(a[2], b[2], k)]
/** Where there is most room for what should be seen, a little rather at the right. */
function room(at: At): { x: number; y: number } {
  let best = { x: at.w * 0.84, y: at.h * 0.42, v: -Infinity }
  for (let i = 0; i < 320; i++) {
    const x = at.w * (0.05 + 0.9 * at.random()), y = at.h * (0.08 + 0.84 * at.random()), v = Math.min(at.away(x, y), at.near(x, y).far + 60, 330) + 0.9 * Math.min(170, x, at.w - x, y, at.h - y) - 0.14 * Math.abs(y - at.h * 0.42) + 0.03 * x
    if (v > best.v) best = { x, y, v }
  }
  return best
}

/** Columns of basalt with square heads, seen from above; the middle nine are the mark. */
export const causeway: Ground = (x, at) => {
  const { w, h } = at, land = noise(at.random), a = 62, b = 35, top = room(at)
  x.fillStyle = css(NIGHT); x.fillRect(0, 0, w, h)
  const s0 = Math.round(top.y / b), d0 = Math.round(top.x / a), ci = Math.round((s0 + d0) / 2), cj = s0 - ci
  for (let s = -3; s < h / b + 9; s++) for (let d = -1; d <= w / a + 1; d++) {
    if ((s + d) & 1) continue
    const i = (s + d) / 2, j = (s - d) / 2, di = i - ci, dj = j - cj, far = Math.hypot(di, dj), X = d * a, chance = at.random(), mark = Math.abs(di) < 2 && Math.abs(dj) < 2, l = mark ? smooth(20, 120, Math.min(at.away(X, s * b), at.near(X, s * b).far + 60)) : loud(at, X, s * b, 200), up = l * (mark ? 46 - 14 * far : Math.max(0, Math.round((land(i / 3.1, j / 3.1, 2) + 0.75) * 4) * 13 - Math.max(0, 5 - far) * 5)), Y = s * b - up, deep = 70 + up
    const warm = l * Math.exp(-Math.max(0, far - 1) / 3.4), spark = !mark && chance > 0.955 ? l * (0.35 + 0.5 * at.random()) * smooth(26, 4, far) : 0
    const stone = near(NIGHT, heat(0).map((v) => v * (1.05 + 0.42 * chance)), 0.25 + 0.75 * l)
    const lit = mark ? (far === 0 ? 1 : di && dj ? 1 : 0) : 0
    const head = lit ? near(NIGHT, far === 0 ? [255, 246, 230] : heat([[1, 0.83], [0.67, 0.5]][di > 0 ? 1 : 0][dj > 0 ? 1 : 0]), l) : near(near(stone, heat(0.34), warm * 0.55), heat(0.62), spark)
    const side = (dark: number, x1: number) => {
      const g = x.createLinearGradient(0, Y + b, 0, Y + b + deep), from = lit ? head.map((v) => v * dark * 0.8) : stone.map((v) => v * dark), hot = Math.min(1, warm * 0.95 + spark)
      g.addColorStop(0, css(from)); g.addColorStop(0.45, css(near(from, heat(0.3 * hot + 0.1), hot * 0.6))); g.addColorStop(1, css(near(from, heat(0.25 + 0.55 * hot), hot)))
      x.fillStyle = g; x.beginPath(); x.moveTo(X, Y + b); x.lineTo(x1, Y); x.lineTo(x1, Y + deep); x.lineTo(X, Y + b + deep); x.fill()
    }
    const q = 0.955
    side(0.62, X - a * q); side(0.4, X + a * q)
    x.beginPath(); x.moveTo(X, Y - b * q); x.lineTo(X + a * q, Y); x.lineTo(X, Y + b * q); x.lineTo(X - a * q, Y); x.closePath(); x.fillStyle = css(head); x.fill()
    // the edge towards the core catches its light
    x.strokeStyle = css(near(head, lit ? [255, 246, 230] : heat(0.85), lit ? 0.35 : 0.1 + 0.6 * warm), 0.2 + 0.7 * l); x.lineWidth = 1.4
    x.beginPath(); if (dj > 0 || (!dj && di > 0)) { x.moveTo(X - a * q, Y); x.lineTo(X, Y - b * q); x.lineTo(X + a * q, Y) } else { x.moveTo(X - a * q, Y); x.lineTo(X, Y + b * q); x.lineTo(X + a * q, Y) } x.stroke()
  }
  x.globalCompositeOperation = "screen"; const k = Math.min(1, at.away(top.x, top.y) / 200, at.near(top.x, top.y).far / 60)
  glow(x, d0 * a, s0 * b - 40, 420, corners[1], 0.3 * k); glow(x, d0 * a, s0 * b - 40, 130, middle, 0.35 * k); x.globalCompositeOperation = "source-over"
}
