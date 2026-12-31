// Paper, stone, wood, cloth and prints.
import type { Ground } from "../ground"
import { css, loud, mix, noise, ramp, raster, smooth, tint, veil, wash } from "./tools"

/** A sheet that was folded and opened again. */
export const paper: Ground = (x, at) => {
  const { w, h, random } = at, n = noise(random), cols = Math.max(4, Math.round(w / 210)), rows = Math.max(3, Math.round(h / 170)), cw = w / cols, ch = h / rows
  wash(x, at, ["#f5f1ea", "#efeae1"], "corner")
  for (let r = 0; r < rows; r++) for (let c = 0; c < cols; c++) {
    const X = c * cw, Y = r * ch, up = (r + c) % 2 ? 1 : -1, k = 0.08 + random() * 0.06
    for (const [x0, y0, x1, y1, s] of [[X, Y, X + cw * 0.9, Y, up], [X, Y, X, Y + ch * 0.9, (c % 2 ? 1 : -1) * 0.8]]) { const g = x.createLinearGradient(x0, y0, x1, y1), ink = s > 0 ? "255 255 255" : "88 70 52"; g.addColorStop(0, `rgb(${ink} / ${s > 0 ? k * 8 : k * 1.5})`); g.addColorStop(1, `rgb(${ink} / 0)`); x.fillStyle = g; x.fillRect(X, Y, cw + 0.5, ch + 0.5) }
  }
  const crease = (x0: number, y0: number, x1: number, y1: number) => { for (const [by, ink, wide] of [[1.4, "rgb(255 255 255 / 0.95)", 1.8], [0, "rgb(104 84 62 / 0.34)", 1.1]] as const) { x.strokeStyle = ink; x.lineWidth = wide; x.beginPath(); for (let i = 0; i <= 60; i++) { const k = i / 60; x.lineTo(mix(x0, x1, k) + by + 1.1 * n(k * 9, y0 + by), mix(y0, y1, k) + by + 1.1 * n(k * 9, x0 + 50)) } x.stroke() } }
  for (let c = 1; c < cols; c++) crease(c * cw, 0, c * cw, h)
  for (let r = 1; r < rows; r++) crease(0, r * ch, w, r * ch)
  if (at.scale > 0.5) for (let i = 0; i < (w * h) / 420; i++) { const px = random() * w, py = random() * h, a = random() * 7, l = 2 + random() * 7; x.strokeStyle = random() < 0.5 ? "rgb(110 92 70 / 0.13)" : "rgb(255 255 255 / 0.6)"; x.lineWidth = 0.6; x.beginPath(); x.moveTo(px, py); x.lineTo(px + Math.cos(a) * l, py + Math.sin(a) * l); x.stroke() }
}
/** Pale stone with veins, some of them gold. */
export const marble: Ground = (x, at) => {
  const { w, h, random } = at, n = noise(random), base = ramp(["#fbfaf8", "#f0eeeb", "#d8d6d4", "#a3a3a6", "#6f7077"])
  raster(x, at, 330_000, (px, py) => {
    const u = px / 520, v = py / 520, wx = n(u * 1.4, v * 1.4, 4), wy = n(u * 1.4 + 40, v * 1.4 + 7, 4), vein = 1 - Math.abs(n(u + wx * 0.9, v * 1.3 + wy * 0.9 + u * 0.7, 2)) * 7, fine = 1 - Math.abs(n(u * 2.3 + wy, v * 2.3 + wx + u)) * 16
    return base(0.13 * (wx + 1) * 0.5 + (0.75 * smooth(0, 1, vein) ** 2.2 * smooth(-0.35, 0.4, wy) + 0.25 * smooth(0, 1, fine)) * mix(0.18, 1, loud(at, px, py, 150)))
  })
  x.lineCap = "round"
  for (let i = 0; i < 2 + (w * h) / 600_000; i++) {
    let px = random() * w, py = -10, a = 0.9 + random() * 1.2
    while (py < h + 20 && px > -40 && px < w + 40) { const nx = px + Math.cos(a) * 7, ny = py + Math.sin(a) * 7, k = loud(at, px, py), wide = 0.5 + 2.6 * Math.max(0, n(px / 80, py / 80 + i)); x.strokeStyle = `rgb(${190 + random() * 30} ${146 + random() * 24} 74 / ${0.85 * k})`; x.lineWidth = wide; x.beginPath(); x.moveTo(px, py); x.lineTo(nx, ny); x.stroke(); px = nx; py = ny; a = Math.max(0.25, Math.min(2.9, a + n(px / 60, py / 60 + i * 9) * 0.5)) }
  }
}
/** Chips of stone set in plaster and ground flat. */
export const terrazzo: Ground = (x, at) => {
  const { w, h, random } = at, hues = ["#c9583f", "#2f4a5a", "#e2a857", "#8fa79b", "#ffffff", "#c8b8a4", "#d98b73"], cell = 34, taken = new Map<string, [number, number, number][]>()
  x.fillStyle = "#ede5d9"; x.fillRect(0, 0, w, h)
  for (const [many, least, most] of [[w * h / 5200, 17, 34], [w * h / 1500, 8, 16], [w * h / 420, 2, 5]]) for (let i = 0; i < many; i++) {
    const px = random() * w, py = random() * h, r = least + random() * (most - least), k = at.away(px, py)
    if (k < r + 10 || (k < 90 && r > 8)) continue
    const c = Math.floor(px / cell), q = Math.floor(py / cell); let free = true
    for (let a = c - 2; a <= c + 2 && free; a++) for (let b = q - 2; b <= q + 2 && free; b++) for (const [ox, oy, or] of taken.get(`${a} ${b}`) ?? []) if (Math.hypot(ox - px, oy - py) < or + r + 1.5) { free = false; break }
    if (!free) continue
    const key = `${c} ${q}`; taken.set(key, [...(taken.get(key) ?? []), [px, py, r]])
    const corners = 4 + Math.floor(random() * 4), turn = random() * 7, flat = 0.55 + random() * 0.45
    x.beginPath(); for (let a = 0; a < corners; a++) { const t = turn + ((a + (random() - 0.5) * 0.6) / corners) * Math.PI * 2, l = r * (0.72 + random() * 0.28); x.lineTo(px + Math.cos(t) * l, py + Math.sin(t) * l * flat) } x.closePath()
    x.fillStyle = hues[Math.floor(random() * hues.length)]; x.fill()
  }
}
/** A sawn trunk. */
export const rings: Ground = (x, at) => {
  const { w, h, random } = at, n = noise(random), cx = w * (0.72 + random() * 0.2), cy = Math.min(h, 1100) * (0.3 + random() * 0.4), far = Math.hypot(w, h), tone = ramp(["#c08a55", "#d5a873", "#e3bf8e", "#ecd0a5"])
  x.fillStyle = "#e6c698"; x.fillRect(0, 0, w, h)
  const ring = (r: number) => { x.beginPath(); for (let i = 0; i <= 220; i++) { const a = (i / 220) * Math.PI * 2, q = r * (1 + 0.1 * n(Math.cos(a) * 1.3 + 5, Math.sin(a) * 1.3 + 5, 3)) + 3.5 * n(Math.cos(a) * 6 + r / 40, Math.sin(a) * 6 + 20); x.lineTo(cx + Math.cos(a) * q * 1.12, cy + Math.sin(a) * q) } x.closePath() }
  const all: number[] = []; for (let r = 5; r < far * 1.15; r += 5 + random() * 11 + 6 * Math.abs(n(r / 90, 3))) all.push(r)
  for (const r of all.toReversed()) { ring(r); x.fillStyle = css(tone(0.3 + 0.7 * smooth(20, 700, r) + 0.18 * n(r / 24, 60))); x.fill(); x.strokeStyle = `rgb(110 64 28 / ${0.2 + random() * 0.42})`; x.lineWidth = 0.7 + random() * 1.9; x.stroke() }
  // where it dried it split
  x.fillStyle = "rgb(70 38 16 / 0.6)"
  for (let i = 0; i < 6; i++) { const a = random() * 7, l = 90 + random() * 330; x.beginPath(); x.moveTo(cx, cy); for (let k = 0; k <= 20; k++) x.lineTo(cx + Math.cos(a) * l * (k / 20) + 4 * n(k / 3, i), cy + Math.sin(a) * l * (k / 20) + 4 * n(k / 3, i + 9)); for (let k = 20; k >= 0; k--) x.lineTo(cx + Math.cos(a + 0.018 * (1 - k / 20)) * l * (k / 20) + 4 * n(k / 3, i), cy + Math.sin(a + 0.018 * (1 - k / 20)) * l * (k / 20) + 4 * n(k / 3, i + 9)); x.fill() }
  veil(x, at, "#e8cb9f", 0.8)
}
/** Blue twill with a seam of orange thread. */
export const denim: Ground = (x, at) => {
  const { w, h, random } = at, n = noise(random)
  raster(x, at, 90_000, (px, py) => { const v = 0.5 + 0.35 * n(px / 300, py / 210, 3) + 0.12 * n(px / 14, py / 260); return [mix(20, 40, v), mix(32, 60, v), mix(62, 104, v)] })
  if (at.scale > 0.5) {
    x.lineWidth = 1.5
    for (let d = -h; d < w; d += 4.2) { x.strokeStyle = `rgb(178 200 236 / ${0.05 + random() * 0.12})`; x.setLineDash([3 + random() * 3, 1.6 + random() * 2]); x.lineDashOffset = random() * 9; x.beginPath(); x.moveTo(d, h); x.lineTo(d + h, 0); x.stroke() }
    x.setLineDash([])
    for (let i = 0; i < (w * h) / 260; i++) { x.fillStyle = random() < 0.5 ? "rgb(225 235 250 / 0.12)" : "rgb(6 10 24 / 0.25)"; x.fillRect(random() * w, random() * h, 1 + random() * 5, 0.9) }
  } else wash(x, at, ["#ffffff0a", "#00000014"], "corner")
  // the seam: a fold with two rows of stitches along the edge
  for (const by of [15, 26]) {
    x.setLineDash([12, 6]); x.lineCap = "round"
    x.strokeStyle = "rgb(5 9 20 / 0.55)"; x.lineWidth = 4; x.strokeRect(by + 1, by + 2, w - 2 * by, h - 2 * by)
    x.strokeStyle = "#e2944a"; x.lineWidth = 2.8; x.strokeRect(by, by, w - 2 * by, h - 2 * by)
  }
  x.setLineDash([]); x.strokeStyle = "rgb(5 9 20 / 0.4)"; x.lineWidth = 2; x.strokeRect(36, 36, w - 72, h - 72)
}
/** Waves as they are printed on cloth, row before row. */
export const waves: Ground = (x, at) => {
  const { w, h, random } = at, n = noise(random), r = 46
  x.fillStyle = "#12254a"; x.fillRect(0, 0, w, h)
  for (let row = 0; row * r * 0.5 < h + 2 * r; row++) for (let c = -1; c < w / (2 * r) + 1; c++) {
    const px = c * 2 * r + (row % 2 ? r : 0), py = row * r * 0.5, k = loud(at, px, py, 150), v = n(px / 330, py / 330, 2)
    x.fillStyle = css([mix(18, 30, k * (v + 0.6)), mix(37, 66, k * (v + 0.6)), mix(74, 116, k * (v + 0.6))]); x.beginPath(); x.arc(px, py, r, 0, 7); x.fill()
    x.strokeStyle = v > 0.3 && k > 0.6 ? "#e8b765" : "#ece3cd"
    x.globalAlpha = mix(0.07, 0.42 + 0.4 * Math.max(0, v), k)
    for (const [q, wide] of [[r - 1.5, 2.6], [r * 0.74, 2], [r * 0.5, 1.8], [r * 0.26, 1.6]]) { x.lineWidth = wide; x.beginPath(); x.arc(px, py, q, 0, 7); x.stroke() }
    x.globalAlpha = 1
  }
}
/** Plain forms in a grid, few colours. */
export const forms: Ground = (x, at) => {
  const { w, h, random } = at, s = w / Math.round(w / 134), hues = ["#d8432e", "#1f4e8c", "#f0b429", "#1d1d1b", "#e9dcc3"]
  x.fillStyle = "#f3ead8"; x.fillRect(0, 0, w, h)
  for (let r = 0; r * s < h; r++) for (let c = 0; c * s < w - 1; c++) {
    const X = c * s, Y = r * s, clear = [at.title, ...at.foot].every((b) => X > b.x + b.w + 12 || Y > b.y + b.h + 12 || X + s < b.x - 12 || Y + s < b.y - 12), a = Math.floor(random() * 5), b = (a + 1 + Math.floor(random() * 4)) % 5, kind = Math.floor(random() * 8), turn = Math.floor(random() * 4), skip = random() < 0.16
    if (!clear || skip) continue
    x.save(); x.translate(X + s / 2, Y + s / 2); x.rotate((turn * Math.PI) / 2); x.translate(-s / 2, -s / 2); x.beginPath(); x.rect(-0.3, -0.3, s + 0.6, s + 0.6); x.clip()
    x.fillStyle = a === 3 ? "#e9dcc3" : tint(hues[a], a === 4 ? 1 : 0.94); if (kind !== 7) x.fillRect(-1, -1, s + 2, s + 2)
    x.fillStyle = hues[b]; x.beginPath()
    if (kind === 0) { x.moveTo(0, 0); x.arc(0, 0, s, 0, Math.PI / 2) } else if (kind === 1) x.arc(s / 2, s / 2, s * 0.34, 0, 7); else if (kind === 2) { x.arc(s / 2, 0, s / 2, 0, Math.PI); x.rect(0, s * 0.72, s, s * 0.28) } else if (kind === 3) { x.moveTo(0, 0); x.lineTo(s, 0); x.lineTo(0, s) }
    else if (kind === 4) for (let i = 0; i < 4; i++) x.rect(0, (i * s) / 4, s, s / 8); else if (kind === 5) { x.arc(0, s / 2, s / 2, -Math.PI / 2, Math.PI / 2); x.moveTo(s, 0); x.arc(s, s / 2, s / 2, -Math.PI / 2, Math.PI / 2, true) } else if (kind === 6) { for (const q of [0.95, 0.62, 0.3]) { x.fillStyle = q === 0.62 ? "#f3ead8" : hues[b]; x.beginPath(); x.moveTo(0, 0); x.arc(0, 0, s * q, 0, Math.PI / 2); x.fill() } x.beginPath() } else for (let i = 0; i < 9; i++) { const px = ((i % 3) + 0.5) * (s / 3), py = (Math.floor(i / 3) + 0.5) * (s / 3); x.moveTo(px + s * 0.07, py); x.arc(px, py, s * 0.07, 0, 7) }
    x.fill(); x.restore()
  }
}
/** Dots of one ink, large where it is dark. */
export const dots: Ground = (x, at) => {
  const { w, h, random } = at, n = noise(random), s = 15, a = Math.PI / 7, cos = Math.cos(a), sin = Math.sin(a), r = Math.hypot(w, h)
  wash(x, at, ["#fff3e4", "#ffe6d6"], "corner")
  for (const [hue, dx, dy, own] of [["#ffc24d", 5, 4, 40], ["#ff6d4d", 0, 0, 0]] as const) {
    x.fillStyle = hue; x.beginPath()
    for (let i = -r; i < r; i += s) for (let j = -r; j < r; j += s) {
      const px = i * cos - j * sin + dx, py = i * sin + j * cos + dy
      if (px < -s || py < -s || px > w + s || py > h + s) continue
      const v = 0.3 + 0.78 * n(px / 420 + own, py / 420 + own, 2) + 0.28 * (px / w - 0.5) + 0.2 * Math.sin(py / 260 + own), q = s * 0.66 * Math.sqrt(Math.min(1, Math.max(0, v))) * loud(at, px, py, 190)
      if (q > 0.7) { x.moveTo(px + q, py); x.arc(px, py, q, 0, 7) }
    }
    x.fill()
  }
}
/** Strands of colour that follow one current. */
export const flow: Ground = (x, at) => {
  const { w, h, random } = at, n = noise(random), hues = ["#e8b04a", "#d9583d", "#2f9490", "#eadfc8", "#7d4f8f"]
  wash(x, at, ["#110f10", "#171214"], "corner")
  x.lineCap = "round"
  for (let i = 0; i < (w * h) / 480; i++) {
    let px = random() * (w + 100) - 50, py = random() * (h + 100) - 50
    const hue = hues[Math.min(4, Math.max(0, Math.floor((0.5 + 0.75 * n(px / 520, py / 520 + 70) + (random() - 0.5) * 0.22) * 5)))], from = loud(at, px, py, 170)
    if (random() > from * from + 0.02) continue
    x.strokeStyle = tint(hue, (0.25 + random() * 0.6) * mix(0.15, 1, from)); x.lineWidth = 0.7 + random() ** 3 * 4; x.beginPath(); x.moveTo(px, py)
    for (let k = 0; k < 26 + random() * 24; k++) { const a = n(px / 460, py / 460) * Math.PI * 2.4 + 0.5; px += Math.cos(a) * 6; py += Math.sin(a) * 6; if (at.away(px, py) < 22) break; x.lineTo(px, py) }
    x.stroke()
  }
}
