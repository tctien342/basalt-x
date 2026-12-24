/**
 * The 3D picture (scene.ts) drawn small and flat on a 2D canvas, for beside a text that is read: the pipe seen from its side, a column a
 * layer, the strands of the slots at work through it, and the plates of the n-gram table under it with the lights of its lookups. No React.
 */
import type { Stream } from "./scene"
import { LAYERS, lookups } from "./training"

const ROWS = 6, PLATES = 26
export interface SketchData { tier: readonly number[]; heat: readonly number[]; streams: readonly Stream[]; asleep: boolean; filled: number }
export interface Cell { tier: number; heat: number }

/** The sampled experts of each layer in ROWS squares: the place most of them live in, and how much they are used. */
export function squares(tier: readonly number[], heat: readonly number[]): Cell[] {
  const layer = Math.ceil(Math.sqrt(tier.length / LAYERS)) ** 2, out: Cell[] = []
  for (let l = 0; l < LAYERS; l++) for (let r = 0; r < ROWS; r++) {
    const from = l * layer + Math.floor(r * layer / ROWS), to = Math.max(from + 1, l * layer + Math.floor((r + 1) * layer / ROWS)), many = [0, 0, 0, 0]
    let sum = 0
    for (let i = from; i < to; i++) if (tier[i] !== undefined) { many[Math.min(3, Math.max(0, tier[i]))]++; sum += heat[i] ?? 0 }
    out.push({ tier: many.some(Boolean) ? many.indexOf(Math.max(...many)) : -1, heat: sum / (to - from) })
  }
  return out
}

export function createSketch(canvas: HTMLCanvasElement) {
  const c = canvas.getContext("2d")
  let data: SketchData = { tier: [], heat: [], streams: [], asleep: false, filled: 1 }, cells: Cell[] = [], shown: number[] = [], last = 0, ink: Record<string, string> = {}
  const on: number[] = [0, 0, 0, 0], way: number[] = [0, 0, 0, 0], due: number[] = [0, 0, 0, 0], hot = Array.from({ length: PLATES }, () => ({ at: 0, slot: 0 }))
  let lights: { plate: number; layer: number; at: number; slot: number }[] = []
  const theme = () => { const css = getComputedStyle(canvas); ink = Object.fromEntries(["s0", "s1", "s2", "s3", "gpu0", "gpu1", "ram", "err", "fg-3"].map((n) => [n, css.getPropertyValue(`--${n}`)])) }
  theme()

  function draw(now: number, still = false) {
    const w = canvas.clientWidth, h = canvas.clientHeight, dpr = Math.min(2, devicePixelRatio || 1), dt = Math.min(0.1, (now - last) / 1000), slow = still ? 1 : 1 - Math.exp(-dt * 2.5)
    last = now
    if (!c || !w || !h) return
    if (canvas.width !== Math.round(w * dpr)) canvas.width = Math.round(w * dpr)
    if (canvas.height !== Math.round(h * dpr)) canvas.height = Math.round(h * dpr)
    c.setTransform(dpr, 0, 0, dpr, 0, 0); c.clearRect(0, 0, w, h)
    const left = w * 0.17, wide = w - 2 * left, step = wide / LAYERS, top = h * 0.1, tall = h * 0.52, row = tall / ROWS, box = Math.min(step, row) * 0.66, shelf = h * 0.9, plate = (w - 16) / PLATES
    const x = (l: number) => left + (l + 0.5) * step, hue = (slot: number) => ink[`s${slot % 4}`]

    for (let i = 0; i < 4; i++) {
      const s = data.streams[i], works = s && (s.mode === "read" || s.mode === "write")
      on[i] += ((works ? 0.5 + 0.5 * s.rate : 0) - on[i]) * slow; way[i] += dt * (s?.mode === "read" ? 62 : 40)
      due[i] = works ? due[i] + dt * lookups(s.mode, s.rate) * 0.4 : 0
      if (works && still) due[i] = 3
      for (; due[i] >= 1; due[i]--) { const p = Math.floor(Math.random() * PLATES); hot[p] = { at: 1, slot: i }; lights.push({ plate: p, layer: Math.floor(Math.random() * LAYERS), at: still ? 0.6 : 0, slot: i }) }
    }
    // the strands behind the blocks: gathered at the left, through the lanes between the rows, apart again at the right
    c.lineCap = "round"
    for (let i = 0; i < 4; i++) for (let n = 0; n < 3 && on[i] > 0.02; n++) {
      const lane = top + (((i + n * 2) % (ROWS - 1)) + 1) * row, a = h * (0.02 + 0.68 * ((i * 0.31 + n * 0.37) % 1)), b = h * (0.02 + 0.68 * ((i * 0.47 + n * 0.29 + 0.2) % 1))
      c.beginPath(); c.moveTo(-6, a); c.bezierCurveTo(left * 0.6, a, left * 0.5, lane, left, lane); c.lineTo(left + wide, lane); c.bezierCurveTo(w - left * 0.5, lane, w - left * 0.6, b, w + 6, b)
      c.strokeStyle = hue(i); c.globalAlpha = 0.16 * on[i]; c.lineWidth = 1; c.setLineDash([]); c.stroke()
      c.globalAlpha = 0.9 * on[i]; c.lineWidth = 1.4; c.setLineDash([16, 46 + 14 * n]); c.lineDashOffset = -way[i] - n * 23; c.stroke()
    }
    c.setLineDash([])

    for (const [i, cell] of cells.entries()) {
      const l = Math.floor(i / ROWS), here = data.asleep ? 0.12 : (l + 1) / LAYERS <= data.filled + 0.001 ? 0.28 + 0.72 * Math.min(1, cell.heat * 1.5) : 0.06
      // the wave of a slot at work goes through the layers
      let wave = 0, by = 0
      for (let s = 0; s < 4; s++) { const d = l - ((way[s] / 9 + s * 5) % (LAYERS + 8)) + 3, g = Math.exp(-d * d * (d > 0 ? 1.6 : 0.35)) * on[s]; if (g > wave) { wave = g; by = s } }
      shown[i] = (shown[i] ?? here) + (here - (shown[i] ?? here)) * slow
      const size = box * (1 + 0.25 * wave), px = x(l) - size / 2, py = top + ((i % ROWS) + 0.5) * row - size / 2
      c.globalAlpha = shown[i]; c.fillStyle = ink[["gpu0", "gpu1", "ram", "err"][cell.tier] ?? "fg-3"]; c.fillRect(px, py, size, size)
      if (wave > 0.05) { c.globalAlpha = wave * 0.85; c.fillStyle = hue(by); c.fillRect(px, py, size, size) }
    }
    for (let p = 0; p < PLATES; p++) {
      const px = 8 + p * plate + plate * 0.14
      c.globalAlpha = data.asleep ? 0.14 : 0.3; c.fillStyle = ink["fg-3"]; c.fillRect(px, shelf, plate * 0.72, 4)
      if (hot[p].at > 0.02) { c.globalAlpha = hot[p].at; c.fillStyle = hue(hot[p].slot); c.fillRect(px, shelf, plate * 0.72, 4); hot[p].at *= Math.exp(-dt * 2) }
    }
    c.lineWidth = 1.4
    for (const l of lights) {
      const from = 8 + (l.plate + 0.5) * plate, to = x(l.layer), foot = top + tall, at = (u: number): [number, number] => [from + (to - from) * u * u * (3 - 2 * u), shelf + (foot - shelf) * u], head = Math.min(1, l.at), tail = Math.max(0, l.at - 0.45)
      c.globalAlpha = 0.9 * Math.min(1, (1.45 - l.at) * 2.5); c.strokeStyle = hue(l.slot); c.beginPath(); c.moveTo(...at(tail)); for (let n = 1; n <= 6; n++) c.lineTo(...at(tail + (head - tail) * n / 6)); c.stroke()
      l.at += dt * 1.5
    }
    lights = lights.filter((l) => l.at < 1.45); c.globalAlpha = 1
  }
  return { draw, theme, update(d: SketchData) { data = d; cells = squares(d.tier, d.heat) } }
}
