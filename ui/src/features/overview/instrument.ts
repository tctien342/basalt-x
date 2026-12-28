/** The instrument of the status panel, on a 2D canvas: a dial with a ring for reading (or, in the colour of paper, for the passages that are indexed), one for writing and one for a training around a core of basalt, and a scope that draws both as they go on. No React. */
import type { Act } from "./readings"

const TAU = Math.PI * 2
export type Ink = "read" | "fg" | "ember" | "ok" | "warn" | "err" | "fg-3" | "line-strong"
const INK: Ink[] = ["read", "fg", "ember", "ok", "warn", "err", "fg-3", "line-strong"]

export function createInstrument(canvas: HTMLCanvasElement) {
  const c = canvas.getContext("2d")
  let acts: readonly Act[] = [], job: Act | null = null, ink = {} as Record<Ink, string>, last = 0, time = 0, turn = 0, tint: Ink = "fg-3"
  // how strong each thing is shown, how far the read is, how fast the text is written: all glide
  let read = 0, write = 0, index = 0, part = 0, pace = 0, calm = 1, train = 0, learnt = 0
  const theme = () => { const css = getComputedStyle(canvas); ink = Object.fromEntries(INK.map((n) => [n, css.getPropertyValue(`--${n}`)])) as Record<Ink, string> }
  theme()

  function draw(now: number, still = false) {
    const w = canvas.clientWidth, h = canvas.clientHeight, dpr = Math.min(2, devicePixelRatio || 1), dt = Math.min(0.1, (now - last) / 1000), slow = still ? 1 : 1 - Math.exp(-dt * 3)
    last = now
    if (!c || !w || !h) return
    if (canvas.width !== Math.round(w * dpr)) canvas.width = Math.round(w * dpr)
    if (canvas.height !== Math.round(h * dpr)) canvas.height = Math.round(h * dpr)
    c.setTransform(dpr, 0, 0, dpr, 0, 0); c.clearRect(0, 0, w, h)
    const r = acts.find((a) => a.tone === "read"), e = acts.find((a) => a.tone === "ember"), x8 = acts.find((a) => a.tone === "index"), main = acts[0] ?? job
    read += ((r ? 1 : 0) - read) * slow; write += ((e ? 1 : 0) - write) * slow; index += ((x8 ? 1 : 0) - index) * slow; calm += ((r || e || x8 || job?.busy ? 0 : 1) - calm) * slow
    train += ((job ? (job.busy ? 1 : 0.4) : 0) - train) * slow; learnt += ((job?.part ?? 0) - learnt) * slow
    part += (((r ?? x8)?.part ?? 0) - part) * slow; pace += (Math.min(1, e?.rate ?? 0) - pace) * slow
    if (!still) { time += dt; turn += dt * (0.12 + 0.5 * read + 0.2 * index + 0.9 * write * pace + 0.25 * train) }
    tint = main?.tone === "neutral" || !main ? "fg-3" : main.tone === "index" ? "fg" : main.tone

    // the dial: a ring of ticks that turns with the work, the read's way around it, the writing's speed inside
    const R = 41, x = R + 1, y = R + 1
    c.lineCap = "butt"
    for (let i = 0; i < 60; i++) {
      const a = (i / 60) * TAU + turn * 0.35, long = i % 5 === 0
      c.globalAlpha = long ? 0.75 : 0.35; c.strokeStyle = ink["fg-3"]; c.lineWidth = 1; c.beginPath()
      c.moveTo(x + Math.cos(a) * R, y + Math.sin(a) * R); c.lineTo(x + Math.cos(a) * (R - (long ? 5 : 3)), y + Math.sin(a) * (R - (long ? 5 : 3))); c.stroke()
    }
    const arc = (radius: number, from: number, to: number, colour: string, alpha: number, wide: number, glow = 0) => {
      if (alpha < 0.01 || to - from < 0.002) return
      c.globalAlpha = alpha; c.strokeStyle = colour; c.lineWidth = wide; c.shadowColor = colour; c.shadowBlur = glow * dpr; c.beginPath(); c.arc(x, y, radius, from, to); c.stroke(); c.shadowBlur = 0
    }
    const top = -Math.PI / 2
    arc(R - 9.5, 0, TAU, ink["line-strong"], 0.7, 1); arc(R - 17, 0, TAU, ink["line-strong"], 0.7, 1)
    // several prompts at once have no common end: their light goes round
    if (r && r.part === undefined) arc(R - 9.5, turn * 5, turn * 5 + 1.7, ink.read, read, 3.5, 7)
    else { arc(R - 9.5, top, top + TAU * part, ink.read, read, 3.5, 7); arc(R - 9.5, top + TAU * part - 0.12, top + TAU * part, ink.read, read, 6, 10) }
    arc(R - 9.5, top, top + TAU * part, ink.fg, index * 0.85, 2.5, 4)
    arc(R - 17, top, top + TAU * Math.max(0.04, pace), ink.ember, write * 0.55, 3, 5)
    arc(R - 17, turn * 4, turn * 4 + 0.5, ink.ember, write, 3.5, 9)
    // a training: how much of it is done, and a light that goes round while it computes
    arc(R - 22, 0, TAU, ink["line-strong"], 0.7 * train, 1)
    arc(R - 22, top, top + TAU * learnt, ink.ok, train, 2.5, 6)
    if (job?.busy) arc(R - 22, -turn * 3, -turn * 3 + 0.6, ink.ok, train * 0.8, 2.5, 8)
    // the core: a column of basalt seen from above, in the colour of what goes on
    const beat = still ? 0.6 : 0.5 + 0.5 * Math.sin(time * (calm > 0.5 ? 1.4 : 4 + 3 * pace)), hex = (size: number) => { c.beginPath(); for (let i = 0; i < 6; i++) { const a = (i / 6) * TAU + Math.PI / 6 + turn * 0.2; c.lineTo(x + Math.cos(a) * size, y + Math.sin(a) * size) } c.closePath() }
    c.fillStyle = c.strokeStyle = c.shadowColor = ink[tint]; c.lineWidth = 1.2
    c.globalAlpha = 0.9; hex(15 - 1.5 * train); c.stroke()
    c.globalAlpha = 0.28 + 0.5 * beat; c.shadowBlur = (6 + 10 * beat) * dpr; hex(8.5 - train + 2 * beat); c.fill(); c.shadowBlur = 0

    // the scope: it runs to the left; a read is a row of pulses, indexing passages in groups of eight, writing a wave as high as it is fast, a training a wave and its higher echo, at rest a heart that beats now and then
    const left = x + R + 12, wide = w - left, mid = y, tall = 30
    if (wide < 30) { c.globalAlpha = 1; return }
    c.lineWidth = 1; c.strokeStyle = ink["line-strong"]
    for (let i = 0; i <= 8; i++) { c.globalAlpha = 0.45; c.beginPath(); c.moveTo(left + (wide * i) / 8, mid - 2); c.lineTo(left + (wide * i) / 8, mid + 2); c.stroke() }
    c.globalAlpha = 0.3; c.beginPath(); c.moveTo(left, mid); c.lineTo(w, mid); c.stroke()
    const trace = (colour: string, alpha: number, at: (q: number) => number) => {
      if (alpha < 0.02) return
      const g = c.createLinearGradient(left, 0, w, 0); g.addColorStop(0, "transparent"); g.addColorStop(0.35, colour); g.addColorStop(1, colour)
      c.strokeStyle = g; c.globalAlpha = alpha; c.lineWidth = 1.6; c.lineJoin = "round"; c.shadowColor = colour; c.shadowBlur = 6 * dpr; c.beginPath()
      let head = 0
      for (let px = 0; px <= wide; px += 1.5) { head = at(px + time * 70); c.lineTo(left + px, mid - head) }
      c.stroke(); c.fillStyle = colour; c.beginPath(); c.arc(w - 2.5, mid - head, 2.2, 0, TAU); c.fill(); c.shadowBlur = 0
    }
    const own = (n: number) => { const v = Math.sin(n * 91.7) * 4375.5; return v - Math.floor(v) }
    const bump = (q: number, at: number, size: number) => Math.exp(-(((q - at) / size) ** 2))
    if (calm > 0.02) trace(ink[tint], calm * 0.9, (q) => { const p = q % 130; return main?.tone === "ok" ? 4 * bump(p, 40, 5) - 5 * bump(p, 52, 2.5) + 22 * bump(p, 58, 3) - 9 * bump(p, 64, 3) + 5 * bump(p, 82, 7) : 1.5 * Math.sin(p / 130 * TAU) })
    if (job?.busy) trace(ink.ok, train * (r || e ? 0.45 : 0.95), (q) => { const p = q % 150, swing = (at: number, size: number) => bump(p, at, size) * Math.sin((p - at) * 0.42 + 1.57); return 13 * swing(45, 13) - 25 * swing(92, 15) })
    trace(ink.read, read * 0.95, (q) => { const n = Math.floor(q / 13), p = q - n * 13; return p > 2 && p < 10.5 ? (0.25 + 0.75 * own(n)) * tall * 0.8 : 0 })
    trace(ink.fg, index * 0.8, (q) => { const p = q % 104, n = Math.floor(p / 9); return n < 8 && p - n * 9 > 1.6 && p - n * 9 < 8 ? 13 : 0 })
    trace(ink.ember, write, (q) => (0.3 + 0.7 * pace) * tall * 0.8 * (0.62 * Math.sin(q * 0.085) + 0.38 * Math.sin(q * 0.21 + 1.7)) * (0.55 + 0.45 * Math.sin(q * 0.017)))
    c.globalAlpha = 1
  }
  return { draw, theme, update(now: readonly Act[], training: Act | null = null) { acts = now; job = training } }
}
