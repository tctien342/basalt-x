// How what stands on a ground looks: its colours, the body of a card, a sheet for words, the signature. No React.
import { MARK_AT, MARK_BLOCK, MARK_BOX, MARK_TONES } from "@/lib/mark"
import { brightOf, contrast, INKS } from "./ground"
import { tint } from "./grounds/tools"
import { font, type Pen } from "./letters"
import type { Box } from "./stone"

export interface Paint { ink: string; quiet: string; slab: string; slabInk: string; slabQuiet: string; edge: string; accent: string; /** Theme of a text in a slab. */ theme: "dark" | "light"; ok: string; warn: string; err: string }
/** How the cards stand on the ground: dark ones lit at their edge, or as a sheet, a print with a second plate, a plan. */
export type Slab = "lit" | "sheet" | "print" | "plan"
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

/** The body of a card on its ground, without what is in it. `hue`: whose it is. */
export function card(x: Pen, c: Style, s: Box, hue: string) {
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
    // corner marks that run past the edge
    x.strokeStyle = c.edge; x.lineWidth = 0.9; x.beginPath()
    for (const [cx, dx] of [[s.x, -1], [s.x + s.w, 1]] as const) for (const [cy, dy] of [[s.y, -1], [s.y + s.h, 1]] as const) { x.moveTo(cx + dx * 4, cy); x.lineTo(cx + dx * 13, cy); x.moveTo(cx, cy + dy * 4); x.lineTo(cx, cy + dy * 13) }
    x.stroke()
  }
}
/** A sheet for words that are read on no pattern: like the cards, without a colour of anybody. */
export function labelled(x: Pen | OffscreenCanvasRenderingContext2D, c: Style, b: Box) {
  x.save()
  if (c.cards === "lit" || c.cards === "sheet") { x.shadowColor = `rgb(${c.cards === "lit" ? "0 0 0 / 0.5" : "50 34 20 / 0.28"})`; x.shadowBlur = 14; x.shadowOffsetY = 4 }
  x.fillStyle = c.slab; x.fillRect(b.x, b.y, b.w, b.h); x.restore()
  x.strokeStyle = tint(c.edge, c.cards === "print" ? 1 : 0.7); x.lineWidth = c.cards === "print" ? 1.6 : 1; x.strokeRect(b.x, b.y, b.w, b.h)
}
/** The bottom line: the mark and its name at the left, `said` at the right. Says how wide that is. `u`: the size of letters. */
export function sign(x: Pen, c: Style, { w, margin, y, u }: { w: number; margin: number; y: number; u: number }, said: string): number {
  const tone = MARK_TONES[c.theme], k = (24 * u) / MARK_BOX
  font(x, said, 15 * u, 400); const signed = x.measureText(said).width
  x.fillStyle = c.quiet; x.textAlign = "right"; x.fillText(said, w - margin, y - 3 * u); x.textAlign = "left"
  MARK_AT.forEach((top, r) => MARK_AT.forEach((left, col) => {
    x.fillStyle = r === 1 && col === 1 ? tone.middle : r !== 1 && col !== 1 ? tone.corners[r ? (col ? 2 : 3) : col ? 1 : 0] : tone.empty
    x.fillRect(margin + left * k, y - 21 * u + top * k, MARK_BLOCK * k, MARK_BLOCK * k)
  }))
  font(x, "Basalt-X", 19 * u, 600, -0.01); x.fillStyle = c.ink; x.fillText("Basalt-X", margin + 34 * u, y - 3 * u)
  return signed
}
