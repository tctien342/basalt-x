/** Paints the time line of the Profile view: once whole into a picture, then in every frame that picture with what goes on now. */
import { laneToken, spanAt, toX, waits, type Row, type Span, type View } from "./profile-data"

export interface Tones { lane: Record<string, string>; fg: string; wait: string; line: string; back: string }
export function tones(rows: readonly Row[]): Tones {
  const style = getComputedStyle(document.documentElement), read = (token: string) => style.getPropertyValue(token).trim()
  return { lane: Object.fromEntries(rows.map((r) => [r.lane, read(laneToken(r.lane))])), fg: read("--fg"), wait: read("--fg-3"), line: read("--line"), back: read("--raised") }
}

/** Work fills its line; waiting is a thin striped band in its middle, so that it also differs without colour and when it is narrow. */
function box(row: Row, s: Span, view: View, width: number): [x: number, y: number, w: number, h: number] {
  const a = Math.max(0, toX(view, width, s.from)), b = Math.min(width, toX(view, width, s.to)), wide = b - a, thin = waits(s.stage) ? Math.round(row.h * 0.25) : 0
  // a gap between neighbours where there is room for one
  return [a, row.y + thin, Math.max(0.75, wide > 5 ? wide - 1 : wide), row.h - 2 * thin]
}
const within = (s: Span, [from, to]: View) => s.to > from && s.from < to

function stripes(ctx: CanvasRenderingContext2D, colour: string, dpr: number): CanvasPattern | string {
  const size = Math.round(5 * dpr), tile = document.createElement("canvas"), c = tile.getContext("2d")
  tile.width = tile.height = size
  if (!c) return colour
  c.strokeStyle = colour; c.lineWidth = 1.6 * dpr
  for (const x of [-size, 0, size]) { c.beginPath(); c.moveTo(x - 1, size + 1); c.lineTo(x + size + 1, -1); c.stroke() }
  const pattern = ctx.createPattern(tile, "repeat")
  pattern?.setTransform(new DOMMatrix().scale(1 / dpr))
  return pattern ?? colour
}

/** The whole view standing still. The context is scaled to CSS pixels. */
export function paintAll(ctx: CanvasRenderingContext2D, rows: readonly Row[], view: View, lines: readonly number[], width: number, height: number, tone: Tones, dpr: number): void {
  ctx.clearRect(0, 0, width, height)
  ctx.fillStyle = tone.back
  for (const r of rows) if (r.stage === null) ctx.fillRect(0, r.y, width, r.h)
  ctx.fillStyle = tone.line
  for (const t of lines) ctx.fillRect(Math.round(toX(view, width, t)), 0, 1, height)
  const striped = stripes(ctx, tone.wait, dpr)
  for (const r of rows) for (const s of r.spans) {
    if (!within(s, view)) continue
    const b = box(r, s, view, width)
    if (waits(s.stage)) { ctx.globalAlpha = 0.3; ctx.fillStyle = tone.wait; ctx.fillRect(...b); ctx.globalAlpha = 1; ctx.fillStyle = striped }
    else ctx.fillStyle = tone.lane[r.lane]
    ctx.fillRect(...b)
  }
}

/** The picture with the playhead at `t`: what goes on now is lit, and while it plays what is still to come is dim. */
export function paintNow(ctx: CanvasRenderingContext2D, picture: HTMLCanvasElement, rows: readonly Row[], view: View, t: number, playing: boolean, width: number, height: number, tone: Tones, dpr: number): void {
  const x = Math.min(width - 1, Math.max(0, toX(view, width, t))), cut = Math.round(x * dpr)
  ctx.clearRect(0, 0, width, height)
  ctx.globalAlpha = playing ? 0.4 : 1
  ctx.drawImage(picture, 0, 0, width, height)
  ctx.globalAlpha = 1
  if (playing && cut) { ctx.clearRect(0, 0, cut / dpr, height); ctx.drawImage(picture, 0, 0, cut, picture.height, 0, 0, cut / dpr, height) }
  for (const r of rows) {
    const s = spanAt(r.spans, t)
    if (!s) continue
    const [a, y, w, h] = box(r, s, view, width), wait = waits(s.stage), colour = wait ? tone.wait : tone.lane[r.lane]
    ctx.fillStyle = colour
    ctx.globalAlpha = 0.35
    ctx.fillRect(a - 3, y - 2, w + 6, h + 4)
    ctx.globalAlpha = wait ? 0.6 : 1
    ctx.fillRect(a, y, Math.max(2, w), h)
    if (!wait) { ctx.fillStyle = tone.fg; ctx.globalAlpha = 0.45; ctx.fillRect(a, y, Math.max(2, w), h) }
  }
  ctx.globalAlpha = 1
  ctx.fillStyle = tone.fg
  ctx.fillRect(x - 0.75, 0, 1.5, height)
  ctx.beginPath(); ctx.moveTo(x - 5, 0); ctx.lineTo(x + 5, 0); ctx.lineTo(x, 7); ctx.fill()
}
