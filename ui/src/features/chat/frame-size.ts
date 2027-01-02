// How high the preview of a page is: a screen in the place it has, and higher when the page is. All its numbers are here (PageView, preview.ts).
/** Height to width of a screen and of a phone; no page is lower than LOW, but nothing is higher than this part of the window, unless that is lower than LEAST. */
const SCREEN = 10 / 16, PHONE = 844 / 390, LOW = 420, LEAST = 240, PART = 0.75
/** For so little, such as the line under a canvas, no page gets higher; and by LITTLE, mostly margins, only once. */
const NOTHING = 8, LITTLE = 40
/** Around a drawing. */
export const EDGE = 16

const number = (tag: string, name: string) => { const n = /^\s*([\d.]+)(?:px)?\s*$/.exec(new RegExp(`\\s${name}\\s*=\\s*["']([^"']*)`, "i").exec(tag)?.[1] ?? "")?.[1]; return n ? +n : 0 }
/** A drawing keeps its own shape; 0 when it does not say it. */
function drawingIn(tag: string, width: number): number {
  const [, , vw = 0, vh = 0] = (/\sviewBox\s*=\s*["']([^"']*)/i.exec(tag)?.[1] ?? "").trim().split(/[\s,]+/).map(Number), w = number(tag, "width"), h = number(tag, "height"), room = width - 2 * EDGE
  const shape = vw > 0 && vh > 0 ? vh / vw : w && h ? h / w : 0
  return shape && Math.min(w || (h && h / shape) || room, room) * shape + 2 * EDGE
}

export interface Sizes { base: number; most: number }
/** `width`: of the frame; `tall`: of the window; `svg`: the tag of a drawing, if it is one. */
export function sizesOf({ width, tall, phone = false, svg }: { width: number; tall: number; phone?: boolean; svg?: string }): Sizes {
  const most = Math.max(LEAST, Math.round(tall * PART))
  return { most, base: Math.round(Math.min(most, Math.max(LEAST, (svg && drawingIn(svg, width)) || Math.max(LOW, width * (phone ? PHONE : SCREEN))))) }
}

/** `at`: the height of the frame. `tried`: it is higher than what is shown, to see what the page does with it. `over`: so much hangs over at every height. */
export interface Height extends Sizes { at: number; over: number; tried?: { at: number; height: number } }
export const startOf = (sizes: Sizes): Height => ({ ...sizes, at: sizes.base, over: 0 })
export const shownOf = (h: Height): number => h.tried?.at ?? h.at

/**
 * The page is `height` high in a frame of `view`. A higher one gets its height at once. Only, a page made for one screen (100vh and margins, a canvas of innerHeight) is higher than every frame it gets and
 * would climb to the end step by step: so the frame alone gets the height first, and when the page grew with it, the height stays as it was and the rest scrolls. It never gets lower: that is for a new place.
 */
export function heard(h: Height, height: number, view: number): Height {
  if (Math.abs(view - h.at) > 1) return h            // said of another height
  const over = height - view, { base, most, tried } = h
  if (!tried) return over <= Math.max(NOTHING, h.over) || h.at >= most ? h : height >= most ? { ...h, at: most } : { ...h, at: height, tried: { at: h.at, height } }
  // a page that follows only later would climb by the same little again and again
  if (over <= 1) return { base, most, at: h.at, over: tried.height - tried.at <= LITTLE ? tried.height - tried.at : 0 }
  const follows = (height - tried.height) / (h.at - tried.at)
  return follows > 0.9 ? { base, most, at: tried.at, over: tried.height - tried.at } : { base, most, at: Math.min(most, Math.round(tried.at + (tried.height - tried.at) / (1 - Math.max(0, follows)))), over: 0 }
}
