/** What every part of the kit asks first, and the one clock behind the numbers that roll. No React here. */

/** Nobody sees it, or the browser cannot: nothing is animated at all. */
export const off = (): boolean => typeof Element.prototype.animate !== "function" || document.hidden
/** The reader asked for less motion: what comes and goes may fade for a moment, nothing changes its place. */
export const reduced = (): boolean => typeof matchMedia === "function" && matchMedia("(prefers-reduced-motion: reduce)").matches
/** Nothing may move: the reader asked for that, or nobody sees it. */
export const still = (): boolean => off() || reduced()

export const EASE_OUT = "cubic-bezier(0.16, 1, 0.3, 1)"

/** Marks the page while its tab is hidden; motion.css then holds every animation. */
export function watchHidden(): () => void {
  const mark = () => document.documentElement.toggleAttribute("data-hidden", document.hidden)
  mark()
  document.addEventListener("visibilitychange", mark)
  return () => document.removeEventListener("visibilitychange", mark)
}

let last = -Infinity, place = 0
/** The place of something in the row of things that come in together: 0, 1, 2 …; whoever comes later begins a new row. */
export function nextPlace(now = performance.now()): number {
  if (now - last > 120) place = 0
  last = now
  return Math.min(place++, 10)
}

const NUMBER = /-?\d[\d,]*(?:\.\d+)?/g
export interface Shape { before: string; value: number; after: string; decimals: number; grouped: boolean }
/** The one number of a text ("2,310 tok/s"). Null when there is none, or several (a time, a range): such a text does not roll. */
export function shape(text: string): Shape | null {
  const found = [...text.matchAll(NUMBER)]
  if (found.length !== 1) return null
  const [raw] = found[0], at = found[0].index
  return { before: text.slice(0, at), value: Number(raw.replaceAll(",", "")), after: text.slice(at + raw.length), decimals: raw.split(".")[1]?.length ?? 0, grouped: raw.includes(",") }
}
// a rolling figure is written at every frame: the formatters are kept, `toLocaleString` with options makes a new one at each call
const FORMS = new Map<string, Intl.NumberFormat>()
export function write(s: Shape, value: number): string {
  const useGrouping = s.grouped || Math.abs(value) >= 10_000, key = `${s.decimals} ${useGrouping}`
  let form = FORMS.get(key)
  if (!form) FORMS.set(key, form = new Intl.NumberFormat("en-US", { minimumFractionDigits: s.decimals, maximumFractionDigits: s.decimals, useGrouping }))
  return s.before + form.format(value) + s.after
}

/** By how many places a line of readings moved on, 0 when it did not or when that cannot be told. */
export function shifted(before: readonly (number | null)[], now: readonly (number | null)[], most = 4): number {
  if (before.length !== now.length || now.length < 8) return 0
  const same = (k: number) => { let hit = 0; for (let i = 0; i + k < now.length; i++) if (now[i] === before[i + k]) hit++; return hit / (now.length - k) }
  if (same(0) > 0.9) return 0
  for (let k = 1; k <= most; k++) if (same(k) > 0.8) return k
  return 0
}

const running = new Map<object, (t: number) => boolean>()
let frame = 0
function tick(t: number) {
  for (const [key, step] of running) if (!step(t)) running.delete(key)
  frame = running.size ? requestAnimationFrame(tick) : 0
}
/** Calls `step` on every frame until it says false. One `key`, one run: a new one takes the place of the old. */
export function run(key: object, step: (t: number) => boolean): void {
  running.set(key, step)
  if (!frame) frame = requestAnimationFrame(tick)
}
export const stop = (key: object): void => { running.delete(key) }

/** Milliseconds between two frames of a small drawing: at work, and while it hardly moves. */
export const PACE = { work: 100 / 3, rest: 200 / 3 } as const
/** Milliseconds to the next beat. All drawings of the page keep the same beats, so that they share a frame of the browser and not each asks for one of its own. */
export const toBeat = (now: number, every: number): number => every - (now % every)
/** Calls `step` once every so many milliseconds, before a frame. In between the browser has nothing to do. Gives back what ends it. */
export function paced(every: () => number, step: (t: number) => void): () => void {
  let raf = 0, timer: ReturnType<typeof setTimeout> | undefined
  const loop = (t: number) => { step(t); timer = setTimeout(() => { raf = requestAnimationFrame(loop) }, toBeat(performance.now(), every())) }
  raf = requestAnimationFrame(loop)
  return () => { cancelAnimationFrame(raf); clearTimeout(timer) }
}
