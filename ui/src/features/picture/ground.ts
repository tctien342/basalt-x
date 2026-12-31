// What a ground of the shared picture is: a function that paints everything behind the cards and the title. The same for ours (grounds/) and for those a model writes. No React.
import type { Box } from "./stone"

export type Ctx = OffscreenCanvasRenderingContext2D
/** What can be sent to where it is drawn. `scale`: pixels to a unit. `title` and `foot`: where words stand on the ground itself, `title` the most of them. There may be no cards. */
export interface Spec { w: number; h: number; scale: number; seed: number; title?: Box; foot: Box[]; cards: (Box & { /** The colour of its alias, "" when names are hidden. */ hue: string })[] }
export interface At extends Spec {
  /** The first of the foot when there is none. */ title: Box
  /** 0 <= n < 1, from the seed. */ random(): number
  /** From a point to the nearest place where words stand on the ground; 0 inside. */ away(x: number, y: number): number
  /** The same for the cards, and which one it is. */ near(x: number, y: number): { far: number; card: number }
}
export type Ground = (x: Ctx, at: At) => void | { accent?: string }

/** It goes into a stranger's frame by its source text (run.ts), so it may use nothing from outside itself. */
export function atOf(spec: Spec): At {
  let a = spec.seed >>> 0
  const random = () => { a = (a + 0x6d2b79f5) | 0; let t = Math.imul(a ^ (a >>> 15), 1 | a); t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t; return ((t ^ (t >>> 14)) >>> 0) / 4294967296 }
  const from = (x: number, y: number, b: { x: number; y: number; w: number; h: number }) => Math.hypot(Math.max(b.x - x, 0, x - b.x - b.w), Math.max(b.y - y, 0, y - b.y - b.h))
  const words = spec.title ? [spec.title, ...spec.foot] : spec.foot
  return {
    ...spec, random, title: words[0] ?? { x: 0, y: 0, w: 0, h: 0 },
    away: (x, y) => { let far = Infinity; for (const b of words) far = Math.min(far, from(x, y, b)); return far },
    near: (x, y) => { let far = Infinity, card = 0; spec.cards.forEach((b, i) => { const d = from(x, y, b); if (d < far) { far = d; card = i } }); return { far, card } },
  }
}

export type Fault = { kind: "script" | "time" | "empty" | "holes" | "contrast" | "mixed" | "faint" | "bare"; text: string; line?: number }
/** The ink that words on the ground get. */
export const INKS = { dark: "#f4ede4", light: "#1e1a17" } as const
const channel = (v: number) => { v /= 255; return v <= 0.04045 ? v / 12.92 : ((v + 0.055) / 1.055) ** 2.4 }
export const bright = (r: number, g: number, b: number): number => 0.2126 * channel(r) + 0.7152 * channel(g) + 0.0722 * channel(b)
export const contrast = (a: number, b: number): number => (Math.max(a, b) + 0.05) / (Math.min(a, b) + 0.05)
export const brightOf = (hex: string): number => bright(parseInt(hex.slice(1, 3), 16), parseInt(hex.slice(3, 5), 16), parseInt(hex.slice(5, 7), 16))

/** Pixels as they are read from a canvas, four numbers each. */
export interface Pixels { data: ArrayLike<number>; width: number; height: number }
/** 0 black, 100 white, in steps that look alike. */
export const light = (y: number) => (y > 0.008856 ? 116 * Math.cbrt(y) - 16 : 903.3 * y)
/** So many steps of lightness lie between the dark and the light parts of a ground at least, and between the parts of a place that has something in it. */
const RANGE = 6.5, FORM = 2.5
/** What is seen of it when it is small: whether it has tones, and whether there is something in most of its places. `free`: whether a point (0..1 of the size) is ground that is seen, and not near words. */
function seenSmall({ data: d, width: w, height: h }: Pixels, free: (x: number, y: number) => boolean): Fault[] {
  const cell = 8, all: number[] = [], sides = { "at the top left": [0, 0], "at the top right": [0, 0], "at the bottom left": [0, 0], "at the bottom right": [0, 0] } as Record<string, [number, number]>
  let bare = 0, cells = 0
  for (let r = 0; r < h; r += cell) for (let c = 0; c < w; c += cell) {
    const v: number[] = []
    for (let y = r; y < Math.min(h, r + cell); y++) for (let x = c; x < Math.min(w, c + cell); x++) if (free((x + 0.5) / w, (y + 0.5) / h)) { const i = (y * w + x) * 4; v.push(light(bright(d[i], d[i + 1], d[i + 2]))) }
    if (v.length < cell * 2) continue
    v.sort((a, b) => a - b); all.push(...v); cells++
    const side = sides[`at the ${r < h / 2 ? "top" : "bottom"} ${c < w / 2 ? "left" : "right"}`]; side[1]++
    if (v[Math.floor(v.length * 0.95)] - v[Math.floor(v.length * 0.05)] < FORM) { bare++; side[0]++ }
  }
  if (cells < 8) return []
  all.sort((a, b) => a - b)
  const low = all[Math.floor(all.length * 0.03)], high = all[Math.floor(all.length * 0.97)]
  if (high - low < RANGE) return [{ kind: "faint", text: `Seen small, the picture is nearly one tone: its lightness goes only from ${Math.round(low)} to ${Math.round(high)} of 100. Draw the main forms at least 15 steps ${low < 50 ? "lighter" : "darker"} than what is behind them, and larger; keep only the places of the words calm.` }]
  if (bare / cells > 0.92) return [{ kind: "bare", text: `${Math.round((bare / cells) * 100)} % of the ground around the cards is empty, most of all ${Object.entries(sides).filter(([, v]) => v[1]).sort((a, b) => b[1][0] / b[1][1] - a[1][0] / a[1][1])[0][0]}. Let the forms of the subject reach there, seen at first sight; only near the words it stays calm.` }]
  return []
}
/** Whether the words on it are light (`dark`) or dark, and what is wrong with it. `all`: the whole picture, small; `places`: what lies under each place of words. */
export function judged(all: Pixels, places: { name: string; pixels: Pixels }[], free: (x: number, y: number) => boolean = () => true): { dark: boolean; faults: Fault[] } {
  const faults: Fault[] = [], { data: d } = all
  let holes = 0, least = [255, 255, 255], most = [0, 0, 0]
  for (let i = 0; i < d.length; i += 4) { if (d[i + 3] < 250) holes++; for (let k = 0; k < 3; k++) { if (d[i + k] < least[k]) least[k] = d[i + k]; if (d[i + k] > most[k]) most[k] = d[i + k] } }
  if (holes === d.length / 4 || (!holes && most.every((v, k) => v - least[k] < 4))) return { dark: brightOf("#1e1a17") > 0 && bright(most[0], most[1], most[2]) < 0.2, faults: [{ kind: "empty", text: holes ? "Nothing was painted." : "The whole picture has one flat colour." }] }
  if (holes > d.length / 4 / 200) faults.push({ kind: "holes", text: `${Math.round((holes / (d.length / 4)) * 100) || 1} % of the picture is see-through. Paint the whole size first.` })
  const seen = places.map(({ name, pixels: p }) => { const v: number[] = []; for (let i = 0; i < p.data.length; i += 4) v.push(bright(p.data[i], p.data[i + 1], p.data[i + 2])); v.sort((a, b) => a - b); return { name, v, mid: v[v.length >> 1] ?? 0 } })
  const inks = { dark: brightOf(INKS.dark), light: brightOf(INKS.light) }, wants = (mid: number) => contrast(mid, inks.dark) >= contrast(mid, inks.light), votes = seen.reduce((n, s) => n + (wants(s.mid) ? 1 : -1), 0), dark = votes > 0
  const other = seen.filter((s) => wants(s.mid) !== dark)
  if (other.length) faults.push({ kind: "mixed", text: `Some of the words (at.title, at.foot) need light letters, others dark ones. Make the ground ${dark ? "dark" : "light"} under all of them.` })
  else for (const s of seen) {
    const bad = s.v.filter((v) => contrast(v, inks[dark ? "dark" : "light"]) < 4.5).length / (s.v.length || 1)
    if (bad > 0.05) { faults.push({ kind: "contrast", text: `Under the words of at.${s.name} ${Math.round(bad * 100)} % of the ground is too ${dark ? "light" : "dark"} for ${dark ? "light" : "dark"} letters. Keep it calmer there: at.away(x, y) tells how far a point is from them.` }); break }
  }
  if (!holes) faults.push(...seenSmall(all, free))
  return { dark, faults }
}
/** A canvas (or a picture) looked at that way. */
export function look(of: CanvasImageSource, spec: Spec, canvas: (w: number, h: number) => { getContext(kind: "2d", o?: object): unknown }): { dark: boolean; faults: Fault[] } {
  const at = atOf(spec), read = (b: Box, w: number): Pixels => {
    const h = Math.max(1, Math.round((w * b.h) / b.w)), c = canvas(w, h).getContext("2d", { willReadFrequently: true }) as Ctx, k = spec.scale
    c.drawImage(of, b.x * k, b.y * k, b.w * k, b.h * k, 0, 0, w, h)
    return c.getImageData(0, 0, w, h)
  }
  return judged(read({ x: 0, y: 0, w: spec.w, h: spec.h }, 160), [...(spec.title ? [{ name: "title", pixels: read(spec.title, 260) }] : []), ...spec.foot.map((b) => ({ name: "foot", pixels: read(b, 120) }))], (x, y) => at.away(x * spec.w, y * spec.h) > 40 && at.near(x * spec.w, y * spec.h).far > 0)
}

/** A made-up picture for the small demo of a ground: as three cards stand, with the prompt in the fourth place, for there most of the ground is seen. */
export const demo = (seed: number, scale: number): Spec => ({
  w: 1600, h: 1000, scale, seed, title: { x: 815, y: 802, w: 741, h: 94 }, foot: [{ x: 44, y: 934, w: 122, h: 24 }, { x: 1300, y: 938, w: 256, h: 20 }],
  cards: [["#5179ea", 0, 0], ["#ee8434", 1, 0], ["#3fa65c", 0, 1]].map(([hue, c, r]) => ({ x: 44 + (c as number) * 771, y: 44 + (r as number) * 441, w: 741, h: 411, hue: hue as string })),
})
/** The same on the tall shape, with four cards: little of the ground is seen. For looking at a new one. */
export const tall = (seed: number, scale: number): Spec => ({
  w: 1200, h: 1400, scale, seed, title: { x: 40, y: 1094, w: 1120, h: 130 }, foot: [{ x: 40, y: 1330, w: 166, h: 33 }, { x: 811, y: 1337, w: 349, h: 27 }],
  cards: [["#5179ea", 0, 0], ["#ee8434", 1, 0], ["#3fa65c", 0, 1], ["#dc5db4", 1, 1]].map(([hue, c, r]) => ({ x: 40 + (c as number) * 575, y: 40 + (r as number) * 530, w: 545, h: 500, hue: hue as string })),
})
