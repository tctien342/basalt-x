// The small demo of each ground: the ground as a picture would have it, with a title and four cards. Made once and kept in this browser. No React.
import { demo, INKS, type Spec } from "./ground"
import { GROUNDS } from "./grounds"
import { paintCode, paintOwn, type Painted } from "./run"
import { labelled, styleOf } from "./style"
import { tint } from "./grounds/tools"

/** Changes when a ground of the house is drawn in another way. */
const DRAWN = 2, SCALE = 0.24
/** With sample cards and words on it, so that one sees what it is behind. */
export function sampled(canvas: HTMLCanvasElement | OffscreenCanvas, p: Painted, spec: Spec, cards?: "lit" | "print" | "plan", accent?: string): void {
  canvas.width = Math.round(spec.w * spec.scale); canvas.height = Math.round(spec.h * spec.scale)
  const x = canvas.getContext("2d") as OffscreenCanvasRenderingContext2D, c = styleOf(p.dark, cards, p.accent ?? accent), ink = cards === "plan" ? c.ink : INKS[p.dark ? "dark" : "light"]
  x.drawImage(p.picture, 0, 0, canvas.width, canvas.height); x.scale(spec.scale, spec.scale)
  for (const b of spec.cards) {
    if (c.cards === "print") { x.fillStyle = b.hue; x.fillRect(b.x + 9, b.y + 9, b.w, b.h) }
    x.save(); if (c.cards === "sheet" || c.cards === "lit") { x.shadowColor = `rgb(0 0 0 / ${p.dark ? 0.5 : 0.25})`; x.shadowBlur = 20 * spec.scale; x.shadowOffsetY = 6 * spec.scale }
    x.fillStyle = c.slab; x.fillRect(b.x, b.y, b.w, b.h); x.restore()
    x.strokeStyle = c.cards === "print" ? c.edge : tint(b.hue || c.accent, 0.85); x.lineWidth = Math.max(2, 0.8 / spec.scale); x.strokeRect(b.x, b.y, b.w, b.h)
    x.fillStyle = tint(c.slabQuiet, 0.16); x.fillRect(b.x + 10, b.y + 10, b.w - 20, b.h - 78)
    x.fillStyle = tint(c.slabInk, 0.8); x.fillRect(b.x + 14, b.y + b.h - 44, b.w * 0.24, 18); x.fillRect(b.x + b.w - 100, b.y + b.h - 44, 86, 18)
  }
  const t = spec.title
  labelled(x, c, t)
  x.fillStyle = c.accent; x.fillRect(t.x + 18, t.y + 16, 150, 10)
  x.fillStyle = tint(c.slabInk, 0.7); for (const [i, k] of [0.95, 0.7].entries()) x.fillRect(t.x + 18, t.y + 42 + i * 22, (t.w - 36) * k, 9)
  x.fillStyle = ink; for (const f of spec.foot) x.fillRect(f.x, f.y + 3, f.w, 9)
}

// a few KB each, for the next visit; where the browser keeps nothing they are drawn again
const base = new Promise<IDBDatabase | null>((done) => {
  if (typeof indexedDB === "undefined") return done(null)
  const r = indexedDB.open("basalt.grounds", 1)
  r.onupgradeneeded = () => { r.result.createObjectStore("tiles") }
  r.onsuccess = () => done(r.result)
  r.onerror = r.onblocked = () => done(null)
})
const keptTile = async (key: string): Promise<Blob | undefined> => { const t = (await base)?.transaction("tiles").objectStore("tiles").get(key); return t && new Promise((done) => { t.onsuccess = () => done(t.result as Blob | undefined); t.onerror = () => done(undefined) }) }
const keepTile = async (key: string, file: Blob): Promise<void> => { try { (await base)?.transaction("tiles", "readwrite").objectStore("tiles").put(file, key) } catch { /* it is drawn again then */ } }

const urls = new Map<string, string>(), asked = new Map<string, Promise<void>>(), listeners = new Set<() => void>()
/** `code`: of a stranger's; it is only asked for when its picture is not there yet. */
export const tiles = {
  subscribe(f: () => void) { listeners.add(f); return () => { listeners.delete(f) } },
  at: (id: string): string | undefined => urls.get(id),
  want(id: string, code?: () => Promise<string | null>): void {
    if (asked.has(id)) return
    asked.set(id, (async () => {
      const key = `${DRAWN}.${id}`
      let file: Blob | null | undefined = await keptTile(key)
      if (!file) {
        const of = GROUNDS.find((g) => g.id === id), spec = demo(7, SCALE), never = new AbortController().signal, text = of ? "" : await code?.()
        if (!of && !text) { asked.delete(id); return }
        const p = of ? await paintOwn(id, spec, never) : await paintCode(text!, spec, never), c = document.createElement("canvas")
        sampled(c, p, spec, of?.slab, of?.accent); p.picture.close()
        file = await new Promise<Blob | null>((r) => c.toBlob(r, "image/webp", 0.9))
        if (file) void keepTile(key, file)
      }
      if (file) { urls.set(id, URL.createObjectURL(file)); for (const f of listeners) f() }
    })().catch(() => { /* its place shows its name */ }))
  },
}
