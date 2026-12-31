// Finished pages and drawings as pictures: each is drawn once, in a window of one size, and kept in this browser (memory, IndexedDB). No React.
import { pageStill, type Drawn } from "@/features/chat/still"
import { WINDOWS, type Width } from "@/features/chat/live-page"
import type { Kind } from "./kinds"

/** `url`: of the small one. `fault`: why there is none. */
export type Pic = (Drawn & { url: string; fault?: undefined }) | { fault: string; url?: undefined }
/** So much is kept for the next visit, and so many are at hand. The oldest go. */
const MOST = 400, LONG = 150e6, AT_HAND = 60

/** 106 bits of the text (cyrb53, twice): the browser's own digest is there only over HTTPS. */
export function digest(text: string): string {
  const part = (seed: number) => {
    let a = 0xdeadbeef ^ seed, b = 0x41c6ce57 ^ seed
    for (let i = 0; i < text.length; i++) { const c = text.charCodeAt(i); a = Math.imul(a ^ c, 2654435761); b = Math.imul(b ^ c, 1597334677) }
    a = Math.imul(a ^ (a >>> 16), 2246822507) ^ Math.imul(b ^ (b >>> 13), 3266489909); b = Math.imul(b ^ (b >>> 16), 2246822507) ^ Math.imul(a ^ (a >>> 13), 3266489909)
    return (4294967296 * (2097151 & b) + (a >>> 0)).toString(36)
  }
  return `${part(1)}.${part(2)}`
}
/** Changes when the way they are drawn does: older ones are then not found and go in time. */
const DRAWN = 1
/** A page is always shown on a light ground, so the theme of the console is no part of it. */
export const keyOf = (code: string, kind: Kind, width: Width, whole = false): string => `${DRAWN}.${kind === "svg" ? "svg" : `${width}${whole ? ".whole" : ""}`}.${digest(code)}`

const hand = new Map<string, Pic>(), listeners = new Set<() => void>()
const tell = () => { for (const f of listeners) f() }
export const pictures = {
  subscribe(f: () => void) { listeners.add(f); return () => { listeners.delete(f) } },
  at: (key: string): Pic | undefined => hand.get(key),
}
function keepAtHand(key: string, pic: Pic): Pic {
  hand.delete(key); hand.set(key, pic)
  for (const [k, p] of hand) { if (hand.size <= AT_HAND) break; hand.delete(k); if (p.url) { const { url } = p; setTimeout(() => URL.revokeObjectURL(url), 60_000) } }
  tell()
  return pic
}

const jobs = new Map<string, { pic: Promise<Pic>; users: number; stop: AbortController }>()
/** The picture of one: from memory, from the last visit, or drawn now. When nobody waits for it any more it is not drawn. Never rejects but for `signal`. */
export async function picture(code: string, kind: Kind, width: Width, signal: AbortSignal, whole = false): Promise<Pic> {
  const key = keyOf(code, kind, width, whole), there = hand.get(key)
  if (there) return there
  let job = jobs.get(key)
  if (!job) {
    const stop = new AbortController()
    const make = async (): Promise<Pic> => {
      const kept = await read(key)
      if (kept) return keepAtHand(key, { ...kept, url: URL.createObjectURL(kept.small) })
      try {
        const { w, h } = WINDOWS[kind === "svg" ? "desktop" : width], d = await pageStill(code, { picture: kind === "svg", width: w, height: h, whole }, stop.signal)
        void write(key, d)
        return keepAtHand(key, { ...d, url: URL.createObjectURL(d.small) })
      } catch (e) {
        if (stop.signal.aborted) throw e
        return keepAtHand(key, { fault: e instanceof Error ? e.message : String(e) })
      }
    }
    job = { pic: make().finally(() => { if (jobs.get(key) === job) jobs.delete(key) }), users: 0, stop }
    job.pic.catch(() => { /* nobody waited for it any more */ })
    jobs.set(key, job)
  }
  const mine = job
  mine.users++
  try {
    return await new Promise<Pic>((done, fail) => { signal.throwIfAborted(); signal.addEventListener("abort", () => fail(signal.reason), { once: true }); mine.pic.then(done, fail) })
  } finally { if (!--mine.users && signal.aborted) { mine.stop.abort(new Error("not needed")); if (jobs.get(key) === mine) jobs.delete(key) } }
}

// For the next visit. Where the browser keeps nothing (a private window) all of this does nothing.
interface About { at: number; bytes: number }
let base: Promise<IDBDatabase | null> | null = null
const open = () => base ??= new Promise((done) => {
  if (typeof indexedDB === "undefined") return done(null)
  const r = indexedDB.open("basalt.compare", 2)
  r.onupgradeneeded = () => { for (const s of ["pictures", "about", "runs", "tiles"]) if (!r.result.objectStoreNames.contains(s)) r.result.createObjectStore(s) }
  r.onsuccess = () => { const db = r.result; db.onversionchange = () => { db.close(); base = null }; done(db) }
  r.onerror = r.onblocked = () => done(null)
})
const got = <T,>(r: IDBRequest<T>) => new Promise<T>((done, fail) => { r.onsuccess = () => done(r.result); r.onerror = () => fail(r.error) })
async function read(key: string): Promise<Drawn | null> {
  try {
    const db = await open()
    if (!db) return null
    const t = db.transaction(["pictures", "about"], "readwrite"), d = await got(t.objectStore("pictures").get(key)) as Drawn | undefined
    if (d) { const s = t.objectStore("about"), a = await got(s.get(key)) as About | undefined; s.put({ at: Date.now(), bytes: a?.bytes ?? 0 }, key) }
    return d ?? null
  } catch { return null }
}
async function write(key: string, d: Drawn): Promise<void> {
  try {
    const db = await open()
    if (!db) return
    const t = db.transaction(["pictures", "about"], "readwrite"), about = t.objectStore("about"), [keys, all] = await Promise.all([got(about.getAllKeys()), got(about.getAll())]) as [string[], About[]]
    const mine = d.small.size + d.fine.size + d.thumb.size, old = keys.map((k, i) => ({ k, ...all[i] })).filter((o) => o.k !== key).sort((a, b) => b.at - a.at)
    let bytes = mine, many = 1
    for (const o of old) { bytes += o.bytes; if (++many > MOST || bytes > LONG) { t.objectStore("pictures").delete(o.k); about.delete(o.k) } }
    t.objectStore("pictures").put(d, key); about.put({ at: Date.now(), bytes: mine }, key)
  } catch { /* it is drawn again then */ }
}

/** The demo pictures of grounds, a few KB each (poster/tiles.ts). */
export async function keptTile(key: string): Promise<Blob | undefined> { try { const db = await open(); return db ? await got(db.transaction("tiles").objectStore("tiles").get(key)) as Blob | undefined : undefined } catch { return undefined } }
export async function keepTile(key: string, file: Blob): Promise<void> { try { (await open())?.transaction("tiles", "readwrite").objectStore("tiles").put(file, key) } catch { /* it is drawn again then */ } }

/** Which pictures a comparison has, in the order of its answers: the history knows no texts. */
export async function remember(run: string, keys: (string | null)[]): Promise<void> { try { (await open())?.transaction("runs", "readwrite").objectStore("runs").put(keys, run) } catch { /* it has none then */ } }
export async function forget(run: string): Promise<void> {
  try {
    const db = await open()
    if (!db) return
    const t = db.transaction(["pictures", "about", "runs"], "readwrite"), runs = t.objectStore("runs"), mine = (await got(runs.get(run)) ?? []) as (string | null)[]
    runs.delete(run)
    // another comparison may have asked the same and got the same
    const others = new Set((await got(runs.getAll()) as (string | null)[][]).flat())
    for (const k of mine) if (k && !others.has(k)) { t.objectStore("pictures").delete(k); t.objectStore("about").delete(k) }
  } catch { /* they go in time */ }
}
/** The small pictures of one in the history, as far as this browser has them. */
export async function thumbs(run: string, most: number): Promise<Blob[]> {
  try {
    const db = await open()
    if (!db) return []
    const t = db.transaction(["pictures", "runs"]), keys = ((await got(t.objectStore("runs").get(run)) ?? []) as (string | null)[]).filter((k) => k !== null).slice(0, most)
    return (await Promise.all(keys.map((k) => got(t.objectStore("pictures").get(k)) as Promise<Drawn | undefined>))).flatMap((d) => (d ? [d.thumb] : []))
  } catch { return [] }
}

/** Which page runs: one at a time. */
let one = ""
const watchers = new Set<() => void>(), change = (id: string) => { one = id; for (const f of watchers) f() }
export const runner = {
  subscribe(f: () => void) { watchers.add(f); return () => { watchers.delete(f) } },
  now: () => one,
  take: (id: string) => change(id),
  leave(id: string) { if (one === id) change("") },
}
if (typeof document !== "undefined") document.addEventListener("visibilitychange", () => { if (document.hidden && one) change("") })
