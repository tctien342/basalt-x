/** A made-up `/v1/caches` for show.html#/engine/cache: a reset empties its row and it fills again. `caches=up|unloaded|refused|old`; the expert matrix is random. */
import type { CacheRow, CachesResponse } from "../src/api/types"

const G = 1024 ** 3, M = 1024 ** 2, PAIRS = 24_576
const ROWS: CacheRow[] = [
  { key: "chats-gpu", place: "vram", bytes: 1.9 * G, room: 4.6 * G, entries: 3, most: 6, filling_s: 14_000, reset: true },
  { key: "chats-ram", place: "ram", bytes: 11.4 * G, room: 32 * G, entries: 6, most: 8, oldest_s: 5400, filling_s: 14_000, reset: true },
  { key: "chats-ssd", place: "ssd", bytes: 52.6 * G, room: 100 * G, entries: 214, oldest_s: 4 * 86_400, filling_s: 14_000, reset: true },
  { key: "prompt-starts", place: "ssd", bytes: 1.3 * G, room: 0, entries: 9, oldest_s: 86_400, filling_s: 14_000, reset: true },
  { key: "expert-profile", place: "vram", bytes: 24.1 * G, room: 24.1 * G, entries: 9780, most: PAIRS, hits: 8.1e6, asked: 9.7e6, filling_s: 14_000, note: "learned", reset: true },
  { key: "expert-copies", place: "ram", bytes: 23.2 * G, room: 24 * G, entries: 15_230, most: 15_744, hits: 510_000, asked: 590_000, filling_s: 14_000, reset: true },
  { key: "experts-kept", place: "ram", bytes: 57.2 * G, room: 57.2 * G, entries: PAIRS, filling_s: 14_000, note: "stays", reset: false },
  { key: "ngram-rows", place: "ram", bytes: 640 * M, room: 675 * M, entries: 7_450_000, most: 7_864_320, hits: 41e6, asked: 46e6, filling_s: 14_000, reset: true },
  { key: "pictures", place: "ram", bytes: 38 * M, room: 256 * M, entries: 5, hits: 12, asked: 17, filling_s: 14_000, reset: true },
  { key: "documents", place: "ram", bytes: 3 * M, room: 0, entries: 2, most: 32, reset: true },
  { key: "picture-files", place: "ssd", bytes: 41 * M, room: G, entries: 6, reset: true },
  { key: "knowledge-vectors", place: "ssd", bytes: 88 * M, room: 0, entries: 45_120, reset: true },
  { key: "gpu-programs", place: "ssd", bytes: 391 * M, room: 0, entries: 1204, reset: false, why: "The running engine uses them. Unload the model first." },
]
const OWN = new Set(["documents", "picture-files", "knowledge-vectors", "gpu-programs"])

export function cacheStore(kind: string) {
  const emptied = new Map<string, number>()
  return {
    list(now: number): CachesResponse {
      const rows = ROWS.filter((r) => kind !== "unloaded" || OWN.has(r.key)).map((r) => {
        const at = emptied.get(r.key), part = at === undefined ? 1 : Math.min(1, (now - at) / 90)
        if (at === undefined) return r
        if (r.key === "expert-profile") return { ...r, note: "shipped", hits: 0, asked: 0, filling_s: now - at }
        return { ...r, bytes: r.bytes * part, entries: Math.round((r.entries ?? 0) * part), hits: r.hits && Math.round(r.hits * part * 0.5), asked: r.asked && Math.round(r.asked * part), oldest_s: r.oldest_s && now - at, filling_s: r.filling_s && now - at }
      })
      return { engine: kind === "unloaded" ? "unloaded" : "up", caches: rows, places: { vram: { total: 31.9 * G, used: 31.1 * G }, ram: { total: 200 * G, used: 128 * G }, ssd: { total: 1860 * G, used: 1210 * G } } }
    },
    reset(key: string, now: number) {
      const row = ROWS.find((r) => r.key === key), freed = key === "expert-profile" ? 0 : row?.bytes ?? 0
      emptied.set(key, now)
      return { key, freed }
    },
    matrix() {
      const home = Uint8Array.from({ length: PAIRS }, (_, i) => { const x = ((i * 2654435761) >>> 0) / 2 ** 32; return x < 0.14 ? 0 : x < 0.4 ? 1 : 2 }), heat = Uint8Array.from({ length: PAIRS }, (_, i) => (home[i] < 2 ? 60 + ((i * 7919) % 190) : (i * 104_729) % 70))
      const b64 = (a: Uint8Array) => btoa(Array.from(a, (c) => String.fromCharCode(c)).join("")), n = (p: number) => home.reduce((k, h) => k + (h === p ? 1 : 0), 0)
      return { layers: 48, experts: 512, seq: 1, home: b64(home), heat: b64(heat), counts: { gpu0: n(0), gpu1: n(1), cpu: n(2), cpu_cached: 0, disk: 0 }, window_s: 74 }
    },
  }
}
