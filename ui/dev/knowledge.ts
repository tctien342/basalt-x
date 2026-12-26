/**
 * Knowledge sources made up for the development page (show.tsx): some that are read, and one whose passages get their search vectors. Nothing here is a measurement.
 * `index`: none | 5 | 45 | 98 (percent done when the page opens) | waits (for a request) | cards (the cards are in use) | end (done after 6 s). `reading`: how many sources are read, 0 to 4.
 */
export interface Know { index: string; reading: number }
const TOTAL = 4823, PER_S = 12

/** `asked`: a request is at work, and the vectors wait for it. */
export function knowledge({ index, reading }: Know, t: number, asked: boolean) {
  const from = index === "none" ? TOTAL : index === "end" ? TOTAL - 6 * PER_S : Math.floor((TOTAL * (index === "waits" || index === "cards" ? 45 : Number(index))) / 100)
  const waits = index === "cards" ? "the cards are in use" : index === "waits" || asked ? "a request is running" : null
  const done = Math.min(TOTAL, from + (waits ? 0 : Math.floor((t * PER_S) / 8) * 8)), left = TOTAL - done
  const now = left ? { source: "nextjs", name: "Next.js Documentation", done, total: TOTAL, per_s: PER_S + 0.2 * Math.round(Math.sin(t)), waits, layers: [16, 48] } : null
  const at = Date.now() / 1000, making = (n: number, next: boolean) => (n && now ? { left: n, per_s: now.per_s, waits, next } : null)
  const source = (id: string, name: string, link: string | null, pages: number, passages: number, vectors: number, more: object = {}) => ({
    id, name, kind: link ? "link" : "upload", link, how: "its list of pages", licence: "MIT", commit: null, every_h: 24, pages, chars: pages * 9200, version: 3, changed: at - 7200, note: "", created: at - 90_000,
    state: "idle", progress: null, last: { at: at - 3600, ok: true, changed: 4, seconds: 31 }, next: at + 80_000, subject: name, learn: null, learnt: null, writing: null, waits: null, wants_pack: false, trainable: true, why_not: null, origin_note: null,
    index: { state: "ready", passages, vectors, at: at - 3000, error: null, making: making(passages - vectors, id !== "nextjs") }, looked_up_by: [], about: "", ...more })
  const read = (i: number, of: number) => {
    if (i >= reading) return {}
    const n = Math.floor(t * (1.3 + 0.7 * i) + of * [0.12, 0.6, 0, 0.35][i]) % of
    return i === 2 && t < 4 ? { state: "checking", progress: { done: 0, total: 0 } } : { state: "checking", progress: { done: n, total: of } }
  }
  const sources = [
    source("nextjs", "Next.js Documentation", "https://nextjs.org/docs", 412, TOTAL, done, { looked_up_by: ["code-lead", "assistant"], about: "Next.js 16: routing, caching, configuration and the API reference" }),
    source("gpui", "gpui.rs", "https://www.gpui.rs", 21, 280, now ? 0 : 280, read(0, 64)),
    source("engine", "Engine docs", null, 38, 1894, 1894, { origin_note: "claude", trainable: false, why_not: "text by Claude is in it, and that must not become training text", looked_up_by: ["assistant"] }),
    source("gdb", "GDB manual (Guix mirror)", "https://guix.example/manual/gdb", 310, 1629, 1629, { ...read(1, 310), looked_up_by: ["reverse-engineer"] }),
    source("radare", "radare2 book", "https://book.example/radare2", 190, 1502, 1502, read(2, 190)),
    source("yara", "YARA docs", "https://yara.example/docs", 44, 499, 499, read(3, 44)),
  ]
  const detail = (id: string) => {
    const s = sources.find((x) => x.id === id)
    return s && { ...s, checks: [s.last], versions: [{ v: 3, at: s.changed, pages: s.pages, commit: null, new: 0, changed: 4, removed: 0 }], page_list: Array.from({ length: 30 }, (_, i) => ({ key: `p${i}`, title: `Page ${i + 1} of ${s.name}`, sha: `s${i}`, chars: 9200, fetched: s.changed, error: null, url: null })), pack: null, names: [], sample: [] }
  }
  return { now, detail, overview: { available: true, reason: null, sources, files: [".md", ".pdf"], upload_mib: 64, languages: { en: "English" }, trained: ["en"], who: null } }
}
