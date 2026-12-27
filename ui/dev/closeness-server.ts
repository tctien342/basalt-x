/** `/v1/alias-check` with made-up figures for `/dev/think.html#/models/aliases/m-fast`: a test takes ten seconds. */
const m = (mean: number, se = mean / 7) => ({ mean, se })
const figures = (kld: number, lost: number, texts = 12) => ({ texts, kld: m(kld), noise: m(0.0024), same: m(0.984 - lost, 0.006), noise_same: m(0.984, 0.004), nll: m(kld * 1.3), noise_nll: m(0.0004) })
const shown = [{ kind: "vi", before: "Bầu trời có màu xanh vì ánh sáng", original: { text: " xanh", p: 0.47 }, path: { text: " mặt", p: 0.44 }, kld: 0.11, again: false }, { kind: "code", before: "def merge(intervals):\n    if not intervals:", original: { text: "\n", p: 0.52 }, path: { text: " return", p: 0.5 }, kld: 0.06, again: true }, { kind: "en", before: "The treaty was signed in", original: { text: " Paris", p: 0.58 }, path: { text: " the", p: null }, kld: 0.05, again: null }]
const path = (kld: number, lost: number, verdict: string, copies: object) => ({ ...figures(kld, lost), kinds: { vi: figures(kld * 1.5, lost * 1.4, 4), code: figures(kld * 0.6, lost * 0.5, 4), en: figures(kld * 0.9, lost, 4) }, covered: 0.968, worst: kld * 14, tokens: 240, copies, verdict, why: null, examples: { changed: 8, tokens: 240, shown } })

export function closenessServer() {
  let since = 0, asked: object = {}, quick = false
  const measured = { missed_q2: "all", prompt_mode: "performance", adaptive_k: 12 }
  const result = (settings: object, at: number) => ({ asked: settings, settings, at, seconds: 61, upper: false, outdated: false, paths: {
    reading: path(0.0062, 0.017, "small", { used: 0, read_used: 41_210 }), writing: path(0.0071, 0.019, "small", { used: 18_340, read_used: 0 }), alias: path(0.0118, 0.031, "small", { used: 18_122, read_used: 41_377 }) } })
  let kept = result(measured, Date.now() / 1000 - 900)
  const passes = ["scout", "original", "reading", "writing", "alias", "again"], of = 1440
  return {
    answer(method: string, url: string, body: { settings?: object; quick?: boolean }) {
      if (url.endsWith("/cancel")) since = 0
      else if (method === "POST") { since = Date.now(); asked = body.settings ?? {}; quick = body.quick ?? false }
      const part = since ? (Date.now() - since) / 10_000 : 0
      if (part >= 1) { since = 0; const r = result(asked, Date.now() / 1000); kept = quick ? { ...r, quick, original_at: r.at - 3000, paths: { alias: { ...r.paths.alias, tokens: 120 } } } as unknown as typeof r : r }
      return { available: true, failed: null, results: { "m-fast": kept }, running: since ? { alias: "m-fast", asked, pass: passes[Math.floor(part * 6)], done: Math.floor(part * of), of, since: since / 1000, held: false, examples: part > 0.4 ? { changed: 2, tokens: 60, shown: shown.slice(0, 2) } : null } : null }
    },
  }
}
