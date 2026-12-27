/**
 * GET and POST /v1/engine/profile, made up for the development page: a window of 48 layers with about the times of a real one,
 * and a measurement that takes its course. Nothing here is a measurement.
 */
import type { ProfileLayer, ProfileResponse, ProfileResult, ProfileSample, ProfileSpan } from "../src/api/types"

export type Show = "ready" | "empty" | "waiting" | "running" | "refused" | "broken" | "cannot" | "old"
const LAYERS = 48, kind = (i: number) => (i % 4 === 3 ? "attention" : "gdn")
const noise = (n: number) => { const x = Math.sin(n * 127.1) * 43758.5453; return x - Math.floor(x) }
const sum = (l: readonly number[]) => l.reduce((a, b) => a + b, 0), round = (v: number, digits = 3) => +v.toFixed(digits)

/** One window; `slow` makes the CPU slower, so that two results differ. */
export function windowOf(seed: number, slow = 1): ProfileSample {
  const spans: ProfileSpan[] = [], put = (lane: string, stage: string, layer: number, from: number, ms: number) => { spans.push([lane, stage, layer, round(from), round(from + ms)]); return from + ms }
  const vary = (i: number, k: number, by = 0.25) => 1 - by + 2 * by * noise(seed * 977 + i * 13 + k * 101)
  let reads = 0.02
  for (let i = 0; i < 6; i++) reads = put("ssd", "ngram", -1, reads + 0.03, 0.2 * vary(i, 9)) + 0.02
  let t = put("gpu0", "ngram_wait", -1, 0, 0.3 * vary(0, 8))
  for (let i = 0; i < LAYERS; i++) {
    t = put("gpu0", "mixer", i, t, (kind(i) === "attention" ? 0.38 : 0.16) * vary(i, 1, 0.1))
    t = put("gpu0", "router", i, t, 0.09 * vary(i, 2, 0.1))
    const second = put("gpu1", "experts1", i, t + 0.02, 0.27 * vary(i, 5)), cpu = put("cpu", "cpu", i, t + 0.03, (0.1 + 0.42 * noise(i + 5)) * slow * vary(i, 6, 0.15))
    t = put("gpu0", "shared", i, t, 0.035 * vary(i, 3, 0.1))
    t = put("gpu0", "experts0", i, t, 0.133 * vary(i, 4))
    const last = Math.max(second, cpu)
    if (last > t) t = put("gpu0", "wait", i, t, last - t)
    t = put("gpu0", "other", i, t, 0.012)
  }
  t = put("gpu0", "head", -1, t, 0.9 * vary(0, 10, 0.05))
  t = put("gpu0", "draft", -1, t, 2.8 * vary(0, 11, 0.1))
  t = put("cpu", "upkeep", -1, t, 0.7 * vary(0, 12))
  t = put("cpu", "between", -1, t, 0.35)
  return { ms: round(t), rows: 6, tokens: 5, spans }
}

/** The means of eight windows, worked out as the server does. */
export function resultOf(seed: number, more: Partial<ProfileResult> = {}, slow = 1): ProfileResult {
  const all = Array.from({ length: 8 }, (_, i) => windowOf(seed + i + 1, slow)), mean = (pick: (s: ProfileSpan) => boolean) => round(sum(all.flatMap((w) => w.spans.filter(pick).map((s) => s[4] - s[3]))) / all.length)
  const ms = round(sum(all.map((w) => w.ms)) / all.length), waits = (id: string) => id === "wait" || id === "ngram_wait", beside = ["experts1", "cpu", "ngram"]
  const lane = (id: string, name: string) => ({ id, name, busy: mean((s) => s[0] === id && !waits(s[1])), wait: mean((s) => s[0] === id && waits(s[1])) })
  const ids = [...new Map(all[0].spans.map((s) => [s[1], s[0]]))], wait = mean((s) => s[1] === "wait"), part = (i: number, id: string) => mean((s) => s[2] === i && s[1] === id)
  return {
    at: Date.now() / 1000 - 180, model: "code-lead", expert_mode: "code", adapters: ["ucen", "frontier-distill"], windows: 64, rows: 5.7, tokens: 4.6, drafted: 4.7, ms,
    lanes: [lane("gpu0", "RTX 5060 Ti"), lane("gpu1", "RTX 3090"), lane("cpu", "CPU"), { ...lane("ssd", "SSD"), reads: 31, mib: 1.4, copies_mib: 12.3 }],
    stages: ids.map(([id, on]) => ({ id, lane: on, ms: mean((s) => s[1] === id), path: !beside.includes(id) })), wait_for: { gpu1: round(wait * 0.35), cpu: round(wait * 0.65) },
    layers: Array.from({ length: LAYERS }, (_, i) => ({ ...Object.fromEntries(["mixer", "router", "shared", "experts0", "wait", "experts1", "cpu"].map((id) => [id, part(i, id)])), kind: kind(i) }) as ProfileLayer),
    by_rows: [{ rows: 1, windows: 9, ms: 20.6, tokens: 1 }, { rows: 2, windows: 4, ms: 24.1, tokens: 1.8 }, { rows: 4, windows: 7, ms: 31.2, tokens: 3.1 }, { rows: 6, windows: 15, ms: 37.4, tokens: 4.9 }, { rows: 8, windows: 29, ms: 42.8, tokens: 6.2 }],
    sample: all[0], ...more,
  }
}

/** The engine's side: what it answers, and a measurement that waits, runs at 20 windows a second and ends. */
export function profiler(show: Show) {
  let result = show === "empty" || show === "waiting" ? null : resultOf(1), began = show === "waiting" || show === "running" ? 0 : -1, want = 64, turn = 1
  const error = (status: number, message: string) => new Response(JSON.stringify({ error: { message } }), { status, headers: { "Content-Type": "application/json" } })
  return {
    /** An answer to a request at `t` seconds; `windows`: what a POST asks for. */
    answer(t: number, windows?: number): Response | ProfileResponse {
      if (show === "old") return error(404, "not found")
      if (show === "broken") return error(503, "the engine is starting")
      if (show === "cannot") return { available: false, why: "This engine was built without the profile. A build from today on has it." }
      if (windows !== undefined) {
        if (windows && show === "refused") return error(409, "two replies are being written; measure when only one is")
        began = windows ? t : -1; want = windows || want
      }
      // the page can be opened in these two and stay there
      const held = (show === "waiting" || show === "running") && began === 0, done = began < 0 ? 0 : held ? (show === "running" ? 23 : 0) : Math.min(want, Math.floor(Math.max(0, t - began - 1.5) * 20))
      if (began >= 0 && done >= want) { began = -1; result = resultOf(++turn * 10, { at: Date.now() / 1000, windows: want, expert_mode: null }, 1.25) }
      return { available: true, state: began < 0 ? "off" : done ? "running" : "waiting", want, done: began < 0 ? 0 : done, result }
    },
  }
}
