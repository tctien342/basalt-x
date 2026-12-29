/** What the 3D picture shows, worked out from one engine frame. */
import { readSpeed, type Frame } from "@/app/engine"
import { copiesASecond } from "@/lib/copies"
import { hot, slowed } from "@/lib/heat"
import { wall } from "@/lib/guard"
import { indexing } from "@/lib/indexing"
import { computes, type JobDetail, type Overview, type Runner, type Summary } from "@/features/train/domain"
import type { SceneData, Stream } from "./scene"
import { copyLayers, type Copies } from "./shell"
import type { Bench } from "./benches"
import type { Training, TrainingMode } from "./training"
import { DARTS, type Indexed } from "./vectors"

/** How often each sampled expert was used lately, 0..1, on a scale that keeps the quiet ones visible. */
export function heat(recent: readonly number[] | undefined, count: number): number[] {
  const max = Math.max(0, ...(recent ?? []))
  return Array.from({ length: count }, (_, i) => (max > 0 ? Math.sqrt((recent?.[i] ?? 0) / max) : 0))
}

/**
 * The card each block is coloured for. The engine marks a block by where its lookups went, and with hardly any lookups by
 * where copies lie, which turns the whole picture to one card for a moment; so such a map only counts when there is no other.
 */
export function places(map: { tier?: number[]; routed?: number[] } | null | undefined, before: number[]): number[] {
  if (!map?.tier?.length && before.length) return before   // no reading now, as while the model is away: they stay where they were
  const tier = map?.tier ?? [], routed = map?.routed ?? []
  const used = routed.reduce((sum, n) => sum + n, 0) >= 5 * tier.length
  return used || before.length !== tier.length ? tier : before
}

/** What each slot sends through the picture. The rates are full at what one slot reaches on a good day. */
export function streams(f: Frame): Stream[] {
  return (f.slots ?? []).map((s): Stream => {
    const x = s.experts, writes = s.state === "decoding"
    // chosen from the prompt: that is read with all of them
    const own = x && x.of > 0 ? { ...(x.kept < x.of ? { keep: x.auto && !writes ? 1 : x.kept / x.of } : {}), ...(x.k && writes ? { k: x.k } : {}) } : {}
    const more = { ...own, ...(s.loras?.length ? { loras: s.loras.length } : {}) }
    if (s.held) return { mode: "hold", rate: 0 }
    if (s.system) return { mode: s.is_processing ? "read" : "off", rate: s.is_processing ? 1 : 0, system: true }
    if (s.state === "prefill") return { mode: "read", rate: Math.min(1, (readSpeed(f) ?? 0) / 2500), ...more }
    if (s.state === "decoding") return { mode: "write", rate: Math.min(1, (s.tok_s ?? 0) / 100), ...more }
    return { mode: "off", rate: 0 }
  })
}

/** How much of the model is in place, 0..1: it fills while it is loaded or woken, and is empty when there is none. */
export function filled(f: Frame): number {
  if (f.live.state === "unloaded") return 0
  return f.live.state === "loading" && f.live.load?.kind !== "wake" ? Math.max(0, Math.min(1, (f.live.load?.percent ?? 0) / 100)) : 1
}

/** A training the Overview shows. */
export interface Show {
  job: Summary
  /** Beside a running engine: where its second card is. Null when the training has both cards, or none. */
  card: NonNullable<Runner["card"]> | null
  /** It has just ended; its `state` says how. */
  over: boolean
}

/** The training that goes on now: the runner's job, also while it is paused for a chat if it runs beside the engine. */
export function showOf(o: Overview | undefined): Show | null {
  const job = o?.runner.job ? o.jobs.find((j) => j.id === o.runner.job) : undefined
  if (!o || !job || job.kind === "experts") return null          // it trains nothing: the engine is shown as it is
  const card = job.pack ? o.runner.card ?? null : null
  // a job for the night waits for its hours like any other: only one that goes on by itself in a moment is shown as paused
  return o.runner.state === "training" || (card && job.state === "paused" && job.mode === "now") ? { job, card, over: false } : null
}

/** The engine sleeps for this training. While the result is tried it is awake. */
export const rests = (s: Show | null): boolean => !!s && !s.over && !s.card && s.job.state !== "evaluating"

const OVER_MS = 12_000
/** Follows the overview and keeps a training that has ended in the picture for a moment, so that one sees how. */
export function createFollower() {
  let shown = "", ended: { id: string; at: number } | null = null
  return (o: Overview | undefined, now = Date.now()): Show | null => {
    const show = showOf(o)
    if (show) { shown = show.job.id; ended = null; return show }
    const job = o?.jobs.find((j) => j.id === shown)
    if (!job || !["done", "failed", "stopped"].includes(job.state)) return null
    if (ended?.id !== job.id) ended = { id: job.id, at: now }
    if (now - ended.at < OVER_MS) return { job, card: null, over: true }
    shown = ""
    return null
  }
}

/** A trainer that has just gone on with a round may send its names only once that is done: its light needs plates until then. */
const UNNAMED = Array.from({ length: 200 }, (_, i) => ({ key: `#${i}`, learnt: false }))
/** What the picture shows of it. Until the trainer computes it is still loading. */
export function training(show: Show | null, trainer?: JobDetail["trainer"]): Training | null {
  if (!show) return null
  const { job, card, over } = show, p = job.progress, step = p?.step ?? 0, total = p?.total ?? 0, names = trainer?.names ?? p?.names
  const mode: TrainingMode = over ? (job.state as "done" | "failed" | "stopped") : job.state === "evaluating" ? "test" : job.state !== "running" || card === "engine" || card === "returning" ? "rest" : computes(p) ? "learn" : "start"
  return {
    kind: job.pack ? "pack" : "lora", mode, step, done: mode === "test" ? 1 : total > 0 ? Math.min(1, step / total) : 0,
    // a trainer that only counts its names gets plates without their names
    names: !job.pack ? [] : !names ? (mode === "learn" ? UNNAMED : []) : names.each?.map((n) => ({ key: n.name, learnt: n.learnt })) ?? Array.from({ length: names.all }, (_, i) => ({ key: `#${i}`, learnt: i < names.learnt })),
  }
}

/** The n-gram table's row cache for the picture; null when the engine does not count it. */
export function tableRows(f: Frame): { filled: number; ssd: number } | null {
  const t = f.table_rows
  return t && t.room > 0 ? { filled: Math.min(1, t.held / t.room), ssd: t.ssd_share ?? 0 } : null
}

/** The search vectors that are made this moment, for the picture. Until the pace is known a group comes every two seconds; an engine that does not say how deep it computes is taken to use all layers. */
export function indexed(f: Frame): Indexed | null {
  const x = indexing(f)
  return x && { done: Math.min(1, x.done / x.total), pace: (x.per_s ?? DARTS.each / 2) / DARTS.each, depth: x.layers && x.layers[1] > 0 ? x.layers[0] / x.layers[1] : 1 }
}

/**
 * The 2-bit copies for the picture. Measured: the places and the copies as parts of all experts, and how many are used a second. Derived: `layers`, the
 * share of each layer in that use, from the blocks as they are shown (`tier`) and their latest use. Null: the engine has no copies.
 */
export function copies(f: Frame, tier: readonly number[]): Copies | null {
  const c = f.expert_copies
  return c && c.experts > 0 ? { room: Math.min(1, c.room / c.experts), held: Math.min(1, c.held / c.experts), used: copiesASecond(f.copies_lately), layers: copyLayers(tier, f.experts_map?.recent) } : null
}

/** Seconds a sandbox stays in the picture after its last use, as `BENCH_S` in serve/monitor.py. */
const STAYS = 300
/** The sandboxes, each with the slot that writes for it: the one whose request began at the same moment. */
export const benches = (f: Frame): Bench[] => (f.sandboxes ?? []).map((b) => {
  const slot = b.started === null ? -1 : (f.slots ?? []).findIndex((s) => s.is_processing && s.started != null && Math.abs(s.started - b.started!) < 1)
  return { id: b.id, running: b.running, busy: b.busy, slot: slot < 0 ? null : slot, rest: 1 - b.idle_s / STAYS, ran: b.ran }
})

/** All that the picture shows, from one frame. `tier`: from `places`. */
export function sceneData(f: Frame, show: Show | null, trainer: JobDetail["trainer"] | undefined, live: boolean, tier: number[]): SceneData {
  const asleep = rests(show) || f.live.state === "asleep"
  return { tier, heat: heat(asleep ? [] : f.experts_map?.recent, tier.length), streams: asleep ? [] : streams(f), live, training: training(show, trainer), asleep, filled: filled(f), waking: f.live.state === "loading" && f.live.load?.kind === "wake", table: tableRows(f), copies: copies(f, tier), index: indexed(f), hot: hot(slowed(f.hardware)), guard: wall(f.hardware), benches: benches(f) }
}
