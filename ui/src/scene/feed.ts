/** What the 3D picture shows, worked out from one engine frame. */
import type { Frame } from "@/app/engine"
import type { Overview, Summary } from "@/features/train/domain"
import type { Stream, Training } from "./scene"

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
  const tier = map?.tier ?? [], routed = map?.routed ?? []
  const used = routed.reduce((sum, n) => sum + n, 0) >= 5 * tier.length
  return used || before.length !== tier.length ? tier : before
}

/** What each slot sends through the picture. The rates are full at what one slot reaches on a good day. */
export function streams(f: Frame): Stream[] {
  return (f.slots ?? []).map((s) => {
    if (s.state === "prefill") return { mode: "read", rate: Math.min(1, (f.live.prefill_tok_s_mean ?? 0) / 2500) }
    if (s.state === "decoding") return { mode: "write", rate: Math.min(1, (s.tok_s ?? 0) / 100) }
    return { mode: "off", rate: 0 }
  })
}

/** The job that holds the engine's cards, if there is one. */
export const trainingJob = (o: Overview | undefined): Summary | null =>
  (o?.runner?.state === "training" ? o.jobs.find((j) => j.id === o.runner.job) : null) ?? null

/** What the picture shows of it. Before the first step the trainer is still loading. */
export function training(job: Summary | null): Training | null {
  if (!job) return null
  const step = job.progress?.step ?? 0, total = job.progress?.total ?? 0, done = total > 0 ? Math.min(1, step / total) : 0
  if (job.state === "evaluating") return { mode: "test", done: 1 }
  if (job.state === "running") return { mode: step > 0 ? "learn" : "start", done }
  return { mode: "rest", done }
}
