/** What the Overview shows, worked out from one engine frame. No React here. */
import type { MetricsRequest } from "@/api/types"
import type { Frame } from "@/app/engine"
import { loss, timeLeft, type JobDetail, type NightWindow } from "@/features/train/domain"
import { clock, duration, fixed, int, isNum, NONE, percent, tokens } from "@/lib/format"
import type { Show } from "@/scene/feed"

export interface Reading { label: string; value: string; unit?: string; note: string; dim?: boolean; tone?: string }

const fresh = (r: MetricsRequest): number | null => (isNum(r.prompt_tokens) && isNum(r.reused) ? Math.max(0, r.prompt_tokens - r.reused) : null)
/** A read this short says nothing about the reading speed. */
const MIN_READ = 512

export function readings(f: Frame): Reading[] {
  const l = f.live, generating = l.state === "generating", reading = l.state === "reading" || (f.slots ?? []).some((s) => s.state === "prefill")
  const lastDecode = f.requests.find((r) => isNum(r.decode_tok_s)), lastRead = f.requests.find((r) => (fresh(r) ?? 0) >= MIN_READ && isNum(r.prompt_ms) && r.prompt_ms > 0)
  const active = l.slots?.active ?? 0, total = l.slots?.total ?? 0, queued = l.queued ?? 0
  const t = f.totals
  return [
    {
      label: "Generating", tone: "text-ember", unit: "tok/s", value: fixed(generating ? l.tok_s : lastDecode?.decode_tok_s), dim: !generating,
      note: generating ? `Now, over ${active} ${active === 1 ? "slot" : "slots"}` : lastDecode ? "Last request" : "No request yet",
    },
    {
      label: "Reading prompts", tone: "text-read", unit: "tok/s", dim: !reading,
      value: int(reading ? l.prefill_tok_s_mean : lastRead ? fresh(lastRead)! / ((lastRead.prompt_ms as number) / 1000) : null),
      note: reading ? "Now, average of this read" : lastRead ? `Last read: ${tokens(fresh(lastRead))} new tokens in ${duration((lastRead.prompt_ms as number) / 1000)}` : "No read yet",
    },
    {
      label: "Prompt from cache", value: percent(t?.reused, t?.prompt, 1).replace("%", ""), unit: "%",
      note: t ? `${tokens(t.reused)} of ${tokens(t.prompt)} tokens, all requests` : "No request yet",
    },
    { label: "Slots in use", value: String(active), unit: `of ${total}`, dim: active === 0, note: queued ? `${queued} waiting` : "Nobody is waiting" },
  ]
}

/** The four readings of a training. Beside a running engine the first two stay the engine's. Nothing is said that the server does not send. */
export function trainingReadings(show: Show, f: Frame, detail?: JobDetail): Reading[] {
  const { job, card } = show, p = job.progress, started = !!p?.step, moving = job.state === "running" && started
  const left: Reading = {
    label: "Time left", value: moving ? timeLeft(p?.eta_s) : NONE, dim: !moving,
    note: !moving ? (job.state === "running" ? "Known after the first step" : "Paused") : job.pack ? "At most: it ends once all are memorised" : isNum(p?.eta_s) ? `Ends about ${clock(Date.now() / 1000 + p.eta_s).replace(/:\d\d$/, "")}` : "",
  }
  const first = detail?.metrics?.train?.[0]?.[1], fell = isNum(first) && isNum(p?.loss) ? first - p.loss : null
  const ofLoss: Reading = {
    label: "Loss", value: loss(p?.loss), dim: !started,
    note: !started ? "Loading the model" : fell === null || p!.step! < 2 ? (job.pack ? "Mean over all names" : "") : `${fell >= 0 ? "Down" : "Up"} ${loss(Math.abs(fell))} from ${loss(first)} at the start`,
  }
  if (job.pack) {
    const n = p?.names, open = n ? n.all - n.learnt : 0
    const learnt: Reading = { label: "Names memorised", tone: "text-ok", value: n ? int(n.learnt) : NONE, unit: n ? `of ${int(n.all)}` : undefined, dim: !n, note: !n ? (started ? "Not sent by this trainer" : "Loading the model") : open ? `${int(open)} still open` : "All of them" }
    return card ? [...readings(f).slice(0, 2), learnt, left]
      : [learnt, ofLoss, { label: "Round", value: started ? int(p?.step) : NONE, unit: isNum(p?.total) ? `of ${int(p.total)}` : undefined, dim: !started, note: started ? "At most" : "None yet" }, left]
  }
  return [
    ofLoss,
    { label: "Step", value: started ? int(p?.step) : NONE, unit: isNum(p?.total) ? `of ${int(p.total)}` : undefined, dim: !started, note: started && isNum(p?.epoch) ? `Pass ${Math.floor(p.epoch) + 1} through the data` : started ? "" : "None yet" },
    { label: "Training speed", tone: "text-ok", unit: "tok/s", value: moving ? int(p?.tok_s) : NONE, dim: !moving, note: moving ? "Tokens it learns from" : "Known after the first step" },
    left,
  ]
}

/** What a message to the engine does while it sleeps for a training. */
export const messageNow = (night?: NightWindow): string =>
  `A message wakes the engine and the training pauses. Waking took 23 to 93 seconds when measured. The training goes on after ${isNum(night?.idle_min) ? `${int(night.idle_min)} idle minutes` : "a while"}.`
/** When a training paused for a chat goes on. */
export const goesOn = (night?: NightWindow): string => `Goes on after ${isNum(night?.resume_after_s) ? `${int(night.resume_after_s)} seconds` : "a while"} without a message.`

/** The moving mean of a noisy curve, weighted to the newest. A gap keeps the last mean. */
export function smooth(values: readonly (number | null)[], keep = 0.85): (number | null)[] {
  let mean = 0, weight = 0
  return values.map((v) => {
    if (v === null) return weight ? mean / weight : null
    mean = keep * mean + (1 - keep) * v; weight = keep * weight + (1 - keep)
    return mean / weight
  })
}
/** An axis just around the values, so that a small fall can be seen. */
export function range(values: readonly (number | null)[]): [number, number] {
  const known = values.filter(isNum)
  if (!known.length) return [0, 1]
  const low = Math.min(...known), high = Math.max(...known), step = [0.02, 0.05, 0.1, 0.2, 0.5, 1, 2, 5].find((s) => (high - low) / s <= 6) ?? 10
  return [Math.max(0, Math.floor(low / step) * step), Math.ceil(high / step + 1e-6) * step]
}

export interface Room { card0: number; card1: number; total: number }

/** How many experts each card has room for, and how many there are. (The map's own marks are not a count: see `places`.) */
export function room({ engine: e }: Frame): Room | null {
  if (!isNum(e.expert_slots) || !isNum(e.expert_total) || !e.expert_total) return null
  const card0 = isNum(e.expert_slots_primary) ? Math.min(e.expert_slots_primary, e.expert_slots) : e.expert_slots
  return { card0, card1: e.expert_slots - card0, total: e.expert_total }
}

/** The last 60 readings, padded so that the newest is at the right. */
export function last60(values: readonly (number | null)[] | undefined): (number | null)[] {
  const v = (values ?? []).slice(-60)
  return [...Array<null>(60 - v.length).fill(null), ...v]
}

/** Reading of all slots: their sum, and the engine's own mean for the time before this page was open. */
export function readAll(mean: readonly (number | null)[] | undefined, slots: readonly (number | null)[][]): (number | null)[] {
  return last60(mean).map((v, i) => (slots[0]?.[i] == null ? v : slots.reduce((sum, s) => sum + (s[i] ?? 0), 0)))
}

export const requestRead = fresh
