/** What the Overview shows, worked out from one engine frame. No React here. */
import type { MetricsRequest } from "@/api/types"
import { readSpeed, waiting, type Frame } from "@/app/engine"
import type { Tone } from "@/components/ui/badge"
import { CARD_TEXT, cardsText, computes, loss, speedText, stateWord, timeLeft, type JobDetail, type NightWindow } from "@/features/train/domain"
import { ago, aliasName, clock, duration, fixed, int, isNum, NONE, percent, tokens } from "@/lib/format"
import { doneText, indexing, paceText, waitsFor } from "@/lib/indexing"
import { clientRequests, noneListed } from "@/lib/requests"
import type { Show } from "@/scene/feed"

export interface Reading { label: string; value: string; unit?: string; note: string; dim?: boolean; tone?: string }

const fresh = (r: MetricsRequest): number | null => (isNum(r.prompt_tokens) && isNum(r.reused) ? Math.max(0, r.prompt_tokens - r.reused) : null)
/** A read this short says nothing about the reading speed. */
const MIN_READ = 512
/** And an answer this short nothing about the writing speed. */
const MIN_WRITTEN = 16

export function readings(f: Frame): Reading[] {
  const l = f.live, generating = l.state === "generating", reading = (l.state === "reading" && !(f.slots ?? []).some((s) => s.system && s.is_processing)) || (f.slots ?? []).some((s) => s.state === "prefill" && !s.system)
  const asked = clientRequests(f.requests), lastDecode = asked.find((r) => isNum(r.decode_tok_s) && (r.output_tokens ?? 0) >= MIN_WRITTEN), lastRead = asked.find((r) => (fresh(r) ?? 0) >= MIN_READ && isNum(r.prompt_ms) && r.prompt_ms > 0)
  const judging = (f.slots ?? []).filter((s) => s.system && s.is_processing).length
  const active = Math.max(0, (l.slots?.active ?? 0) - judging), total = (l.slots?.total ?? 0) - (l.slots?.system ?? 0), queued = waiting(l), own = (f.slots ?? []).filter((s) => s.background).length
  const t = f.totals
  return [
    {
      label: "Generating", tone: "text-ember", unit: "tok/s", value: fixed(generating ? l.tok_s : lastDecode?.decode_tok_s), dim: !generating,
      note: generating ? `${own && own === active ? "Background work" : "Now"}, over ${active} ${active === 1 ? "slot" : "slots"}` : lastDecode ? "Last answer" : asked.length ? "No answer long enough to tell" : noneListed(f.requests),
    },
    {
      label: "Reading prompts", tone: "text-read", unit: "tok/s", dim: !reading,
      value: int(reading ? readSpeed(f) : lastRead ? fresh(lastRead)! / ((lastRead.prompt_ms as number) / 1000) : null),
      note: reading ? (isNum(f.reading) ? "Now, over the last seconds" : "Now, average of this read") : lastRead ? `Last read: ${tokens(fresh(lastRead))} new tokens in ${duration((lastRead.prompt_ms as number) / 1000)}` : asked.length ? "No prompt long enough to tell" : noneListed(f.requests),
    },
    {
      label: "Prompt from cache", value: percent(t?.reused, t?.prompt, 1).replace("%", ""), unit: "%",
      note: t ? `${tokens(t.reused)} of ${tokens(t.prompt)} tokens, all requests` : "No request since the start",
    },
    { label: "Slots in use", value: String(active), unit: `of ${total}`, dim: active === 0, note: [own ? `${own} of them background work` : "", judging ? "System slot is deciding" : "", queued ? `${queued} waiting` : own || judging ? "" : "Nobody is waiting"].filter(Boolean).join(", ") },
  ]
}

export interface Doing { word: string; tone: Tone; busy: boolean; detail: string; /** 0..1 while something with a known end goes on. */ part?: number }
const several = (n: number, one: string, more = `${one}s`) => `${int(n)} ${n === 1 ? one : more}`

/** Whether nothing runs but the server's own work. */
const onlyOwn = (at: { background?: string | null; is_processing?: boolean }[]) => at.some((s) => s.background) && at.every((s) => s.background || !s.is_processing)

/** The background work that stands still, in a slot or without one. */
function stillText(f: Frame): string {
  const n = (f.slots ?? []).filter((s) => s.held).length + (f.live.slots?.aside ?? 0)
  return n ? `${several(n, "background task stands", "background tasks stand")} still` : ""
}

/** What the engine does this moment, as one says it: the words to the 3D picture. */
export function doing(f: Frame, now = Date.now() / 1000): Doing {
  const l = f.live, slots = f.slots ?? [], held = slots.filter((s) => s.held).length, at = slots.filter((s) => !s.held)
  const judging = at.some((s) => s.system && s.is_processing), read = at.filter((s) => s.state === "prefill" && !s.system), write = at.filter((s) => s.state === "decoding").length, queued = waiting(l)
  const standing = stillText(f)
  const say = (word: string, tone: Tone, busy: boolean, ...detail: string[]): Doing => ({ word, tone, busy, detail: detail.filter(Boolean).join(" · ") })
  if (l.state === "loading") {
    const p = l.load?.percent, gib = l.load?.gib
    if (l.load?.kind === "wake") return say("Waking up", "read", true, "Its experts go back onto the cards")
    return { ...say("Loading", "read", true, isNum(p) ? `${int(p)}% of the model is in place` : "Opening the model", isNum(gib) && gib > 0 ? `${fixed(gib, 1)} GiB` : ""), ...(isNum(p) ? { part: p / 100 } : {}) }
  }
  if (l.state === "asleep") return say("Asleep", "neutral", false, "The next request wakes it")
  if (l.state === "unloaded") return say("No model", "neutral", false, "Load one on the Engine page")
  const first = read[0], one = read.length === 1 && isNum(first.prompt_tokens) && first.prompt_tokens > 0
  const reads = one ? `${tokens(first.prompt_tokens)} tokens for ${aliasName(first.model, f.engine.model)}, ${percent(first.prefill_done ?? 0, first.prompt_tokens)}` : read.length ? several(read.length, "prompt") : ""
  const part = one ? { part: Math.min(1, (first.prefill_done ?? 0) / first.prompt_tokens!) } : {}, waits = [onlyOwn(at) ? "background work" : "", queued ? `${int(queued)} waiting` : ""].filter(Boolean).join(" · ")
  if (read.length && write) return { ...say("Reading and writing", "read", true, reads, `${several(write, "answer")} beside it`, standing, waits), ...part }
  if (read.length) return { ...say("Reading", "read", true, reads, standing, waits), ...part }
  if (write) return say("Writing", "ember", true, several(write, "answer"), standing, waits)
  if (judging) return say("Deciding", "read", true, "A quick yes or no in the system slot", standing, waits)
  if (held) return say("Standing still", "warn", false, standing, "It goes on after your request")
  const x = indexing(f), rests = f.live.indexing
  if (x) return { ...say("Indexing", "index", true, `${x.name}, ${doneText(x)}`, paceText(x.per_s)), part: x.done / x.total }
  const last = clientRequests(f.requests)[0]?.time
  return say("Ready", "ok", false, isNum(last) ? `Last request ${ago(last, now)}` : noneListed(f.requests), standing, rests?.waits ? `Indexing ${rests.name} ${waitsFor(rests.waits) ? `waits: ${waitsFor(rests.waits)}` : "goes on in a moment"}` : "")
}

/** One thing the engine does. `rate`: 0..1, how fast. */
export interface Act extends Doing { figure?: string; unit?: string; rate?: number }

/** What the engine does, one by one: reading and writing are two things when both go on. All else is what `doing` says. */
export function acts(f: Frame, now = Date.now() / 1000): Act[] {
  const d = doing(f, now), all = (f.slots ?? []).filter((s) => !s.held), at = all.filter((s) => !s.system), read = at.filter((s) => s.state === "prefill"), write = at.filter((s) => s.state === "decoding").length
  if (f.live.state === "asleep" || f.live.state === "loading" || f.live.state === "unloaded" || !(read.length + write)) {
    const x = d.tone === "index" ? f.live.indexing : null
    if (x) return [{ ...d, figure: int(x.done), unit: [`of ${int(x.total)}`, paceText(x.per_s)].filter(Boolean).join(", "), detail: x.name }]
    return [{ ...d, ...(d.part !== undefined ? { figure: percent(d.part, 1) } : {}) }]
  }
  const queued = waiting(f.live)
  const rest = [all.length > at.length && all.some((s) => s.system && s.is_processing) ? "a decision beside it" : "", onlyOwn(at) ? "background work" : "", stillText(f), queued ? `${int(queued)} waiting` : ""], out: Act[] = [], first = read[0]
  if (read.length) {
    const one = read.length === 1 && isNum(first.prompt_tokens) && first.prompt_tokens > 0, speed = readSpeed(f)
    const part = one ? Math.min(1, (first.prefill_done ?? 0) / first.prompt_tokens!) : undefined
    out.push({ word: "Reading", tone: "read", busy: true, ...(part !== undefined ? { part, figure: percent(part, 1) } : isNum(speed) && speed > 0 ? { figure: int(speed), unit: "tok/s" } : {}), rate: (speed ?? 0) / 2500,
      detail: [one ? `${tokens(first.prompt_tokens)} tokens for ${aliasName(first.model, f.engine.model)}` : several(read.length, "prompt"), ...(write ? [] : rest)].filter(Boolean).join(" · ") })
  }
  if (write) out.push({ word: "Writing", tone: "ember", busy: true, ...(isNum(f.live.tok_s) && f.live.tok_s > 0 ? { figure: fixed(f.live.tok_s, 0), unit: "tok/s" } : {}), rate: (f.live.tok_s ?? 0) / 120, detail: [several(write, "answer"), ...rest].filter(Boolean).join(" · ") })
  return out
}

/** The training as one of the things that go on. `alone`: the engine itself is at rest, so the training is what there is to say. */
export interface Training extends Act { id: string; name: string; alone: boolean; /** Its speed and cards while it computes. */ pace?: string }
export function trainingNow(show: Show, f: Frame, night?: NightWindow): Training {
  const { job, card, over } = show, p = job.progress, { word, tone, live } = stateWord(job.state, job.mode), n = p?.names
  const said = over ? ({ done: "Training done", failed: "Training failed", stopped: "Training stopped" } as Record<string, string>)[job.state] ?? word
    : job.state === "running" && !computes(p) ? "Training starts" : job.state === "paused" ? "Training paused" : word
  const pace = !over && job.state === "running" && (p?.tok_s ?? 0) > 0 ? [speedText(p), cardsText(p)].filter(Boolean).join(" ") : undefined
  const detail = over ? (job.state === "failed" ? job.why ?? "" : "") : card === "engine" ? (job.state === "paused" ? goesOn(night) : "") : card ? CARD_TEXT[card] : ""
  const part = job.pack ? (n?.all ? n.learnt / n.all : 0) : isNum(p?.step) && p?.total ? p.step / p.total : 0
  return { id: job.id, name: job.name, word: said, tone, busy: !over && !!live, detail, part, pace, alone: ["Ready", "Indexing", "Asleep"].includes(doing(f).word) }
}

/** The four readings of a training. Beside a running engine the first two stay the engine's. Nothing is said that the server does not send. */
export function trainingReadings(show: Show, f: Frame, detail?: JobDetail): Reading[] {
  const { job, card } = show, p = job.progress, started = !!p?.step, moving = job.state === "running" && computes(p), early = computes(p) ? `In the first ${job.pack ? "round" : "step"}` : "Loading the model"
  const left: Reading = {
    label: "Time left", value: moving ? timeLeft(p?.eta_s) : NONE, dim: !moving || !isNum(p?.eta_s),
    note: job.state !== "running" ? "Paused" : !moving || !isNum(p?.eta_s) ? (job.pack ? "Known after the first batch" : "Known after the first step") : job.pack ? "At most: it ends once all are memorised" : isNum(p?.eta_s) ? `Ends about ${clock(Date.now() / 1000 + p.eta_s).replace(/:\d\d$/, "")}` : "",
  }
  const first = detail?.metrics?.train?.[0]?.[1], fell = isNum(first) && isNum(p?.loss) ? first - p.loss : null
  const ofLoss: Reading = {
    label: "Loss", value: loss(p?.loss), dim: !started,
    note: !started ? early : fell === null || p!.step! < 2 ? (job.pack ? "Mean over all names" : "") : `${fell >= 0 ? "Down" : "Up"} ${loss(Math.abs(fell))} from ${loss(first)} at the start`,
  }
  if (job.pack) {
    const n = p?.names ?? detail?.trainer?.names, open = n ? n.all - n.learnt : 0
    const learnt: Reading = { label: "Names memorised", tone: "text-ok", value: n ? int(n.learnt) : NONE, unit: n ? `of ${int(n.all)}` : undefined, dim: !n, note: !n ? (started ? "Not sent by this trainer" : early) : open ? `${int(open)} still open` : "All of them" }
    const r = p?.round?.all ? p.round : null, running = r ? (p?.step ?? 0) + 1 : p?.step
    return card ? [...readings(f).slice(0, 2), learnt, left]
      : [learnt, ofLoss, { label: "Round", value: r || started ? int(running) : NONE, unit: isNum(p?.total) ? `of ${int(p.total)}` : undefined, dim: !(r || started), note: r ? `${percent(Math.min(1, r.done / r.all))} of it done` : started ? "At most" : "None yet" }, left]
  }
  return [
    ofLoss,
    { label: "Step", value: started ? int(p?.step) : NONE, unit: isNum(p?.total) ? `of ${int(p.total)}` : undefined, dim: !started, note: started && isNum(p?.epoch) ? `Pass ${Math.floor(p.epoch) + 1} through the data` : started ? "" : "None yet" },
    { label: "Training speed", tone: "text-ok", unit: "tok/s", value: moving ? int(p?.tok_s) : NONE, dim: !moving, note: moving ? "Tokens it learns from" : "Known after the first step" },
    left,
  ]
}

/** What a message to the engine does while it sleeps for a training. */
export const messageNow = (night?: NightWindow, pack = false): string => {
  const idle = isNum(night?.idle_min) ? `${int(night.idle_min)} idle minutes` : "a while"
  return `A message wakes the engine and the training pauses. Waking took 15 to 25 seconds when measured. The training goes on ${pack && night?.night_cards === "both" ? `on one card after a short rest, and with both after ${idle}` : `after ${idle}`}.`
}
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
/** What a card of the picture is called: the engine counts them in its own order, the panels by their number in the machine. */
export const cardName = (f: Frame, i: number): string => `Card ${f.hardware?.gpus?.[i]?.index ?? i}`

export function room({ engine: e, hardware }: Frame): Room | null {
  if (!isNum(e.expert_slots) || !isNum(e.expert_total) || !e.expert_total) return null
  const held = hardware?.gpus?.map((g) => g.expert_slots)      // now: the cards lend places to conversations
  if (held?.length === 2 && isNum(held[0]) && isNum(held[1])) return { card0: held[0], card1: held[1], total: e.expert_total }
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
