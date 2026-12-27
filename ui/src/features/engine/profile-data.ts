/** The Profile view without React: words, shares, the sentence, comparing, the copied table, and the time line's geometry. */
import type { ProfileLane, ProfileResult, ProfileSample, ProfileSpan, ProfileStage } from "@/api/types"
import { fixed, isNum, percent } from "@/lib/format"
import { getProfiles, setProfiles } from "@/lib/storage"

/** All figures for one output token, or for the window the engine works in. */
export type Per = "token" | "window"
export const perWords = (per: Per) => (per === "token" ? "ms a token" : "ms a window")
/** A window writes `tokens` tokens, so one token costs that part of it. Null when none came out. */
export const cost = (r: Pick<ProfileResult, "tokens">, ms: number | null | undefined, per: Per): number | null => (!isNum(ms) ? null : per === "window" ? ms : r.tokens > 0 ? ms / r.tokens : null)

/* ---- words ---- */

/** In the order they happen. `short` stands in the time line. */
const STAGES: Record<string, { name: string; short: string; about: string }> = {
  mixer: { name: "Mixer", short: "Mixer", about: "GDN or attention of each layer, with the reads it needs" },
  router: { name: "Router", short: "Router", about: "Chooses the experts of each layer for every row" },
  shared: { name: "Shared expert", short: "Shared expert", about: "The one expert that every row goes through" },
  experts0: { name: "Routed experts, main card", short: "Experts", about: "The chosen experts that lie on the main card" },
  wait: { name: "Waiting for the others", short: "Waiting", about: "The main card is done with its experts, the second card or the CPU is not" },
  experts1: { name: "Routed experts, second card", short: "Experts", about: "The chosen experts that lie on the second card" },
  cpu: { name: "Routed experts, CPU", short: "Experts", about: "The chosen experts that no card holds" },
  other: { name: "Combining and gaps", short: "Combining", about: "Adds up what the experts gave, and the gaps between layers" },
  ngram: { name: "N-gram table, SSD", short: "N-gram reads", about: "Reads of the n-gram table" },
  ngram_wait: { name: "Waiting for the n-gram table", short: "Table wait", about: "The main card stands still until the table's rows are there" },
  head: { name: "Output head", short: "Output head", about: "Turns the last layer's result into a score for every token" },
  draft: { name: "Drafting", short: "Drafting", about: "Guesses the next tokens, which the next window checks" },
  upkeep: { name: "Upkeep", short: "Upkeep", about: "Moves experts between the cards and the RAM, and commits the window" },
  between: { name: "Between two windows", short: "Between", about: "The server's own work before the next window begins" },
}
const ORDER = Object.keys(STAGES), BESIDE = new Set(["experts1", "cpu", "ngram"]), WAITS = new Set(["wait", "ngram_wait"])
export const stageWords = (id: string) => STAGES[id] ?? { name: id, short: id, about: "A step this page has no words for yet" }
export const waits = (stage: string) => WAITS.has(stage)
const LANES: Record<string, string> = { gpu0: "Main card", gpu1: "Second card", cpu: "CPU", ssd: "SSD" }
export const laneName = (id: string, lanes: readonly ProfileLane[] = []) => LANES[id] ?? lanes.find((l) => l.id === id)?.name ?? id
/** The colour of a lane, a token of index.css. */
export const laneToken = (id: string) => ({ gpu0: "--gpu0", gpu1: "--gpu1", cpu: "--ram" })[id] ?? "--fg-2"

/* ---- figures ---- */

export const idle = (r: Pick<ProfileResult, "ms">, l: ProfileLane) => Math.max(0, r.ms - l.busy - l.wait)
const onPath = (s: ProfileStage) => s.path ?? !BESIDE.has(s.id)
/** The steps that add up to the window, and what runs beside them; the largest first. */
export function split(stages: readonly ProfileStage[]): { path: ProfileStage[]; beside: ProfileStage[] } {
  const sorted = [...stages].sort((a, b) => b.ms - a.ms)
  return { path: sorted.filter(onPath), beside: sorted.filter((s) => !onPath(s)) }
}
/** What the drafts do in a window: one token is the model's own, the others are drafts it kept. */
export function drafts(r: ProfileResult) {
  if (!isNum(r.drafted)) return null
  const kept = Math.min(r.drafted, Math.max(0, r.tokens - 1)), one = byRows(r).find((x) => x.rows === 1), now = cost(r, r.ms, "token")
  return { tried: r.drafted, kept, lost: r.drafted - kept, drafting: cost(r, r.stages.find((s) => s.id === "draft")?.ms, "token"), without: one && now ? { ms: one.ms, windows: one.windows, times: one.ms / now } : null }
}
/** ms a token by the number of rows a window had. */
export const byRows = (r: ProfileResult) => (r.by_rows ?? []).filter((x) => x.tokens > 0 && x.windows > 0).map((x) => ({ rows: x.rows, windows: x.windows, ms: x.ms / x.tokens })).sort((a, b) => a.rows - b.rows)

/** The main point in words, made from the figures. */
export function mainPoint(r: ProfileResult): string {
  const main = r.lanes.find((l) => l.id === "gpu0"), of = (id: string) => r.stages.find((s) => s.id === id)?.ms ?? 0
  if (!main || !(r.ms > 0)) return ""
  const some = (ms: number) => ms / r.ms >= 0.005, pc = (ms: number) => percent(ms, r.ms)
  const last = Object.entries(r.wait_for ?? {}).map(([id, ms]) => ({ ms, who: id === "cpu" ? "the CPU" : id === "gpu1" ? "the second card" : laneName(id, r.lanes) }))
  const why = [...(last.length ? last : [{ ms: of("wait"), who: "the second card and the CPU" }]), { ms: of("ngram_wait"), who: "the n-gram table" }].filter((w) => some(w.ms)).sort((a, b) => b.ms - a.ms)
  const waiting = !some(main.wait) ? "hardly waits" : why.length === 1 ? `waits ${pc(main.wait)} for ${why[0].who}` : `waits ${pc(main.wait)}${why.length ? `: ${why.map((w) => `${pc(w.ms)} for ${w.who}`).join(", ")}` : ""}`
  const top = split(r.stages).path.find((s) => !waits(s.id))
  return `The main card works ${pc(main.busy)} of the time and ${waiting}.${top ? ` The largest step is “${stageWords(top.id).name}” with ${pc(top.ms)}.` : ""}`
}

export const LAYER_PARTS = ["mixer", "router", "shared", "experts0", "wait"] as const
/** What a layer takes on the main card, waiting included. The second card and the CPU work inside that time. */
export const layerMs = (l: ProfileResult["layers"][number]) => LAYER_PARTS.reduce((sum, k) => sum + l[k], 0)
export const kindWord = (kind?: string) => (kind === "gdn" ? "GDN" : kind ?? "")

/* ---- kept results, comparing, text ---- */

/** A kept result has no sample: only its figures are compared. */
export const KEEP = 8
const whole = (r: unknown): r is ProfileResult => {
  const x = r as Partial<ProfileResult> | null
  return !!x && isNum(x.at) && isNum(x.ms) && isNum(x.tokens) && Array.isArray(x.lanes) && Array.isArray(x.stages)
}
export const loadKept = (): ProfileResult[] => getProfiles().filter(whole)
export function keep(list: readonly ProfileResult[], r: ProfileResult): ProfileResult[] {
  const { sample: _, ...figures } = r
  const next = [figures, ...list.filter((x) => x.at !== r.at)].sort((a, b) => b.at - a.at).slice(0, KEEP)
  setProfiles(next)
  return next
}

export interface Change { key: string; lane: string; name: string; was: number | null; now: number | null; /** ms more (+) or fewer (−) now. A step that one of them does not have counts as 0. */ diff: number | null }
export function compare(now: ProfileResult, was: ProfileResult, per: Per): { total: Change; lanes: Change[]; stages: Change[] } {
  const change = (key: string, lane: string, name: string, a: number | undefined, b: number | undefined): Change => {
    const before = cost(was, a ?? 0, per), after = cost(now, b ?? 0, per)
    return { key, lane, name, was: a === undefined ? null : before, now: b === undefined ? null : after, diff: before === null || after === null ? null : after - before }
  }
  const ids = <T,>(a: readonly T[], b: readonly T[], key: (x: T) => string) => [...new Set([...a, ...b].map(key))]
  const lanes = ids(now.lanes, was.lanes, (l) => l.id).flatMap((id) => {
    const a = was.lanes.find((l) => l.id === id), b = now.lanes.find((l) => l.id === id), name = laneName(id, [...now.lanes, ...was.lanes])
    return [change(`${id} busy`, id, `${name}, works`, a?.busy, b?.busy), ...(a?.wait || b?.wait ? [change(`${id} wait`, id, `${name}, waits`, a?.wait, b?.wait)] : [])]
  })
  const key = (s: ProfileStage) => `${s.lane} ${s.id}`
  const stages = ids(now.stages, was.stages, key).map((k) => {
    const a = was.stages.find((s) => key(s) === k), b = now.stages.find((s) => key(s) === k), s = (b ?? a)!
    return change(k, s.lane, stageWords(s.id).name, a?.ms, b?.ms)
  }).sort((a, b) => Math.abs(b.diff ?? 0) - Math.abs(a.diff ?? 0))
  return { total: change("total", "", per === "token" ? "One output token" : "One window", was.ms, now.ms), lanes, stages }
}

const signed = (v: number | null) => (v === null ? "–" : `${v > 0 ? "+" : v < 0 ? "−" : ""}${fixed(Math.abs(v), 2)}`)
export const signedMs = (v: number | null): string => (v !== null && Math.abs(v) < 0.005 ? "0.00" : signed(v))
const DAY = new Intl.DateTimeFormat("en-GB", { day: "numeric", month: "short", hour: "2-digit", minute: "2-digit" })
export const when = (r: ProfileResult) => DAY.format(r.at * 1000)
/** What was measured: "code-lead, expert list code, with ucen". */
export const setOf = (r: ProfileResult) => [r.model, r.expert_mode ? `expert list ${r.expert_mode}` : "", r.adapters?.length ? `with ${r.adapters.join(", ")}` : ""].filter(Boolean).join(", ")
export const inShort = (r: ProfileResult) => `${fixed(cost(r, r.ms, "token"), 1)} ms a token`

function table(rows: string[][]): string[] {
  const wide = rows[0].map((_, i) => Math.max(...rows.map((r) => r[i].length)))
  return rows.map((r) => r.map((c, i) => (i ? c.padStart(wide[i]) : c.padEnd(wide[i]))).join("  ").trimEnd())
}
/** Everything as plain text in columns, to paste into a chat. */
export function textOf(r: ProfileResult, per: Per, was?: ProfileResult | null): string {
  const ms = (v: number | null | undefined) => fixed(cost(r, v, per), 2), token = cost(r, r.ms, "token"), d = drafts(r), { path, beside } = split(r.stages), rows = byRows(r)
  const step = (s: ProfileStage) => [stageWords(s.id).name, laneName(s.lane, r.lanes), ms(s.ms), percent(s.ms, r.ms, 1)]
  const ssd = r.lanes.find((l) => l.id === "ssd")
  const out = [
    `Profile of ${setOf(r)}, ${when(r)}, mean of ${r.windows} windows`,
    `${fixed(token, 2)} ms a token, ${fixed(token ? 1000 / token : null, 1)} tokens a second. A window: ${fixed(r.ms, 1)} ms, ${fixed(r.rows, 1)} rows, ${fixed(r.tokens, 1)} tokens`,
    ...(d ? [`Drafts a window: ${fixed(d.tried, 1)} tried, ${fixed(d.kept, 1)} kept, ${fixed(d.lost, 1)} thrown away. Drafting: ${fixed(d.drafting, 2)} ms a token${d.without ? `. Without drafts: ${fixed(d.without.ms, 1)} ms a token (${d.without.windows} windows)` : ""}`] : []),
    mainPoint(r),
    "", `All figures below: ${perWords(per)}`, "",
    ...table([["Lane", "Hardware", "works", "waits", "idle"], ...r.lanes.map((l) => [laneName(l.id, r.lanes), l.name, ms(l.busy), ms(l.wait), ms(idle(r, l))])]),
    ...(isNum(ssd?.reads) ? [`SSD, a window: ${fixed(ssd.reads, 1)} reads, ${fixed(ssd.mib, 1)} MiB of the n-gram table${isNum(ssd.copies_mib) ? `, ${fixed(ssd.copies_mib, 1)} MiB of 2-bit copies` : ""}`] : []), "",
    ...table([["Step", "Where", "ms", "part"], ...path.map(step), ["Together", "", ms(r.ms), "100.0%"]]),
    ...(beside.length ? ["", "Beside these steps, at the same time", ...table(beside.map(step))] : []),
    ...(rows.length ? ["", ...table([["Rows a window", "windows", "ms a token"], ...rows.map((x) => [String(x.rows), String(x.windows), fixed(x.ms, 1)])])] : []),
  ]
  if (was) {
    const c = compare(r, was, per), line = (x: Change) => [x.name, fixed(x.was, 2), fixed(x.now, 2), signedMs(x.diff)]
    out.push("", `Compared with ${setOf(was)}, ${when(was)}, mean of ${was.windows} windows`, ...table([["", "before", "now", "change"], ...[c.total, ...c.lanes, ...c.stages].map(line)]))
  }
  return out.join("\n")
}

/* ---- the time line ---- */

export interface Span { lane: string; stage: string; layer: number; from: number; to: number }
/** A line of the picture: a whole lane, or one step of it. */
export interface Row { key: string; lane: string; stage: string | null; y: number; h: number; spans: Span[] }
export type View = readonly [from: number, to: number]

const place = (id: string) => { const i = ORDER.indexOf(id); return i < 0 ? ORDER.length : i }
const LANE_H = 16, STEP_H = 11, STEP_GAP = 5, LANE_GAP = 12
/** Each lane as one line, and under a lane with several steps a line a step. */
export function rowsOf(sample: ProfileSample, lanes: readonly ProfileLane[]): { rows: Row[]; height: number } {
  const all = sample.spans.map(([lane, stage, layer, from, to]: ProfileSpan): Span => ({ lane, stage, layer, from, to })).filter((s) => s.to > s.from).sort((a, b) => a.from - b.from)
  const rows: Row[] = []
  let y = 0
  for (const lane of new Set([...lanes.map((l) => l.id), ...all.map((s) => s.lane)])) {
    const spans = all.filter((s) => s.lane === lane), stages = [...new Set(spans.map((s) => s.stage))].sort((a, b) => place(a) - place(b))
    rows.push({ key: lane, lane, stage: null, y, h: LANE_H, spans })
    y += LANE_H
    if (stages.length > 1) for (const stage of stages) {
      y += STEP_GAP
      rows.push({ key: `${lane} ${stage}`, lane, stage, y, h: STEP_H, spans: spans.filter((s) => s.stage === stage) })
      y += STEP_H
    }
    y += LANE_GAP
  }
  return { rows, height: Math.max(0, y - LANE_GAP) }
}

/** Where each layer begins, and where the last one ends. */
export function layerStarts(sample: ProfileSample): { starts: { layer: number; from: number }[]; end: number } {
  const from = new Map<number, number>()
  let end = 0
  for (const [, , layer, a, b] of sample.spans) if (layer >= 0) { from.set(layer, Math.min(from.get(layer) ?? Infinity, a)); end = Math.max(end, b) }
  return { starts: [...from].map(([layer, at]) => ({ layer, from: at })).sort((a, b) => a.from - b.from), end }
}
type Layers = ReturnType<typeof layerStarts>
export const layerAt = ({ starts, end }: Layers, t: number): number => (t >= end ? -1 : starts.findLast((s) => s.from <= t)?.layer ?? -1)
/** The next layer's beginning, or the one before; what lies before the first and after the last layer counts as one step each. */
export function stepLayer({ starts, end }: Layers, t: number, by: 1 | -1): number {
  const stops = [0, ...starts.map((s) => s.from), end], E = 1e-6
  return (by > 0 ? stops.find((s) => s > t + E) : stops.findLast((s) => s < t - E)) ?? (by > 0 ? end : 0)
}
/** The window cut into views of so many layers, with one before the first and one after the last layer where there is something; 0: all in one. */
export function viewsOf(ms: number, { starts, end }: Layers, layers: number): View[] {
  if (!layers || !starts.length) return [[0, ms]]
  const cuts = [0, ...starts.filter((_, i) => i % layers === 0).map((s) => s.from), end, ms].filter((c, i, all) => !i || c - all[i - 1] > ms * 0.002)
  if (cuts.at(-1)! < ms) cuts[cuts.length - 1] = ms
  return cuts.slice(1).map((to, i) => [cuts[i], to])
}
export const viewAt = (views: readonly View[], t: number): number => { const i = views.findIndex(([, to]) => t < to); return i < 0 ? views.length - 1 : i }
export const toX = ([from, to]: View, width: number, t: number) => ((t - from) / (to - from)) * width
export const toMs = ([from, to]: View, width: number, x: number) => Math.min(to, Math.max(from, from + (x / width) * (to - from)))

/** The playhead crosses what is on screen in this time. */
export const CROSS_MS = 8000
/** `dt` later; after the end it begins again. A long pause between two frames does not make it jump. */
export function advance(t: number, dt: number, [from, to]: View, ms: number): number {
  const next = t + (Math.min(100, dt) / CROSS_MS) * (to - from)
  return next >= ms ? 0 : next
}
/** What goes on in a line at `t`: the span that began last. */
export const spanAt = (spans: readonly Span[], t: number): Span | undefined => spans.findLast((s) => s.from <= t && t < s.to)
/** The span under the pointer, or the nearest one no further away than `slack` ms. */
export function spanNear(spans: readonly Span[], t: number, slack: number): Span | undefined {
  const far = (s: Span) => Math.max(0, s.from - t, t - s.to)
  return spanAt(spans, t) ?? spans.filter((s) => far(s) <= slack).sort((a, b) => far(a) - far(b))[0]
}
/** Round times for the axis, `apart` pixels or more from one another. */
export function ticks(view: View, width: number, apart = 56): number[] {
  const least = ((view[1] - view[0]) / width) * apart, step = [0.05, 0.1, 0.2, 0.5, 1, 2, 5, 10, 20, 50, 100, 200, 500].find((s) => s >= least) ?? 1000
  const out: number[] = []
  for (let i = Math.ceil(view[0] / step); i * step <= view[1]; i++) out.push(+(i * step).toFixed(2))
  return out
}
