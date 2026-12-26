/** Thinking templates as the pages read and write them (server: serve/thinking_templates.py). No React here. */
import { isNum } from "@/lib/format"

export interface Phase { text: string; share: number }
export interface Template { name: string; title: string; about: string; target_tokens: number; phases: Phase[]; max_defers?: number; total_cap?: number; cap_grace?: number }
export interface Stats { replies: number; inserts: number; defers: number; capped: number; thinking_tokens_median: number | null }
export interface Row extends Template { updated: number; used_by: string[]; stats?: Stats }
export interface ThinkData { templates: Row[]; broken?: { file: string; why: string }[]; /** The sentence before thinking is closed at the limit. */ handover?: string; supported?: boolean }
/** What the server says of a reply that a template led: at its end, and in the Requests log. */
export interface Led { name?: string | null; /** Only when the engine was to pick one of several. */ picked?: Picked; phases: { text: string; budget: number; tokens: number }[]; inserts: number; defers: number; self: number; capped: boolean; thinking_tokens: number; answer_tokens: number }

/** What the decision model chose; `name` null: none, and `why`. In `probabilities` the option "no template" is "free". */
export interface Picked { from?: string[]; name: string | null; p?: number | null; probabilities?: Record<string, number>; ms?: number | null; model?: string | null; why?: string | null; /** What the likeliest one must reach. */ sure?: number }

/** An alias or a request has none, one, or several of which the engine picks one for each message: `AMONG` at the most. */
export const AMONG = 8
export const namesOf = (v: unknown): string[] => (Array.isArray(v) ? v : [v]).filter((n): n is string => typeof n === "string" && !!n && n !== "free")
/** As the server stores it. */
export const valueOf = (names: readonly string[]): string | string[] | undefined => (names.length > 1 ? [...names] : names[0])

/* ---- the draft ---- */

/** `id` stays with a phase while it changes its place. */
export interface PhaseDraft extends Phase { id: number }
export interface Draft { name: string; title: string; about: string; target: number; phases: PhaseDraft[]; max_defers: number; total_cap: number; cap_grace: number }

export const PHASES_MAX = 6, TEXT_MAX = 200, LEAST = 0.02
export const TARGET = { min: 50, max: 64_000 }
/** What the server takes when a template leaves these out. */
export const SAFETY = { max_defers: 3, total_cap: 16_000, cap_grace: 1000 }

let next = 1
export const phase = (text = "", share = 1): PhaseDraft => ({ id: next++, text, share })
export const EMPTY = (): Draft => ({ name: "", title: "", about: "", target: 800, phases: [phase("What is asked:", 0.3), phase("Now the key points:", 0.7)], ...SAFETY })

export const draftOf = (t: Template): Draft => ({
  name: t.name, title: t.title ?? "", about: t.about ?? "", target: t.target_tokens, phases: t.phases.map((p) => phase(p.text, p.share)),
  max_defers: t.max_defers ?? SAFETY.max_defers, total_cap: t.total_cap ?? SAFETY.total_cap, cap_grace: t.cap_grace ?? SAFETY.cap_grace,
})
/** What a save sends, and with its name what a test sends. */
export const bodyOf = (d: Draft) => ({
  title: d.title.trim(), about: d.about.trim(), target_tokens: d.target, phases: d.phases.map((p) => ({ text: p.text.trim(), share: p.share })),
  max_defers: d.max_defers, total_cap: d.total_cap, cap_grace: d.cap_grace,
})
export const templateOf = (d: Draft): Template => ({ name: d.name || "draft", ...bodyOf(d) })
export const sameDraft = (a: Draft, b: Draft): boolean => a.name === b.name && JSON.stringify(bodyOf(a)) === JSON.stringify(bodyOf(b))

/** "Fix a bug" as a name the server takes. */
export const nameFrom = (title: string): string => title.normalize("NFD").replace(/\p{M}/gu, "").replace(/đ/gi, "d").toLowerCase().replace(/[^a-z0-9]+/g, "-").slice(0, 40).replace(/^-+|-+$/g, "")
export function freeName(name: string, taken: readonly string[]): string {
  for (let i = 2, one = name; ; one = `${name.slice(0, 37)}-${i++}`) if (!taken.includes(one)) return one
}

/* ---- shares ---- */

const cent = (v: number) => Math.round(v * 100) / 100
/** Shares in whole percents that sum to 1; what the rounding leaves goes to the largest. */
function even(phases: PhaseDraft[]): PhaseDraft[] {
  const all = phases.reduce((n, p) => n + p.share, 0) || 1, out = phases.map((p) => ({ ...p, share: Math.max(LEAST, cent(p.share / all)) }))
  const rest = 1 - out.reduce((n, p) => n + p.share, 0), top = out.reduce((a, b) => (b.share > a.share ? b : a), out[0])
  if (top) top.share = cent(top.share + rest)
  return out
}
/** Moves the border behind phase `i`: what one gets, its neighbour gives. */
export function moveBorder(phases: PhaseDraft[], i: number, share: number): PhaseDraft[] {
  const both = phases[i].share + phases[i + 1].share, a = cent(Math.min(both - LEAST, Math.max(LEAST, share)))
  return phases.map((p, n) => (n === i ? { ...p, share: a } : n === i + 1 ? { ...p, share: cent(both - a) } : p))
}
/** Sets one share; the others keep their proportions. */
export function setShare(phases: PhaseDraft[], i: number, share: number): PhaseDraft[] {
  if (phases.length < 2) return phases
  const a = cent(Math.min(1 - LEAST * (phases.length - 1), Math.max(LEAST, share))), rest = 1 - phases[i].share || 1
  const others = phases.filter((_, n) => n !== i).map((p) => ({ ...p, share: Math.max(LEAST, cent((p.share / rest) * (1 - a))) }))
  const over = 1 - a - others.reduce((n, p) => n + p.share, 0), top = others.reduce((x, y) => (y.share > x.share ? y : x))
  top.share = cent(top.share + over)
  return phases.map((p, n) => (n === i ? { ...p, share: a } : others.find((o) => o.id === p.id)!))
}
export const addPhase = (phases: PhaseDraft[]): PhaseDraft[] => even([...phases, phase("", phases.length ? phases.reduce((n, p) => n + p.share, 0) / phases.length : 1)])
export const dropPhase = (phases: PhaseDraft[], i: number): PhaseDraft[] => even(phases.filter((_, n) => n !== i))
export function movePhase(phases: PhaseDraft[], from: number, to: number): PhaseDraft[] {
  const out = [...phases], [one] = out.splice(from, 1)
  out.splice(to, 0, one)
  return out
}
/** Another target. The end of the thinking lies above it: a target that reaches it moves it to twice the target, and back with it. */
export function withTarget<D extends Draft>(d: D, target: number): D {
  const follows = d.total_cap > SAFETY.total_cap && d.total_cap === 2 * d.target
  return { ...d, target, total_cap: follows || target >= d.total_cap ? Math.max(SAFETY.total_cap, 2 * target) : d.total_cap }
}
export const budget = (target: number, share: number): number => Math.round(target * share)

/* ---- what is wrong with it ---- */

/** Where a problem belongs: "title", "phases.1.text"… as the server's `field` says it. */
export type Problems = Record<string, string>
const whole = (v: number, min: number, max: number) => Number.isInteger(v) && v >= min && v <= max
export function problems(d: Draft, taken: readonly string[] = []): Problems {
  const e: Problems = {}
  if (!d.title.trim()) e.title = "Give it a title: the lists show it."
  if (!/^[a-z0-9-]{1,40}$/.test(d.name)) e.name = "Small letters, digits and -, at most 40."
  else if (d.name === "free" || d.name === "new") e.name = `“${d.name}” is kept for the server and this page; take another name.`
  else if (taken.includes(d.name)) e.name = "There is a template with this name already."
  if (!whole(d.target, TARGET.min, TARGET.max)) e.target_tokens = `A whole number from ${TARGET.min} to ${TARGET.max.toLocaleString("en-US")}.`
  d.phases.forEach((p, i) => {
    const text = p.text.trim(), at = `phases.${i}.text`
    if (!text) e[at] = "Write what this phase should think about."
    else if (/[\r\n]/.test(text)) e[at] = "One line only."
    else if (/<\/?(think|tool_call|tool_response)>|<\|[^|]*\|>|```/i.test(text)) e[at] = "A control token such as </think>, or ```, would break the reply."
    else if (text.length > TEXT_MAX) e[at] = `At most ${TEXT_MAX} characters, this has ${text.length}.`
  })
  if (!d.phases.length) e.phases = "It needs at least one phase."
  if (!whole(d.max_defers, 0, 100)) e.max_defers = "A whole number from 0 to 100."
  if (!whole(d.total_cap, 1, 1_000_000)) e.total_cap = "A whole number of tokens."
  else if (d.total_cap <= d.target) e.total_cap = "More than the target, or every reply is cut."
  if (!whole(d.cap_grace, 0, 1_000_000)) e.cap_grace = "A whole number of tokens."
  return e
}
export const SAFETY_KEYS = ["max_defers", "total_cap", "cap_grace"] as const

/* ---- colours ---- */

/** A phase by its place, everywhere the same (index.css `--p0`…). */
export const phaseColor = (i: number): string => `var(--p${i % PHASES_MAX})`

/* ---- figures ---- */

export function median(list: readonly (number | null | undefined)[]): number | null {
  const v = list.filter(isNum).sort((a, b) => a - b), m = v.length >> 1
  return !v.length ? null : v.length % 2 ? v[m] : (v[m - 1] + v[m]) / 2
}
/** "−32%" of what it was; "" when one is missing. */
export function change(from: number | null, to: number | null): string {
  if (from === null || to === null || !from) return ""
  const p = Math.round(((to - from) / from) * 100)
  return p ? `${p > 0 ? "+" : "−"}${Math.abs(p)}%` : "the same"
}
export const times = (n: number): string => (n === 1 ? "once" : n === 2 ? "twice" : `${Math.round(n)} times`)
/** What a reply in the Requests log was led by. */
export const ledName = (l: Led): string => (l.name && l.name !== "draft" ? l.name : "an unsaved draft")
const p2 = (p?: number | null) => (isNum(p) ? p.toFixed(2) : "")
export const ledSays = (l: Led): string => (!l.picked ? `led by ${ledName(l)}` : l.name ? `picked ${l.name} by itself${isNum(l.picked.p) ? ` (${p2(l.picked.p)})` : ""}` : "picked none")
/** Why none was picked, as the end of a sentence. */
export function whyNone(p: Picked): string {
  switch (p.why) {
    case "none": return "none of them fits the message"
    case "unsure": return `not sure enough${isNum(p.p) ? `, the likeliest had ${p2(p.p)}` : ""}`
    case "late": return "the thinking had ended before the choice was there"
    case "timeout": return "the decision took too long"
    case "busy": return "the decision model had too much to do"
    default: return "the decision failed"
  }
}
