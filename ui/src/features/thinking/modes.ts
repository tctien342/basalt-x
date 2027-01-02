/** The thinking modes of an alias and `auto` (serve/thinking_modes.py): its settings in the form, and what the server says of a reply. */
import { int, isNum, percent } from "@/lib/format"
import { whyNone, type Picked } from "./domain"

export type By = "decision" | "model"
export interface Auto { by: By; /** What it begins with, or falls back to. */ start: string }
type Defaults = Record<string, unknown>

export const AUTO = "auto"
/** Every mode there is, as serve/thinking_modes.py names them. */
export const ALL_MODES = ["off", "minimal", "low", "medium", "high", "xhigh", "max"]
export const BY: Record<By, { title: string; about: string }> = {
  decision: { title: "Chosen before the reply", about: "The decision model reads each message first and picks a mode. The reply waits for it, a few seconds at most." },
  model: { title: "The model changes it itself", about: "It begins in one mode and moves up or down when a message needs it. The mode then stays for the conversation." },
}
export const ABOUT: Record<string, string> = {
  off: "Answers at once, without thinking.", minimal: "Next to no thinking.", low: "Thinks briefly.", medium: "Thinks as much as the task needs.",
  high: "Thinks carefully and checks its assumptions.", xhigh: "Thinks carefully and checks its assumptions.", max: "The longest thinking, with more experts for each word. The slowest.",
}
export const titleOf = (mode: string) => (mode === "xhigh" ? "XHigh" : mode === "none" ? "Off" : mode.charAt(0).toUpperCase() + mode.slice(1))

/** `none` and `off` are one; a model may have only one of high and xhigh. */
const on = (levels: readonly string[], mode: unknown): string => {
  const m = mode === "none" ? "off" : String(mode ?? ""), twin = { high: "xhigh", xhigh: "high" }[m]
  return !levels.includes(m) && twin && levels.includes(twin) ? twin : m
}
/** `to`, or the one of `modes` that is closest to it. */
const near = (modes: readonly string[], levels: readonly string[], to: string) => {
  const far = (m: string) => Math.abs(levels.indexOf(m) - levels.indexOf(to))
  return modes.includes(to) ? to : [...modes].sort((a, b) => far(a) - far(b))[0]
}

export const autoOf = (d: Defaults): Auto | null => (d.auto_thinking && typeof d.auto_thinking === "object" ? (d.auto_thinking as Auto) : null)
export function settingsOf(d: Defaults, levels: readonly string[]): { modes: string[]; auto: Auto | null; /** "" leaves it to the server. */ usual: string } {
  const auto = autoOf(d)
  return { modes: (Array.isArray(d.thinking_modes) ? d.thinking_modes : []).map((m) => on(levels, m)), auto: auto && { ...auto, start: on(levels, auto.start) }, usual: d.reasoning_effort === AUTO ? AUTO : on(levels, d.reasoning_effort) }
}
/** The defaults with these settings, so that they fit together: the default and the fixed mode are modes of the alias, and auto has two to choose from. `server`: the mode of a request on this server that names none. */
export function withSettings<D extends Defaults>(d: D, levels: readonly string[], server: string, change: Partial<{ modes: string[]; by: By | ""; start: string; usual: string }>): D {
  const was = settingsOf(d, levels), { thinking_modes: _m, auto_thinking: _a, reasoning_effort: _e, ...rest } = d
  let modes = change.modes ?? was.modes, by = change.by ?? was.auto?.by ?? "", usual = change.usual ?? was.usual
  if (change.by && !modes.length) modes = levels.filter((m) => m !== "max")       // max only where it was asked for
  modes = levels.filter((m) => modes.includes(m)).concat(modes.filter((m) => !levels.includes(m)))
  if (modes.length < 2) by = ""
  const plain = (usual === AUTO ? was.auto?.start : usual) || on(levels, server)
  if (change.by && by && !was.auto) usual = AUTO
  if (usual === AUTO && !by) usual = plain
  if (modes.length && usual !== AUTO) usual = near(modes, levels, plain)
  const start = by ? near(modes, levels, change.start ?? was.auto?.start ?? plain) : ""
  return { ...rest, ...(modes.length ? { thinking_modes: modes } : {}), ...(by ? { auto_thinking: { by, start } } : {}), ...(usual ? { reasoning_effort: usual } : {}) } as unknown as D
}

/* ---- what ran ---- */

/** What the server says of a reply's mode when there is more to say than its effort. */
export interface RanIn {
  mode: string; asked?: string | null; auto?: By | null; why?: string | null
  p?: number | null; probabilities?: Record<string, number> | null; ms?: number | null; model?: string | null
  steps?: { mode: string; /** Tokens of the reply before it. */ at: number }[]
}
const word = (mode: string) => (mode === "off" ? "no thinking" : mode)

/** In a few words: "auto: high", "auto: medium, then high", or the mode that ran in place of the one asked for. */
export const ranShort = (r: RanIn): string => `${r.auto ? "auto: " : ""}${r.steps && r.steps.length > 1 ? r.steps.map((s) => word(s.mode)).join(", then ") : word(r.mode)}`
/** How sure, when it changed, or why it is not what was asked for. */
export function ranFacts(r: RanIn): string[] {
  const out: string[] = []
  if (r.auto === "decision") out.push(r.why ? `the fixed mode: ${r.why === "nothing_said" ? "there was no message to go by" : whyNone(r as unknown as Picked)}` : `chosen before the reply${isNum(r.p) ? `, ${percent(r.p, 1)} sure` : ""}`)
  else if (r.auto === "model") {
    const moves = (r.steps ?? []).slice(1)
    out.push(moves.length ? `the model changed it ${moves.map((s) => `after ${int(s.at)} tokens`).join(" and ")}` : r.why === "no_tool" ? "this request leaves the model no tool to change it" : r.why === "error" ? "the fixed mode: the conversation's own was not found" : "the model left it there")
  }
  if (r.asked && r.asked !== AUTO && r.asked !== r.mode && !r.auto) out.push(`${r.asked === "off" ? "no thinking" : r.asked} was asked for, which this alias does not have`)
  if (r.why === "no_auto") out.push("auto was asked for, which this alias does not have")
  return out
}
