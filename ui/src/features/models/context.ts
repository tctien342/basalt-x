/** How much of a conversation an alias reads at once (`defaults.context`; serve/context_size.py has the server's rules). No React here. */
import type { Defaults } from "./domain"

export const SIZES = [65536, 131072, 262144, 524288, 1048576, "infinity"] as const
export type Size = (typeof SIZES)[number]
/** `base`: what Infinity reads at once. `rope`: how far the positions are stretched, 0 for the model's own. */
export interface Context { size: Size; base?: number; rope?: number }
/** What the running engine and server can do (`/v1/lora/aliases`); absent on a server that does not know the setting. */
export interface ContextChoices { max: number; rope: number[]; infinity: boolean }

/** The positions the model was made for; a stretch is counted from here. */
export const NATIVE = 262144
export const BASES = [262144, 524288] as const
/** What `/v1/models` gives as the length of an alias without an end, and what its clients are to be set to. */
export const ENDLESS = 10_000_000
const USUAL: Context = { size: 524288 }

/** 512K, 1M: in steps of 1,024, as the sizes are named everywhere. */
export const cellsName = (n: number): string => (n >= 1048576 ? `${+(n / 1048576).toFixed(1)}M` : `${Math.round(n / 1024)}K`)
export const sizeName = (s: Size): string => (s === "infinity" ? "Infinity" : cellsName(s))
/** What the model has before it at once. */
export const cellsOf = (c: Context): number => (c.size === "infinity" ? c.base ?? BASES[0] : c.size)
/** The stretch that this size can have, 0 for none. */
export const stretchOf = (c: Context): number => (cellsOf(c) === 1048576 ? 4 : cellsOf(c) === 524288 ? 2 : 0)

export function contextOf(defaults: Defaults | undefined): Context {
  const c = defaults?.context as Context | undefined
  return c && SIZES.includes(c.size) ? c : USUAL
}
/** The defaults with this context. The usual one is not stored, nor is a stretch the size cannot have. */
export function withContext(defaults: Defaults, c: Context): Defaults {
  const { context: _, ...rest } = defaults, rope = c.rope && c.rope === stretchOf(c) ? { rope: c.rope } : {}
  if (c.size === USUAL.size && !("rope" in rope)) return rest
  return { ...rest, context: { size: c.size, ...(c.size === "infinity" ? { base: cellsOf(c) } : {}), ...rope } }
}
/** Why the running engine cannot do this, or "". */
export function whyNot(c: Context, can: ContextChoices): string {
  if (c.size === "infinity" && !can.infinity) return "This server does not fold conversations: it needs the notes switched on and an engine with at least 256K."
  if (cellsOf(c) > can.max) return `The engine runs with ${cellsName(can.max)} at most.`
  if (c.rope && !can.rope.includes(c.rope)) return `The engine runs without RoPE stretched ×${c.rope}.`
  return ""
}
/** In a list or a table: "1M, RoPE ×4", "Infinity, 256K at a time". */
export const contextWords = (c: Context): string =>
  [sizeName(c.size), c.size === "infinity" ? `${cellsName(cellsOf(c))} at a time` : "", c.rope ? `RoPE ×${c.rope}` : ""].filter(Boolean).join(", ")
/** The same, and "" for the usual one. */
export const ownContext = (defaults: Defaults | undefined): string => (defaults?.context ? contextWords(contextOf(defaults)) : "")

/* ---- what Infinity keeps, and how much of each ---- */

export type LaneId = "tail" | "flow" | "facts" | "pins"
/** From the newest to what never changes. The colours are those of a series, always with the name beside them. */
export const LANES: { id: LaneId; name: string; about: string; color: string }[] = [
  { id: "tail", name: "Newest messages", about: "Kept word for word.", color: "var(--p0)" },
  { id: "flow", name: "Older work", about: "A short label for each task. When they fill up, several labels become one, a level higher.", color: "var(--p1)" },
  { id: "facts", name: "Facts", about: "Files, values, commands and errors.", color: "var(--p3)" },
  { id: "pins", name: "Pinned rules", about: "What you said must hold, in your words. Never folded.", color: "var(--p2)" },
]
/** For the picture: the server measures the real system prompt and tools. */
export const EXAMPLE_FIXED = 8000
/** The budgets of the design, in tokens (serve/infinity/budget.py): shares of what is left after the reply and the fixed part, with limits that grow with the base. */
export function budgetsOf(base: number): Record<LaneId | "out", number> {
  const wide = base / NATIVE, clamp = (v: number, least: number, most: number) => Math.round(Math.max(least, Math.min(most * wide, v)))
  const out = clamp(0.06 * base, 2000, 16_000), left = base - out - EXAMPLE_FIXED
  return { out, pins: clamp(0.05 * left, 500, 8000), facts: clamp(0.08 * left, 1000, 12_000), flow: clamp(0.12 * left, 1500, 30_000), tail: clamp(0.25 * left, 3000, 50_000) }
}
