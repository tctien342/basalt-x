/**
 * Adapter-weight rules (plan Task 6 Interfaces): shared by the alias editor
 * and — later — the chat tools. The port of serve/web/aliases.js's weight
 * helpers: the slider covers 0–2 (step 0.05), the numeric box up to 4, the
 * author-recommended defaults table carries `stem: 0.5`, and only weights
 * that differ from 1.0 are ever sent.
 */

export const WEIGHT_DEFAULTS: Readonly<Record<string, number>> = { stem: 0.5 }
export const DEFAULT_WEIGHT = 1.0
/** The numeric box's cap (the server accepts [0, 4]). */
export const WEIGHT_MAX = 4
/** Above this the engine's validate warns the output may degrade. */
export const WEIGHT_WARN_ABOVE = 1.5

export function defaultWeight(id: string): number {
  return Object.prototype.hasOwnProperty.call(WEIGHT_DEFAULTS, id) ? WEIGHT_DEFAULTS[id] : DEFAULT_WEIGHT
}

/** "1.5" / "0.5" / "0.05" — the trimmed fixed-3 text the inputs show. */
export function weightText(w: number): string {
  return String(Number(Number(w).toFixed(3)))
}

/** Clamp to [0, 4] at 3-decimal precision; a non-number falls back to 1. */
export function clampWeight(v: number): number {
  if (typeof v !== "number" || !Number.isFinite(v)) return DEFAULT_WEIGHT
  return Math.min(WEIGHT_MAX, Math.max(0, Math.round(v * 1000) / 1000))
}

/** The weights a draft actually sends: only listed adapters, only ≠ 1.0 —
 *  an empty record clears the alias's weights (the "{} clear" rule). */
export function draftWeights(adapters: string[] | undefined, weights: Record<string, number> | undefined): Record<string, number> {
  const out: Record<string, number> = {}
  for (const id of adapters ?? []) {
    const w = weights?.[id]
    if (typeof w === "number" && Number.isFinite(w) && w !== DEFAULT_WEIGHT) out[id] = w
  }
  return out
}
