/** One line of the engine about a wait: it tells the last eight, one for each slot that waited. */
export interface Gap { slot?: number; t: number; gap_ms: number; cause?: string }
export interface Gaps { bar_ms?: number; gap_max_ms?: number; engine_start?: number; counts?: Record<string, number>; last?: Gap[] }
/** A moment in which writing stood still, with all slots that waited in it. */
export interface Pause { key: string; t: number; ms: number; cause?: string; slots: number[] }

/** The engine works its times out anew for every line, some ms apart; two steps are never as close as this, for a pause is longer. */
const SAME_S = 0.02
const MOST = 60

/** The pauses in what the engine tells, oldest first: the slots of one step waited together. */
export function together(last: readonly Gap[]): Omit<Pause, "key">[] {
  const out: Omit<Pause, "key">[] = []
  for (const { slot = 0, t, gap_ms: ms, cause } of [...last].sort((a, b) => a.t - b.t)) {
    const p = out.at(-1)
    if (!p || t - p.t > SAME_S || p.slots.includes(slot)) { out.push({ t, ms, cause, slots: [slot] }); continue }
    p.slots = [...p.slots, slot].sort((a, b) => a - b)
    if (ms > p.ms) { p.ms = ms; p.cause = cause }
  }
  return out
}

/** Keeps the pauses seen while the page is open, oldest first, because the engine forgets them so soon. */
export function createPauseLog() {
  let kept: Pause[] = [], began = 0, made = 0
  return {
    push(g: Gaps | null | undefined): Pause[] {
      if (g?.engine_start && Math.abs(g.engine_start - began) > 2) { kept = []; began = g.engine_start }
      const next = [...kept]
      for (const p of together(g?.last ?? [])) {
        const i = next.findLastIndex((k) => Math.abs(k.t - p.t) <= SAME_S && Math.abs(k.ms - p.ms) < 1)
        if (i < 0) next.push({ key: String(made++), ...p })
        // of the oldest one told some slots may be gone already
        else if (p.slots.some((s) => !next[i].slots.includes(s))) next[i] = { ...next[i], slots: [...new Set([...next[i].slots, ...p.slots])].sort((a, b) => a - b) }
      }
      if (next.length !== kept.length || next.some((p, i) => p !== kept[i])) kept = next.sort((a, b) => a.t - b.t).slice(-MOST)
      return kept
    },
  }
}
