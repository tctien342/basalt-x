// The way of the reply: how long the engine read, thought and wrote for it, and the tools worked. No React, no clock of its own.
import type { Phase } from "./status"

/** `at` is null while it stands: it waits for the user, or is over. */
export interface Way { at: Phase | null; since: number; spent: Partial<Record<Phase, number>> }

/** Seconds in one part so far, over all rounds of the reply. */
export const spent = (w: Way, phase: Phase, now: number): number => (w.spent[phase] ?? 0) + (w.at === phase ? Math.max(0, now - w.since) / 1000 : 0)

export const step = (w: Way, at: Phase | null, now: number): Way =>
  w.at === at ? w : { at, since: now, spent: w.at ? { ...w.spent, [w.at]: spent(w, w.at, now) } : w.spent }
