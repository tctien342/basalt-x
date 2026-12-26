import type { ExpertCopies } from "@/api/types"

/** What was asked of the 2-bit copies over some time. */
export type CopyCounts = Pick<ExpertCopies, "missed" | "allowed" | "used" | "read_missed" | "read_used">
export interface CopiesLately extends CopyCounts { seconds: number }

const RECENT_MS = 5000
const since = (c: ExpertCopies, b: ExpertCopies): CopyCounts =>
  ({ missed: c.missed - b.missed, allowed: c.allowed - b.allowed, used: c.used - b.used, read_missed: c.read_missed - b.read_missed, read_used: c.read_used - b.read_used })

/** The engine only counts since its start. This keeps the last seconds of its totals, and their difference is what goes on now. */
export function createCopiesMeter() {
  let marks: { at: number; c: ExpertCopies }[] = []
  return {
    push(c: ExpertCopies | null | undefined, now: number) {
      const last = marks.at(-1)?.c
      // a total that went back is another engine's: it has started again
      if (!c || (last && (c.loaded < last.loaded || Object.values(since(c, last)).some((n) => n < 0)))) marks = []
      if (c) marks.push({ at: now, c })
      marks = marks.filter((m) => m.at >= now - RECENT_MS)
    },
    /** Null until there are two readings to compare. */
    lately(): CopiesLately | null {
      const a = marks[0], b = marks.at(-1)
      return a && b && b.at > a.at ? { ...since(b.c, a.c), seconds: (b.at - a.at) / 1000 } : null
    },
  }
}
