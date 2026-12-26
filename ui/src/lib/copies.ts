/** The 2-bit copies of experts in figures and words, for the Settings and the Overview. */
import type { ExpertCopies } from "@/api/types"
import type { CopiesLately, CopyCounts } from "@/app/copies-meter"
import { bytes, percent } from "./format"

/** A hit: a missed expert that was allowed to come from its copy did. `rate` is null when none was asked for: then there is no hit rate. */
export interface Hits { asked: number; used: number; rate: number | null }
const hits = (asked: number, used: number): Hits => ({ asked, used, rate: asked > 0 ? Math.min(1, used / asked) : null })
export const copyHits = (c: CopyCounts) => ({ write: hits(c.allowed, c.used), read: hits(c.read_missed, c.read_used), all: hits(c.allowed + c.read_missed, c.used + c.read_used) })

/** Copies used in a second, now. */
export const copiesASecond = (l: CopiesLately | null | undefined): number => (l && l.seconds > 0 ? (l.used + l.read_used) / l.seconds : 0)

/** Writing and reading together, in a few words. */
export function copiesNote(c: ExpertCopies, lately: CopiesLately | null | undefined): string {
  const now = lately ? copyHits(lately).all.rate : null, ever = copyHits(c).all.rate
  return now !== null ? `${percent(now)} hits now` : ever !== null ? `${percent(ever)} hits since the start` : "Not used yet"
}

/** What the store itself does: it changes its size, fills, or is full. */
export function copiesState(c: ExpertCopies): string {
  if (c.target > c.room) return `Growing to ${bytes(c.target * c.bytes)}, ${bytes(c.room * c.bytes)} so far`
  if (c.target < c.room) return `Shrinking to ${bytes(c.target * c.bytes)}, ${bytes(c.room * c.bytes)} left`
  if (!c.room) return "No memory for copies: every missed expert is computed from its full weights"
  if (c.loading) return `Reading ${c.loading === 1 ? "1 copy" : `${c.loading} copies`} from the disk`
  return c.held < c.room ? "Fills up as experts are missed" : "Full: the experts missed most keep their copies"
}
