import type { SlotRow } from "@/api/types"

/** How long an idle slot still shows what it ran last. */
export const RECALL_MS = 5 * 60_000

/** An idle slot carries the last picture of its last request for a while (`last`), so that its card keeps its height between requests. */
export function createRecall() {
  const seen = new Map<number, { row: SlotRow; at: number }>()
  return (slots: SlotRow[], now: number): SlotRow[] => slots.map((s, i) => {
    if (s.is_processing) { seen.set(i, { row: s, at: now }); return s }
    const was = seen.get(i)
    return was && now - was.at < RECALL_MS ? { ...s, last: was.row } : s
  })
}
