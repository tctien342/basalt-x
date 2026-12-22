import type { SlotRow } from "@/api/types"

/**
 * The engine reports the reading speed of all slots together. This works out each slot's own from how far its prompt got
 * between two frames, in one-second steps.
 */
export function createReadMeter() {
  let since = 0, before: SlotRow[] = []
  const seconds = new Map<number, number[]>()
  return {
    push(slots: SlotRow[], now: number) {
      const at = Math.floor(now / 1000), first = !since
      if (first) since = at
      const row = seconds.get(at) ?? []
      slots.forEach((s, i) => {
        const old = before[i], done = s.prefill_done ?? 0, same = old && old.started === s.started
        // a read that began since the last frame started after what the cache gave it
        const from = same ? old.prefill_done ?? 0 : s.reused ?? 0
        const read = first || !s.started ? 0 : Math.max(0, done - from)
        row[i] = (row[i] ?? 0) + read
      })
      seconds.set(at, row)
      before = slots
      for (const t of seconds.keys()) if (t < at - 60) seconds.delete(t)
    },
    last60(now: number): (number | null)[][] {
      const at = Math.floor(now / 1000)
      return before.map((_, i) => Array.from({ length: 60 }, (_, n) => { const t = at - 59 + n; return t < since ? null : seconds.get(t)?.[i] ?? 0 }))
    },
  }
}
