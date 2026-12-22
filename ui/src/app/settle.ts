import type { SlotRow } from "@/api/types"

/** How long a request may stay without a slot of its own before it is shown where the server put it. */
const WAIT_MS = 1500

/**
 * For its first moments a request has no slot yet, and the server shows it in the first free row; then it jumps to its real
 * one. Such a row keeps what it showed before until the engine names the slot (`native_slot`).
 */
export function createSettler() {
  let shown: SlotRow[] = [], seen = new Map<number, number>()
  return (slots: SlotRow[], now: number): SlotRow[] => {
    const next = new Map<number, number>()
    shown = slots.map((s, i) => {
      if (!s.started) return s
      const since = seen.get(s.started) ?? now
      next.set(s.started, since)
      const guessed = s.state === "prefill" && s.native_slot == null && now - since < WAIT_MS
      if (!guessed || shown[i]?.started === s.started) return s
      // the row's last request has ended by now, so only an idle picture of it may stay
      return shown[i] && !shown[i].is_processing ? shown[i] : { ...s, state: "idle", is_processing: false, model: null, started: null, ctx_used: 0, prompt_tokens: 0, prefill_done: 0, generated: 0, tok_s: 0 }
    })
    seen = next
    return shown
  }
}
