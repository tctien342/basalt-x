// What a question waits for, worked out from the engine's state. No React.
import type { SlotRow } from "@/api/types"
import { isNum } from "@/lib/format"

export interface Waiting { text: string; /** 0..1 while the prompt is read, null when nobody knows how far it is. */ part: number | null }
interface Seen { live: { state?: string | null; queued?: number | null; load?: { kind?: string | null; percent?: number | null } | null }; slots?: SlotRow[] }

const key = (s: SlotRow) => `${s.id}:${s.started}`
/** The requests that ran already when the question was asked: none of them is ours. */
export const running = (frame: Seen | null): ReadonlySet<string> => new Set((frame?.slots ?? []).filter((s) => s.is_processing).map(key))

export function waiting(frame: Seen | null, before: ReadonlySet<string>, model: string): Waiting {
  const plain = { text: "Waiting for the engine", part: null }
  if (!frame) return plain
  const { state, load, queued } = frame.live
  if (state === "loading") {
    const part = isNum(load?.percent) ? load.percent / 100 : null
    return { text: load?.kind === "wake" ? "Waking the engine" : "Loading the model", part }
  }
  if (state === "asleep") return { text: "Waking the engine", part: null }
  // ours is one that began after the question, with our model; with two of them nobody can tell
  const ours = (frame.slots ?? []).filter((s) => s.state === "prefill" && s.path === "/v1/chat/completions" && (!model || s.model === model) && !before.has(key(s)))
  if (ours.length === 1 && isNum(ours[0].prompt_tokens) && ours[0].prompt_tokens > 0) return { text: "Reading the conversation", part: Math.min(1, (ours[0].prefill_done ?? 0) / ours[0].prompt_tokens) }
  return queued ? { text: "Waiting for a free slot", part: null } : plain
}
