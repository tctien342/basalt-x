/** Search vectors for the passages of a knowledge source, which the engine makes while nobody asks for it (`now` in serve/knowledge/index.py), in words. No React. */
import type { Indexing, MetricsLive, SlotRow } from "@/api/types"
import { fixed, int, isNum } from "@/lib/format"

/** What is indexed this moment. A request goes before it: while a slot is at work, or the vectors wait, there is nothing to show. */
export const indexing = (f: { live: MetricsLive; slots?: readonly SlotRow[] | null }): Indexing | null => {
  const x = f.live.indexing
  return x && x.total > 0 && !x.waits && f.live.state === "idle" && !(f.slots ?? []).some((s) => s.is_processing) ? x : null
}
/** "2,136 of 4,823". */
export const doneText = (x: Pick<Indexing, "done" | "total">): string => `${int(x.done)} of ${int(x.total)}`
export const paceText = (perS: number | null | undefined): string => (isNum(perS) && perS > 0 ? `${fixed(perS, perS < 10 ? 1 : 0)} a second` : "")
/** How long still at this pace; "" while there is none. */
export function stillText(left: number, perS: number | null | undefined): string {
  if (!isNum(perS) || perS <= 0 || left <= 0) return ""
  const min = left / perS / 60
  return min < 0.9 ? "less than a minute left" : min < 90 ? `about ${int(Math.round(min))} min left` : `about ${int(Math.round(min / 60))} h left`
}
/** The server's reason, as the end of a sentence; "" when it only waits a moment for the engine to be idle. */
export const waitsFor = (why: string): string => (/^waiting for|^a request is running/.test(why) ? "" : why)
