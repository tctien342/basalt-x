import type { SlotRow } from "@/api/types"

/** How far back the speed of this moment looks, from the newest mark. */
const RECENT_MS = 5000

interface Span { from: number; to: number; tokens: number; /** Request it belongs to while that still reads; a guess until then. */ of?: number }

/**
 * The engine reports the reading speed of all slots together. This works out each slot's own, as tokens read in each second.
 * While a prompt is read there are only progress marks every few seconds, and nobody knows yet how much came from the cache:
 * so what lies between two marks counts, spread over the time between them. Once the read ends its exact figures replace that.
 */
export function createReadMeter() {
  let since = 0
  const slots: { spans: Span[]; started: number | null; exact: boolean; reads: boolean; mark: { at: number; done: number } | null }[] = []
  return {
    push(rows: SlotRow[], now: number) {
      since ||= now
      rows.forEach((s, i) => {
        const me = slots[i] ??= { spans: [], started: null, exact: false, reads: false, mark: null }
        me.reads = !!s.started && s.state === "prefill"
        me.spans = me.spans.filter((x) => x.to > now - 62_000)
        if (!s.started) return
        if (s.started !== me.started) Object.assign(me, { started: s.started, exact: false, mark: null })
        if (s.state === "prefill") {
          const done = s.prefill_done ?? 0
          if (done && me.mark && done > me.mark.done) me.spans.push({ from: me.mark.at, to: now, tokens: done - me.mark.done, of: s.started })
          if (done && done !== me.mark?.done) me.mark = { at: now, done }
        } else if (!me.exact && s.reused != null && s.prompt_ms) {
          me.exact = true
          me.spans = me.spans.filter((x) => x.of !== s.started)
          // seen before: it ended just now. Otherwise it may have ended long ago, and only its age says when.
          const end = now - Math.max(0, now / 1000 - s.started - (s.ttft_s ?? 0)) * 1000
          me.spans.push({ from: end - s.prompt_ms, to: end, tokens: Math.max(0, (s.prompt_tokens ?? 0) - s.reused) })
        }
      })
      slots.length = rows.length
    },
    /** Tokens a second over the last few seconds of progress, of all slots that read now; null until one of them has made two marks. */
    speed(): number | null {
      const each = slots.flatMap(({ spans, reads, started, mark }) => {
        const near = reads && mark ? spans.filter((x) => x.of === started && x.to > mark.at - RECENT_MS) : []
        return near.length ? [(near.reduce((n, x) => n + x.tokens, 0) * 1000) / Math.max(1, mark!.at - near[0].from)] : []
      })
      return each.length ? each.reduce((a, b) => a + b) : null
    },
    /** For each slot the last 60 seconds, newest last; null before this page was open. */
    last60(now: number): (number | null)[][] {
      const at = Math.floor(now / 1000) * 1000
      return slots.map(({ spans }) => Array.from({ length: 60 }, (_, n) => {
        const a = at - (59 - n) * 1000, b = a + 1000
        if (b <= since) return null
        return spans.reduce((sum, x) => sum + (x.tokens * Math.max(0, Math.min(b, x.to) - Math.max(a, x.from))) / Math.max(1, x.to - x.from), 0)
      }))
    },
  }
}
