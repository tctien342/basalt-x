/** The engine keeps no history of the processor's load, so the page notes it itself, one reading a second. */
export function createLoadMeter() {
  let marks: { at: number; value: number }[] = []
  return {
    push(value: number | null | undefined, now: number) {
      marks = marks.filter((m) => m.at > now - 66_000)
      if (value != null) marks.push({ at: now, value })
    },
    /** The last 60 seconds, newest last. A reading stands until the next one, for 5 s at most; null where there is none. */
    last60(now: number): (number | null)[] {
      const end = Math.floor(now / 1000) * 1000 + 1000
      return Array.from({ length: 60 }, (_, n) => {
        const b = end - (59 - n) * 1000, m = marks.findLast((x) => x.at < b)
        return m && b - m.at <= 5000 ? m.value : null
      })
    },
  }
}
