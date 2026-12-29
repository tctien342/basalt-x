/**
 * The time for words like "3 min ago". The React Compiler keeps what a component worked out until its inputs change, so a clock that is
 * read while drawing would stand still: take the time from here and hand it on (`ago(t, now)`).
 */
import { useSyncExternalStore } from "react"

const waiting = new Set<() => void>()
let timer: ReturnType<typeof setInterval> | undefined
const subscribe = (f: () => void) => {
  waiting.add(f)
  timer ??= setInterval(() => { for (const g of waiting) g() }, 1000)
  return () => { waiting.delete(f); if (!waiting.size) { clearInterval(timer); timer = undefined } }
}

/** Now in seconds, moving on in steps of `step` seconds: the component is drawn again once a step, not more. */
export function useNow(step = 10): number {
  const read = () => Math.floor(Date.now() / 1000 / step) * step
  return useSyncExternalStore(subscribe, read, read)
}
