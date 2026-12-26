/** The comparisons of this session: each asks the same question without a template and with a draft. They last until the page is loaded anew. */
import { useSyncExternalStore } from "react"

import type { Template } from "./domain"
import { ask, isOver, NEW_REPLY, type Reply } from "./stream"

export interface Side { plain: Reply; led: Reply }
export interface Run { id: number; at: number; question: string; model: string; effort: string; /** The draft as it was. */ template: Template; /** One for each time it was asked. */ rounds: Side[]; over: boolean }
export interface Order { question: string; model: string; effort: string; template: Template; times: number; /** The model gets no tools of the server's, so the question cannot make it save anything. */ bare?: true }

const KEEP = 20
let runs: Run[] = [], next = 1, ctl: AbortController | null = null
const subscribers = new Set<() => void>()
const set = (to: Run[]) => { runs = to; for (const f of subscribers) f() }
const subscribe = (f: () => void) => { subscribers.add(f); return () => { subscribers.delete(f) } }
/** Newest first. */
export const useRunList = (): Run[] => useSyncExternalStore(subscribe, () => runs)
export const stopRun = () => ctl?.abort()
export const clearRuns = () => { stopRun(); set([]) }

export const isRunning = (): boolean => runs.some((r) => !r.over)

/** Once: both at the same time. Several times: one reply after the other, so that none slows another down, and the two take turns at being first. Gives the run as it ended; `signal` stops it, as `stopRun` does. */
export async function startRun({ times, ...of }: Order, signal?: AbortSignal): Promise<Run> {
  stopRun()
  const mine = new AbortController(), run: Run = { ...of, id: next++, at: Date.now() / 1000, rounds: Array.from({ length: times }, () => ({ plain: NEW_REPLY, led: NEW_REPLY })), over: false }
  ctl = mine
  signal?.addEventListener("abort", () => mine.abort(), { once: true })
  if (signal?.aborted) mine.abort()
  let ended = run
  set([run, ...runs].slice(0, KEEP))
  const change = (f: (r: Run) => Run) => { ended = f(ended); set(runs.map((r) => (r.id === run.id ? ended : r))) }
  const one = (n: number, side: keyof Side) => {
    let last = NEW_REPLY, timer: ReturnType<typeof setTimeout> | undefined
    const put = () => { clearTimeout(timer); timer = undefined; change((r) => ({ ...r, rounds: r.rounds.map((x, i) => (i === n ? { ...x, [side]: last } : x)) })) }
    // fifteen pictures a second are enough to read along
    return ask({ ...of, template: side === "led" ? of.template : null }, mine.signal, (r) => { last = r; if (isOver(r)) put(); else timer ??= setTimeout(put, 66) })
  }
  if (times === 1) await Promise.all([one(0, "plain"), one(0, "led")])
  else for (let n = 0; n < times && !mine.signal.aborted; n++) for (const side of n % 2 ? (["led", "plain"] as const) : (["plain", "led"] as const)) if (!mine.signal.aborted) await one(n, side)
  // what was never asked is left out, unless nothing was
  change((r) => { const begun = r.rounds.filter((x) => isOver(x.plain) || isOver(x.led)); return { ...r, over: true, rounds: begun.length ? begun : r.rounds.slice(0, 1) } })
  if (ctl === mine) ctl = null
  return ended
}
