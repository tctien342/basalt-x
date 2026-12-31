/** What the two lists have in common: their box, and the rows behind the last one. */
import { useEffect, useState, type ReactNode, type RefObject } from "react"
import { useLocation } from "react-router"
import { cn } from "cn"

import { Button } from "@/components/ui/button"
import type { LongListHandle } from "@/components/ui/long-list"
import { int } from "@/lib/format"
import { have, MOST, older, type Listed } from "./listed"

/** The box of a list. `late`: another question was asked, and these rows are still those of the one before. */
export function ListBox({ late, children }: { late: boolean; children: ReactNode }) {
  return (
    <div aria-busy={late || undefined} className={cn("relative min-h-0 flex-1", late && "late")}>
      <div data-scroll className="h-full overflow-y-auto pb-16 [overflow-anchor:none]">{children}</div>
    </div>
  )
}

const sighted = new Map<string, string>()
/** Scrolls the list to the row that was opened: not when it opened by itself, and not when one only comes back. `there`: the list has rows. */
export function useInSight(tab: string, list: RefObject<LongListHandle | null>, id: string | undefined, there: boolean): void {
  const itself = !!(useLocation().state as { newest?: boolean } | null)?.newest
  useEffect(() => {
    if (!id || !there || sighted.get(tab) === id) return
    sighted.set(tab, id)
    if (!itself) list.current?.show(id)
  }, [tab, list, id, there, itself])
}

interface More { load(): void; asks: boolean; failed: boolean }
/** Loads the rows behind the last one, once at a time. */
export function useOlder<T extends { id: string }>(tab: string, now: Listed<T> | undefined, ask: (last: T) => Promise<{ rows: T[]; more: boolean }>, refresh: () => void): More {
  const [state, set] = useState({ asks: false, failed: false }), about = now?.about ?? ""
  const load = async () => {
    const last = have<T>(tab, about)?.at(-1)
    if (!last || state.asks) return
    set({ asks: true, failed: false })
    try { older(tab, about, await ask(last)); refresh(); set({ asks: false, failed: false }) } catch { set({ asks: false, failed: true }) }
  }
  return { ...state, load: () => void load() }
}
/** Under the last row: what comes by itself when one gets near, and for the keyboard a button. */
export function Older({ of, more, full }: { of: More; more: boolean; full: boolean }) {
  if (full) return <p className="p-3 text-sm text-fg-3">These are the newest {int(MOST)}. Search or filter to find older ones.</p>
  return more ? <p className="p-3 text-center text-sm text-fg-3">{of.failed ? "The older ones did not load. " : null}<Button size="sm" disabled={of.asks} onClick={of.load}>{of.asks ? "Loading…" : of.failed ? "Try again" : "Show older"}</Button></p> : null
}
