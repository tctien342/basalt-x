import { useMemo, useRef, useState, type KeyboardEvent, type ReactNode, type RefObject } from "react"
import { cn } from "cn"

import { finder, kept, type Texts } from "@/lib/find"
import { int } from "@/lib/format"
import { useShortcuts } from "@/lib/useShortcuts"
import { Button } from "./button"
import { SearchInput } from "./fields"
import { Empty } from "./panel"

/** A text of a list that lasts as long as the page is open. */
export function useKept(list: string): [string, (text: string) => void] {
  const [text, setText] = useState(() => kept.get(list) ?? "")
  return [text, (now) => { kept.set(list, now); setText(now) }]
}

export interface Find { query: string; set(text: string): void; /** Something is typed. */ on: boolean; hit(texts: Texts): boolean; box: RefObject<HTMLInputElement | null> }
/** The search of one list, by a name of its own. `slash`: the key / puts the cursor in it; not in a form or a sheet. */
export function useFind(list: string, slash = true): Find {
  const [query, set] = useKept(list), box = useRef<HTMLInputElement>(null), hit = useMemo(() => finder(query), [query])
  useShortcuts({ "/": (e) => { e.preventDefault(); box.current?.focus(); box.current?.select() } }, slash)
  return { query, set, on: query.trim() !== "", hit, box }
}

/** Esc empties a search that has something in it; the next one leaves it. */
export const escEmpties = (query: string, empty: () => void) => (e: KeyboardEvent) => { if (e.key === "Escape" && query) { e.preventDefault(); e.stopPropagation(); empty() } }

/** What the search field says at its end: nothing while nothing is typed. */
export const countOf = (on: boolean, shown: number, of: number) => (on ? `${int(shown)} of ${int(of)}` : "")

/** Stands at the head of its list, and says how many of how many are left. */
export function ListSearch({ find, label, shown, of, className }: { find: Find; label: string; shown: number; of: number; className?: string }) {
  return <SearchInput ref={find.box} label={label} count={countOf(find.on, shown, of)} className={cn("w-full sm:max-w-96", className)} value={find.query} onChange={(e) => find.set(e.target.value)} onKeyDown={escEmpties(find.query, () => find.set(""))} />
}

/** In the place of the rows. `what`: "skill"; `clear`: when more than the search narrows the list. */
export function NothingFound({ find, what, clear, children, className }: { find: Find; what: string; clear?(): void; children?: ReactNode; className?: string }) {
  return <Empty className={className} title={find.on ? `No ${what} matches “${find.query.trim()}”` : `No ${what} matches`} action={<Button onClick={clear ?? (() => find.set(""))}>{clear ? "Show all" : "Clear search"}</Button>}>{children}</Empty>
}
