/** The rows of a list as far as they were read: the newest are asked for again and again, older ones once, when one comes near them. No React. */
import { joined } from "@/lib/long-list"

/** Rows of a list at most, all in the memory of the page. */
export const MOST = 5000
export interface Listed<T> { about: string; rows: T[]; more: boolean }
/** By tab: they are there at once when one comes back. */
const kept = new Map<string, Listed<never>>()
export const forget = (tab: string) => { kept.delete(tab) }

/** The newest rows came. `about`: what was asked for; another question begins anew. */
export function newest<T extends { id: string }>(tab: string, about: string, got: { rows: T[]; more: boolean }, at: (row: T) => number): Listed<T> {
  const was = kept.get(tab) as Listed<T> | undefined, rows = joined(was?.about === about ? was.rows : [], got.rows, got.more, at).slice(0, MOST)
  const now = { about, rows, more: rows.length > got.rows.length ? was!.more : got.more }
  kept.set(tab, now as Listed<never>)
  return now
}
/** Older ones came, for the question `about`; if another one was asked since, they are of no use. */
export function older<T extends { id: string }>(tab: string, about: string, got: { rows: T[]; more: boolean }): void {
  const was = kept.get(tab) as Listed<T> | undefined
  if (was?.about !== about) return
  const ids = new Set(was.rows.map((r) => r.id)), rows = [...was.rows, ...got.rows.filter((r) => !ids.has(r.id))].slice(0, MOST)
  kept.set(tab, { about, rows, more: got.more } as Listed<never>)
}
export const have = <T>(tab: string, about: string): T[] | null => { const was = kept.get(tab); return was?.about === about ? (was.rows as T[]) : null }
