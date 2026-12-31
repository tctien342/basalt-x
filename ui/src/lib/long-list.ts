/** Where the rows of a long list stand, of which only those near the view are in the page: heights that were measured, and a guess for the others. No React. */

/** The place of what is read: the row at the top of the view, and how far the view's top is below that row's. It stays there whatever comes, goes or grows above it. */
export interface Anchor { key: string; by: number }

/** The top of each row, and at last the height of all. */
export function topsOf(keys: readonly string[], known: ReadonlyMap<string, number>, guess: number): Float64Array {
  const tops = new Float64Array(keys.length + 1)
  for (let i = 0; i < keys.length; i++) tops[i + 1] = tops[i] + (known.get(keys[i]) ?? guess)
  return tops
}
/** The row that has the height `y`: the first or the last one for a height outside of all. */
export function rowAt(tops: Float64Array, y: number): number {
  let low = 0, high = tops.length - 2
  while (low < high) { const mid = (low + high + 1) >> 1; if (tops[mid] <= y) low = mid; else high = mid - 1 }
  return Math.max(0, low)
}
export type Range = readonly [first: number, end: number]
/** The rows that are to be in the page for a view from `from` to `to`; the same as `now` while that does it, so that not every bit of scrolling draws anew. */
export function rangeFor(tops: Float64Array, from: number, to: number, now: Range, over: number): Range {
  const n = tops.length - 1
  if (!n) return now[0] === 0 && now[1] === 0 ? now : [0, 0]
  const first = rowAt(tops, from - over / 2), end = rowAt(tops, to + over / 2) + 1
  if (now[1] <= n && now[0] <= first && now[1] >= end && now[1] - now[0] <= (end - first) * 4 + 20) return now
  return [rowAt(tops, from - over), rowAt(tops, to + over) + 1]
}

/** The rows of a list that goes on: the newest as they are now, and behind them the older ones that were read before.
 *  When so much came in between that the two do not meet, the older ones go: a list with a hole would lie. */
export function joined<T extends { id: string }>(was: readonly T[], now: readonly T[], more: boolean, at: (row: T) => number): T[] {
  if (!was.length || !more) return [...now]
  const ids = new Set(now.map((r) => r.id))
  if (!was.some((r) => ids.has(r.id))) return [...now]
  const last = at(now[now.length - 1])
  return [...now, ...was.filter((r) => !ids.has(r.id) && at(r) < last)]
}
