const plain = (v: unknown): v is Record<string, unknown> => !!v && typeof v === "object" && Object.getPrototypeOf(v) === Object.prototype
const idOf = (v: unknown) => (plain(v) ? v.id : undefined)

/**
 * `now`, with every part that is the same as in `was` being that very part. A reading that says nothing new then is the old one, and a row
 * wrapped in `memo` is drawn again only when its own data changed. Rows with an `id` are compared by it, so that a new one at the top does
 * not make all others new. For what came as JSON.
 */
export function share<T>(was: unknown, now: T): T {
  if (Object.is(was, now)) return now
  if (Array.isArray(was) && Array.isArray(now)) {
    const rows = idOf(now[0]) === undefined ? null : new Map(was.map((r) => [idOf(r), r]))
    let same = was.length === now.length
    const out = now.map((v, i) => { const kept = share(rows ? rows.get(idOf(v)) : was[i], v); if (!Object.is(kept, was[i])) same = false; return kept })
    return (same ? was : out) as T
  }
  if (plain(was) && plain(now)) {
    const keys = Object.keys(now), out: Record<string, unknown> = {}
    let same = keys.length === Object.keys(was).length
    for (const k of keys) { out[k] = share(was[k], now[k]); if (!Object.is(out[k], was[k]) || !Object.hasOwn(was, k)) same = false }
    return (same ? was : out) as T
  }
  return now
}
