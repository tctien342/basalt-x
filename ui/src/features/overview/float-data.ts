/** Which lines of the log float over the picture. No React. */
import type { Api } from "@/api/client"
import { foldLines, toLine, type Entry, type Line } from "@/features/engine/log-data"

/** The last lines of the log, from where it last stopped; a restarted server starts over. */
export function newestFeed(client: Pick<Api, "logs">, keep = 80) {
  let cursor = 0, held: Line[] = []
  return async (): Promise<Line[]> => {
    const r = await client.logs({ after: cursor || undefined, limit: 500 })
    if (r.last < cursor) { cursor = 0; held = []; return held }
    cursor = r.last
    held = [...held, ...r.lines.map(toLine)].slice(-keep)
    return held
  }
}

/** The newest first. What is made for programs (a line of JSON) and empty lines are left to the Log page. */
export const said = (lines: Line[], most = 9): Entry[] => foldLines(lines.filter((l) => l.text.trim() && !/[{[]"/.test(l.text))).slice(-most).reverse()

/** The entries that slide in: those not shown before, when they are few. A burst just stands there, or the whole list would blink. */
export function arriving(before: ReadonlySet<Entry["key"]> | null, now: readonly Entry[]): Set<Entry["key"]> {
  const fresh = before ? now.filter((e) => !before.has(e.key)) : []
  return new Set(fresh.length <= 3 ? fresh.map((e) => e.key) : [])
}
