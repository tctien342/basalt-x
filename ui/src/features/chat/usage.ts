// What the runs in the sandbox of a chat use (serve/usage.py), as two lines over the last minute. The server says only what is so now; the line is what this page has seen. No React.
/** `at`, `began`: seconds of the server's clock. `cpu`: seconds used since `began`, by all runs of this stretch of work. `cpus`, `room`: the limits, null for none. */
export interface Now { at: number; began: number; cpu: number; memory: number; processes: number; cpus: number | null; room: number | null }
export interface Usage { now: Now | null; /** The last stretch of work that took a second or more and is over. */ last: { cpu: number; peak: number; seconds: number } | null }
/** `first`: a stretch of work begins here, so no line leads to it. */
export interface Point { at: number; cores: number; memory: number; first?: true }
export interface Line { began: number; cpu: number; points: readonly Point[]; cpus: number | null; room: number | null }

export const SPAN = 60

/** The line with what was read now. `cores`: on average since the reading before. */
export function grown(line: Line | undefined, now: Now): Line {
  const before = line?.points.at(-1)
  if (line && now.at === before?.at) return line
  const same = line && before && line.began === now.began && now.at > before.at ? { at: before.at, cpu: line.cpu } : null, from = same ?? { at: now.began, cpu: 0 }
  const point = { at: now.at, cores: Math.max(0, (now.cpu - from.cpu) / Math.max(0.05, now.at - from.at)), memory: now.memory }
  const old = before && now.at > before.at ? line!.points : [], all: Point[] = [...old, ...(same ? [] : [{ at: now.began, cores: 0, memory: 0, first: true as const }]), point]
  const edge = all.findLastIndex((p) => p.at <= now.at - SPAN)        // one before the edge, so that the line comes in from outside
  return { began: now.began, cpu: now.cpu, points: all.slice(Math.max(0, edge)), cpus: now.cpus, room: now.room }
}

/** The line and the area under it in a box of `w` by `h`, the newest at the right, from 0 to `most` (null: a little over its own highest). */
export function drawn(points: readonly Point[], of: "cores" | "memory", most: number | null, w: number, h: number): { line: string; area: string } {
  const top = most ?? 1.15 * Math.max(...points.map((p) => p[of]), Number.EPSILON), end = points.at(-1)?.at ?? 0
  const xy = points.map((p) => [w - ((end - p.at) / SPAN) * w, h - Math.min(1, p[of] / top) * (h - 1)].map((n) => +n.toFixed(1)))
  const parts: number[][][] = []
  points.forEach((p, i) => { if (p.first || !parts.length) parts.push([xy[i]]); else parts.at(-1)!.push(xy[i]) })
  const line = parts.map((part) => `M${part.map((p) => p.join(" ")).join("L")}`)
  return { line: line.join(""), area: parts.map((part, i) => `${line[i]}L${part.at(-1)![0]} ${h}L${part[0][0]} ${h}Z`).join("") }
}
