/** What of the machine is slowed down now, by its heat or by a limit on its power, from the readings of one frame. */
import type { MetricsHardware, Thermals } from "@/api/types"
import { percent } from "@/lib/format"

export type Place = "gpu0" | "gpu1" | "ram" | "cpu" | "ssd"
/** `share`: the part of the last half minute it was slowed for; null where only this moment is known. `capped`: held at its power limit, which is no fault. */
export interface Slowed { place: Place; share: number | null; temp: number | null; capped: boolean; why: string }

/** Less than this is a short dip that nobody notices. */
const SOME = 0.005
/** A memory module as warm as this is close to where its controller slows it down. */
export const WARM = 70

const most = (v: readonly (number | null | undefined)[]) => { const n = v.filter((x): x is number => typeof x === "number"); return n.length ? Math.max(...n) : null }
export const hottest = (t: Thermals | null | undefined): number | null => most((t?.ram ?? []).map((c) => c.temp))

export function slowed(hw: MetricsHardware | null | undefined): Slowed[] {
  const t = hw?.thermals, out: Slowed[] = []
  for (const [i, g] of (hw?.gpus ?? []).slice(0, 2).entries()) {
    if (g.throttle) out.push({ place: i ? "gpu1" : "gpu0", share: null, temp: g.temp ?? null, capped: g.throttle === "power cap", why: g.throttle })
  }
  const share = (rows: readonly { throttled: number | null; temp: number | null }[], place: Place, why: string) => {
    const s = most(rows.map((r) => r.throttled)) ?? 0
    if (s >= SOME) out.push({ place, share: s, temp: most(rows.filter((r) => (r.throttled ?? 0) >= SOME).map((r) => r.temp)), capped: false, why })
  }
  share(t?.ram ?? [], "ram", "A memory channel stood still, and all of them wait for the slowest")
  share(t?.cpu ?? [], "cpu", "The processor lowered its clock to cool down")
  const ssd = (t?.ssd ?? []).filter((s) => s.limit !== null && s.temp >= s.limit)
  if (ssd.length) out.push({ place: "ssd", share: null, temp: most(ssd.map((s) => s.temp)), capped: false, why: "It is as hot as the drive allows and reads more slowly" })
  return out
}

/** "Throttled 11%", for a label. */
export const slowText = (s: Slowed): string => (s.capped ? "At its power limit" : s.share === null ? "Throttled" : `Throttled ${percent(s.share, 1)}`)

/** How red the places of the picture are, 0..1: the blocks of each card and those in RAM (which a slow processor holds up as well), and the table on the SSD. */
export interface Hot { gpu0: number; gpu1: number; ram: number; table: number }
export function hot(all: readonly Slowed[]): Hot | null {
  const real = all.filter((s) => !s.capped); if (!real.length) return null
  // it is plain to see from the first moment; a third of the time is as bad as it gets
  const much = (...places: Place[]) => Math.max(0, ...real.filter((s) => places.includes(s.place)).map((s) => (s.share === null ? 1 : 0.6 + 0.4 * Math.min(1, s.share * 3))))
  return { gpu0: much("gpu0"), gpu1: much("gpu1"), ram: much("ram", "cpu"), table: much("ssd") }
}
