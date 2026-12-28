/**
 * Heat in the picture, for 3D and 2D: what is throttled glows red like coal, and embers rise from its blocks. Measured: which place it is and how long it
 * is held back (`lib/heat.ts`). Made up: the flicker, and which block an ember leaves.
 */
import type { Hot } from "@/lib/heat"

const MOST = 120, A_SECOND = 34, STILL = 28
/** Numbers of an ember: from where (3), a chance of its own, how far through its life (0..1). */
export const EMBER = 5
/** How hot the places in the order of `tier` are. */
export const levels = (h: Hot | null | undefined): [number, number, number] => (h ? [h.gpu0, h.gpu1, h.ram] : [0, 0, 0])
/** The glow of coal, 0..1: every block breathes on its own. */
export const coal = (time: number, own: number): number => 0.62 + 0.24 * Math.sin(time * (1.4 + 2.1 * own) + own * 40) + 0.14 * Math.sin(time * 5.3 + own * 97)

/** The red of what burns: a colour with most of its grey taken out. */
export const deep = (c: readonly number[]): [number, number, number] => { const low = Math.min(...c), top = Math.max(...c, 0.001); return c.map((v) => Math.max(0, (v - low * 0.85) / (top - low * 0.85)) * Math.max(top, 0.8)) as [number, number, number] }

export interface Ember { block: number; own: number; life: number }
export function createEmbers(random: () => number, still: boolean) {
  let all: Ember[] = [], due = 0
  /** A block of a hot place; the hotter, the more often. None after some tries: there are hardly any. */
  const pick = (tier: readonly number[], hot: readonly number[]) => {
    for (let n = 0; n < 12; n++) { const b = Math.floor(random() * tier.length); if (random() < (hot[tier[b]] ?? 0)) return b }
    return -1
  }
  return {
    get all() { return all },
    step(dt: number, tier: readonly number[], hot: readonly number[]) {
      const top = tier.length ? Math.max(...hot) : 0, add = (life: number) => { const block = pick(tier, hot); if (block >= 0) all.push({ block, own: random(), life }) }
      all = all.filter((e) => (e.life += dt * (0.32 + 0.3 * e.own)) < 1 && e.block < tier.length)
      if (still) { if (top < 0.05) all = []; else if (!all.length) for (let n = 0; n < STILL; n++) add((n + 0.5) / STILL); return }
      due = top < 0.05 ? 0 : Math.min(3, due + dt * A_SECOND * top)
      for (; due >= 1; due--) if (all.length < MOST) add(0)
    },
  }
}
