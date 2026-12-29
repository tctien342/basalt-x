/** Behind a slot that waits for a tool: small squares that change places, as the small cubes do in its sandbox in the 3D picture. */
import type { CSSProperties } from "react"
import { cn } from "cn"

const COLS = 12, ROWS = 6, STEP = 16, HOPS = 4
/** Pairs of cells [column, row] that swap, a pair a hop; the last hops lead back. Each square's way is a loop. */
const PAIRS = [[[1, 1], [3, 1]], [[4, 3], [4, 5]], [[6, 0], [6, 2]], [[7, 4], [9, 4]], [[8, 1], [10, 1]], [[11, 3], [11, 5]], [[2, 4], [2, 2]], [[9, 2], [9, 0]]] as const

export function ToolTiles({ on, color }: { on: boolean; color: string }) {
  return (
    <span aria-hidden="true" data-on={on || undefined} className={cn("tool-tiles pointer-events-none absolute inset-y-0 right-0 -z-10 overflow-hidden opacity-0 transition-opacity duration-500", on && "opacity-100")}
      style={{ width: COLS * STEP, "--tile": color } as CSSProperties}>
      {on ? PAIRS.flatMap(([a, b], n) => [[a, b], [b, a]].map(([from, to], k) => (
        <i key={`${n}.${k}`} style={{ left: from[0] * STEP, top: `calc(50% + ${(from[1] - ROWS / 2) * STEP}px)`, "--dx": `${(to[0] - from[0]) * STEP}px`, "--dy": `${(to[1] - from[1]) * STEP}px`, opacity: k ? 0.13 : 0.36, animationDelay: `${-(n % HOPS) * 0.6}s` } as CSSProperties} />
      ))) : null}
    </span>
  )
}
