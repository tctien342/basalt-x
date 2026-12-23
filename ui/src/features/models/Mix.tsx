/** An alias as it is built: the model at the bottom, each adapter a slab as thick as it is strong, a sheet of instructions, a block a skill. */
import type { CSSProperties } from "react"

import type { Layer } from "./use"

const W = 46, D = 20, GAP = 5          // half a slab's width and depth, and the air between two
const THICK = { base: 22, adapter: 0, text: 1.5, skills: 8 } as const
const thick = (l: Layer) => (l.kind === "adapter" ? 2 + 9 * l.weight : THICK[l.kind])

/** A block seen from above and the side: `x`, `y` the middle of its floor. */
function Block({ x, y, w, d, h }: { x: number; y: number; w: number; d: number; h: number }) {
  const top = y - h
  return (
    <>
      <path className="mix-left" d={`M${x - w} ${top}V${y}L${x} ${y + d}V${top + d}Z`} />
      <path className="mix-right" d={`M${x + w} ${top}V${y}L${x} ${y + d}V${top + d}Z`} />
      <path className="mix-top" d={`M${x} ${top - d}L${x + w} ${top}L${x} ${top + d}L${x - w} ${top}Z`} />
    </>
  )
}

/** `lights`: the colours of the slots it answers in now. The slabs then have that light. Labelled by the list beside it. */
export function Mix({ layers, lights }: { layers: Layer[]; lights: string[] }) {
  const height = layers.reduce((sum, l) => sum + thick(l) + GAP, 0) - GAP + 2 * D
  let floor = height - D
  return (
    <svg aria-hidden="true" viewBox={`-50 -3 100 ${height + 6}`} className="mix w-30 shrink-0" data-lit={lights.length ? "" : undefined}>
      {layers.map((l, i) => {
        const y = floor, h = thick(l), n = Math.min(4, l.count)
        floor -= h + GAP
        return (
          // the light goes round the slots when more than one answers
          <g key={l.key} className={`mix-${l.kind}`} style={{ "--i": i, "--c": lights.length ? lights[i % lights.length] : undefined } as CSSProperties}>
            {l.kind !== "skills" ? <Block x={0} y={y} w={W} d={D} h={h} />
              // from the back to the front, so that the nearer one covers the farther
              : [[0, -10], [-23, 0], [23, 0], [0, 10]].slice(0, n).map(([x, z], k) => <Block key={k} x={x} y={y + z} w={15} d={6.5} h={h} />)}
            {l.kind === "text" ? <path className="mix-lines" d="M-26 0L0 11.3M-15 -4.8L11 6.5M-4 -9.6L22 1.7" transform={`translate(0 ${y - h})`} /> : null}
          </g>
        )
      })}
    </svg>
  )
}
