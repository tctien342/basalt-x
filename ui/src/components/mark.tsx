/** The mark of Basalt-X, which does what the engine does. It moves on by a count: every step is a transition to a place, so whatever the
 *  engine turns to, the step that runs is finished and nothing jumps. Idle, no timer runs. Shape and colours are in `lib/mark.ts`. */
import { useEffect, useState } from "react"
import { cn } from "cn"

import { still } from "@/components/motion/clock"
import { MARK_AT, MARK_BLOCK, MARK_BOX, MARK_RING, MARK_TONES } from "@/lib/mark"
import { useTheme } from "@/lib/theme"

/** `off`: asleep, no model or no connection. */
export type MarkState = "idle" | "read" | "write" | "load" | "off"
/** `turn`: how many places the outer blocks went on, odd between the corners. */
export interface Course { state: MarkState; tick: number; turn: number }

/** How long a tick is in ms; what is not here stands still. A step of the blocks takes two of them. */
const TICK: Partial<Record<MarkState, number>> = { write: 350, read: 800, load: 200 }
/** Loading in ticks: the blocks stand, go, and drop in again one after the other. It begins and rests where all stand. */
const ROUND = 16, STAND = 12

export const begin = (state: MarkState, turn = 0): Course => ({ state, turn, tick: state === "load" ? STAND : 0 })
export const next = (c: Course): Course => ({ ...c, tick: c.tick + 1, turn: c.turn + (c.state === "write" && c.tick % 2 === 0 ? 1 : 0) })

export interface Pose { outer: { x: number; y: number; opacity: number }[]; middle: { y: number; scale: number; opacity: number } }
export function pose({ state, tick, turn }: Course): Pose {
  const beat = (state === "write" || state === "read") && tick % 2 === 1, at = tick % ROUND
  const shown = (i: number) => state !== "load" || (at > i && at <= STAND), lift = (i: number) => (state === "load" && (at <= i || at === ROUND - 1) ? -26 : 0)
  return {
    outer: [0, 1, 2, 3].map((i) => { const [x, y] = MARK_RING[(i * 2 + turn) % 8]; return { x, y: y + lift(i), opacity: !shown(i) ? 0 : state === "read" && beat ? 0.45 : 1 } }),
    middle: { y: lift(4), scale: beat ? 1.22 : 1, opacity: shown(4) ? 1 : 0 },
  }
}

const MID = MARK_AT[1], MOVE = "transform .42s cubic-bezier(.6,0,.2,1), opacity .4s ease-in-out"

export function Mark({ state, className }: { state: MarkState; className?: string }) {
  const tone = MARK_TONES[useTheme().resolved], [course, setCourse] = useState(() => begin(state))
  if (course.state !== state) setCourse(begin(state, course.turn))
  useEffect(() => {
    const ms = TICK[state]
    if (!ms) return
    const timer = setInterval(() => { if (!still()) setCourse(next) }, ms)
    return () => clearInterval(timer)
  }, [state])
  // left between the corners, the blocks take the one step that makes the X again
  const between = state !== "write" && course.turn % 2 === 1
  useEffect(() => {
    if (!between) return
    const timer = setTimeout(() => setCourse((c) => ({ ...c, turn: c.turn + 1 })), 450)
    return () => clearTimeout(timer)
  }, [between])

  const { outer, middle } = pose(course), block = { width: MARK_BLOCK, height: MARK_BLOCK }
  const inMiddle = (opacity: number) => ({ transform: `translateY(${middle.y}px) scale(${middle.scale})`, transformBox: "fill-box", transformOrigin: "center", transition: MOVE, opacity }) as const
  return (
    <svg viewBox={`0 0 ${MARK_BOX} ${MARK_BOX}`} aria-hidden="true" data-state={state} className={cn("overflow-visible transition-opacity duration-500", state === "off" && "opacity-40", className)}>
      {MARK_RING.map(([x, y]) => <rect key={`${x} ${y}`} x={x} y={y} {...block} fill={tone.empty} />)}
      {outer.map((b, i) => <rect key={i} {...block} fill={tone.corners[i]} style={{ transform: `translate(${b.x}px, ${b.y}px)`, opacity: b.opacity, transition: MOVE }} />)}
      <rect x={MID} y={MID} {...block} fill={tone.middle} style={inMiddle(middle.opacity)} />
      <rect x={MID} y={MID} {...block} fill="var(--read)" style={inMiddle(state === "read" ? 1 : 0)} />
    </svg>
  )
}
