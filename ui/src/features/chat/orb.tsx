// The chat as one small instrument: on the round button, in the quick chat's head, and beside a reply on its way.
import "./orb.css"
import type { CSSProperties } from "react"
import { cn } from "cn"

import type { OrbState } from "./status"

const SIGN: Partial<Record<OrbState, string>> = { idle: "M16.5 17.5h15v11h-8l-4 3.6v-3.6h-3z", approval: "M24 16v9.5M24 31.6v.2", done: "M17 24.6 22 29.4 31.4 19", failed: "M18.5 18.5l11 11M29.5 18.5l-11 11" }

/** Only the picture: whoever shows it also says the state in words. */
export function Orb({ state, size, className }: { state: OrbState; size: number; className?: string }) {
  const small = size < 32
  return (
    <span aria-hidden="true" data-state={state} className={cn("orb", className)} style={{ width: size, height: size }}>
      <i className="glow" />
      <svg viewBox="0 0 48 48" className="rim"><circle cx="24" cy="24" r="22.5" /></svg>
      {small ? null : <svg viewBox="0 0 48 48" className="ticks"><circle cx="24" cy="24" r="18.2" pathLength="120.4" /></svg>}
      <svg viewBox="0 0 48 48" className="arc" style={small ? { strokeWidth: 4 } : undefined}><circle cx="24" cy="24" r={small ? 22.5 : 14} pathLength="126" /></svg>
      <svg viewBox="0 0 48 48" className="moons"><circle cx="24" cy="11.5" r="2.4" /><circle cx="34.8" cy="30.2" r="2.4" /><circle cx="13.2" cy="30.2" r="2.4" /></svg>
      <i className="core" />
      <span className="wave">{[0, 1, 2, 3].map((i) => <i key={i} style={{ "--i": i } as CSSProperties} />)}</span>
      <svg viewBox="0 0 48 48" className="sign">{SIGN[state] ? <path key={state} d={SIGN[state]} pathLength="1" className="stroke-draw" /> : null}</svg>
    </span>
  )
}
