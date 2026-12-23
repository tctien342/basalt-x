import { useState } from "react"
import { Link } from "react-router"
import { cn } from "cn"

import type { NoteAround } from "@/api/types"
import { catLabel, kindLabel, orbit } from "./model"

const SIZE = 240, MID = SIZE / 2

/** The notes closest in meaning, as a picture: this note in the middle, the closest one next to it, the others further out in turn. */
export function Around({ around, similar, href, className }: { around: NoteAround[]; /** The one the list calls similar. */ similar?: string; href(id: string): string; className?: string }) {
  const [lit, setLit] = useState<number | null>(null)
  const at = orbit(around.map((n) => n.score)).map(({ angle, r }) => ({ x: MID + Math.cos(angle) * r, y: MID + Math.sin(angle) * r }))
  const point = (i: number) => ({ onPointerEnter: () => setLit(i), onPointerLeave: () => setLit(null), onFocus: () => setLit(i), onBlur: () => setLit(null) })
  return (
    <section aria-labelledby="around" className={cn("min-w-0", className)}>
      <h3 id="around" className="font-medium">Nearest in meaning</h3>
      <div className="mt-2 grid items-center gap-x-6 gap-y-3 @md:grid-cols-[15rem_minmax(0,1fr)] @4xl:grid-cols-1">
        <div aria-hidden="true" className="relative mx-auto" style={{ width: SIZE, height: SIZE }}>
          <svg viewBox={`0 0 ${SIZE} ${SIZE}`} className="absolute inset-0 fill-none">
            {[36, 66, 96].map((r) => <circle key={r} cx={MID} cy={MID} r={r} className="stroke-line" />)}
            <circle cx={MID} cy={MID} r={112} className="stroke-fg-3/50" strokeWidth={5} strokeDasharray="1 7.8" />
            {at.map((p, i) => <path key={around[i].id} d={`M${MID} ${MID}L${p.x} ${p.y}`} pathLength={1} style={{ "--i": i } as object} className={cn("stroke-draw", lit === i ? "stroke-ember" : "stroke-fg-3/60")} />)}
            <circle cx={MID} cy={MID} r={9} className="fill-surface stroke-fg-2" /><circle cx={MID} cy={MID} r={4} className="fill-fg" />
          </svg>
          <div className="stagger">
            {at.map((p, i) => (
              <Link key={around[i].id} to={href(around[i].id)} tabIndex={-1} {...point(i)} style={{ left: p.x - 13, top: p.y - 13 }}
                className={cn("num absolute flex size-6.5 items-center justify-center rounded-full border bg-surface text-xs font-medium transition-colors", lit === i ? "border-ember text-ember" : "border-fg-3 text-fg-2")}>{i + 1}</Link>
            ))}
          </div>
        </div>
        <ol className="stagger min-w-0">
          {around.map((n, i) => (
            <li key={n.id}>
              <Link to={href(n.id)} {...point(i)} className={cn("flex gap-2.5 rounded-md px-2 py-1.5 -outline-offset-2 transition-colors", lit === i && "bg-hover")}>
                <span aria-hidden="true" className={cn("num w-3 shrink-0 text-sm", lit === i ? "text-ember" : "text-fg-3")}>{i + 1}</span>
                <span className="min-w-0"><span className="line-clamp-2 text-sm break-words">{n.title || "(untitled)"}</span>
                  <span className="block text-sm text-fg-3">{kindLabel(n.kind)} in {catLabel(n.category)}{n.id === similar ? ", similar" : ""}</span></span>
              </Link>
            </li>
          ))}
        </ol>
      </div>
    </section>
  )
}
