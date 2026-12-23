// The dream while it runs, and for a moment what it did. What it does to the notes shows in the list itself.
import { useEffect, useState } from "react"
import { cn } from "cn"

import type { DreamRun, DreamState } from "@/api/types"
import { Outcome, Progress } from "@/components/motion"
import { duration, isNum } from "@/lib/format"
import { counts, dreamStage, DREAM_STAGES, runEpoch, runResult } from "./model"

/** How long what it did stays, after it ended while somebody was looking. */
const STAYS = 12_000

export function DreamBand({ dream, last, className }: { dream: DreamState; last: DreamRun | null | undefined; className?: string }) {
  const active = !!dream.active, [ran, setRan] = useState<number | null>(null), [now, setNow] = useState(Date.now)
  if (active && ran !== dream.started && isNum(dream.started)) setRan(dream.started)
  useEffect(() => {
    if (active) { const t = setInterval(() => setNow(Date.now()), 1000); return () => clearInterval(t) }
    if (ran === null) return
    const t = setTimeout(() => setRan(null), STAYS)
    return () => clearTimeout(t)
  }, [active, ran])
  if (!active) {
    // the log may still show the run before
    const done = ran !== null && last && (runEpoch(last.run) ?? 0) >= ran - 5 ? last : null
    if (!done) return null
    return <p role="status" className={cn("arrive-plate hud flex items-center gap-2.5 px-4 py-2.5", className)}><Outcome ok={!done.cancelled} /><span><span className="font-medium">Dream finished.</span> {counts(done.applied) || runResult(done)}</span></p>
  }
  const { at, detail, paused } = dreamStage(dream.step)
  return (
    <section aria-label="Dream running" className={cn("arrive-plate hud px-4 py-2.5", className)}>
      <p className="flex items-baseline justify-between gap-3"><span className="min-w-0"><span className="font-medium">The dream is tidying the notes</span><span className="text-fg-3">{paused ? ", and waits while a request runs" : detail ? `, now ${detail}` : ""}</span></span>
        {isNum(dream.started) ? <span className="num shrink-0 text-sm text-fg-3">{duration(Math.max(1, Math.floor(now / 1000 - dream.started)))}</span> : null}</p>
      <ol className="mt-2 grid grid-cols-5 gap-x-1.5">
        {DREAM_STAGES.map((name, i) => (
          <li key={name} aria-current={i === at ? "step" : undefined} className="min-w-0">
            <div aria-hidden="true"><Progress label={name} live={false} value={i < at ? 1 : i === at && !paused ? null : 0} /></div>
            <p className={cn("mt-1 truncate text-sm", i === at ? "text-ember" : i < at ? "text-fg-2" : "text-fg-3", i !== at && "max-sm:hidden", i === at && "max-sm:overflow-visible")}>{name}</p>
          </li>
        ))}
      </ol>
    </section>
  )
}
