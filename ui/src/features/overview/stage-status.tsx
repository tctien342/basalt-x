/** What the engine does now, first of the panels: an instrument that shows it, and a line for each thing with its figure. */
import { useEffect, useRef } from "react"
import { cn } from "cn"

import { useCameUp, type Frame } from "@/app/engine"
import { Outcome, Roll } from "@/components/motion"
import { run, stop } from "@/components/motion/clock"
import type { Tone } from "@/components/ui/badge"
import { Panel } from "@/components/ui/panel"
import { LoadButton } from "@/features/engine/model-panel"
import { useMediaQuery } from "@/lib/useMediaQuery"
import { createInstrument } from "./instrument"
import { acts } from "./readings"

const TEXT: Record<Tone, string> = { neutral: "text-fg-2", ok: "text-ok", warn: "text-warn", err: "text-err", ember: "text-ember", read: "text-read" }
const EDGE: Record<Tone, string> = { neutral: "var(--fg-3)", ok: "var(--ok)", warn: "var(--warn)", err: "var(--err)", ember: "var(--ember)", read: "var(--read)" }

export function StatusPanel({ frame, className }: { frame: Frame; className?: string }) {
  const now = acts(frame), box = useRef<HTMLCanvasElement>(null), instrument = useRef<ReturnType<typeof createInstrument> | null>(null)
  const still = useMediaQuery("(prefers-reduced-motion: reduce)"), colours = now.map((a) => EDGE[a.tone])
  useEffect(() => {
    const s = instrument.current = createInstrument(box.current!), key = {}
    let last = 0
    if (!still) run(key, (t) => { if (t - last > 30) { last = t; s.draw(t) } return true })
    const themes = new MutationObserver(() => { s.theme(); if (still) s.draw(performance.now(), true) })
    themes.observe(document.documentElement, { attributes: true, attributeFilter: ["data-theme"] })
    return () => { stop(key); themes.disconnect(); instrument.current = null }
  }, [still])
  useEffect(() => { instrument.current?.update(acts(frame)); if (still) instrument.current?.draw(performance.now(), true) }, [frame, still])
  return (
    <Panel title="Now" className={cn("relative", className)} light={colours[0]} signal={now.map((a) => a.word).join()}>
      {/* the light of what goes on comes from above, two colours when it does two things */}
      <i aria-hidden="true" className="pointer-events-none absolute inset-0 opacity-15" style={{ background: `radial-gradient(90% 80% at 15% 0%, ${colours[0]}, transparent 70%)${colours[1] ? `, radial-gradient(80% 80% at 95% 0%, ${colours[1]}, transparent 70%)` : ""}` }} />
      <canvas ref={box} aria-hidden="true" className="relative block h-21 w-full" />
      {/* side by side, so that the panel keeps its height when one of them ends */}
      <ul className="relative mt-3 flex min-h-17 gap-4">
        {now.map((a) => (
          <li key={a.word} className="arrive min-w-0 flex-1">
            <p className={cn("font-medium", a.figure ? "text-sm" : "text-xl font-semibold tracking-tight", TEXT[a.tone])}>{a.word}</p>
            {a.figure ? <p className={cn("num text-xl font-semibold tracking-tight whitespace-nowrap", TEXT[a.tone])}><Roll>{a.figure}</Roll>{a.unit ? <span className="ml-1 text-sm font-normal tracking-normal text-fg-3">{a.unit}</span> : null}</p> : null}
            {a.detail ? <p className={cn("num text-sm text-fg-2", now.length > 1 ? "truncate" : "text-pretty")} title={now.length > 1 ? a.detail : undefined}>{a.detail}</p> : null}
          </li>
        ))}
      </ul>
    </Panel>
  )
}

/** On the picture itself: that the engine has just come up, and what loads a model when there is none. */
export function StageLine({ frame, live }: { frame: Frame; live: boolean }) {
  const up = useCameUp(frame.live.state)
  return (
    <div className="pointer-events-none grid justify-items-center gap-1 px-2 pt-1 text-center">
      {up ? <p className="arrive flex items-center gap-2 text-lg font-medium text-ok"><Outcome ok />The engine is up</p> : null}
      <LoadButton frame={frame} live={live} />
    </div>
  )
}
