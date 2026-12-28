/** What the engine does now, first of the panels: an instrument that shows it, and a line for each thing with its figure. A training is one of them: in large while the engine rests, else a line under its work. */
import { useEffect, useRef } from "react"
import { Link } from "react-router"
import { cn } from "cn"

import { useCameUp, type Frame } from "@/app/engine"
import { Outcome, Roll } from "@/components/motion"
import { PACE, paced } from "@/components/motion/clock"
import { Status, type Tone } from "@/components/ui/badge"
import { Panel } from "@/components/ui/panel"
import { LoadButton } from "@/features/engine/model-panel"
import { useMediaQuery } from "@/lib/useMediaQuery"
import { createInstrument } from "./instrument"
import type { NightWindow } from "@/features/train/domain"
import type { Show } from "@/scene/feed"
import { acts, trainingNow } from "./readings"
import { HeatStatus } from "./throttle"
import { slowed } from "@/lib/heat"

const TEXT: Record<Tone, string> = { neutral: "text-fg-2", ok: "text-ok", warn: "text-warn", err: "text-err", ember: "text-ember", read: "text-read", index: "text-fg" }
const EDGE: Record<Tone, string> = { neutral: "var(--fg-3)", ok: "var(--ok)", warn: "var(--warn)", err: "var(--err)", ember: "var(--ember)", read: "var(--read)", index: "var(--fg)" }

export function StatusPanel({ frame, live, show, night, className }: { frame: Frame; live: boolean; show?: Show | null; night?: NightWindow; className?: string }) {
  const train = show ? trainingNow(show, frame, night) : null, now = train?.alone ? [train] : acts(frame), box = useRef<HTMLCanvasElement>(null), instrument = useRef<ReturnType<typeof createInstrument> | null>(null), busy = useRef(true)
  const burns = live && slowed(frame.hardware).some((s) => !s.capped)
  const still = useMediaQuery("(prefers-reduced-motion: reduce)"), colours = now.map((a) => EDGE[a.tone])
  useEffect(() => {
    const s = instrument.current = createInstrument(box.current!), end = still ? null : paced(() => (busy.current ? PACE.work : PACE.rest), (t) => s.draw(t))
    const themes = new MutationObserver(() => { s.theme(); if (still) s.draw(performance.now(), true) })
    themes.observe(document.documentElement, { attributes: true, attributeFilter: ["data-theme"] })
    return () => { end?.(); themes.disconnect(); instrument.current = null }
  }, [still])
  useEffect(() => { busy.current = !!train || now.some((a) => a.tone === "read" || a.tone === "ember" || a.tone === "index"); instrument.current?.update(train?.alone ? [] : acts(frame), train); if (still) instrument.current?.draw(performance.now(), true) })   // each reading is a new frame
  return (
    <Panel title="Now" actions={live ? <HeatStatus frame={frame} /> : null} className={cn("relative", className)} light={colours[0]} signal={[...now, ...(train ? [train] : [])].map((a) => a.word).join()}>
      {/* the light of what goes on comes from above, two colours when it does two things */}
      <i aria-hidden="true" className="pointer-events-none absolute inset-0 opacity-15" style={{ background: `radial-gradient(90% 80% at 15% 0%, ${colours[0]}, transparent 70%)${colours[1] ? `, radial-gradient(80% 80% at 95% 0%, ${colours[1]}, transparent 70%)` : ""}` }} />
      <i aria-hidden="true" className={cn("pointer-events-none absolute inset-0 transition-opacity duration-1000", burns ? "opacity-30" : "opacity-0")} style={{ background: "radial-gradient(120% 100% at 100% 0%, var(--err), transparent 75%)" }} />
      <canvas ref={box} aria-hidden="true" className="relative block h-21 w-full" />
      {/* side by side, so that the panel keeps its height when one of them ends */}
      {train?.alone ? (
        <div key={train.word} className="arrive relative mt-3 min-h-23">
          <p className={cn("text-xl font-semibold tracking-tight", TEXT[train.tone])}>{train.word}</p>
          <JobLink {...train} className="block" />
          {train.pace ? <p className="num text-sm text-fg-2">{train.pace}</p> : null}
          {train.detail ? <p className={cn("line-clamp-3 text-sm text-pretty [overflow-wrap:anywhere]", train.tone === "err" ? "text-err" : "text-fg-2")} title={train.detail}>{train.detail}</p> : null}
        </div>
      ) : <ul className="relative mt-3 flex min-h-17 gap-4">
        {now.map((a) => (
          <li key={a.word} className="arrive min-w-0 flex-1">
            <p className={cn("font-medium", a.figure ? "text-sm" : "text-xl font-semibold tracking-tight", TEXT[a.tone])}>{a.word}</p>
            {a.figure ? <p className={cn("num text-xl font-semibold tracking-tight whitespace-nowrap", TEXT[a.tone])}><Roll>{a.figure}</Roll>{a.unit ? <span className="ml-1 text-sm font-normal tracking-normal text-fg-3">{a.unit}</span> : null}</p> : null}
            {a.detail ? <p className={cn("num text-sm text-fg-2", now.length > 1 || a.tone === "index" ? "truncate" : "text-pretty")} title={now.length > 1 || a.tone === "index" ? a.detail : undefined}>{a.detail}</p> : null}
          </li>
        ))}
      </ul>}
      {train && !train.alone ? <p className="relative mt-1 flex h-5 min-w-0 items-center gap-2 text-sm"><Status tone={train.tone} live={train.busy} className="shrink-0">{train.word}</Status><JobLink {...train} />{train.pace ? <span className="num ml-auto shrink-0 text-fg-2">{train.pace}</span> : null}</p> : null}
    </Panel>
  )
}

const JobLink = ({ id, name, className }: { id: string; name: string; className?: string }) =>
  <Link to={`/models/training/${encodeURIComponent(id)}`} title={name} className={cn("min-w-0 truncate rounded-sm text-sm font-medium text-fg underline-offset-3 hover:underline", className)}>{name}</Link>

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
