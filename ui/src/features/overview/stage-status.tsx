/** The state over the picture: a line for each thing the engine does, with its figure and a strip of ticks that shows how far or how fast. */
import { cn } from "cn"

import type { Tone } from "@/components/ui/badge"
import { useCameUp, type Frame } from "@/app/engine"
import { Outcome, Roll } from "@/components/motion"
import { LoadButton } from "@/features/engine/model-panel"
import { acts, type Act } from "./readings"
import "./stage-status.css"

const TICKS = 40
const TEXT: Record<Tone, string> = { neutral: "text-fg-2", ok: "text-ok", warn: "text-warn", err: "text-err", ember: "text-ember", read: "text-read" }

/** `part`: lit as far as it is done. Else a wave while something goes on, higher when it is faster; flat when nothing does. */
function Strip({ act: { part, busy, rate = 0 } }: { act: Act }) {
  const lit = part === undefined ? -1 : Math.round(part * TICKS)
  return (
    <div aria-hidden="true" className="flex h-3 items-end gap-[3px]" data-wave={busy && part === undefined ? "" : undefined} style={{ "--high": 0.45 + 0.55 * Math.min(1, rate) } as React.CSSProperties}>
      {Array.from({ length: TICKS }, (_, i) => (
        <i key={i} className={cn("stage-tick h-full flex-1 bg-current", part === undefined ? (busy ? "opacity-80" : "opacity-30") : i < lit ? "opacity-90" : "opacity-20", i === lit - 1 && "stage-front")} style={{ animationDelay: `${-((i * 0.37) % 1.3)}s` }} />
      ))}
    </div>
  )
}

export function StageStatus({ frame, live, className }: { frame: Frame; live: boolean; className?: string }) {
  const up = useCameUp(frame.live.state), pick = frame.live.state === "unloaded" && !!frame.models?.length   // the button below says it then
  return (
    <div className={cn("pointer-events-none grid gap-3 px-2 pt-1", className)}>
      {up ? <p className="arrive flex items-center gap-2 font-medium text-ok"><Outcome ok />The engine is up</p> : null}
      {/* side by side where the stage is narrow and there is little height */}
      <div className="flex gap-x-6 gap-y-3 @min-[34rem]:flex-col">{acts(frame).map((a) => (
        <div key={a.word} className={cn("arrive grid min-w-0 flex-1 content-start gap-1.5", TEXT[a.tone])}>
          <p className="flex items-baseline justify-between gap-3">
            <span className="stage-word text-xl font-semibold tracking-tight">{a.word}</span>
            {a.figure ? <span className="num text-lg font-semibold whitespace-nowrap"><Roll>{a.figure}</Roll>{a.unit ? <span className="ml-1 text-sm font-normal text-fg-3">{a.unit}</span> : null}</span> : null}
          </p>
          <Strip act={a} />
          {a.detail && !pick ? <p className="num text-sm text-pretty text-fg-2">{a.detail}</p> : null}
        </div>
      ))}</div>
      <LoadButton frame={frame} live={live} />
    </div>
  )
}
