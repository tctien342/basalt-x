import { useEffect, useState } from "react"
import { IconPlugConnectedX } from "@tabler/icons-react"
import { cn } from "cn"

import { useEngine } from "@/app/engine"
import { Empty, Skeleton } from "@/components/ui/panel"
import { Drafting, Pauses } from "./activity"
import { ExpertMatrix } from "./matrix-panel"
import { ModelChoicePanel } from "./model-choice"
import { ModelPanel } from "./model-panel"
import { Memory, Scheduler } from "./now"
import { Totals } from "./totals"

export default function ControlView() {
  const { frame, status, live } = useEngine(), [rest, setRest] = useState(false)
  // the last row, mostly out of view, one frame later: all at once would hold the page for a tenth of a second. It fades in after the others anyway
  useEffect(() => { const id = requestAnimationFrame(() => setRest(true)); return () => cancelAnimationFrame(id) }, [])
  if (!frame) {
    return status === "offline"
      ? <Empty icon={<IconPlugConnectedX />} title="The engine is not answering">The controls appear by themselves as soon as it is back.</Empty>
      : <div className="grid gap-4"><Skeleton className="h-28" /><Skeleton className="h-80" /></div>
  }
  return (
    <div className={cn("grid gap-4 xl:grid-cols-[minmax(0,1fr)_minmax(20rem,26rem)]", !live && "opacity-60")}>
      <div className="min-w-0 xl:col-span-2"><ModelPanel frame={frame} live={live} /></div>
      <div className="min-w-0 empty:hidden xl:col-span-2"><ModelChoicePanel live={live} loading={!!frame.live.load} /></div>
      <div className="min-w-0 xl:col-span-2"><Totals totals={frame.totals} live={live} /></div>
      <div className="min-w-0 xl:col-span-2"><ExpertMatrix main={frame?.hardware?.gpus?.[0]?.index} /></div>
      {rest ? <>
        <div className="flex min-w-0 flex-col gap-4">
          <Drafting frame={frame} />
          <Pauses frame={frame} />
        </div>
        <div className="grid min-w-0 content-start items-start gap-4 md:max-xl:grid-cols-2">
          <Scheduler frame={frame} />
          <Memory frame={frame} live={live} />
        </div>
      </> : null}
    </div>
  )
}
