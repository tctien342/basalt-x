import { IconPlugConnectedX } from "@tabler/icons-react"
import { cn } from "cn"

import { useEngine } from "@/app/engine"
import { Empty, Skeleton } from "@/components/ui/panel"
import { Drafting, Pauses } from "./activity"
import { ExpertMatrix } from "./matrix-panel"
import { HelperPanel } from "./helper-panel"
import { ModelPanel } from "./model-panel"
import { Memory, Scheduler } from "./now"
import { Settings } from "./settings"
import { HubToken } from "./token"
import { Setup } from "./setup"
import { Totals } from "./totals"

export default function ControlView() {
  const { frame, status, live } = useEngine()
  if (!frame) {
    return status === "offline"
      ? <Empty icon={<IconPlugConnectedX />} title="The engine is not answering">The controls appear by themselves as soon as it is back.</Empty>
      : <div className="grid gap-4"><Skeleton className="h-28" /><Skeleton className="h-80" /></div>
  }
  return (
    <div className={cn("grid gap-4 xl:grid-cols-[minmax(0,1fr)_minmax(20rem,26rem)]", !live && "opacity-60")}>
      <div className="min-w-0 xl:col-span-2"><ModelPanel frame={frame} live={live} /></div>
      <div className="min-w-0 xl:col-span-2"><ExpertMatrix /></div>
      <div className="flex min-w-0 flex-col gap-4">
        <Settings live={live} />
        <HelperPanel />
        <HubToken />
        <Setup frame={frame} />
        <Totals totals={frame.totals} live={live} />
        <Drafting frame={frame} />
        <Pauses frame={frame} />
      </div>
      <div className="grid min-w-0 content-start items-start gap-4 md:max-xl:grid-cols-2">
        <Scheduler frame={frame} />
        <Memory frame={frame} live={live} />
      </div>
    </div>
  )
}
