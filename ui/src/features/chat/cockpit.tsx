// What stands beside the conversation on the Chat page: its steps, the engine at work, its tools and its sandbox.
import { cn } from "cn"

import { engineState, useEngine } from "@/app/engine"
import { Status } from "@/components/ui/badge"
import { Panel } from "@/components/ui/panel"
import { doing, readings } from "@/features/overview/readings"
import { gib, int } from "@/lib/format"
import { Sketch } from "@/scene/sketch-view"
import type { Seen } from "./folder"
import { Todos } from "./panels"
import { Sandbox } from "./sandbox"
import { Trace } from "./timeline"

/** Beside the conversation on a wide window. */
export function Side({ sandbox: { folder, line, jobs, refresh, onSeen } }: { sandbox: Seen }) {
  const engine = useEngine(), { frame, status } = engine
  if (!frame) return null
  const [writes, reads] = readings(frame), hw = frame.hardware, d = status !== "offline" && status !== "locked" ? doing(frame) : engineState(engine)
  const loads = [
    ...(hw?.gpus ?? []).map((g, i) => ({ name: `Card ${g.index ?? i}`, load: g.util ?? 0, used: gib(g.mem_used ?? 0), of: gib(g.mem_total ?? 0) })),
    { name: "CPU", load: hw?.cpu ?? 0, used: gib(hw?.ram_used ?? 0, 0), of: gib(hw?.ram_total ?? 0, 0) },
  ]
  return (
    <aside aria-label="This chat and the engine" className="flex w-72 shrink-0 flex-col gap-4 overflow-y-auto">
      <Todos />
      <Panel title="Engine" className="shrink-0" actions={<Status tone={d.tone} live={d.busy} className="text-sm">{d.word}</Status>}>
        <Sketch className="-mx-4 mb-1 block h-38 w-[calc(100%+2rem)]" />
        <p className="num mb-4 min-h-5 text-sm text-pretty text-fg-3">{d.detail}</p>
        <dl className="grid grid-cols-2 gap-x-4">
          {[writes, reads].map((r) => (
            <div key={r.label} className="min-w-0">
              <dt className="text-sm text-fg-2">{r.label}</dt>
              <dd className={cn("text-xl font-semibold tracking-tight", r.dim ? "text-fg-2" : r.tone)}>{r.value}<span className="ml-1 text-sm font-normal tracking-normal text-fg-3">{r.unit}</span></dd>
            </div>
          ))}
        </dl>
        <ul className="mt-4 flex justify-between gap-x-2">
          {loads.map((l) => (
            <li key={l.name} className="min-w-0">
              <p className="text-sm text-fg-2">{l.name}</p>
              <p className="num font-medium">{int(l.load)}%<span className="sr-only"> load</span></p>
              <p className="num text-xs whitespace-nowrap text-fg-3">{l.used}/{l.of} GiB<span className="sr-only"> of memory used</span></p>
            </li>
          ))}
        </ul>
      </Panel>
      <Trace jobs={jobs} />
      <Sandbox folder={folder} line={line} refresh={refresh} onSeen={onSeen} />
    </aside>
  )
}
