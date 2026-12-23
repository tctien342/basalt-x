// What stands around the conversation on the Chat page: the engine at work, and the way of the reply.
import { cn } from "cn"

import { engineState, useEngine } from "@/app/engine"
import { Status } from "@/components/ui/badge"
import { Panel } from "@/components/ui/panel"
import { doing, readings } from "@/features/overview/readings"
import { duration, gib, int } from "@/lib/format"
import type { Phase } from "./status"
import { useChat } from "./store"
import { spent } from "./way"

const PARTS: { phase: Phase; name: string; now: string; bar: string; text: string }[] = [
  { phase: "reading", name: "Read", now: "Reading", bar: "bg-read", text: "text-read" },
  { phase: "thinking", name: "Thought", now: "Thinking", bar: "bg-ember/60", text: "text-ember" },
  { phase: "tool", name: "Tools", now: "Tools", bar: "bg-ember", text: "text-ember" },
  { phase: "writing", name: "Wrote", now: "Writing", bar: "bg-ember", text: "text-ember" },
]

/** Stands still between two readings: a part that moves all the time here costs a streamed answer more than all else on the page. */
const Bar = ({ part, className }: { part: number; className: string }) => (
  <div aria-hidden="true" className="h-1 overflow-hidden rounded-full bg-raised"><div className={cn("h-full origin-left rounded-full", className)} style={{ transform: `scaleX(${Math.min(1, part)})` }} /></div>
)

/** The way of the reply through its parts, with the time each took. `strip`: in one row over the message field. */
export function Way({ strip = false }: { strip?: boolean }) {
  useEngine()   // its reading comes once a second and moves the time on: a clock of its own would be one more drawing beside the text
  const way = useChat((s) => s.way), now = Date.now(), at = way?.at
  if (!way) return null
  return (
    <ol aria-label="Way of the reply" className={cn("grid", strip ? "grid-cols-4 gap-x-1.5" : "gap-y-3")}>
      {PARTS.map((p) => {
        const on = at === p.phase, s = spent(way, p.phase, now), was = s > 0
        return (
          <li key={p.phase} aria-current={on ? "step" : undefined} className={cn("min-w-0", !strip && "grid gap-1.5")}>
            <p className={cn("flex justify-between gap-x-2 text-sm", strip ? "mb-1.5 flex-col" : "items-baseline")}>
              <span className={cn("font-medium", on ? p.text : was ? "text-fg-2" : "text-fg-3")}>{was && !on ? p.name : p.now}</span>
              <span className="num min-h-5 text-fg-3">{was || on ? duration(s) : ""}</span>
            </p>
            <Bar part={on || was ? 1 : 0} className={p.bar} />
          </li>
        )
      })}
    </ol>
  )
}

/** Room for the 3D picture, under the words for what the engine does. The picture draws itself where `data-stage` is; `calm` at half the frames, beside a text that is written. */
export function Stage({ calm = false, className }: { calm?: boolean; className?: string }) {
  const engine = useEngine(), { frame, status } = engine
  const d = frame && status !== "offline" && status !== "locked" ? doing(frame) : engineState(engine)
  return (
    <div data-stage={calm ? "calm" : ""} className={cn("grid cursor-grab content-start justify-items-center gap-0.5 text-center active:cursor-grabbing", className)}>
      <p key={d.word} className={calm ? undefined : "arrive"}><Status tone={d.tone} live={d.busy && !calm} className="text-lg font-semibold tracking-tight">{d.word}</Status></p>
      <p className="num text-sm text-pretty text-fg-2">{d.detail}</p>
    </div>
  )
}

const LOAD = ["bg-gpu0", "bg-gpu1"]

/** Beside the conversation on a wide window. */
export function Side({ stage }: { stage: boolean }) {
  const { frame } = useEngine(), way = useChat((s) => s.way), busy = useChat((s) => s.busy)
  if (!frame) return null
  const [writes, reads] = readings(frame), hw = frame.hardware
  const loads = [
    ...(hw?.gpus ?? []).map((g, i) => ({ name: `Card ${g.index ?? i}`, load: g.util ?? 0, note: `${gib(g.mem_used ?? 0)} of ${gib(g.mem_total ?? 0)} GiB`, color: LOAD[i % 2] })),
    { name: "CPU", load: hw?.cpu ?? 0, note: `${gib(hw?.ram_used ?? 0, 0)} of ${gib(hw?.ram_total ?? 0, 0)} GiB`, color: "bg-ram" },
  ]
  return (
    <aside aria-label="Engine now" className="flex w-72 shrink-0 flex-col gap-4 overflow-y-auto">
      {way ? <Panel title={busy ? "This reply" : "Last reply"} className="shrink-0 animate-none!"><Way /></Panel> : null}
      <Panel title="Engine" className="shrink-0">
        <dl className="grid grid-cols-2 gap-x-4">
          {[writes, reads].map((r) => (
            <div key={r.label} className="min-w-0">
              <dt className="text-sm text-fg-2">{r.label}</dt>
              <dd className={cn("text-2xl font-semibold tracking-tight", r.dim ? "text-fg-2" : r.tone)}>{r.value}<span className="ml-1 text-sm font-normal tracking-normal text-fg-3">{r.unit}</span></dd>
            </div>
          ))}
        </dl>
        <ul className="mt-4 grid gap-3">
          {loads.map((l) => (
            <li key={l.name}>
              <p className="flex items-baseline gap-2 text-sm"><span className="font-medium">{l.name}</span><span className="num text-fg-3">{l.note}</span><span className="num ml-auto">{int(l.load)}%<span className="sr-only"> load</span></span></p>
              <div className="mt-1.5"><Bar part={l.load / 100} className={l.color} /></div>
            </li>
          ))}
        </ul>
      </Panel>
      {stage ? <Stage calm className="min-h-56 flex-1 pt-2" /> : null}
    </aside>
  )
}
