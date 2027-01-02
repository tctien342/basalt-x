// What stands around the conversation on the Chat page: the engine at work, and the way of the reply.
import { cn } from "cn"

import { engineState, useEngine } from "@/app/engine"
import { Status } from "@/components/ui/badge"
import { Panel } from "@/components/ui/panel"
import { doing, readings } from "@/features/overview/readings"
import { duration, gib, int } from "@/lib/format"
import { useNow } from "@/lib/useNow"
import { Sketch } from "@/scene/sketch-view"
import type { Phase } from "./status"
import type { Seen } from "./folder"
import { Todos } from "./panels"
import { Sandbox } from "./sandbox"
import { useChat } from "./threads"
import { Trace } from "./timeline"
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

/** In one bar two parts that stand side by side need colours of their own. */
const SHARE: Partial<Record<Phase, string>> = { thinking: "bg-ember", tool: "bg-fg-3", writing: "bg-fg" }

/** How long the reply took so far, as one bar, each part as long as it took, and a line for each. It moves once a second and by itself, without a transition. */
export function WayBar() {
  const way = useChat((s) => s.way), at = way?.at, now = useNow(at ? 1 : 3600) * 1000
  if (!way) return null
  const parts = PARTS.map((p) => ({ ...p, on: at === p.phase, s: spent(way, p.phase, now), color: SHARE[p.phase] ?? p.bar })).filter((p) => p.s > 0 || p.on)
  return (
    <>
      <p className="num text-xl font-semibold tracking-tight">{duration(parts.reduce((sum, p) => sum + p.s, 0))}<span className="sr-only"> in all</span></p>
      <div aria-hidden="true" className="mt-2 flex h-1.5 gap-0.5 overflow-hidden rounded-full bg-raised">{parts.map((p) => <i key={p.phase} data-part={p.phase} className={cn("min-w-1.5", p.color)} style={{ flex: `${Math.max(p.s, 0.01)} 1 0` }} />)}</div>
      <ol aria-label="Way of the reply" className="mt-3 grid gap-1 text-sm">
        {parts.map((p) => (
          <li key={p.phase} aria-current={p.on ? "step" : undefined} className="flex items-center gap-2">
            <i aria-hidden="true" className={cn("size-2 shrink-0 rounded-full", p.color)} /><span className={cn(p.on ? "font-medium text-fg" : "text-fg-2")}>{p.on ? p.now : p.name}</span><span className={cn("num ml-auto whitespace-nowrap", p.on ? "text-fg" : "text-fg-3")}>{duration(p.s)}</span>
          </li>
        ))}
      </ol>
    </>
  )
}

/** The way of the reply through its parts, with the time each took, in one row over the message field of a narrow window. */
export function Way() {
  const way = useChat((s) => s.way), at = way?.at, now = useNow(at ? 1 : 3600) * 1000      // no part runs: nothing to move
  if (!way) return null
  return (
    <ol aria-label="Way of the reply" className="grid grid-cols-4 gap-x-1.5">
      {PARTS.map((p) => {
        const on = at === p.phase, s = spent(way, p.phase, now), was = s > 0
        return (
          <li key={p.phase} aria-current={on ? "step" : undefined} className="min-w-0">
            <p className="mb-1.5 flex flex-col justify-between gap-x-2 text-sm">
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

/** Beside the conversation on a wide window. */
export function Side({ sandbox: { folder, line, jobs, refresh, onSeen } }: { sandbox: Seen }) {
  const engine = useEngine(), { frame, status } = engine, way = useChat((s) => s.way), busy = useChat((s) => s.busy)
  if (!frame) return null
  const [writes, reads] = readings(frame), hw = frame.hardware, d = status !== "offline" && status !== "locked" ? doing(frame) : engineState(engine)
  const loads = [
    ...(hw?.gpus ?? []).map((g, i) => ({ name: `Card ${g.index ?? i}`, load: g.util ?? 0, used: gib(g.mem_used ?? 0), of: gib(g.mem_total ?? 0) })),
    { name: "CPU", load: hw?.cpu ?? 0, used: gib(hw?.ram_used ?? 0, 0), of: gib(hw?.ram_total ?? 0, 0) },
  ]
  return (
    <aside aria-label="This chat and the engine" className="flex w-72 shrink-0 flex-col gap-4 overflow-y-auto">
      <Todos />
      {way ? (
        <Panel title={busy ? "This reply" : "Last reply"} className="shrink-0 animate-none!" actions={busy ? <Status tone={!way.at ? "neutral" : way.at === "reading" ? "read" : "ember"} live={!!way.at} className="text-sm">{PARTS.find((p) => p.phase === way.at)?.now ?? "Waiting"}</Status> : null}>
          <WayBar />
        </Panel>
      ) : null}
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
