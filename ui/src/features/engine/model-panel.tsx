import { useEffect, useState } from "react"
import { cn } from "cn"
import { IconCopy, IconMoon, IconPlayerPlay, IconPower, IconSun } from "@tabler/icons-react"

import { api } from "@/api/client"
import { useCameUp, type Frame } from "@/app/engine"
import { Outcome, Roll } from "@/components/motion"
import { Status } from "@/components/ui/badge"
import { Button, IconButton } from "@/components/ui/button"
import { Confirm } from "@/components/ui/overlay"
import { Empty, ErrorNote, Panel } from "@/components/ui/panel"
import { tokens } from "@/lib/format"
import { copyText, message } from "./copy"
import { modelView, models, took, type Action, type ControlPath, type Model, type Pending } from "./info"

const ICONS = { load: <IconPlayerPlay />, unload: <IconPower />, sleep: <IconMoon />, wake: <IconSun /> }
const FAILED: Record<ControlPath, string> = { load: "Load failed", unload: "Unload failed", sleep: "Sleep failed", wake: "Wake failed" }
const ASK: Partial<Record<ControlPath, { verb: string; text: string }>> = {
  unload: { verb: "Unload", text: "No request is running on it. The graphics cards are freed and conversations held by the engine in memory are dropped. Loading it again takes a while." },
  sleep: { verb: "Sleep", text: "No request is running on it. Its memory on the graphics cards is freed. The next request wakes it, which takes a moment." },
}

export function ModelPanel({ frame, live }: { frame: Frame; live: boolean }) {
  const list = models(frame)
  const [pending, setPending] = useState<Pending | null>(null), [error, setError] = useState(""), [ask, setAsk] = useState<{ path: ControlPath; id: string } | null>(null)
  // the stream often shows the change before the request answers
  useEffect(() => { if (pending && took(pending, models(frame))) setPending(null) }, [frame, pending])

  const run = (path: ControlPath, id: string) => {
    setError(""); setPending({ path, id })
    api.control[path](id)
      .catch((e) => setError(`${FAILED[path]} for ${id}: ${message(e)}`))
      .finally(() => setPending(null))
  }
  const press = (a: Action, id: string) => (ASK[a.path] ? setAsk({ path: a.path, id }) : run(a.path, id))
  const asking = ask ? ASK[ask.path] : undefined
  const refused = (frame.startup?.failed ?? []) as { model: string; error: string }[]

  return (
    <Panel title={list.length > 1 ? "Models" : "Model"}>
      {error ? <div className="mb-3"><ErrorNote action={<Button size="sm" onClick={() => setError("")}>Dismiss</Button>}>{error}</ErrorNote></div> : null}
      {refused.map((r) => <div key={r.model} className="mb-3"><ErrorNote>{r.model} could not be set up: {r.error}</ErrorNote></div>)}
      {list.length === 0 ? <Empty title="No model is configured">Start the engine with a model to control it here.</Empty> : (
        <ul className="divide-y divide-line">
          {list.map((m) => <Row key={m.id} m={m} frame={frame} pending={pending} disabled={!live} onPress={press} />)}
        </ul>
      )}
      <Confirm open={!!ask} onOpenChange={(o) => { if (!o) setAsk(null) }} title={`${asking?.verb} ${ask?.id}?`} description={asking?.text} action={`${asking?.verb} model`}
        onConfirm={() => { if (ask) run(ask.path, ask.id) }} />
    </Panel>
  )
}

function Row({ m, frame, pending, disabled, onPress }: { m: Model; frame: Frame; pending: Pending | null; disabled: boolean; onPress(a: Action, id: string): void }) {
  const v = modelView(m, frame, pending), up = useCameUp(v.loading ? "loading" : m.asleep ? "asleep" : m.status?.value === "loaded" ? "up" : "unloaded")
  const facts = [m.context_length ? `${tokens(m.context_length)} context` : "", m.basalt?.gpus ? `${m.basalt.gpus} ${m.basalt.gpus === 1 ? "card" : "cards"}` : "", (m.architecture?.input_modalities ?? []).join(", ")].filter(Boolean).join(" · ")
  return (
    <li className="py-3 first:pt-1 last:pb-0">
      <div className="flex flex-wrap items-center gap-x-4 gap-y-3">
        <div className="min-w-0 flex-1 basis-64">
          <p className="flex items-center gap-1">
            <span className="min-w-0 text-xl font-semibold tracking-tight break-all">{m.id}</span>
            <IconButton label="Copy model name" size="sm" onClick={() => void copyText(m.id, "Model name copied")}><IconCopy /></IconButton>
          </p>
          <p className="flex flex-wrap items-center gap-x-3 text-sm text-fg-3">{up ? <span className="arrive flex items-center gap-1.5 text-base font-medium text-ok"><Outcome ok />Up</span> : null}<Status tone={v.tone} live={v.busy} className="text-base font-medium text-fg">{v.word}</Status><span>{facts}</span></p>
        </div>
        <div className="flex gap-2">
          {v.actions.map((a) => (
            <Button key={a.label} variant={a.path === "load" && a.label === "Load" ? "primary" : "secondary"} disabled={a.off || disabled} onClick={() => onPress(a, m.id)}>{ICONS[a.path]}{a.label}</Button>
          ))}
        </div>
      </div>
      {v.loading ? <Start label={`${v.word} ${m.id}`} percent={v.percent} gib={frame.live.load?.gib} /> : null}
      {v.blocked ? <p className="mt-2 text-sm text-fg-3">{v.blocked}</p> : null}
      {m.status?.error ? <p className="mt-2 text-sm text-err">{m.status.error}</p> : null}
    </li>
  )
}

/** The one thing to do on the Overview when no model is up: load the model, or wake it. Nothing when it runs. */
export function LoadButton({ frame, live }: { frame: Frame; live: boolean }) {
  const [pending, setPending] = useState<Pending | null>(null), [error, setError] = useState(""), list = models(frame), m = list.find((x) => x.id === frame.engine.model) ?? list[0]
  if (!m || (frame.live.state !== "unloaded" && frame.live.state !== "asleep")) return null
  const action = modelView(m, frame, pending).actions.find((a) => a.label === "Load" || a.label === "Wake")
  if (!action) return null
  const run = () => { setError(""); setPending({ path: action.path, id: m.id }); api.control[action.path](m.id).catch((e) => setError(`${FAILED[action.path]}: ${message(e)}`)).finally(() => setPending(null)) }
  return (
    <div className="arrive pointer-events-auto mt-2 grid justify-items-center gap-2">
      <Button variant="primary" disabled={!live || action.off} onClick={run}>{ICONS[action.path]}{action.label} {m.id}</Button>
      {error ? <p role="alert" className="max-w-md text-sm text-err">{error}</p> : null}
    </div>
  )
}

const MARKS = 64
/** The start of the engine: a row of marks, one by one in place as the weights are; a wave runs along them while nobody knows how far it is. */
function Start({ label, percent, gib }: { label: string; percent: number | null; gib?: number | null }) {
  const on = percent === null ? 0 : Math.round((percent / 100) * MARKS)
  return (
    <div className="arrive mt-5 mb-1 flex flex-wrap items-end gap-x-6 gap-y-3">
      <div role="progressbar" aria-label={label} aria-valuenow={percent ?? undefined} aria-valuemin={0} aria-valuemax={100} className="flex h-12 min-w-64 flex-1 items-end gap-[3px]">
        {Array.from({ length: MARKS }, (_, i) => (
          <i key={i} aria-hidden="true" style={{ "--i": i } as never}
            className={cn("h-full flex-1 origin-bottom rounded-t-[1px]", percent === null ? "tick-wave bg-read" : ["transition-[transform,background-color,opacity] duration-500 ease-(--ease-back)", i < on ? "bg-read" : "scale-y-30 bg-fg-3 opacity-40"], i === on && percent !== null && "scale-y-70 animate-pulse bg-read opacity-100")} />
        ))}
      </div>
      {percent === null ? null : <p className="text-right"><Roll className="block text-4xl font-semibold tracking-tight text-read">{`${percent}%`}</Roll>{gib ? <Roll className="text-sm text-fg-3">{`${gib.toFixed(1)} GiB in place`}</Roll> : null}</p>}
    </div>
  )
}
