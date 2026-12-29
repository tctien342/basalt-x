/** The calls that the engine ran itself, inside the thinking: what ran, how it went, and on a click the whole of it. */
import { useState, type ReactNode } from "react"
import { IconAlertTriangle, IconChevronRight } from "@tabler/icons-react"
import { cn } from "cn"

import type { PrivateCall, PrivateStep } from "@/api/types"
import { Status } from "@/components/ui/badge"
import { Button } from "@/components/ui/button"
import { LookedUpList, useLookedUp } from "@/features/knowledge/LookedUp"
import { duration, int } from "@/lib/format"
import { useNow } from "@/lib/useNow"
import { argsOf, gist, toolName } from "./trace"

const FOLD = 1600
/** Text of a tool as it is, folded when it is long. */
export function Output({ text, cut = 0, label }: { text: string; cut?: number; label?: string }) {
  const [open, setOpen] = useState(false), long = text.length > FOLD * 1.25
  return (
    <div className="min-w-0">
      {label ? <p className="mb-1 text-sm text-fg-3">{label}</p> : null}
      <pre tabIndex={0} aria-label={label} className="max-h-96 overflow-auto rounded-md bg-raised px-3 py-2 font-mono text-sm break-words whitespace-pre-wrap">{(long && !open ? `${text.slice(0, FOLD)}…` : text) || "(nothing)"}</pre>
      {long ? <Button size="sm" variant="ghost" className="mt-1 -ml-2.5" aria-expanded={open} onClick={() => setOpen(!open)}>{open ? "Show less" : `Show all ${int(text.length)} characters`}</Button> : null}
      {cut ? <p className="mt-1 text-sm text-fg-3">The engine kept the start; {int(cut)} more characters followed.</p> : null}
    </div>
  )
}

/** What a tool was given: a command, a script or a file as text, the rest as names and values. */
export function Given({ raw }: { raw: string }) {
  const args = argsOf(raw)
  if (!args) return raw ? <Output text={raw} /> : null
  const all = Object.entries(args), long = all.filter(([, v]) => typeof v === "string" && (v.includes("\n") || v.length > 90)), short = all.filter((x) => !long.includes(x))
  return (
    <div className="grid gap-2.5">
      {short.length ? (
        <dl className="grid grid-cols-[auto_minmax(0,1fr)] gap-x-4 gap-y-1 text-sm">
          {short.map(([k, v]) => <div key={k} className="contents"><dt className="text-fg-3">{k}</dt><dd className="font-mono break-words whitespace-pre-wrap">{typeof v === "string" ? v : JSON.stringify(v)}</dd></div>)}
        </dl>
      ) : null}
      {long.map(([k, v]) => <Output key={k} label={k} text={v as string} />)}
    </div>
  )
}

/** One line that opens: the name, in a few words what it was asked, and at the right how it went. */
export function CallLine({ name, about, end, failed, open, onOpen, children }: { name: string; about: string; end?: ReactNode; failed?: boolean; open: boolean; onOpen(): void; children: ReactNode }) {
  return (
    <div className="min-w-0">
      <button type="button" aria-expanded={open} onClick={onOpen} className="-ml-1.5 flex min-h-7 w-[calc(100%+0.75rem)] min-w-0 items-center gap-2 rounded-md px-1.5 text-left hover:bg-hover">
        <IconChevronRight aria-hidden="true" className={cn("size-4 shrink-0 text-fg-3 transition-transform", open && "rotate-90")} />
        <span className="shrink-0 font-mono text-sm font-medium">{name}</span>
        <span className="min-w-0 flex-1 truncate font-mono text-sm text-fg-3">{about}</span>
        {failed ? <span className="flex shrink-0 items-center gap-1 text-sm text-err"><IconAlertTriangle aria-hidden="true" className="size-4" />failed</span> : null}
        {end}
      </button>
      {open ? <div className="mt-1.5 mb-2 grid gap-2.5 border-l-2 border-line pl-4">{children}</div> : null}
    </div>
  )
}

function OwnCall({ call, ms, live, open: opened }: { call: PrivateCall; ms: number | null; live: boolean; open?: boolean }) {
  const [open, setOpen] = useState<boolean | null>(null), shown = open ?? opened ?? false
  return (
    <CallLine name={toolName(call.tool)} about={gist(call.args)} failed={call.ok === false} open={shown} onOpen={() => setOpen(!shown)}
      end={live ? null : ms !== null ? <span className="num shrink-0 text-sm text-fg-3">{duration(ms / 1000)}</span> : null}>
      <Given raw={call.args} />
      {call.result !== undefined ? <Output label={call.ok === false ? "What went wrong" : "Result"} text={call.result} cut={call.cut} /> : live ? <p className="text-sm text-fg-3">The result comes when it is done.</p> : null}
    </CallLine>
  )
}

/** Counts while it runs; the engine says how long it took once it is over. */
function Runs({ step, began }: { step: PrivateStep; began: number }) {
  const now = useNow(1)
  return <Status tone="ember" live className="text-sm text-ember"><span className="num">Running{now - began >= 1 ? ` for ${Math.round(now - began)} s` : ""}{step.calls.length > 1 ? `, ${step.calls.length} at once` : ""}</span></Status>
}

/** One batch of calls: they run side by side, so the time is that of all. */
export function OwnCalls({ step, record = "", live = false, began, open }: { step: PrivateStep; record?: string; live?: boolean; began: number; open?: boolean }) {
  const { calls: found } = useLookedUp(record), many = step.calls.length > 1
  return (
    <div className="min-w-0">
      {live ? <Runs step={step} began={began} /> : many ? <p className="num text-sm text-fg-3">{step.calls.length} calls{step.ms !== null ? ` in ${duration(step.ms / 1000)}` : ""}</p> : null}
      {step.calls.map((c, i) => <OwnCall key={i} call={c} ms={many ? null : step.ms} live={live} open={open} />)}
      <LookedUpList calls={found} className="mt-1.5 pl-6" />
    </div>
  )
}
