/** The whole way of the data on one strip, from the source to its use: each stage with its state and what came out of it. On a narrow screen it is one line that opens downwards. */
import { useState } from "react"
import { IconChevronDown } from "@tabler/icons-react"
import { cn } from "cn"

import { Roll } from "@/components/motion"
import { DOT } from "./Rail"
import type { Tone } from "@/components/ui/badge"

/** `out`: how much goes on from here, as far as it can be compared with the others. `go`: opens where it is done, or the id of the part of this page that tells more. */
export interface Stage { id: string; name: string; note: string; tone: Tone; live?: boolean; out?: number; go?: string | (() => void) }

/** The line to the next stage: a little thicker the more goes on, never a bar. */
const line = (out: number | undefined, most: number) => (out ? 2 + 2 * Math.sqrt(out / most) : 2)

const toPart = (id: string) => { const el = document.getElementById(id); el?.scrollIntoView?.({ block: "start" }); el?.focus?.({ preventScroll: true }) }

export function Way({ stages, label }: { stages: Stage[]; label: string }) {
  const most = Math.max(1, ...stages.map((s) => s.out ?? 0)), [open, setOpen] = useState(false)
  return (
    <nav aria-label={label} className="@container mb-4">
      <button type="button" aria-expanded={open} onClick={() => setOpen(!open)} className="-mx-2 flex min-h-11 w-full items-center justify-between rounded-md px-2 hover:bg-hover @3xl:hidden">
        <SmallWay stages={stages} /><IconChevronDown aria-hidden="true" className={cn("size-4 text-fg-3 transition-transform", open && "rotate-180")} />
      </button>
      <ol className={cn("flex-col @3xl:mt-0 @3xl:flex @3xl:flex-row", open ? "mt-3 flex" : "hidden")}>
        {stages.map((s, n) => (
          <li key={s.id} className="relative flex min-w-0 flex-1 gap-3 pb-3 last:pb-0 @3xl:block @3xl:pr-3 @3xl:pb-0">
            <div className="relative flex w-5 shrink-0 justify-center self-stretch @3xl:h-5 @3xl:w-auto @3xl:items-center @3xl:justify-start">
              {n < stages.length - 1 ? <i aria-hidden="true" className={cn("absolute -bottom-4 z-1 size-0 border-x-4 border-t-6 border-x-transparent @3xl:top-1/2 @3xl:-right-3 @3xl:bottom-auto @3xl:-translate-y-1/2 @3xl:border-x-0 @3xl:border-y-4 @3xl:border-t-4 @3xl:border-l-6 @3xl:border-y-transparent", s.out === undefined ? "border-t-line-strong @3xl:border-l-line-strong" : "border-t-read/60 @3xl:border-l-read/60")} /> : null}
              {n < stages.length - 1 ? <i aria-hidden="true" style={{ "--band": `${line(s.out, most)}px` } as React.CSSProperties}
                className={cn("absolute top-4 -bottom-4 w-(--band) rounded-xs transition-[width,height] duration-(--t-arrive) @3xl:top-1/2 @3xl:-right-3 @3xl:bottom-auto @3xl:left-3 @3xl:h-(--band) @3xl:w-auto @3xl:-translate-y-1/2", s.out === undefined ? "bg-line-strong" : "bg-read/60")} /> : null}
              <i aria-hidden="true" className={cn("relative z-1 mt-1 size-3 rounded-full border-2 @3xl:mt-0", DOT[s.tone], s.live && "ping")} />
            </div>
            <Told go={s.go}>
              <span className="block font-medium">{s.name}</span>
              <span role={s.live ? "status" : undefined} className={cn("num block text-sm text-pretty [overflow-wrap:anywhere]", s.tone === "err" ? "text-err" : s.tone === "warn" ? "text-warn" : "text-fg-3")}>{/^\D*[\d,.]+\D*$/.test(s.note) ? <Roll>{s.note}</Roll> : s.note}</span>
            </Told>
          </li>
        ))}
      </ol>
    </nav>
  )
}

function Told({ go, children }: { go?: Stage["go"]; children: React.ReactNode }) {
  const look = "min-w-0 flex-1 rounded-md text-left @3xl:mt-1"
  return go ? <button type="button" onClick={() => (typeof go === "string" ? toPart(go) : go())} className={cn(look, "-mx-2 -my-1 block px-2 py-1 transition-colors hover:bg-hover @3xl:mt-0 @3xl:w-full")}>{children}</button> : <div className={look}>{children}</div>
}

/** The same way in a row of a list: a dot for each stage, and the name of the one that was reached or is going on. */
export function SmallWay({ stages }: { stages: Pick<Stage, "id" | "name" | "tone" | "live">[] }) {
  const on = stages.findIndex((s) => s.live), at = on >= 0 ? on : stages.findLastIndex((s) => s.tone !== "neutral"), name = stages[at]?.name ?? "Not begun"
  return (
    <span className="flex items-center gap-2 text-sm text-fg-3">
      <span role="img" aria-label={at < 0 ? `Nothing of ${stages.length} stages done` : `Stage ${at + 1} of ${stages.length}`} className="flex items-center">
        {stages.map((s, n) => (
          <span key={s.id} title={s.name} className="flex items-center">
            {n ? <i className={cn("h-0.5 w-3", n <= at ? "bg-read/60" : "bg-line-strong")} /> : null}
            <i className={cn("size-2 rounded-full border", DOT[s.tone], s.live && "ping")} />
          </span>
        ))}
      </span>
      {name}
    </span>
  )
}
