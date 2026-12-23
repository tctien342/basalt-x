/** The whole way of the data on one strip, from the source to its use: each stage with its state and what came out of it. On a narrow screen it runs downwards. */
import { cn } from "cn"

import { Roll } from "@/components/motion"
import { DOT, wide } from "./Rail"
import type { Tone } from "@/components/ui/badge"

/** `out`: how much goes on from here, as far as it can be compared with the others. `go`: opens where it is done, or the id of the part of this page that tells more. */
export interface Stage { id: string; name: string; note: string; tone: Tone; live?: boolean; out?: number; go?: string | (() => void) }

const toPart = (id: string) => { const el = document.getElementById(id); el?.scrollIntoView?.({ block: "start" }); el?.focus?.({ preventScroll: true }) }

export function Way({ stages, label }: { stages: Stage[]; label: string }) {
  const most = Math.max(1, ...stages.map((s) => s.out ?? 0))
  return (
    <nav aria-label={label} className="@container mb-4">
      <ol className="flex flex-col @3xl:flex-row">
        {stages.map((s, n) => (
          <li key={s.id} className="relative flex min-w-0 flex-1 gap-3 pb-3 last:pb-0 @3xl:block @3xl:pr-3 @3xl:pb-0">
            <div className="relative flex w-5 shrink-0 justify-center self-stretch @3xl:h-5 @3xl:w-auto @3xl:items-center @3xl:justify-start">
              {n < stages.length - 1 ? <i aria-hidden="true" style={{ "--band": `${wide(s.out, most) * 0.8}px` } as React.CSSProperties}
                className={cn("absolute top-4 -bottom-4 w-(--band) rounded-xs transition-[width,height] duration-(--t-arrive) @3xl:top-1/2 @3xl:-right-3 @3xl:bottom-auto @3xl:left-3 @3xl:h-(--band) @3xl:w-auto @3xl:-translate-y-1/2", s.out === undefined ? "bg-line-strong" : "bg-read/35")} /> : null}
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
