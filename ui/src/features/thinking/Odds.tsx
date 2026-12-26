/** The probabilities of a pick, the likeliest first, and what the decision took. */
import { cn } from "cn"

import { isNum } from "@/lib/format"
import type { Picked } from "./domain"

export function Odds({ picked, title = (n) => n }: { picked: Picked; title?(name: string): string }) {
  const odds = Object.entries(picked.probabilities ?? {}).sort((a, b) => b[1] - a[1])
  const facts = [isNum(picked.sure) ? `One is taken from ${picked.sure.toFixed(2)} on` : "", isNum(picked.ms) ? `the decision took ${Math.round(picked.ms).toLocaleString("en-US")} ms` : "", picked.model ? `by ${picked.model}` : ""].filter(Boolean).join(", ")
  return (
    <>
      {odds.length ? (
        <ul className="grid grid-cols-[minmax(0,auto)_minmax(3rem,1fr)_auto] items-center gap-x-3 gap-y-1.5 text-sm">
          {odds.map(([name, p]) => {
            const it = name === picked.name
            return (
              <li key={name} className="col-span-3 grid grid-cols-subgrid items-center">
                <span className={cn("truncate", it ? "font-medium" : "text-fg-2")}>{name === "free" ? "No template" : title(name)}{it ? <span className="sr-only">, picked</span> : null}</span>
                <span aria-hidden="true" className="h-1.5 rounded-full bg-raised"><i className={cn("block h-full min-w-0.5 rounded-full", it ? "bg-ember" : "bg-fg-3")} style={{ width: `${Math.min(1, p) * 100}%` }} /></span>
                <span className={cn("num", !it && "text-fg-3")}>{p.toFixed(2)}</span>
              </li>
            )
          })}
        </ul>
      ) : null}
      {facts ? <p className="num mt-2 text-sm text-fg-3 first-letter:uppercase">{facts}</p> : null}
    </>
  )
}
