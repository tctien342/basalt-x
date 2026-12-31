// What all comparisons do while another request runs: one setting for all of them, kept on the server.
import { useState } from "react"
import { cn } from "cn"

import { words } from "@/components/ui/failure"
import { Segmented } from "@/components/ui/segmented"
import { Num } from "@/features/thinking/Num"
import { compare, useCompare } from "./store"
import type { Setting, WhenBusy } from "./wire"

type Unit = "none" | "percent" | "tokens"
/** The number put in first, and the highest one. */
const FIRST = 10, MOST = { percent: 50, tokens: 1000 }

/** What holds now. A limit that the engine cannot keep to has no effect. */
export function holdsSaid({ when_busy, limit, can_limit }: Setting): string {
  if (when_busy === "pause") return "Beside other requests: paused until they are done."
  if (!limit || !can_limit) return "Beside other requests: they share the engine."
  return `Beside other requests: at most ${limit.value}${limit.unit === "percent" ? " % of the engine's time" : ` ${limit.value === 1 ? "token" : "tokens"} a second`}.`
}

/** The same in one quiet line, with the way to change it. */
export function Holds({ onChange, className }: { onChange(): void; className?: string }) {
  const setting = useCompare((s) => s.queue?.setting)
  return setting ? <p className={cn("text-sm text-fg-3", className)}>{holdsSaid(setting)} <button type="button" onClick={onChange} aria-label="Change what comparisons do beside other requests" className="font-medium underline underline-offset-3 hover:text-fg">Change</button></p> : null
}

export function AllComparisons() {
  const setting = useCompare((s) => s.queue?.setting), [fault, setFault] = useState("")
  if (!setting) return null
  const { when_busy, limit, can_limit, why_not } = setting, unit: Unit = can_limit && limit ? limit.unit : "none"
  const save = (change: Partial<Pick<Setting, "when_busy" | "limit">>) => { void compare.setting(change).then(() => setFault(""), (e) => setFault(words(e))) }
  const hold = (u: Unit, value: number) => { if (u === "none") save({ limit: null }); else if (Number.isInteger(value) && value >= 1 && value <= MOST[u]) save({ limit: { unit: u, value } }); else setFault(`A whole number from 1 to ${MOST[u]}.`) }
  return (
    <div className="grid gap-4">
      <div>
        <p className="mb-1.5 text-sm font-medium text-fg-2">When another request runs</p>
        <Segmented<WhenBusy> label="When another request runs" value={when_busy} onChange={(v) => save({ when_busy: v })} options={[{ value: "share", label: "Share the engine" }, { value: "pause", label: "Pause" }]} />
        {when_busy === "pause" ? <p className="mt-1.5 text-sm text-pretty text-fg-3">They stand still until it is done, so it has the whole engine.</p> : null}
      </div>
      {when_busy === "pause" ? null : (
        <div>
          <p className="mb-1.5 text-sm font-medium text-fg-2">Limit</p>
          {can_limit ? (
            <div className="flex flex-wrap items-center gap-2">
              <Segmented<Unit> label="Limit" value={unit} onChange={(u) => { if (u !== unit) hold(u, FIRST) }} options={[{ value: "none", label: "None" }, { value: "percent", label: "Engine time" }, { value: "tokens", label: "Tokens a second" }]} />
              {unit === "none" ? null : <span className="flex items-center gap-1.5 text-sm text-fg-2"><Num lazy aria-label={unit === "percent" ? "Percent of the engine's time" : "Tokens a second, all comparisons together"} className="h-8 w-16 px-2" value={limit!.value} onValue={(v) => hold(unit, v)} />{unit === "percent" ? "%" : null}</span>}
            </div>
          ) : <p className="text-sm text-pretty text-fg-3">Off. {why_not}</p>}
          {unit === "none" ? null : <p className="mt-1.5 text-sm text-pretty text-fg-3">They run at full speed while nothing else does. {unit === "percent" ? "Reading their prompts counts too. At 10 % your own reply keeps most of its speed; a long page may take a quarter of an hour." : "For all of them together. Thinking counts, reading their prompts does not."}</p>}
        </div>
      )}
      {fault ? <p role="alert" className="text-sm text-err">{fault}</p> : null}
    </div>
  )
}
