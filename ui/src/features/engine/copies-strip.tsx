/** The 2-bit copies at work, under their size on the Settings page: how full the memory is, how often a copy served, and what goes on between RAM and computing. */
import type { CSSProperties } from "react"
import { Link } from "react-router"
import { cn } from "cn"

import { api } from "@/api/client"
import type { ExpertCopies } from "@/api/types"
import type { CopiesLately } from "@/app/copies-meter"
import { Legend, Meter } from "@/components/ui/meter"
import type { AliasesData } from "@/features/models/domain"
import { copiesASecond, copiesState, copyHits, type Hits } from "@/lib/copies"
import { bytes, int, percent, tokens } from "@/lib/format"
import { usePoll } from "@/lib/usePoll"

export function CopiesStrip({ c, lately }: { c: ExpertCopies; lately?: CopiesLately | null }) {
  const now = lately ? copyHits(lately) : null, ever = copyHits(c), changing = c.target !== c.room, size = Math.max(c.room, c.target), mark = Math.min(c.room, c.target)
  return (
    <section aria-label="2-bit copies now" className="mt-2 border-l border-line pl-3 lg:col-span-2">
      <p className="num flex flex-wrap items-baseline justify-between gap-x-4 text-sm">
        <span className="text-fg-2">{int(c.held)} of {int(c.room)} places filled</span>
        <span className="text-fg-2">{bytes(c.held * c.bytes)} of {bytes(c.room * c.bytes)}</span>
      </p>
      <div className="relative my-1.5">
        <Meter className="h-2" total={size} live={changing} label={`${int(c.held)} copies in ${int(c.room)} places${changing ? `, ${int(c.target)} places wanted` : ""}`}
          parts={[{ label: "Copies", value: Math.min(c.held, c.room), className: "bg-ram" }, { label: "Free places", value: Math.max(0, c.room - c.held), className: "bg-line-strong" }]} />
        {/* what is given up, or the size it had: the way lies between this mark and the end of the bar */}
        {changing ? <i aria-hidden="true" className="absolute -inset-y-1 w-0.5 bg-fg transition-[left] duration-500" style={{ left: `min(${(mark / size) * 100}%, calc(100% - 2px))` }} /> : null}
      </div>
      <div className="flex flex-wrap items-baseline justify-between gap-x-4 gap-y-1">
        <p className={cn("num text-sm", changing ? "font-medium text-fg" : "text-fg-3")}>{copiesState(c)}</p>
        <Legend items={[{ label: "From its copy", className: "h-1 bg-ram" }, { label: "From full weights", className: "h-3 bg-line-strong" }]} />
      </div>
      <Lane used={copiesASecond(lately)} rate={now?.all.rate ?? 0} />
      <div className="grid gap-x-8 gap-y-3 sm:grid-cols-2">
        <Rate label="Writing" now={now?.write} ever={ever.write} none={c.missed ? `${tokens(c.missed)} experts were missed, and no copy was allowed for any of them` : "No reply has missed an expert yet"} />
        <Rate label="Reading short prompts" now={now?.read} ever={ever.read} none="No prompt was read in Performance" />
      </div>
      {ever.all.asked ? null : <WhereOn />}
      <p className="mt-2 text-sm text-pretty text-fg-3">A hit: no graphics card held the expert, its 2-bit copy was allowed to stand in, and that copy was in RAM. Without a hit the expert is computed from its full weights.</p>
    </section>
  )
}

function Rate({ label, now, ever, none }: { label: string; now?: Hits; ever: Hits; none: string }) {
  const at = now && now.rate !== null ? now : null, total = `${tokens(ever.used)} of ${tokens(ever.asked)}`
  return (
    <div className="min-w-0">
      <p className="text-sm text-fg-2">{label}</p>
      {ever.rate === null ? <p className="font-medium text-fg-2">Not used yet</p>
        : <p className={cn("num text-xl font-semibold tracking-tight", !at && "text-fg-2")}>{percent(at ? at.rate : ever.rate)}<span className="ml-1.5 text-sm font-normal tracking-normal text-fg-3">{at ? "hits, last seconds" : "hits since the start"}</span></p>}
      <p className="num text-sm text-pretty text-fg-3">{ever.rate === null ? none : at ? `${percent(ever.rate)} since the start, ${total}` : `${total}, none asked for now`}</p>
    </div>
  )
}

const RUNNERS = 16
/** Numbers 0..1 whose first few are already spread out: a runner more never moves the others. */
const spot = (i: number) => (i * 0.618034) % 1
/** Experts on their way from RAM: thin ones are copies, the tall ones had none, in the measured proportion. It moves only while copies are used. */
function Lane({ used, rate }: { used: number; rate: number }) {
  const many = used > 0 ? Math.round(4 + (RUNNERS - 4) * Math.min(1, Math.sqrt(used / 6000))) : 0
  return (
    <div aria-hidden="true" className="my-2 flex h-5 items-center gap-2 text-xs text-fg-3">
      <span className={cn("transition-colors duration-500", many && "text-ram")}>RAM</span>
      <div data-lane={many ? "busy" : "still"} className="relative h-full min-w-0 flex-1 overflow-x-clip">
        <i className="absolute inset-x-0 bottom-0 h-px bg-line-strong" />
        {many ? Array.from({ length: RUNNERS }, (_, i) => (
          <span key={i} className="copy-run absolute inset-0" style={{ "--at": spot(i) } as CSSProperties}>
            <i className={cn("absolute bottom-px left-0 w-2 rounded-xs transition-opacity duration-500", (i * 0.7549) % 1 < rate ? "h-1 bg-ram" : "h-4 bg-line-strong", i < many ? "opacity-100" : "opacity-0")} />
          </span>
        )) : null}
      </div>
      <span>Computed</span>
    </div>
  )
}

/** Nothing has asked for a copy yet: whether an alias could, and where that is set. */
function WhereOn() {
  const feed = usePoll("models-aliases", async () => (await api.lora.aliases()) as unknown as AliasesData, { intervalMs: 10_000 })
  const users = feed.data?.aliases?.filter((a) => (a.defaults?.missed_q2 ?? "off") !== "off" || a.defaults?.prompt_mode === "performance")
  return (
    <p className="mt-3 text-sm text-pretty text-fg-2">
      {users?.length ? `${users.length === 1 ? "1 alias" : `${users.length} aliases`} may use the copies, and nothing has asked for one since the engine started.` : <>
        {users ? "No alias uses the copies. " : ""}Switch them on in an alias on the <Link to="/models" className="rounded-sm underline underline-offset-3 hover:text-fg">Models page</Link>, under Model: "2-bit copies of missed experts" for writing, "Reading short prompts" for prompts.
      </>}
    </p>
  )
}
