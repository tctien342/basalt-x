import { Fragment } from "react"
import { Link } from "react-router"
import { cn } from "cn"

import type { NotesOverview } from "@/api/types"
import { Glider, Roll } from "@/components/motion"
import { Select } from "@/components/ui/fields"
import { Meter } from "@/components/ui/meter"
import { bytes, int } from "@/lib/format"
import type { Place } from "./model"

/** The global block against its limit, with a mark where the dream shrinks it to. */
export function GlobalMeter({ block, className }: { block: NonNullable<NotesOverview["global"]>; className?: string }) {
  const { tokens = 0, cap = 0, target = 0 } = block
  if (!cap) return null
  return (
    <span className={cn("block", className)}>
      <span className="relative block" title={`The dream shrinks the block to ${int(target)} tokens`}>
        <Meter total={cap} label={`${int(tokens)} of ${int(cap)} tokens in the global block`} parts={[{ label: "Used", value: tokens, className: tokens > cap ? "bg-warn" : "bg-fg-3" }]} />
        <i aria-hidden="true" className="absolute -top-0.5 h-2.5 w-px bg-fg-2" style={{ left: `${Math.min(100, (target / cap) * 100)}%` }} />
      </span>
      <span className="num mt-1 block text-xs font-normal text-fg-3">{int(tokens)} of {int(cap)} tokens</span>
    </span>
  )
}

interface Props { places: Place[]; active: string; /** The project the dream is at. */ dreaming?: string; overview: NotesOverview; href(p: Place): string }

export function PlaceColumn({ places, active, dreaming, overview, href }: Props) {
  const stats = overview.stats
  return (
    <nav aria-label="Projects and views" className="relative flex min-h-0 flex-col gap-0.5 overflow-y-auto pr-1">
      <Glider className="rounded-md bg-raised" />
      {places.map((p, i) => {
        const on = p.key === active, first = i === 0 || places[i - 1].group !== p.group
        return (
          <Fragment key={p.key}>
            {first && p.group === "project" ? <p className="px-2.5 pt-3 pb-1 text-sm text-fg-3">Projects</p> : null}
            {first && p.group === "view" ? <hr className="my-2 border-line" /> : null}
            <Link to={href(p)} title={p.title} aria-current={on ? "page" : undefined} data-on={on || undefined}
              className={cn("relative shrink-0 rounded-md px-2.5 py-1.5 transition-colors", on ? "font-medium text-fg" : "text-fg-2 hover:bg-hover hover:text-fg")}>
              <span className="flex items-baseline gap-2"><span className="min-w-0 flex-1 truncate">{p.label}{p.group === "project" && p.label === dreaming ? <><i aria-hidden="true" className="ping ml-2.5 inline-block size-2 rounded-full bg-ember align-middle" /><span className="sr-only">, the dream is tidying it</span></> : null}</span><Roll className="text-sm font-normal text-fg-3">{int(p.count)}</Roll></span>
              {p.key === "global" && overview.global ? <GlobalMeter block={overview.global} className="mt-1.5" /> : null}
            </Link>
          </Fragment>
        )
      })}
      <p className="num mt-auto px-2.5 pt-4 text-sm text-fg-3">{int(stats?.live)} live, {int(stats?.deleted)} deleted<br />{bytes(stats?.bytes)} on disk</p>
    </nav>
  )
}

export function PlaceSelect({ places, active, onPick }: { places: Place[]; active: string; onPick(p: Place): void }) {
  const option = (p: Place) => <option key={p.key} value={p.key}>{p.label} ({int(p.count)})</option>
  const group = (g: Place["group"]) => places.filter((p) => p.group === g).map(option)
  return (
    <Select aria-label="Project or view" className="w-full" value={active} onChange={(e) => { const p = places.find((x) => x.key === e.target.value); if (p) onPick(p) }}>
      {group("fixed")}
      <optgroup label="Projects">{group("project")}</optgroup>
      <optgroup label="Views">{group("view")}</optgroup>
      {places.some((p) => p.key === active) ? null : <option value={active}>{active}</option>}
    </Select>
  )
}
