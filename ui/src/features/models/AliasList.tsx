import { useState } from "react"
import { Link, useNavigate } from "react-router"
import { IconStack2 } from "@tabler/icons-react"
import { cn } from "cn"

import { useEngine } from "@/app/engine"
import { Avatar } from "@/components/avatar"
import { Badge, Status } from "@/components/ui/badge"
import { Button } from "@/components/ui/button"
import { ListSearch, NothingFound, useFind } from "@/components/ui/find"
import { Empty, Panel } from "@/components/ui/panel"
import { lookOf, type Look } from "@/lib/avatar"
import { ago, fixed } from "@/lib/format"
import { slotColor } from "@/lib/slots"
import { useNow } from "@/lib/useNow"
import { CopyButton } from "./bits"
import { ownContext } from "./context"
import { aliasLooks, groupAliases, matches, ownDisplay, shownWeight, splitName, weightText, type AliasRow, type AliasesData } from "./domain"
import { Mix } from "./Mix"
import { layersOf, usageOf, type Use } from "./use"

export function AliasList({ data }: { data: AliasesData }) {
  const { frame } = useEngine(), find = useFind("aliases"), { query } = find, [showOff, setShowOff] = useState(false)
  const found = data.aliases.filter((a) => matches(a, query)), { groups, off } = groupAliases(found), looks = aliasLooks(data)
  const offShown = showOff || query.trim() !== ""
  const sections = [...groups, ...(off.length && offShown ? [{ title: "Not served", rows: off }] : [])]
  return (
    <div className="flex flex-col gap-4">
      {data.aliases.length ? <ListSearch find={find} label="Search aliases" shown={found.length} of={data.aliases.length} /> : null}
      {found.length === 0 ? (
        <Panel>
          {data.aliases.length === 0
            ? <Empty icon={<IconStack2 />} title="No aliases yet">An alias is a model name that adds adapters, instructions or skills to the base model.</Empty>
            : <NothingFound find={find} what="alias">Names, purposes, adapters and skills are searched.</NothingFound>}
        </Panel>
      ) : (
        <>
          <ul className="grid gap-4 md:grid-cols-[repeat(auto-fill,minmax(21rem,1fr))]">
            {sections.flatMap((g) => g.rows.map((a) => <Plate key={a.name} a={a} data={data} look={lookOf(looks, a.name)} kind={g.title === "Mixes" || g.title === "Not served" ? "" : g.title} use={usageOf(a.name, frame?.slots, frame?.requests)} />))}
          </ul>
          {off.length && !query.trim() ? <Button variant="ghost" size="sm" className="self-start" aria-expanded={showOff} onClick={() => setShowOff(!showOff)}>{showOff ? "Hide planned and removed" : `Show ${off.length} planned or removed`}</Button> : null}
        </>
      )}
    </div>
  )
}


/** One alias: its slabs, the same from top to bottom in words, and whether it works now. */
function Plate({ a, data, look, kind, use }: { a: AliasRow; data: AliasesData; look: Look | undefined; kind: string; use: Use }) {
  const navigate = useNavigate(), now = useNow(), to = `/models/aliases/${encodeURIComponent(a.name)}`
  const [stem, short] = splitName(a.name, data.base), display = ownDisplay(a, data.aliases, data.base), purpose = a.purpose || a.about
  const layers = layersOf(a, (id) => a.effective?.[id] ?? a.weights[id] ?? 1)
  return (
    <li onClick={(e) => { if (!(e.target as Element).closest("a, button") && !getSelection()?.toString()) void navigate(to) }} className="mix-plate flex min-w-0 cursor-pointer">
      <Panel signal={use.slots.map((s) => s.at).join()} light={use.slots.length ? slotColor(use.slots[0].at) : undefined} className="w-full transition-colors hover:bg-hover" bodyClassName="flex flex-col gap-3 pt-3">
        <div className="flex gap-3">
          <Avatar look={look} size={40} className="-ml-0.5" />
          <div className="min-w-0 flex-1">
            <div className="flex items-start gap-1">
              <Link to={to} className="min-w-0 rounded-sm text-lg/6 font-semibold [overflow-wrap:anywhere]"><span className="font-normal text-fg-3">{stem}</span>{short}</Link>
              <CopyButton text={a.name} label="Copy model id" className="-my-0.5 opacity-60 hover:opacity-100" />
              <span className="ml-auto shrink-0 pl-2 text-sm"><AliasStatus a={a} /></span>
            </div>
            {display || kind ? <p className="text-sm text-fg-3">{[display, kind].filter(Boolean).join(", ")}</p> : null}
            {a.generated ? <Badge title={a.generated.why}>Auto generated</Badge> : null}
            <p className="mt-0.5 line-clamp-2 min-h-10 text-sm text-pretty text-fg-2" title={purpose}>{purpose || <span className="text-fg-3">No purpose written</span>}</p>
          </div>
        </div>
        <div className="my-auto flex items-center gap-4">
          <Mix layers={layers} lights={use.slots.map((s) => slotColor(s.at))} />
          <ol aria-label="Made of, from the top down" className="min-w-0 flex-1 divide-y divide-line text-sm">
            {[...layers].reverse().map((l) => {
              const w = l.kind === "adapter" ? shownWeight(a, l.key) : undefined, set = [ownContext(a.defaults), a.looped ? (typeof a.looped === "number" ? `looped (${a.looped} passes)` : "looped") : ""].filter(Boolean).join(", ")
              return <li key={l.key} className={cn("flex justify-between gap-2 py-0.5", l.kind === "adapter" ? "text-fg" : "text-fg-3")}>
                <span className="min-w-0 [overflow-wrap:anywhere]">{l.kind === "base" ? (a.adapters.length ? "The model" : "The model, no adapters") : l.kind === "adapter" ? l.key : l.kind === "text" ? "Instructions" : `${l.count} ${l.count === 1 ? "skill" : "skills"}`}</span>
                {l.kind === "base" && set ? <span title={ownContext(a.defaults) ? "Context size" : undefined} className="num text-right">{set}</span> : w !== undefined ? <span className="num text-fg-2">×{weightText(w)}</span> : null}
              </li>
            })}
          </ol>
        </div>
        <p className="num flex flex-wrap gap-x-3 border-t border-line pt-2 text-sm text-fg-3">
          {use.slots.length ? use.slots.map((s) => <Status key={s.at} live tone={s.reading ? "read" : "ember"} className="text-fg">{s.reading ? "Reading" : "Writing"} in slot {s.at + 1}{s.rate ? <span className="text-fg-3">{fixed(s.rate, 0)} tok/s</span> : null}</Status>)
            : use.last ? `Last used ${ago(use.last, now)}, ${use.asked} of the last ${use.of} requests` : use.of ? `Not among the last ${use.of} requests` : "No requests since the start"}
        </p>
      </Panel>
    </li>
  )
}

export function AliasStatus({ a }: { a: AliasRow }) {
  if (a.status === "testing") return <Badge tone="warn" title="Served, but left out of the model list">Testing, hidden</Badge>
  if (a.status !== "live") return <Badge>{a.status.charAt(0).toUpperCase() + a.status.slice(1)}</Badge>
  return a.served ? <Status tone="ok">Live</Status> : <Badge tone="warn" title="The running engine does not serve it">Not loaded</Badge>
}
