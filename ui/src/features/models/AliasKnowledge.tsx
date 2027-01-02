/** What an alias knows beyond the model: each set with its two uses. "Look up" is a field of the alias, the pack belongs to the engine (`/v1/ple`); both wait for the save. */
import type { ReactNode } from "react"
import { Link } from "react-router"

import { Button } from "@/components/ui/button"
import { Status } from "@/components/ui/badge"
import { Switch } from "@/components/ui/fields"
import { ListSearch, NothingFound, useFind } from "@/components/ui/find"
import { ErrorNote, Panel, Skeleton } from "@/components/ui/panel"
import { useOverview } from "@/features/knowledge/bits"
import type { Source } from "@/features/knowledge/domain"
import { indexText, noPack, onlyLookUp } from "@/features/knowledge/lookUp"
import { edited, MAX_STRENGTH, packFrom, rowsOf, usual, type AliasPack, type Pack, type PackEdits } from "@/features/knowledge/packData"
import { usePacks } from "@/features/knowledge/Packs"
import { KnowledgeArt, Explained } from "./Art"
import { errorText, isMissing } from "./domain"
import { Strength } from "./Strength"

interface Row { key: string; name: string; source?: Source; /** It is in the alias, and there is no such source. */ gone?: boolean; pack?: [string, Pack] }

export function AliasKnowledge({ alias, look, setLook, edits, setEdits, noPacks, children }: {
  /** "" for one that is not saved yet. */ alias: string; look: string[]; setLook(ids: string[]): void; edits: PackEdits; setEdits(e: PackEdits): void; /** Why the packs cannot be changed now. */ noPacks?: string; children?: ReactNode
}) {
  const feed = useOverview(), packs = usePacks(), data = noPacks ? undefined : packs.data, sources = feed.data?.sources ?? []
  const places = data ? Object.fromEntries(rowsOf(data, alias).map((p) => [p.id, { ...p, ...edits[p.id] }])) : {}
  const rows: Row[] = [...sources.map((s) => ({ key: s.id, name: s.name, source: s, pack: packFrom(data?.packs, s.id) }))]
  for (const id of look) if (feed.data && !sources.some((s) => s.id === id)) rows.push({ key: id, name: id, gone: true })
  for (const [id, p] of Object.entries(data?.packs ?? {})) if (!rows.some((r) => r.pack?.[0] === id)) rows.push({ key: `pack ${id}`, name: p.name || id, pack: [id, p] })
  const find = useFind("alias knowledge", false), many = rows.length > 10, shown = many ? rows.filter((r) => find.hit([r.name, r.key, r.source?.about, r.source?.link, r.pack?.[1].about])) : rows
  const toggle = (id: string, on: boolean) => setLook(on ? [...look, id] : look.filter((x) => x !== id))
  const packsOn = Object.values(places).some((p) => p.on && p.strength > 0)
  const unread = !noPacks && !!packs.error && !data && !isMissing(packs.error)
  return (
    <Panel title="Knowledge" note="Sources it can use, each in one way or both">
      <div className="mb-4"><Explained art={<KnowledgeArt lookUp={look.length > 0} pack={packsOn} />}>
        <p><span className="font-medium text-fg">Look up</span>: the model searches the source while it answers and reads the passages. Good for exact answers with their place, on anything the source says. It takes one more step.</p>
        <p className="mt-1.5"><span className="font-medium text-fg">Pack</span>: short facts trained into the model’s table. Good for names and values that should come at once, when the question says the name.</p>
      </Explained></div>
      {many ? <ListSearch find={find} label="Search sources" shown={shown.length} of={rows.length} className="mb-3" /> : null}
      {!feed.data ? feed.error && !isMissing(feed.error) ? <ErrorNote action={<Button size="sm" onClick={feed.refresh}>Try again</Button>}>Could not load the sources: {errorText(feed.error)}</ErrorNote> : <div aria-busy="true" className="grid gap-2"><Skeleton className="h-14" /><Skeleton className="h-14" /></div>
        : rows.length && !shown.length ? <NothingFound find={find} what="source" /> : rows.length ? (
          <ul aria-label="Knowledge sources" className="divide-y divide-line border-y border-line">
            {shown.map((r) => <SetRow key={r.key} r={r} on={look.includes(r.key)} noPack={!!noPacks} setOn={(on) => toggle(r.key, on)} place={r.pack && places[r.pack[0]]} setPack={(to) => data && r.pack && setEdits(edited(data, alias, edits, r.pack[0], to))} />)}
          </ul>
        ) : <p className="text-sm text-fg-3">There are no sources yet.</p>}
      {unread ? <p className="mt-2 text-sm text-warn">The packs did not load: {errorText(packs.error)}</p> : null}
      {noPacks ? <p className="mt-2 text-sm text-fg-3">{noPacks}</p> : null}
      {children}
      <p className="mt-3 text-sm text-fg-3">Sources are added, and searches tried, on the <Link to="/knowledge" className="rounded-sm underline underline-offset-3 hover:text-fg">Sources page</Link>.</p>
    </Panel>
  )
}

function SetRow({ r, on, noPack: shut, setOn, place, setPack }: { r: Row; on: boolean; /** Nothing is said of packs. */ noPack: boolean; setOn(on: boolean): void; place?: Required<AliasPack>; setPack(to: { on?: boolean; strength?: number }): void }) {
  const { source: s, pack } = r, state = s?.index && indexText({ index: s.index, state: s.state })
  return (
    <li className="py-3">
      <div className="flex flex-wrap items-start gap-x-5 gap-y-2">
        <div className="min-w-0 flex-1 basis-56">
          <p className="font-medium [overflow-wrap:anywhere]">{s ? <Link to={`/knowledge/${encodeURIComponent(s.id)}`} className="rounded-sm underline-offset-3 hover:underline">{r.name}</Link> : r.name}</p>
          <p className="text-sm text-pretty text-fg-3 [overflow-wrap:anywhere]">{r.gone ? "This source is not there any more." : !s ? pack?.[1].about || "A pack without a source here." : s.about || (state ? state.note : "")}</p>
          {state && !state.ready ? <Status tone={state.tone} live={state.live} className="text-sm">{state.text}</Status> : null}
        </div>
        <div className="grid shrink-0 grid-cols-[7rem_8rem] items-center gap-x-3 text-sm">
          {s || r.gone ? <label className="flex min-h-7 items-center gap-2"><Switch label={`Look up in ${r.name}`} checked={on} onCheckedChange={setOn} />Look up</label> : <span className="text-fg-3">No text</span>}
          {pack && place ? <label className="flex min-h-7 items-center gap-2"><Switch label={`Pack of ${r.name}`} checked={place.on} disabled={pack[1].state === "failed"} onCheckedChange={(v) => setPack({ on: v })} />Pack</label>
            : <span className="text-fg-3">{shut ? "" : s && onlyLookUp(s) ? "Not for a pack" : r.gone ? "" : s && noPack(s) ? "No pack" : "No pack yet"}</span>}
        </div>
      </div>
      {pack && place?.on ? <Strength id={`the pack of ${r.name}`} value={place.strength} usual={usual(pack[1])} max={MAX_STRENGTH} onChange={(strength) => setPack({ strength })} className="mt-2" /> : null}
    </li>
  )
}
