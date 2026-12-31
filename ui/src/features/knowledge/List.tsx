/** The sources: the Sources view of the Knowledge page. */
import { Link, useNavigate } from "react-router"
import { IconBook2, IconRefresh } from "@tabler/icons-react"
import { cn } from "cn"

import { api } from "@/api/client"
import { Button, IconButton } from "@/components/ui/button"
import { Failure } from "@/components/ui/failure"
import { ListSearch, NothingFound, useFind } from "@/components/ui/find"
import { Empty, ErrorNote, Panel, Skeleton } from "@/components/ui/panel"
import { errorText, isMissing } from "@/features/models/domain"
import { ago, percent } from "@/lib/format"
import { useNow } from "@/lib/useNow"
import { EdgeBar, SourceState, useDo, useMaking, useOverview } from "./bits"
import { WhoDoes } from "@/features/engine/helper-panel"
import { SmallWay } from "@/features/script"
import { canLookUp, hasPassages } from "./lookUp"
import { onFor, packFrom, type Pack } from "./packData"
import { packHit, Packs, usePacks } from "./Packs"
import { TrySearch } from "./Search"
import { SmallUses } from "./Uses"
import { count, foundText, nextText, things, wayOf, type Source } from "./domain"

export function KnowledgeList() {
  const feed = useOverview(), { data } = feed, packs = usePacks(), find = useFind("sources")
  if (isMissing(feed.error)) return <Panel><Empty icon={<IconBook2 />} title="This server cannot keep sources yet">A newer engine server shows its documentation sources here.</Empty></Panel>
  if (data && !data.available) return <Panel><Empty icon={<IconBook2 />} title="Knowledge is not set up">{data.reason}</Empty></Panel>
  if (!data) return feed.error ? <ErrorNote action={<Button size="sm" onClick={feed.refresh}>Try again</Button>}>Could not load the sources: {errorText(feed.error)}</ErrorNote>
    : <div aria-busy="true"><Skeleton className="h-72" /></div>
  const aliasesOf = (id: string) => { const p = packFrom(packs.data?.packs, id)?.[1]; return p ? onFor(p) : [] }
  const ids = Object.entries(packs.data?.packs ?? {}), sources = data.sources.filter((s) => find.hit([s.name, s.id, s.link, s.about, s.subject, s.note, s.kind === "upload" ? "files" : s.kind, ...(s.looked_up_by ?? []), ...aliasesOf(s.id)])), hits = ids.filter(([id, p]) => packHit(find, id, p)).length
  return (
    <div className="flex flex-col gap-3">
      {data.sources.length || ids.length ? <ListSearch find={find} label={ids.length ? "Search sources and packs" : "Search sources"} shown={sources.length + hits} of={data.sources.length + ids.length} /> : null}
      {feed.stale ? <ErrorNote action={<Button size="sm" onClick={feed.refresh}>Try now</Button>}>Cannot reach the engine, so this is the last reading. {errorText(feed.error)}</ErrorNote> : null}
      {data.sources.length && !sources.length ? hits ? null : <Panel><NothingFound find={find} what={ids.length ? "source or pack" : "source"}>Names, links, what they are good for and the aliases that use them are searched.</NothingFound></Panel> : data.sources.length ? (
        <Panel bodyClassName="p-0 pt-0">
          <ul aria-label="Knowledge sources" className="divide-y divide-line">{sources.map((s) => <Row key={s.id} source={s} pack={packFrom(packs.data?.packs, s.id)?.[1]} refresh={feed.refresh} />)}</ul>
        </Panel>
      ) : (
        <Panel>
          <Empty icon={<IconBook2 />} title="No sources yet">
            Add a link to documentation, such as https://nextjs.org/docs, or your own files. A link is read again by itself and only what changed is taken in.
          </Empty>
        </Panel>
      )}
      {data.sources.some(hasPassages) ? <TrySearch /> : null}
      <WhoDoes jobs={["knowledge-reader", "knowledge-writer", "knowledge-checker", "knowledge-rank"]} />
      <Packs find={find} />
    </div>
  )
}

function Row({ source: s, pack, refresh }: { source: Source; pack?: Pack; refresh(): void }) {
  const navigate = useNavigate(), to = `/knowledge/${encodeURIComponent(s.id)}`, { run, busy } = useDo(refresh), making = useMaking(s, refresh), now = useNow(10)
  const failed = s.last && !s.last.ok
  return (
    <li onClick={(e) => { if (!(e.target as Element).closest("a, button") && !getSelection()?.toString()) void navigate(to) }}
      className="relative flex cursor-pointer items-start gap-3 px-4 py-3 hover:bg-hover">
      <div className="min-w-0 flex-1">
        <p className="flex flex-wrap items-baseline gap-x-3">
          <Link to={to} className="min-w-0 rounded-sm font-medium [overflow-wrap:anywhere]">{s.name}</Link>
          <SourceState source={s} className="text-sm" />
        </p>
        <p className="truncate text-sm text-fg-2" title={s.link ?? undefined}>{s.link ?? "Uploaded files"}</p>
        {canLookUp(s) ? <SmallUses source={s} pack={pack} /> : <div className="my-1"><SmallWay stages={wayOf(s, pack && onFor(pack), () => undefined)} /></div>}
        <p className="num text-sm text-fg-3">
          {[count(s.pages, things(s)), s.version ? `version ${s.version}` : "", s.changed ? `changed ${ago(s.changed, now)}` : "", nextText(s, now)].filter(Boolean).join(", ")}
          {s.last?.ok && s.state === "idle" && s.kind !== "upload" ? <span className="max-md:hidden">. Last check: {foundText(s.last)}</span> : null}
        </p>
        {failed ? <p className={cn("text-sm [overflow-wrap:anywhere]", s.last!.limit ? "text-warn" : "text-err")}><Failure {...s.last!} /></p> : null}
      </div>
      {/* always as wide, and never higher than the text beside it: what comes and goes here moves nothing */}
      <div className="num flex w-9 shrink-0 flex-col items-end gap-1.5 text-right text-sm text-fg-3 lg:w-60">
        {s.kind !== "upload" ? <IconButton label={`Check ${s.name} now`} size="sm" disabled={busy || s.state !== "idle"} onClick={() => void run("check it", () => api.knowledge.act(s.id, "check"))}><IconRefresh /></IconButton> : <span className="h-7" />}
        {making ? (
          <>
            <p className="lg:hidden" title={`${making.word}: ${making.far} by their meaning too`}>{percent(making.share)}</p>
            <p className="max-lg:hidden"><span className="block text-fg-2">By meaning too: {making.far}</span><span className="block">{making.live ? making.pace || "Indexing" : making.word}</span></p>
          </>
        ) : null}
      </div>
      <EdgeBar source={s} making={making} className="bottom-0" />
    </li>
  )
}
