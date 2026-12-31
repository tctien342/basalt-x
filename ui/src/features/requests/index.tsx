import { memo, useEffect, useRef, useState } from "react"
import { Link, useLocation, useNavigate, useParams } from "react-router"
import { IconArrowLeft, IconBulb, IconGauge, IconKeyboard } from "@tabler/icons-react"
import { cn } from "cn"
import { Popover } from "radix-ui"

import { api, ApiError } from "@/api/client"
import type { MetricsRequest, SlotRow } from "@/api/types"
import { useEngine } from "@/app/engine"
import { Page } from "@/app/page"
import { Comes } from "@/components/motion/comes"
import { Badge, Status } from "@/components/ui/badge"
import { Button, IconButton } from "@/components/ui/button"
import { LongList, type LongListHandle } from "@/components/ui/long-list"
import { Select } from "@/components/ui/select"
import { Confirm } from "@/components/ui/overlay"
import { Empty, ErrorNote, Panel, Skeleton } from "@/components/ui/panel"
import { Segmented } from "@/components/ui/segmented"
import { toast } from "@/components/ui/toast"
import { FirstRequest, neverAsked } from "@/features/overview/first"
import { aliasName, duration, fixed, int, isNum, tokens } from "@/lib/format"
import { useMediaQuery } from "@/lib/useMediaQuery"
import { usePoll } from "@/lib/usePoll"
import { useShortcuts } from "@/lib/useShortcuts"
import { waitingOf } from "@/lib/waiting"
import { Clients, FindBox, Restored, useFilters } from "./Filters"
import { Spans } from "./Journey"
import { ListBox, Older, useInSight, useOlder } from "./List"
import { forget, MOST, newest as latest } from "./listed"
import { Logo } from "./Logo"
import { ranShort } from "@/features/thinking/modes"
import { copyable, copyText, counts, done, endedOf, filtered, filterCounts, facets, isLive, KINDS, kindOf, named, ledOf, ledShort, leftOut, lossyMode, ranInOf, readOn, rowState, slotOf, together, took, watch, when, within, type Counted, type Filter, type Kind, type Rec, type RowState, type Seen, type View } from "./model"
import { Reader } from "./Reader"

/** Rows asked for at a time. */
const PAGE = 100, TAB = "requests"
const began = (r: Rec) => r.started_at
const VIEWS: View[] = ["conversation", "tools", "request", "response"]
const KEYS: [string, string][] = [["j  k", "Next or previous request"], ["1 – 4", "Conversation, tools, raw request, raw response"], ["c", "Copy what is shown"], ["/", "Filter the list"], ["Esc", "Back to the list on a phone"]]

/** Slots older than this (ms) say nothing about now: the stream sends them every second, and stands still in a hidden tab. */
const FRESH = 2500

/** The list's answer for one id; `rec` is null when the engine no longer keeps it. */
interface Detail { id: string; rec: Rec | null; seen?: Seen; /** As for a conversation (Sessions.tsx). */ visit: number }
let visits = 0
const last: { current: Detail | null } = { current: null }

export default function RequestsPage() { return <Restored tab={TAB}><Requests /></Restored> }

function Requests() {
  const { id: opened } = useParams(), navigate = useNavigate(), location = useLocation(), { asked, set, clear: showAll } = useFilters(TAB)
  const wide = useMediaQuery("(min-width: 48rem)"), { frame } = useEngine()
  const [view, setView] = useState<View>("conversation"), [clearing, setClearing] = useState(false)
  const [cleared, setCleared] = useState<ReadonlySet<string>>(new Set())
  const base = frame?.engine.model, slots = frame?.slots, ended = frame?.requests

  const filter: Filter = asked.show === "running" || asked.show === "failed" ? asked.show : "all", { kind, model, who } = asked, query = asked.find.trim()
  const ask = { kind: kind || undefined, model: model || undefined, who: who || undefined, state: filter === "all" ? undefined : filter === "failed" ? "error" : "running", find: query || undefined }, about = JSON.stringify(ask)

  const running = useRef(false)
  const feed = usePoll("requests", async () => {
    const got = await api.monitor({ limit: PAGE, ...ask }), rows = (got.requests ?? []) as Rec[]
    running.current = rows.some(isLive)
    return { ...got, ...latest<Rec>(TAB, about, { rows, more: !!got.more }, began) }
  }, { intervalMs: () => (running.current ? 700 : 2000), key: about })
  const more = useOlder(TAB, feed.data, (row: Rec) => api.monitor({ limit: PAGE, ...ask, before: began(row) }).then((got) => ({ rows: (got.requests ?? []) as Rec[], more: !!got.more })), feed.refresh)
  const all = (feed.data?.rows ?? []).filter((r) => !cleared.has(r.id)), late = !!feed.data && feed.data.about !== about
  // a server with a log on disk counts all it has; the list holds the newest of them
  const every: Counted[] = feed.data?.groups ? together(feed.data.groups, feed.data.whos, who) : all, { kinds, models, whos } = facets(every, kind, model, who)
  // one without a log knows no filters; one with a log has sent what fits, and while another answer is on its way the old rows stay
  const shown = feed.data?.groups ? all : filtered(within(all, kind, model), filter, query, base), n = filterCounts(within(every, kind, model, who)), kept = filterCounts(every), finished = kept.all - kept.running
  const to = (rid?: string) => ({ pathname: rid ? `/requests/${rid}` : "/requests", search: location.search })

  // a wide screen has room for a reader, so it never stands empty: the newest opens by itself, at once and not only when the address has it
  const newest = shown[0]?.id, id = opened ?? (wide ? newest : undefined)
  useEffect(() => {
    if (wide && !opened && newest) void navigate({ pathname: `/requests/${newest}`, search: location.search }, { replace: true, state: { newest: true } })
  }, [wide, opened, newest, navigate, location.search])

  const rows = useRef<{ slots?: SlotRow[]; at: number }>({ at: 0 })
  useEffect(() => { rows.current = { slots, at: Date.now() } }, [slots])
  const detail = usePoll<Detail>("request", async () => {
    const rid = id as string, { slots: now, at } = rows.current
    try {
      const before = last.current?.id === rid ? last.current : null, visit = before?.visit ?? ++visits, had = before?.rec, seen = before?.seen
      // while it is written only what is new is asked for; the last look brings the whole of it
      let rec = (had && isLive(had) ? await api.monitorMore(rid, had.output?.length ?? 0, had.reasoning?.length ?? 0, done(had.steps).length) : await api.monitorDetail(rid)) as Rec | null
      if (rec && had && isLive(had)) rec = isLive(rec) ? readOn(had, rec) : (await api.monitorDetail(rid)) as Rec | null
      last.current = { id: rid, rec, seen: rec ? watch(seen, rec, slotOf(rec, now), Date.now() / 1000, !!now && Date.now() - at < FRESH) : undefined, visit }
    }
    catch (e) { if (!(e instanceof ApiError && e.status === 404)) throw e; last.current = { id: rid, rec: null, visit: 0 } }
    return last.current
  }, {
    key: id, active: !!id,
    // a finished request does not change any more
    intervalMs: () => (last.current && last.current.id === id && (!last.current.rec || !isLive(last.current.rec)) ? 3_600_000 : last.current?.rec?.state === "generating" ? 200 : 700),
  })
  const got = id && detail.data?.id === id ? detail.data : undefined

  const list = useRef<LongListHandle>(null)
  useInSight(TAB, list, id, shown.length > 0)

  const copy = async () => {
    if (!got?.rec) return
    const { what, text } = copyable(got.rec, view)
    if (!text) toast("Nothing to copy yet")
    else if (await copyText(text)) toast(`Copied the ${what}`)
    else toast("The browser did not allow copying. Select the text instead.", { tone: "err" })
  }
  const back = () => void ((location.state as { list?: boolean } | null)?.list ? navigate(-1) : navigate(to()))
  const move = (step: number) => (e: KeyboardEvent) => {
    // the arrows keep scrolling the reader while it has the focus
    if (e.key.startsWith("Arrow") && (e.target as Element).closest("[data-reader]")) return
    e.preventDefault()
    const i = shown.findIndex((r) => r.id === id), next = shown[i < 0 ? 0 : Math.max(0, Math.min(shown.length - 1, i + step))]
    if (next) void navigate(to(next.id), { replace: true, state: location.state })
  }
  useShortcuts({
    j: move(1), ArrowDown: move(1), k: move(-1), ArrowUp: move(-1),
    ...Object.fromEntries(VIEWS.map((v, i) => [String(i + 1), () => setView(v)])),
    c: () => void copy(),
    "/": (e) => { e.preventDefault(); document.getElementById("request-filter")?.focus() },
    Escape: () => { if (!wide && id) back() },
  })

  const clear = async () => {
    await api.control.monitorClear()
    forget(TAB); forget("sessions")
    setCleared(new Set(all.filter((r) => !isLive(r)).map((r) => r.id)))
    void navigate(to(), { replace: true })
    feed.refresh()
    toast("List cleared")
  }

  // nothing was ever asked: how to ask stands in the reader's place, on a phone in the list's
  const first = feed.data && !kept.all && !id && base && neverAsked(frame) ? <FirstRequest model={base} className="min-h-0" /> : null
  const now = Date.now() / 1000
  const offline = feed.error ? (feed.error instanceof Error ? feed.error.message : String(feed.error)) : ""

  return (
    <Page title="Requests" fill
      note={feed.data && wide ? `${kept.running ? `${kept.running} running, ` : ""}${int(kept.all)} kept${feed.data.days ? `, for ${feed.data.days} days` : ` in memory, the last ${int(feed.data.capacity)} of each kind`}` : undefined}
      actions={<>
        <span className="hidden md:block"><Shortcuts /></span>
        {wide || !id ? <Button disabled={!finished} onClick={() => setClearing(true)}>Clear list</Button> : null}
      </>}>
      <div className="grid h-full min-h-0 grid-cols-1 grid-rows-1 gap-4 md:grid-cols-[18.5rem_minmax(0,1fr)] lg:grid-cols-[23.75rem_minmax(0,1fr)]">
        {first && !wide ? first : wide || !id ? (
          <Panel className="min-h-0" bodyClassName="overflow-hidden flex flex-col p-0">
            <div className="flex flex-col gap-2 border-b border-line p-3">
              <FindBox id="request-filter" label="Filter by question, model or id" count={query && feed.data && !late ? `${int(shown.length)}${feed.data.more ? "+" : ""} found` : ""} value={asked.find} onChange={(text) => set({ find: text })} />
              <Segmented label="Which requests" className="self-start" value={filter} onChange={(v) => set({ show: v === "all" ? "" : v })} options={[
                { value: "all", label: "All", count: n.all }, { value: "running", label: "Running", count: n.running }, { value: "failed", label: "Failed", count: n.failed }]} />
              <Clients list={named(whos, feed.data?.whos)} value={who} onChange={(id) => set({ who: id })} />
              {kinds.length > 1 || models.length > 1 || kind || model ? (
                <div className="grid grid-cols-2 gap-2">
                  <Select aria-label="Kind of request" className="w-full min-w-0" value={kind} onChange={(k) => set({ kind: k })}
                    options={[{ value: "", title: "Every kind" }, ...kinds.map(([k, c]) => ({ value: k, title: `${KINDS[k]?.many ?? k} (${int(c)})`, about: KINDS[k]?.about }))]} />
                  <Select aria-label="Alias" className="w-full min-w-0" value={model} onChange={(m) => set({ model: m })}
                    options={[{ value: "", title: "Every alias" }, ...models.map(([m, c]) => ({ value: m, title: aliasName(m, base), about: `${int(c)} ${c === 1 ? "request" : "requests"}` }))]} />
                </div>
              ) : null}
              {offline && feed.data ? <ErrorNote>Connection lost. This is the last list; trying again.</ErrorNote> : null}
            </div>
            {!feed.data ? (
              offline ? <div className="p-3"><ErrorNote action={<Button size="sm" onClick={feed.refresh}>Try again</Button>}>The list did not load: {offline}.</ErrorNote></div>
                : <div className="grid gap-3 p-3">{[0, 1, 2, 3, 4].map((i) => <Skeleton key={i} className="h-11" />)}</div>
            ) : shown.length ? (
              <ListBox late={late}>
                <LongList key={feed.data.about} handle={list} place={`${TAB} ${feed.data.about}`} label="Requests, newest first" items={shown} keyOf={(r) => r.id} guess={72} row="border-b border-line" onEnd={feed.data.more ? more.load : undefined}>
                  {(r) => <Item r={r} base={base} slot={slotOf(r, slots)} ended={endedOf(r, ended)} on={r.id === id} search={location.search} wide={wide} started={when(r.started_at)} now={isLive(r) || r.wallclock_s == null ? now : 0} />}
                </LongList>
                <Older of={more} more={!!feed.data.more} full={!!feed.data.groups && shown.length >= MOST} />
              </ListBox>
            ) : kept.all ? (
              <Empty title="No request matches" action={<Button size="sm" onClick={showAll}>Show all requests</Button>}>
                {query ? `Nothing here contains “${query}”.` : kind || model || who ? "Nothing that is kept fits these filters." : filter === "running" ? "Nothing is running right now." : "No request has failed."}
              </Empty>
            ) : <Empty title="No requests in the list">Calls to the API appear here as they happen.</Empty>}
          </Panel>
        ) : null}
        {first && wide ? first : wide || id ? (
          <Panel className="min-h-0" bodyClassName="overflow-hidden flex flex-col p-0">
            {!wide ? <div className="flex items-center justify-between border-b border-line py-1 pr-4 pl-2">
              <Button variant="ghost" onClick={back}><IconArrowLeft />All requests</Button>
              {/* the summary scrolls away while the reader follows the writing */}
              {got?.rec && isLive(got.rec) ? <State {...rowState(got.rec, slotOf(got.rec, slots))} /> : null}
            </div> : null}
            {got?.rec ? (
              <>
                {detail.stale ? <div className="px-4 pt-3"><ErrorNote>Connection lost. This is the last copy of the request.</ErrorNote></div> : null}
                <Reader key={id} place={`request ${got.visit}`} d={got.rec} base={base} slot={slotOf(got.rec, slots)} seen={got.seen} ended={endedOf(got.rec, ended)} view={view} onView={setView} onCopy={() => void copy()} onNamed={() => { feed.refresh(); detail.refresh() }} />
              </>
            ) : got ? (
              <Empty title="This request is no longer kept" action={newest && newest !== id ? <Button size="sm" onClick={() => void navigate(to(newest), { replace: true })}>Show the newest request</Button> : undefined}>
                {feed.data?.days ? `Requests are kept for ${feed.data.days} days, or until the list is cleared.` : "The engine keeps the latest requests in memory, until it restarts or the list is cleared."}
              </Empty>
            ) : id && detail.error ? (
              <div className="p-4"><ErrorNote action={<Button size="sm" onClick={detail.refresh}>Try again</Button>}>The request did not load: {detail.error instanceof Error ? detail.error.message : String(detail.error)}.</ErrorNote></div>
            ) : id || (!feed.data && !offline) ? (
              <div className="grid gap-4 p-4"><Skeleton className="h-6 w-60" /><Skeleton className="h-16" /><Skeleton className="h-64" /></div>
            ) : (
              <Empty title="No request selected">{all.length ? "Pick one to read what the client sent and what it got back." : "The newest request opens here."}</Empty>
            )}
          </Panel>
        ) : null}
      </div>
      <Confirm open={clearing} onOpenChange={setClearing} title="Clear the request list?" action="Clear list"
        description={`${feed.data?.days ? "Deletes" : "Removes"} ${finished === 1 ? "the finished request" : `the ${int(finished)} finished requests`} the engine keeps${feed.data?.days ? ` of the last ${feed.data.days} days` : " in memory"}. Running ones stay. This cannot be undone.`} onConfirm={clear} />
    </Page>
  )
}

const State = ({ tone, busy, word }: RowState) => (
  <Status tone={tone} live={busy} className={cn("num text-sm", tone === "ember" && "text-ember", tone === "read" && "text-read", tone === "err" && "text-err", tone === "warn" && "text-warn")}>{word}</Status>
)

const KindBadge = ({ kind }: { kind: Kind }) => <Badge>{KINDS[kind].one}</Badge>

interface RowProps { r: Rec; base?: string | null; slot?: SlotRow; ended?: MetricsRequest; /** When it began, in words: a new day changes them. */ started: string; /** The time, for one that runs; it stays 0 once it is over. */ now: number }

/** One of the list, which stands as it is while the engine says nothing new about it: hundreds of them come with every reading. */
const Item = memo(function Item({ on, search, wide, ...row }: RowProps & { on: boolean; search: string; wide: boolean }) {
  return (
      <Link data-row={row.r.id} to={{ pathname: `/requests/${row.r.id}`, search }} replace={wide} state={{ list: true }} aria-current={on ? "true" : undefined}
        className={cn("block px-3 py-2 -outline-offset-2", on ? "bg-raised" : "hover:bg-hover")}>
        <Row {...row} />
      </Link>
  )
})

function Row({ r, base, slot, ended, started, now }: RowProps) {
  const state = rowState(r, slot, ended), c = counts(r), live = isLive(r)
  const out = live ? slot?.generated : c.out, rate = live ? (slot?.state === "decoding" ? slot.tok_s : null) : c.rate
  const led = ledOf(r, slot, ended), ranIn = ranInOf(r, slot, ended), name = aliasName(r.model, base), title = r.background ? r.task || "The engine's own work" : r.asked
  const facts = [
    title ? name : "",
    duration(took(r, now)),
    slot?.state === "prefill" && slot.prompt_tokens ? `${tokens(slot.prompt_tokens)} prompt` : "",
    out ? `${int(out)} tokens` : "",
    isNum(rate) ? `${fixed(rate, 0)} tok/s` : "",
    lossyMode(slot, ended),
    leftOut(slot, ended),
    r.state === "error" && r.http_status ? `HTTP ${r.http_status}` : "",
  ].filter(Boolean)
  return (
    <>
      <span className="flex items-center justify-between gap-2">
        <Logo who={r.who} className="text-fg-2" />
        <span className="min-w-0 flex-1 truncate font-medium">{title || name}</span>
        <span className="num shrink-0 text-sm text-fg-3">{started}</span>
      </span>
      <span className="num flex flex-wrap items-center gap-x-3 text-sm text-fg-3">
        <State {...state} />
        <KindBadge kind={kindOf(r)} />
        {ranIn ? <span className="inline-flex min-w-0 items-center gap-1 text-fg-2"><IconGauge aria-hidden="true" className="size-3.5 shrink-0" /><span className="sr-only">Thinking mode: </span><span className="truncate">{ranShort(ranIn)}</span></span> : null}
        {led ? <span className="inline-flex min-w-0 items-center gap-1 text-fg-2"><IconBulb aria-hidden="true" className="size-3.5 shrink-0" /><span className="sr-only">Thinking template: </span><span className="truncate">{ledShort(led)}</span></span> : null}
        {facts.map((f) => <span key={f}>{f}</span>)}
      </span>
      {live && r.tail ? <span className="block truncate text-sm text-left text-fg-2 [direction:rtl]"><bdi>{waitingOf(r.tail).rest}</bdi></span> : null}
      <Spans r={r} slot={slot} now={now} />
    </>
  )
}

function Shortcuts() {
  return (
    <Popover.Root>
      <Popover.Trigger asChild><IconButton label="Keyboard shortcuts"><IconKeyboard /></IconButton></Popover.Trigger>
      <Popover.Portal>
        <Popover.Content align="end" sideOffset={6} collisionPadding={8} className="z-50 w-72 origin-(--radix-popover-content-transform-origin) hud hud-solid p-3 shadow-float">
          <Comes kind="menu" />
          <p className="mb-2 font-medium">Keyboard shortcuts</p>
          <dl className="grid grid-cols-[3rem_minmax(0,1fr)] gap-x-3 gap-y-1.5 text-sm">
            {KEYS.map(([key, what]) => (
              <div key={key} className="contents"><dt><kbd className="font-mono whitespace-pre">{key}</kbd></dt><dd className="text-fg-2">{what}</dd></div>
            ))}
          </dl>
        </Popover.Content>
      </Popover.Portal>
    </Popover.Root>
  )
}
