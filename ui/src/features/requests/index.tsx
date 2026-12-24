import { useEffect, useRef, useState } from "react"
import { Link, useLocation, useNavigate, useParams, useSearchParams } from "react-router"
import { IconArrowLeft, IconKeyboard } from "@tabler/icons-react"
import { cn } from "cn"
import { Popover } from "radix-ui"

import { api, ApiError } from "@/api/client"
import type { MetricsRequest, SlotRow } from "@/api/types"
import { useEngine } from "@/app/engine"
import { Page } from "@/app/page"
import { Rows } from "@/components/motion"
import { Status } from "@/components/ui/badge"
import { Button, IconButton } from "@/components/ui/button"
import { SearchInput } from "@/components/ui/fields"
import { Confirm } from "@/components/ui/overlay"
import { Empty, ErrorNote, Panel, Skeleton } from "@/components/ui/panel"
import { Segmented } from "@/components/ui/segmented"
import { toast } from "@/components/ui/toast"
import { FirstRequest, neverAsked } from "@/features/overview/first"
import { aliasName, duration, fixed, int, isNum, tokens } from "@/lib/format"
import { useMediaQuery } from "@/lib/useMediaQuery"
import { usePoll } from "@/lib/usePoll"
import { useShortcuts } from "@/lib/useShortcuts"
import { Spans } from "./Journey"
import { copyable, copyText, counts, endedOf, filtered, filterCounts, isLive, lossyMode, rowState, slotOf, took, watch, when, type Filter, type Rec, type RowState, type Seen, type View } from "./model"
import { Reader } from "./Reader"

const VIEWS: View[] = ["conversation", "tools", "request", "response"]
const KEYS: [string, string][] = [["j  k", "Next or previous request"], ["1 – 4", "Conversation, tools, raw request, raw response"], ["c", "Copy what is shown"], ["/", "Filter the list"], ["Esc", "Back to the list on a phone"]]

/** Slots older than this (ms) say nothing about now: the stream sends them every second, and stands still in a hidden tab. */
const FRESH = 2500

/** The list's answer for one id; `rec` is null when the engine no longer keeps it. */
interface Detail { id: string; rec: Rec | null; seen?: Seen }

export default function RequestsPage() {
  const { id } = useParams(), navigate = useNavigate(), location = useLocation(), [params, setParams] = useSearchParams()
  const wide = useMediaQuery("(min-width: 48rem)"), { frame } = useEngine()
  const [query, setQuery] = useState(""), [view, setView] = useState<View>("conversation"), [clearing, setClearing] = useState(false)
  const [cleared, setCleared] = useState<ReadonlySet<string>>(new Set())
  const base = frame?.engine.model, slots = frame?.slots, ended = frame?.requests

  const running = useRef(false)
  const feed = usePoll("requests", async () => {
    const got = await api.monitor()
    running.current = ((got.requests ?? []) as Rec[]).some(isLive)
    return got
  }, { intervalMs: () => (running.current ? 700 : 2000) })
  const all = ((feed.data?.requests ?? []) as Rec[]).filter((r) => !cleared.has(r.id))
  const filter: Filter = params.get("show") === "running" ? "running" : params.get("show") === "failed" ? "failed" : "all"
  const shown = filtered(all, filter, query, base), n = filterCounts(all), finished = n.all - n.running
  const to = (rid?: string) => ({ pathname: rid ? `/requests/${rid}` : "/requests", search: location.search })

  // a wide screen has room for a reader, so it never stands empty
  const newest = all[0]?.id
  useEffect(() => {
    if (wide && !id && newest) void navigate({ pathname: `/requests/${newest}`, search: location.search }, { replace: true })
  }, [wide, id, newest, navigate, location.search])

  const last = useRef<Detail | null>(null), rows = useRef<{ slots?: SlotRow[]; at: number }>({ at: 0 })
  useEffect(() => { rows.current = { slots, at: Date.now() } }, [slots])
  const detail = usePoll<Detail>("request", async () => {
    const rid = id as string, { slots: now, at } = rows.current
    try {
      const rec = (await api.monitorDetail(rid)) as Rec | null, seen = last.current?.id === rid ? last.current.seen : undefined
      last.current = { id: rid, rec, seen: rec ? watch(seen, rec, slotOf(rec, now), Date.now() / 1000, !!now && Date.now() - at < FRESH) : undefined }
    }
    catch (e) { if (!(e instanceof ApiError && e.status === 404)) throw e; last.current = { id: rid, rec: null } }
    return last.current
  }, {
    key: id, active: !!id,
    // a finished request does not change any more
    intervalMs: () => (last.current && last.current.id === id && (!last.current.rec || !isLive(last.current.rec)) ? 3_600_000 : 700),
  })
  const got = id && detail.data?.id === id ? detail.data : undefined

  useEffect(() => { [...document.querySelectorAll<HTMLElement>("[data-row]")].find((el) => el.dataset.row === id)?.scrollIntoView({ block: "nearest" }) }, [id])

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
    setCleared(new Set(all.filter((r) => !isLive(r)).map((r) => r.id)))
    void navigate(to(), { replace: true })
    feed.refresh()
    toast("List cleared")
  }

  // nothing was ever asked: how to ask stands in the reader's place, on a phone in the list's
  const first = feed.data && !all.length && !id && base && neverAsked(frame) ? <FirstRequest model={base} className="min-h-0" /> : null
  const offline = feed.error ? (feed.error instanceof Error ? feed.error.message : String(feed.error)) : ""

  return (
    <Page title="Requests" fill
      note={feed.data && wide ? `${n.running ? `${n.running} running, ` : ""}${int(n.all)} of ${int(feed.data.capacity)} kept in memory` : undefined}
      actions={<>
        <span className="hidden md:block"><Shortcuts /></span>
        {wide || !id ? <Button disabled={!finished} onClick={() => setClearing(true)}>Clear list</Button> : null}
      </>}>
      <div className="grid h-full min-h-0 grid-cols-1 grid-rows-1 gap-4 md:grid-cols-[18.5rem_minmax(0,1fr)] lg:grid-cols-[23.75rem_minmax(0,1fr)]">
        {first && !wide ? first : wide || !id ? (
          <Panel className="min-h-0 overflow-hidden" bodyClassName="flex flex-col p-0">
            <div className="flex flex-col gap-2 border-b border-line p-3">
              <SearchInput id="request-filter" label="Filter by question, model or id" value={query} onChange={(e) => setQuery(e.target.value)} />
              <Segmented label="Which requests" className="self-start" value={filter} onChange={(v) => setParams(v === "all" ? {} : { show: v }, { replace: true })} options={[
                { value: "all", label: "All", count: n.all }, { value: "running", label: "Running", count: n.running }, { value: "failed", label: "Failed", count: n.failed }]} />
              {offline && feed.data ? <ErrorNote>Connection lost. This is the last list; trying again.</ErrorNote> : null}
            </div>
            {!feed.data ? (
              offline ? <div className="p-3"><ErrorNote action={<Button size="sm" onClick={feed.refresh}>Try again</Button>}>The list did not load: {offline}.</ErrorNote></div>
                : <div className="grid gap-3 p-3">{[0, 1, 2, 3, 4].map((i) => <Skeleton key={i} className="h-11" />)}</div>
            ) : shown.length ? (
              <Rows className="min-h-0 flex-1 divide-y divide-line overflow-y-auto pb-16" label="Requests, newest first">
                {shown.map((r) => (
                  <li key={r.id}>
                    <Link data-row={r.id} to={to(r.id)} replace={wide} state={{ list: true }} aria-current={r.id === id ? "true" : undefined}
                      className={cn("block px-3 py-2 -outline-offset-2", r.id === id ? "bg-raised" : "hover:bg-hover")}>
                      <Row r={r} base={base} slot={slotOf(r, slots)} ended={endedOf(r, ended)} />
                    </Link>
                  </li>
                ))}
              </Rows>
            ) : all.length ? (
              <Empty title="No request matches" action={<Button size="sm" onClick={() => { setQuery(""); setParams({}, { replace: true }) }}>Show all requests</Button>}>
                {query ? `Nothing here contains “${query.trim()}”.` : filter === "running" ? "Nothing is running right now." : "No request has failed."}
              </Empty>
            ) : <Empty title="No requests in the list">Calls to the API appear here as they happen.</Empty>}
          </Panel>
        ) : null}
        {first && wide ? first : wide || id ? (
          <Panel className="min-h-0 overflow-hidden" bodyClassName="flex flex-col p-0">
            {!wide ? <div className="flex items-center justify-between border-b border-line py-1 pr-4 pl-2">
              <Button variant="ghost" onClick={back}><IconArrowLeft />All requests</Button>
              {/* the summary scrolls away while the reader follows the writing */}
              {got?.rec && isLive(got.rec) ? <State {...rowState(got.rec, slotOf(got.rec, slots))} /> : null}
            </div> : null}
            {got?.rec ? (
              <>
                {detail.stale ? <div className="px-4 pt-3"><ErrorNote>Connection lost. This is the last copy of the request.</ErrorNote></div> : null}
                <Reader key={id} d={got.rec} base={base} slot={slotOf(got.rec, slots)} seen={got.seen} ended={endedOf(got.rec, ended)} view={view} onView={setView} onCopy={() => void copy()} />
              </>
            ) : got ? (
              <Empty title="This request is no longer kept" action={newest && newest !== id ? <Button size="sm" onClick={() => void navigate(to(newest), { replace: true })}>Show the newest request</Button> : undefined}>
                The engine keeps the latest requests in memory, until it restarts or the list is cleared.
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
        description={`Removes ${finished === 1 ? "the finished request" : `the ${int(finished)} finished requests`} the engine keeps in memory. Running ones stay. This cannot be undone.`} onConfirm={clear} />
    </Page>
  )
}

const State = ({ tone, busy, word }: RowState) => (
  <Status tone={tone} live={busy} className={cn("num text-sm", tone === "ember" && "text-ember", tone === "read" && "text-read", tone === "err" && "text-err", tone === "warn" && "text-warn")}>{word}</Status>
)

function Row({ r, base, slot, ended }: { r: Rec; base?: string | null; slot?: SlotRow; ended?: MetricsRequest }) {
  const state = rowState(r, slot, ended), c = counts(r), live = isLive(r), now = Date.now() / 1000
  const out = live ? slot?.generated : c.out, rate = live ? (slot?.state === "decoding" ? slot.tok_s : null) : c.rate
  const name = aliasName(r.model, base), title = r.background ? "The engine's own work" : r.asked
  const facts = [
    title ? name : "",
    duration(took(r, now)),
    slot?.state === "prefill" && slot.prompt_tokens ? `${tokens(slot.prompt_tokens)} prompt` : "",
    out ? `${int(out)} tokens` : "",
    isNum(rate) ? `${fixed(rate, 0)} tok/s` : "",
    lossyMode(slot, ended),
    r.state === "error" && r.http_status ? `HTTP ${r.http_status}` : "",
  ].filter(Boolean)
  return (
    <>
      <span className="flex items-baseline justify-between gap-3">
        <span className="min-w-0 truncate font-medium">{title || name}</span>
        <span className="num shrink-0 text-sm text-fg-3">{when(r.started_at)}</span>
      </span>
      <span className="num flex flex-wrap items-center gap-x-3 text-sm text-fg-3">
        <State {...state} />
        {facts.map((f) => <span key={f}>{f}</span>)}
      </span>
      <Spans r={r} slot={slot} now={now} />
    </>
  )
}

function Shortcuts() {
  return (
    <Popover.Root>
      <Popover.Trigger asChild><IconButton label="Keyboard shortcuts"><IconKeyboard /></IconButton></Popover.Trigger>
      <Popover.Portal>
        <Popover.Content align="end" sideOffset={6} collisionPadding={8} className="z-50 w-72 hud hud-solid p-3 shadow-float animate-in fade-in-0 duration-100">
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
