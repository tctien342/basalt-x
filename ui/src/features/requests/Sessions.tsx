/** The conversations (`#/requests/sessions/:session?`): each with everything the model did in it, step by step. */
import { memo, useCallback, useEffect, useMemo, useRef, useState, type ReactNode } from "react"
import { Link, useLocation, useNavigate, useParams } from "react-router"
import { IconAlertTriangle, IconArrowLeft, IconBrain, IconDeviceDesktop, IconFileImport, IconMessage, IconServer, IconUser } from "@tabler/icons-react"
import { cn } from "cn"

import { api, ApiError } from "@/api/client"
import type { Session, SessionTurn } from "@/api/types"
import { useEngine } from "@/app/engine"
import { Page } from "@/app/page"
import { Badge, Status } from "@/components/ui/badge"
import { Button } from "@/components/ui/button"
import { Follow, LongList, useStay, type LongListHandle } from "@/components/ui/long-list"
import { Legend, Meter } from "@/components/ui/meter"
import { Empty, ErrorNote, Panel, Skeleton } from "@/components/ui/panel"
import { Segmented } from "@/components/ui/segmented"
import { Select } from "@/components/ui/select"
import { Sideways } from "@/components/ui/sideways"
import { ago, aliasName, duration, int, percent, tokens } from "@/lib/format"
import { useMediaQuery } from "@/lib/useMediaQuery"
import { useNow } from "@/lib/useNow"
import { usePoll } from "@/lib/usePoll"
import { useShortcuts } from "@/lib/useShortcuts"
import { waitingOf } from "@/lib/waiting"
import { counts, endOf, isLive, named, sessionFacets, together, when, type Filter } from "./model"
import { Given, Output, Prose, SourceSwitch } from "./Content"
import { givesBack } from "./kinds"
import { Client } from "./Client"
import { Clients, FindBox, Restored, useFilters } from "./Filters"
import { ListBox, Older, useInSight, useOlder } from "./List"
import { MOST, newest as latest } from "./listed"
import { Logo } from "./Logo"
import { CallLine, OwnCalls } from "./OwnCalls"
import { gist, inView, merged, since, spent, spoken, stepsOf, titleOf, toolName, type Step, type View } from "./trace"
import { Strip } from "./Strip"

/** Rows asked for at a time. */
const PAGE = 60, TAB = "sessions"

interface Detail { id: string; session: Session | null; turns: SessionTurn[]; more: boolean; /** Counts what was opened: who comes back to the same is where they left it, who opens it again is at its end. */ visit: number }
let visits = 0
/** The one that was read last, as far as it was read: who comes back to it asks only for what is new. */
const last: { current: Detail | null } = { current: null }
/** A phone opens it from the list, where it may be the one that was read last. */
const again = (id: string) => { if (last.current?.id === id) last.current.visit = ++visits }

export default function SessionsPage() { return <Restored tab={TAB}><Sessions /></Restored> }

function Sessions() {
  const { session: opened } = useParams(), { search } = useLocation(), navigate = useNavigate(), wide = useMediaQuery("(min-width: 48rem)"), { frame } = useEngine(), base = frame?.engine.model
  const { asked, set, clear } = useFilters(TAB), find = asked.find.trim(), show: Filter = asked.show === "running" || asked.show === "failed" ? asked.show : "all"
  const ask = { find: find || undefined, who: asked.who || undefined, model: asked.model || undefined, state: show === "all" ? undefined : show }, about = JSON.stringify(ask)
  const running = useRef(false)
  const feed = usePoll("sessions", async () => {
    const got = await api.sessions({ limit: PAGE, ...ask })
    running.current = got.sessions.some((s) => s.running)
    return { ...got, ...latest<Session>(TAB, about, { rows: got.sessions, more: got.more }, endOf) }
  }, { intervalMs: () => (running.current ? 1000 : 3000), key: about })
  const list = feed.data?.rows ?? [], newest = list[0]?.id, late = !!feed.data && feed.data.about !== about, groups = together(feed.data?.groups ?? [], feed.data?.whos, asked.who), n = sessionFacets(groups, asked)
  const more = useOlder(TAB, feed.data, (row: Session) => api.sessions({ limit: PAGE, ...ask, before: endOf(row) }).then((got) => ({ rows: got.sessions, more: got.more })), feed.refresh)
  const to = (sid?: string) => ({ pathname: sid ? `/requests/sessions/${sid}` : "/requests/sessions", search })
  // a wide screen has room for one, so the newest opens by itself, at once and not only when the address has it
  const id = opened ?? (wide ? newest : undefined)
  useEffect(() => { if (wide && !opened && newest) void navigate({ pathname: `/requests/sessions/${newest}`, search }, { replace: true, state: { newest: true } }) }, [wide, opened, newest, search, navigate])

  const detail = usePoll<Detail>("session", async () => {
    const ident = id as string, had = last.current?.id === ident ? last.current : null, visit = had?.visit ?? ++visits
    try {
      const got = await api.session(ident, had?.turns.length ? { after: since(had.turns) } : {})
      last.current = { id: ident, session: got.session, turns: merged(had?.turns ?? [], got.turns), more: had ? had.more : got.more, visit }
    } catch (e) { if (!(e instanceof ApiError && e.status === 404)) throw e; last.current = { id: ident, session: null, turns: had?.turns ?? [], more: false, visit } }
    return last.current
  }, { key: id, active: !!id, intervalMs: () => (last.current?.turns.some(isLive) ? 600 : 3000) })
  const got = id && detail.data?.id === id ? detail.data : undefined
  const before = async () => {
    const had = last.current
    if (!had?.turns.length) return
    const more = await api.session(had.id, { before: had.turns[0].started_at })
    if (last.current?.id !== had.id) return
    last.current = { ...last.current, turns: merged(more.turns, last.current.turns), more: more.more }
    detail.refresh()
  }

  const move = (step: number) => (e: KeyboardEvent) => {
    if (e.key.startsWith("Arrow") && (e.target as Element).closest("[data-reader]")) return
    e.preventDefault()
    const i = list.findIndex((s) => s.id === id), next = list[i < 0 ? 0 : Math.max(0, Math.min(list.length - 1, i + step))]
    if (next) void navigate(to(next.id), { replace: true })
  }
  const back = () => void navigate(to())
  useShortcuts({ j: move(1), ArrowDown: move(1), k: move(-1), ArrowUp: move(-1), "/": (e) => { e.preventDefault(); document.getElementById("session-filter")?.focus() }, Escape: () => { if (!wide && id) back() } })
  const rows = useRef<LongListHandle>(null)
  useInSight(TAB, rows, id, list.length > 0)
  const problem = feed.error ? (feed.error instanceof Error ? feed.error.message : String(feed.error)) : ""

  return (
    <Page title="Requests" fill note={feed.data && wide ? `Conversations of the last ${feed.data.days} days` : undefined}>
      <div className="grid h-full min-h-0 grid-cols-1 grid-rows-1 gap-4 md:grid-cols-[18.5rem_minmax(0,1fr)] lg:grid-cols-[23.75rem_minmax(0,1fr)]">
        {wide || !id ? (
          <Panel className="min-h-0" bodyClassName="overflow-hidden flex flex-col p-0">
            <div className="flex flex-col gap-2 border-b border-line p-3">
              <FindBox id="session-filter" label="Filter by question, alias or id" count={find && feed.data && !late ? `${int(list.length)}${feed.data.more ? "+" : ""} found` : ""} value={asked.find} onChange={(text) => set({ find: text })} />
              <Segmented label="Which conversations" className="self-start" value={show} onChange={(v) => set({ show: v === "all" ? "" : v })} options={[
                { value: "all", label: "All", count: n.all }, { value: "running", label: "Running", count: n.running }, { value: "failed", label: "With failures", count: n.failed }]} />
              <Clients list={named(n.whos, feed.data?.whos)} value={asked.who} onChange={(who) => set({ who })} />
              {n.models.length > 1 || asked.model ? <Select aria-label="Alias" className="w-full min-w-0" value={asked.model} onChange={(model) => set({ model })}
                options={[{ value: "", title: "Every alias" }, ...n.models.map(([m, c]) => ({ value: m, title: aliasName(m, base), about: many(c, "conversation") }))]} /> : null}
              {problem && feed.data ? <ErrorNote>Connection lost. This is the last list; trying again.</ErrorNote> : null}
            </div>
            {!feed.data ? (
              problem ? <div className="p-3"><ErrorNote action={<Button size="sm" onClick={feed.refresh}>Try again</Button>}>The list did not load: {problem}.</ErrorNote></div>
                : <div className="grid gap-3 p-3">{[0, 1, 2, 3, 4].map((i) => <Skeleton key={i} className="h-11" />)}</div>
            ) : list.length ? (
              <ListBox late={late}>
                <LongList key={feed.data.about} handle={rows} place={`${TAB} ${feed.data.about}`} label="Conversations, the latest first" items={list} keyOf={(s) => s.id} guess={65} row="border-b border-line" onEnd={feed.data.more ? more.load : undefined}>
                  {(s) => <Item s={s} on={s.id === id} base={base} wide={wide} search={search} last={ago(s.last)} />}
                </LongList>
                <Older of={more} more={feed.data.more} full={list.length >= MOST} />
              </ListBox>
            ) : find || asked.who || asked.model || show !== "all" ? <Empty title="No conversation matches" action={<Button size="sm" onClick={clear}>Show all conversations</Button>}>{find ? `Nothing here contains “${find}”.` : "None of the conversations that are kept fits these filters."}</Empty>
              : <Empty title="No conversations yet">{feed.data.kept ? "Chats from before this view existed are not in it. New ones appear as they happen." : "This server keeps no requests on its disk, so it cannot put them together."}</Empty>}
          </Panel>
        ) : null}
        {wide || id ? (
          <Panel className="min-h-0" bodyClassName="overflow-hidden flex flex-col p-0">
            {!wide ? <div className="border-b border-line py-1 pl-2"><Button variant="ghost" onClick={back}><IconArrowLeft />All conversations</Button></div> : null}
            {got?.session ? <Reader key={id} d={{ ...got, session: got.session }} base={base} stale={detail.stale} onEarlier={before} onNamed={() => { feed.refresh(); detail.refresh() }} />
              : got ? <Empty title="This conversation is no longer kept">Conversations are kept as long as their requests: {feed.data?.days ?? 7} days, or until the list is cleared.</Empty>
              : id && detail.error ? <div className="p-4"><ErrorNote action={<Button size="sm" onClick={detail.refresh}>Try again</Button>}>The conversation did not load.</ErrorNote></div>
              : id || (!feed.data && !problem) ? <div className="grid gap-4 p-4"><Skeleton className="h-6 w-60" /><Skeleton className="h-16" /><Skeleton className="h-64" /></div>
              : <Empty title="No conversation selected">The latest one opens here.</Empty>}
          </Panel>
        ) : null}
      </div>
    </Page>
  )
}

const many = (n: number, one: string, more = `${one}s`) => `${int(n)} ${n === 1 ? one : more}`

const Item = memo(function Item({ s, on, base, wide, search, last }: { s: Session; on: boolean; base?: string | null; wide: boolean; search: string; last: string }) {
  const facts = [aliasName(s.models[0] ?? "", base) + (s.models.length > 1 ? ` +${s.models.length - 1}` : ""), many(s.requests, "request"), s.own + s.client ? many(s.own + s.client, "tool call") : "", s.failed ? `${int(s.failed)} failed` : ""].filter(Boolean)
  return (
      <Link data-session={s.id} onClick={wide ? undefined : () => again(s.id)} to={{ pathname: `/requests/sessions/${s.id}`, search }} replace={wide} aria-current={on ? "true" : undefined} className={cn("block px-3 py-2 -outline-offset-2", on ? "bg-raised" : "hover:bg-hover")}>
        <span className="flex items-center justify-between gap-2">
          <Logo who={s.who} className="text-fg-2" />
          <span className="min-w-0 flex-1 truncate font-medium">{titleOf(s)}</span>
          {s.running ? <Status tone="ember" live className="shrink-0 text-sm text-ember">{s.now ? `Running ${toolName(s.now)}` : "Working"}</Status> : <span className="num shrink-0 text-sm text-fg-3">{last}</span>}
        </span>
        <span className="num flex flex-wrap gap-x-3 text-sm text-fg-3">{facts.map((f) => <span key={f} className={f.endsWith("failed") ? "text-err" : undefined}>{f}</span>)}</span>
        {s.running && s.tail ? <span className="block truncate text-sm text-left text-fg-2 [direction:rtl]"><bdi>{waitingOf(s.tail).rest}</bdi></span> : null}
      </Link>
  )
})

/* ---------- one conversation ---------- */

function Reader({ d, base, stale, onEarlier, onNamed }: { d: Detail & { session: Session }; base?: string | null; stale: boolean; onEarlier(): Promise<void>; onNamed(): void }) {
  const [view, setView] = useState<View>("all"), [open, setOpen] = useState<boolean | undefined>(undefined), [asks, setAsks] = useState(false), [failed, setFailed] = useState(false)
  const { turns, session: s } = d, place = `conversation ${d.visit}`, steps = useMemo(() => stepsOf(turns), [turns]), shown = steps.filter((x) => inView(x, view)), live = turns.some(isLive)
  const earlier = async () => { setAsks(true); setFailed(false); try { await onEarlier() } catch { setFailed(true) } finally { setAsks(false) } }
  // a step that the view hides brings all of them back first
  const rows = useRef<LongListHandle>(null), [goal, setGoal] = useState<{ id: string } | null>(null), [at, setAt] = useState<string | null>(null)
  const go = useCallback((id: string) => { setView((v) => { const s = steps.find((x) => x.id === id); return s && !inView(s, v) ? "all" : v }); setGoal({ id }) }, [steps])
  useEffect(() => { if (goal) rows.current?.go(goal.id) }, [goal])
  // with room for it the head stays, and only the steps below it scroll
  const tall = useMediaQuery("(min-width: 48rem) and (min-height: 45rem)"), head = <Head s={s} turns={turns} whole={!d.more} base={base} live={live} onNamed={onNamed} />
  const own = steps.filter((x) => x.kind === "own").length, client = steps.filter((x) => x.kind === "client").length
  return (
    <article data-still aria-label="Conversation" className="arrive flex min-h-0 flex-1 flex-col">
      {tall ? head : null}
      <Follow end place={place} back="Newest">
        {tall ? null : head}
        <div data-over className="sticky top-0 z-10 border-y border-line bg-surface">
        <Strip steps={steps} at={at} live={live} more={d.more} onEarlier={() => void earlier()} onGo={go} />
        <Sideways at={view} className="border-t border-line px-2 py-2 sm:px-4" row="items-center gap-2">
          <Segmented label="What is shown" value={view} onChange={(v) => setView(v)} options={[{ value: "all" as View, label: "Every step" }, { value: "tools", label: "Tools", count: own + client || null }, { value: "talk", label: "Messages" }]} />
          <SourceSwitch className="ml-auto max-sm:ml-0" />
          <Button size="sm" variant="ghost" onClick={() => setOpen(!open)}>{open ? "Close all" : "Open all"}</Button>
        </Sideways>
        </div>
        <div className="px-4 pt-4 pb-20">
          {stale ? <div className="mb-3"><ErrorNote>Connection lost. This is the last copy of the conversation.</ErrorNote></div> : null}
          {d.more ? <div className="mb-3"><Button size="sm" disabled={asks} onClick={() => void earlier()}>{asks ? "Loading…" : "Show earlier steps"}</Button></div>
            : turns[0]?.before ? <p className="mb-3 text-sm text-fg-3">{many(turns[0].before, "earlier message")} came with the first request; what the model did for them is not kept.</p> : null}
          {failed ? <div className="mb-3"><ErrorNote>The earlier steps did not load.</ErrorNote></div> : null}
          <LongList as="ol" handle={rows} end place={place} className="min-w-0" epoch={String(open)} items={shown} keyOf={(x) => x.id} guess={90} onStart={d.more && !failed ? () => void earlier() : undefined} onTop={setAt}>
            {(x, i) => <StepRow s={x} open={open} last={i === shown.length - 1} />}
          </LongList>
          {!shown.some((x) => x.kind !== "user") ? <p className="pl-9 text-sm text-fg-3">{live ? "The model has begun." : view === "tools" ? "No tool was used." : "Nothing was answered."}</p> : null}
        </div>
      </Follow>
    </article>
  )
}

const PARTS = [["read", "Reading prompts", "bg-read"], ["wrote", "Model", "bg-ember"], ["own", "Engine's tools", "bg-fg-2"], ["client", "Client's tools", "bg-line-strong"], ["waited", "Waiting for a slot", "bg-warn"]] as const

function Head({ s, turns, whole, base, live, onNamed }: { s: Session; turns: readonly SessionTurn[]; whole: boolean; base?: string | null; live: boolean; onNamed(): void }) {
  const now = useNow(live ? 1 : 3600), time = useMemo(() => spent(turns, now), [turns, now]), total = Object.values(time).reduce((a, b) => a + b, 0), parts = PARTS.filter(([k]) => time[k] >= 0.05)
  return (
    <div className="px-4 pt-3 pb-3.5">
      <div className="flex flex-wrap items-center gap-x-3 gap-y-1">
        <Logo who={s.who} className="size-5" />
        <h2 className="min-w-0 flex-1 text-lg font-semibold text-pretty [overflow-wrap:anywhere]">{titleOf(s)}</h2>
        {live ? <Status tone="ember" live className="font-medium text-ember">{s.now ? `Running ${toolName(s.now)}` : "Working"}</Status> : null}
      </div>
      <p className="num mt-0.5 flex flex-wrap gap-x-4 text-sm text-fg-3">
        <Client who={s.who} from={s.from} onNamed={onNamed} /><span>{s.models.map((m) => aliasName(m, base)).join(", ")}</span><span>Began {when(s.first, false)}</span><span>{many(s.requests, "request")}</span>
        {s.out ? <span>{tokens(s.out)} tokens written</span> : null}<span>id <span className="font-mono select-all">{s.id}</span></span>
      </p>
      {total > 0.1 ? (
        <div className="mt-3 grid gap-2">
          <Meter total={total} label={parts.map(([k, name]) => `${name} ${duration(time[k])}`).join(", ")} parts={parts.map(([k, name, colour]) => ({ label: name, value: time[k], className: colour }))} />
          <Legend items={parts.map(([k, name, colour]) => ({ label: name, value: duration(time[k]), className: colour }))} />
          {whole ? null : <p className="text-sm text-fg-3">Of the steps that are shown.</p>}
        </div>
      ) : null}
    </div>
  )
}

const LOOK: Record<Step["kind"], { icon: ReactNode; className?: string }> = {
  user: { icon: <IconUser />, className: "bg-solid text-on-solid" }, read: { icon: <IconFileImport /> }, thinking: { icon: <IconBrain /> }, own: { icon: <IconServer />, className: "bg-raised text-fg" },
  client: { icon: <IconDeviceDesktop />, className: "bg-raised text-fg" }, result: { icon: <IconDeviceDesktop /> }, answer: { icon: <IconMessage />, className: "bg-raised text-fg" }, error: { icon: <IconAlertTriangle />, className: "text-err" },
}

/** A step on the line that runs down through all of them. */
const StepRow = memo(function StepRow({ s, open, last }: { s: Step; open?: boolean; last: boolean }) {
  const live = "live" in s && s.live, look = LOOK[s.kind]
  return (
    <div data-step={s.id} className={cn("relative grid grid-cols-[1.5rem_minmax(0,1fr)] gap-x-3", s.kind === "user" && "mt-5 in-[[aria-posinset='1']]:mt-0", s.kind === "read" ? "pb-1.5" : "pb-3")}>
      {last ? null : <i aria-hidden="true" className="absolute top-6 bottom-0 left-3 w-px -translate-x-1/2 bg-line" />}
      <span aria-hidden="true" className={cn("mt-0.5 grid size-6 place-items-center rounded-full [&_svg]:size-4", live ? "text-ember" : look.className ?? "text-fg-3")}>{look.icon}</span>
      <div className="min-w-0 pt-0.5"><StepBody s={s} open={open} /></div>
    </div>
  )
}, (a, b) => a.open === b.open && a.last === b.last && JSON.stringify(a.s) === JSON.stringify(b.s))

const Name = ({ children, tone }: { children: ReactNode; tone?: string }) => <span className={cn("text-sm font-medium", tone)}>{children}</span>

function StepBody({ s, open }: { s: Step; open?: boolean }) {
  switch (s.kind) {
    case "user": return <Said s={s} />
    case "read": return <ReadLine t={s.turn} />
    case "thinking": return <Thinks s={s} open={open} />
    case "own": return <><p className="flex items-center gap-2"><Name>On the engine</Name></p><OwnCalls step={s.step} record={s.record} live={s.live} began={s.began} open={open} /></>
    case "client": return <ClientCall s={s} open={open} />
    case "result": return <><Name>Result from the client</Name><div className="mt-1"><Output text={s.text} cut={s.cut} /></div></>
    case "answer": return <><Name tone={s.live ? "text-ember" : undefined}>Answer</Name><Prose text={s.text} live={s.live} fold={12_000} className="mt-1" /></>
    case "error": return <ErrorNote>{s.text}</ErrorNote>
  }
}

function Said({ s }: { s: Extract<Step, { kind: "user" }> }) {
  const { said, added } = useMemo(() => spoken(s.text), [s.text])
  return (
    <>
      <p className="num flex items-baseline gap-2"><Name>User</Name><span className="text-sm text-fg-3">{when(s.at)}</span></p>
      <Prose text={said} fold={1500} className="mt-1 font-medium" />
      {added ? <details className="mt-1 text-sm text-fg-3"><summary className="cursor-pointer rounded-sm hover:text-fg">Added by the client, {int(added.length)} characters</summary><div className="mt-1.5"><Output label="Added" text={added} /></div></details> : null}
    </>
  )
}

function ReadLine({ t }: { t: SessionTurn }) {
  const c = counts(t), live = isLive(t), waits = live && t.first_token_s == null
  return (
    <p className="num flex flex-wrap items-baseline gap-x-2 text-sm text-fg-3">
      {waits ? <Status tone="read" live className="text-read">Reading the prompt</Status> : c.prompt !== null ? <span>Read {tokens(c.prompt)} tokens{c.cached ? `, ${percent(c.cached, c.prompt)} from the cache` : ""}</span> : <span>Read the prompt</span>}
      {c.read !== null ? <span>in {duration(c.read)}</span> : null}
      <Link to={`/requests/${t.id}`} className="rounded-sm underline underline-offset-3 hover:text-fg">request</Link>
    </p>
  )
}

function Thinks({ s, open: opened }: { s: Extract<Step, { kind: "thinking" }>; open?: boolean }) {
  const [open, setOpen] = useStay<boolean | null>("thinking", null), shown = open ?? opened ?? false, long = s.text.length > 260, took = s.seconds !== null && !s.live ? <span className="num text-sm text-fg-3">{duration(s.seconds)}</span> : null
  if (s.live) return <><p className="flex items-baseline gap-2"><Name tone="text-ember">Thinking</Name></p><p className="mt-1 max-w-192 text-fg-2 whitespace-pre-wrap [overflow-wrap:anywhere]">{s.text.length > 700 ? "…" : ""}{s.text.slice(-700)}</p></>
  return (
    <>
      <p className="flex items-baseline gap-2"><Name>Thinking</Name>{took}</p>
      {shown || !long ? <Prose text={s.text} fold={Infinity} className="mt-1 text-fg-2" /> : <p className="mt-1 line-clamp-2 max-w-192 text-fg-2 [overflow-wrap:anywhere]">{s.text.slice(0, 400)}</p>}
      {long ? <Button size="sm" variant="ghost" className="mt-0.5 -ml-2.5" aria-expanded={shown} onClick={() => setOpen(!shown)}>{shown ? "Show less" : `Show all ${int(s.text.length)} characters`}</Button> : null}
    </>
  )
}

function ClientCall({ s, open: opened }: { s: Extract<Step, { kind: "client" }>; open?: boolean }) {
  const [open, setOpen] = useStay<boolean | null>("call", null), shown = open ?? opened ?? false
  return (
    <>
      <p className="flex items-center gap-2"><Name>On the client</Name>{s.waits ? <Badge>no result came back</Badge> : null}</p>
      <CallLine name={s.call.name || "tool"} about={gist(s.call.arguments ?? "")} open={shown} onOpen={() => setOpen(!shown)} end={s.seconds !== null ? <span className="num shrink-0 text-sm text-fg-3">{duration(s.seconds)}</span> : null}>
        <Given name={s.call.name ?? ""} raw={s.call.arguments ?? ""} />
        {s.result ? <Output label="Result" text={s.result.text} cut={s.result.cut} lang={givesBack(s.call.arguments ?? "")} /> : null}
      </CallLine>
    </>
  )
}
