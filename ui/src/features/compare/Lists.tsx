// What runs and what waits, and everything that was compared before; both are on the server.
import { useEffect, useState, type FormEvent } from "react"
import { IconArrowBarToUp, IconArrowDown, IconArrowUp, IconDots, IconMessageCircle, IconPencil, IconPlayerPauseFilled, IconPlayerPlayFilled, IconPlayerStopFilled, IconPlayerTrackNextFilled, IconTrash, IconX } from "@tabler/icons-react"
import { cn } from "cn"
import { Link } from "react-router"

import { Avatar } from "@/components/avatar"
import { Progress, Rows } from "@/components/motion"
import { Status } from "@/components/ui/badge"
import { Button, IconButton } from "@/components/ui/button"
import { tried, words } from "@/components/ui/failure"
import { Field, Input, SearchInput } from "@/components/ui/fields"
import { Confirm, Menu, Modal, Sheet } from "@/components/ui/overlay"
import { Empty, ErrorNote, Skeleton } from "@/components/ui/panel"
import { modelLooks } from "@/features/chat/store"
import { lookOf, looksWith } from "@/lib/avatar"
import { useNow } from "@/lib/useNow"
import { KIND_ICON } from "./choices"
import { isOpen, rateSaid, tally } from "./domain"
import { AllComparisons } from "./Setting"
import { compare, useCompare } from "./store"
import { Thumbs } from "./Thumbs"
import { ended, type Row } from "./wire"

const DAY = new Intl.DateTimeFormat(undefined, { weekday: "long", day: "numeric", month: "long" })
const TIME = new Intl.DateTimeFormat(undefined, { hour: "2-digit", minute: "2-digit" })
/** "Today", "Yesterday" or the date, by the reader's own clock. */
export function dayOf(at: number, now: number): string {
  const start = new Date(now * 1000); start.setHours(0, 0, 0, 0)
  const days = Math.ceil((start.getTime() / 1000 - at) / 86400)
  return days <= 0 ? "Today" : days === 1 ? "Yesterday" : DAY.format(at * 1000)
}

/** Whom it asks and how often; without the names where they are hidden. */
function Whom({ row }: { row: Row }) {
  const looks = looksWith(modelLooks(useCompare((s) => s.models) ?? []), row.columns.map((c) => c.model)), columns = compare.orderOf(row.id, row.columns.length).map((i) => row.columns[i])
  return (
    <>
      {compare.hides(row.id) ? <span>{row.columns.length} aliases, names hidden</span> : <span className="flex -space-x-1.5" title={columns.map((c) => c.display || c.model).join(", ")}>{columns.map((c, i) => <Avatar key={i} look={c.avatar || lookOf(looks, c.model)} size={20} />)}</span>}
      {row.repeats > 1 ? <span className="num">{row.repeats}x</span> : null}
      {row.temperature == null ? null : <span className="num">Temperature {row.temperature}</span>}
      {row.order === "measured" && !row.columns.some((c) => c.speed?.median) ? <span>Measures speed</span> : null}
      {row.by.who === "agent" ? row.by.chat ? <Link to={`/chat/${row.by.chat}`} className="relative flex items-center gap-1 underline underline-offset-3 hover:text-fg"><IconMessageCircle aria-hidden="true" className="size-3.5" />By the web agent</Link> : <span>By the web agent</span> : null}
    </>
  )
}

/** How one ended, said so that a night's list can be read at a glance. */
function Ended({ row }: { row: Row }) {
  const { all, done, failed } = row.counts
  if (row.state === "stopped") return <Status tone="neutral">Stopped, {done} of {all} done</Status>
  return failed ? <Status tone="err">{failed === all ? "Failed" : `${failed} of ${all} failed`}</Status> : <Status tone="ok">Done</Status>
}

/** The median speed of each alias, of one that measured. */
function Medians({ row }: { row: Row }) {
  const looks = looksWith(modelLooks(useCompare((s) => s.models) ?? []), row.columns.map((c) => c.model))
  if (row.order !== "measured" || compare.hides(row.id) || !row.columns.some((c) => c.speed?.median)) return null
  return (
    <p className="num mt-1.5 flex flex-wrap items-center gap-x-3 gap-y-1 text-sm text-fg-2">
      {compare.orderOf(row.id, row.columns.length).map((i) => row.columns[i]).map((c, i) => <span key={i} className="flex items-center gap-1.5" title={`${c.display || c.model}${c.speed?.of ? `, median of ${c.speed.of}` : ""}`}><Avatar look={c.avatar || lookOf(looks, c.model)} size={16} /><span className="sr-only">{c.display || c.model}</span>{c.speed?.median ? rateSaid(c.speed.median) : "no speed"}</span>)}
    </p>
  )
}

/** One of the history. */
export function Line({ row, shown, onOpen, onRename, onDelete }: { row: Row; shown?: boolean; onOpen?(): void; onRename?(): void; onDelete?(): void }) {
  const Icon = KIND_ICON[row.kind], open = isOpen(row.state)
  return (
    <li className={cn("group relative -mx-2 flex items-start gap-2.5 rounded-md px-2 py-2.5 transition-colors", shown ? "bg-raised" : "hover:bg-hover")}>
      <Icon aria-hidden="true" className="mt-0.5 size-4 shrink-0 text-fg-3" />
      <div className="min-w-0 flex-1">
        <Link to={`/compare/${row.id}`} aria-current={shown || undefined} onClick={onOpen} className="line-clamp-2 font-medium [overflow-wrap:anywhere] after:absolute after:inset-0 after:content-['']">{row.title || row.prompt}</Link>
        <div className="mt-1.5 flex flex-wrap items-center gap-x-2.5 gap-y-1 text-sm text-fg-3">
          {open ? <Status tone={row.state === "running" ? "ember" : row.state === "paused" ? "warn" : "neutral"} live={row.state === "running"}>{row.state === "running" ? `${ended(row)} of ${row.counts.all} done` : row.state === "paused" ? "Paused" : `In the queue${row.place ? `, place ${row.place}` : ""}`}</Status> : <Ended row={row} />}
          <span className="num">{TIME.format((row.ended ?? row.at) * 1000)}</span>
          <Whom row={row} />
        </div>
        {row.checked && !open ? <p className="num mt-1 text-sm text-fg-2">{[tally({ once: row.checked.at_once, mended: row.checked.mended, partly: row.checked.partly, faulty: row.checked.faulty }), row.checked.retries ? `${row.checked.retries} ${row.checked.retries === 1 ? "retry" : "retries"} in all` : ""].filter(Boolean).join(", ")}</p> : null}
        {open || row.kind === "text" || compare.hides(row.id) ? null : <Thumbs run={row.id} />}
        <Medians row={row} />
        {row.error ? <p className="mt-1 line-clamp-2 text-sm text-pretty text-err">{compare.hides(row.id) ? "Why is said with the names." : row.error}</p> : null}
      </div>
      {onRename && onDelete ? <span className="relative shrink-0"><Menu trigger={<IconButton label={`More for ${row.title || row.prompt}`} size="sm"><IconDots /></IconButton>} items={[{ label: "Rename", icon: <IconPencil />, onSelect: onRename }, null, { label: "Delete", icon: <IconTrash />, danger: true, onSelect: onDelete }]} /></span> : null}
    </li>
  )
}

/** The one that runs with its progress, and those behind it in their order. */
export function QueueList({ onOpen }: { onOpen?(): void }) {
  const queue = useCompare((s) => s.queue)
  if (!queue) return null
  const { running, waiting, paused } = queue, n = waiting.length
  return (
    <div className="flex flex-col gap-2">
      <div className="flex min-h-8 items-center gap-2 text-sm text-fg-2">
        <span className="flex-1">{paused ? "Paused. Nothing goes on until you resume it." : running ? n ? `${n} ${n === 1 ? "waits" : "wait"}. One runs after the other, also when this page is closed.` : "Nothing waits behind it." : n ? "The next one begins when the engine is free." : "Empty."}</span>
        {running || n || paused ? <Button size="sm" onClick={() => tried(compare.queue(paused ? "resume" : "pause"))}>{paused ? <><IconPlayerPlayFilled />Resume queue</> : <><IconPlayerPauseFilled />Pause queue</>}</Button> : null}
      </div>
      {running ? (
        <div className="relative rounded-md border border-line-strong px-3 py-2.5 transition-colors hover:bg-hover">
          <div className="flex items-start gap-2">
            <Link to={`/compare/${running.id}`} onClick={onOpen} className="line-clamp-2 min-w-0 flex-1 font-medium [overflow-wrap:anywhere] after:absolute after:inset-0 after:content-['']">{running.title || running.prompt}</Link>
            <span className="relative -my-1 flex shrink-0">
              {n ? <IconButton label="Let the next one go first" size="sm" onClick={() => tried(compare.queue("skip"))}><IconPlayerTrackNextFilled /></IconButton> : null}
              <IconButton label="Stop it" size="sm" onClick={() => tried(compare.act(running.id, "stop"))}><IconPlayerStopFilled /></IconButton>
            </span>
          </div>
          <div className="mt-1.5 mb-2 flex flex-wrap items-center gap-x-2.5 gap-y-1 text-sm text-fg-3">
            <Status tone={running.state === "paused" ? "warn" : "ember"} live={running.state === "running"}>{running.state === "paused" ? running.why === "hand" ? "Paused" : "Paused while a request runs" : running.why === "engine" ? "The engine takes no requests now" : running.why === "busy" ? "Waits until the engine is free" : running.why === "limit" ? "Rests to keep to the limit" : "Runs"}</Status>
            <span className="num">{ended(running)} of {running.counts.all} done</span><Whom row={running} />
          </div>
          <Progress value={ended(running) / Math.max(1, running.counts.all)} label={`${ended(running)} of ${running.counts.all} answers done`} live={running.state === "running"} />
        </div>
      ) : null}
      {n ? (
        <Rows as="ol" className="flex flex-col gap-0.5">
          {waiting.map((r, i) => (
            <li key={r.id} className="group relative -mx-2 flex items-start gap-2.5 rounded-md px-2 py-2 transition-colors hover:bg-hover">
              <span className="num w-5 shrink-0 text-right text-fg-3">{i + 1}</span>
              <div className="min-w-0 flex-1">
                <Link to={`/compare/${r.id}`} onClick={onOpen} className="line-clamp-1 font-medium [overflow-wrap:anywhere] after:absolute after:inset-0 after:content-['']">{r.title || r.prompt}</Link>
                <div className="mt-1 flex flex-wrap items-center gap-x-2.5 gap-y-1 text-sm text-fg-3">{r.why === "model" ? <span>Waits for {r.waits_for ?? r.base ?? "its model"}</span> : null}<Whom row={r} /></div>
              </div>
              <span className="relative flex shrink-0">
                {n > 2 ? <IconButton label="To the front" size="sm" disabled={!i} onClick={() => tried(compare.move(r.id, "first"))}><IconArrowBarToUp /></IconButton> : null}
                {n > 1 ? <><IconButton label="Up" size="sm" disabled={!i} onClick={() => tried(compare.move(r.id, "up"))}><IconArrowUp /></IconButton><IconButton label="Down" size="sm" disabled={i === n - 1} onClick={() => tried(compare.move(r.id, "down"))}><IconArrowDown /></IconButton></> : null}
                <IconButton label="Take out" size="sm" onClick={() => tried(compare.act(r.id, "stop"))}><IconX /></IconButton>
              </span>
            </li>
          ))}
        </Rows>
      ) : null}
    </div>
  )
}

/** The sheet begins here, and not in its first field: that is the limit, which an arrow key would change. */
const begins = (el: HTMLElement | null) => el?.setAttribute("autofocus", "")
/** The queue, the setting for all and the whole history, beside the page. */
export function Lists({ open, onClose, shown }: { /** Where it opens. */ open: "top" | "setting" | null; onClose(): void; shown: string }) {
  const queue = useCompare((s) => s.queue), busy = !!queue && (!!queue.running || !!queue.waiting.length || queue.paused), set = !!queue?.setting
  return (
    <Sheet open={!!open} onOpenChange={(o) => { if (!o) onClose() }} title="Queue and history" description="Kept on the server, the same on every device.">
      <div tabIndex={-1} ref={open === "top" ? begins : undefined} className="flex flex-col gap-6 outline-none">
        {busy ? <section aria-label="Queue"><h3 className="mb-1 font-semibold">Queue</h3><QueueList onOpen={onClose} /></section> : null}
        {set ? <section aria-label="All comparisons" tabIndex={-1} ref={open === "setting" ? begins : undefined} className="outline-none"><h3 className="mb-2 font-semibold">All comparisons</h3><AllComparisons /></section> : null}
        <section aria-label="History">{busy || set ? <h3 className="mb-2 font-semibold">History</h3> : null}<History shown={shown} onOpen={onClose} /></section>
      </div>
    </Sheet>
  )
}

function History({ shown, onOpen }: { shown: string; onOpen(): void }) {
  const all = useCompare((s) => s.rows), more = useCompare((s) => s.more), fault = useCompare((s) => s.noRows), kept = useCompare((s) => s.find), now = useNow(), [find, setFind] = useState(kept), [names, setNames] = useState<Row | null>(null), [drops, setDrops] = useState<Row | null>(null)
  useEffect(() => {
    const t = setTimeout(() => { void compare.find(find) }, find === compare.get().find ? 0 : 250)
    return () => clearTimeout(t)
  }, [find])
  // what runs or waits stands in the queue over it; a search looks through everything
  const rows = all?.filter((r) => kept.trim() || !isOpen(r.state)), days = new Map<string, Row[]>()
  for (const r of rows ?? []) { const day = dayOf(r.ended ?? r.at, now); days.set(day, [...(days.get(day) ?? []), r]) }
  return (
    <div className="flex flex-col gap-3">
      {all?.length || kept || find ? <SearchInput label="Search title and prompt" value={find} onChange={(e) => setFind(e.target.value)} /> : null}
      {fault ? <ErrorNote action={<Button size="sm" onClick={() => void compare.rows()}>Ask again</Button>}>The history did not come. {fault}</ErrorNote> : null}
      {!rows ? fault ? null : <div className="grid gap-2">{[1, 2, 3].map((k) => <Skeleton key={k} className="h-14" />)}</div>
        : !rows.length ? kept.trim() ? <Empty title="Nothing found">No title and no prompt has these words.</Empty> : fault ? null : <Empty title="No comparisons yet">What you compare is kept here, with all its answers.</Empty>
        : [...days].map(([day, list]) => (
          <section key={day} aria-label={day}>
            <h4 className="flex items-baseline gap-2 text-sm font-medium text-fg-2">{day}<Tally rows={list} /></h4>
            <ul className="mt-0.5 flex flex-col gap-0.5">{list.map((r) => <Line key={r.id} row={r} shown={r.id === shown} onOpen={onOpen} onRename={() => setNames(r)} onDelete={() => setDrops(r)} />)}</ul>
          </section>
        ))}
      {more ? <Button className="self-start" onClick={() => void compare.rows(true)}>Older ones</Button> : null}
      {names ? <Rename key={names.id} row={names} onClose={() => setNames(null)} /> : null}
      {drops ? <Confirm open onOpenChange={(o) => { if (!o) setDrops(null) }} title="Delete this comparison?" description={`“${drops.title || drops.prompt}” and its ${drops.counts.all} answers are deleted from the server${isOpen(drops.state) ? ", and it is stopped" : ""}.`} action="Delete comparison" onConfirm={() => compare.remove(drops.id)} /> : null}
    </div>
  )
}
/** How a day went. */
function Tally({ rows }: { rows: Row[] }) {
  const over = rows.filter((r) => !isOpen(r.state)), bad = over.filter((r) => r.counts.failed).length
  return over.length > 1 ? <span className="num font-normal text-fg-3">{over.length} finished{bad ? <span className="text-err">, {bad} with a failure</span> : null}</span> : null
}

function Rename({ row, onClose }: { row: Row; onClose(): void }) {
  const [title, setTitle] = useState(row.title), [fault, setFault] = useState(""), [busy, setBusy] = useState(false)
  const save = async (e: FormEvent) => {
    e.preventDefault()
    if (!title.trim()) return
    setBusy(true)
    try { await compare.rename(row.id, title.trim()); onClose() } catch (x) { setFault(words(x)); setBusy(false) }
  }
  return (
    <Modal open onOpenChange={(o) => { if (!o) onClose() }} title="Rename">
      <form onSubmit={(e) => void save(e)} className="grid gap-4">
        <Field label="Title" error={fault}>{(c) => <Input {...c} autoFocus value={title} maxLength={200} onChange={(e) => setTitle(e.target.value)} />}</Field>
        <div className="flex justify-end gap-2"><Button type="button" variant="ghost" onClick={onClose}>Cancel</Button><Button type="submit" variant="primary" disabled={busy || !title.trim()}>Save</Button></div>
      </form>
    </Modal>
  )
}
