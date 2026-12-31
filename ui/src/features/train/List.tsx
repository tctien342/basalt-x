/** The jobs and the night queue: the Training view of the Models page. */
import { useState, type ReactNode } from "react"
import { Link, useNavigate } from "react-router"
import { IconArrowDown, IconArrowUp, IconPlus, IconSchool, IconX } from "@tabler/icons-react"
import { cn } from "cn"

import { api } from "@/api/client"
import { Badge, Status } from "@/components/ui/badge"
import { Button, IconButton } from "@/components/ui/button"
import { Field, Input, Switch } from "@/components/ui/fields"
import { ListSearch, NothingFound, useFind } from "@/components/ui/find"
import { Meter } from "@/components/ui/meter"
import { Modal } from "@/components/ui/overlay"
import { Empty, ErrorNote, Panel, Skeleton } from "@/components/ui/panel"
import { toast } from "@/components/ui/toast"
import { errorText, isMissing } from "@/features/models/domain"
import { ago, int } from "@/lib/format"
import type { UsePollResult } from "@/lib/usePoll"
import { useNow } from "@/lib/useNow"
import { SmallWay } from "@/features/script"
import { Prepares } from "./Beside"
import { JobState, useAct, useOverview } from "./bits"
import { fieldErrors, fromOwn, isActive, isList, leftText, listProgress, loss, roundText, shortWay, speedText, stateWord, stepsMade, toOwn, when, type NightWindow, type Overview, type Summary } from "./domain"

export function NewTraining() {
  const { data } = useOverview(), navigate = useNavigate()
  return <Button variant="primary" disabled={!data?.available} onClick={() => void navigate("/models/training/new")}><IconPlus />New training</Button>
}

/** Before a first reading, on an older server, or with training switched off. */
export function Unready({ feed }: { feed: UsePollResult<Overview> }) {
  if (isMissing(feed.error)) return <Panel><Empty icon={<IconSchool />} title="This server cannot train adapters yet">A newer engine server shows its training jobs here. Adapters from Hugging Face can be added under Adapters.</Empty></Panel>
  if (feed.data && !feed.data.available) return <Panel><Empty icon={<IconSchool />} title="Training is not set up">{feed.data.reason ?? "The server configuration names no training folder."}</Empty></Panel>
  if (feed.error) return <ErrorNote action={<Button size="sm" onClick={feed.refresh}>Try again</Button>}>Could not load the training jobs: {errorText(feed.error)}</ErrorNote>
  return <div className="grid gap-4" aria-busy="true"><Skeleton className="h-9 max-w-96" /><Skeleton className="h-72" /></div>
}

export function TrainingList() {
  const feed = useOverview(), { data } = feed
  if (!data?.available) return <Unready feed={feed} />
  return (
    <div className="flex flex-col gap-3">
      {feed.stale ? <ErrorNote action={<Button size="sm" onClick={feed.refresh}>Try now</Button>}>Cannot reach the engine, so this is the last reading. {errorText(feed.error)}</ErrorNote> : null}
      <div className="grid gap-4 xl:grid-cols-[minmax(0,1fr)_minmax(20rem,24rem)]">
        <Jobs jobs={data.jobs} />
        <Queue data={data} refresh={feed.refresh} />
      </div>
    </div>
  )
}

function Jobs({ jobs }: { jobs: Summary[] }) {
  const navigate = useNavigate(), find = useFind("trainings"), found = jobs.filter((j) => find.hit([j.name, j.id, j.about, j.adapter, j.list?.id, j.data?.source, j.kind === "experts" ? "expert list" : j.pack ? "knowledge pack" : "lora adapter", stateWord(j.state, j.mode, j.kind).word]))
  if (!jobs.length) {
    return (
      <Panel className="self-start">
        <Empty icon={<IconSchool />} title="No training yet" action={<Button onClick={() => void navigate("/models/training/new")}>New training</Button>}>
          A training job teaches the model something from examples and makes an adapter, or measures which experts your texts need and makes a list. An alias can use either.
        </Empty>
      </Panel>
    )
  }
  return (
    <div className="flex min-w-0 flex-col gap-3">
      <ListSearch find={find} label="Search training jobs" shown={found.length} of={jobs.length} />
      <Panel bodyClassName="p-0 pt-0">
        {found.length ? <ul aria-label="Training jobs" className="divide-y divide-line">{found.map((j) => <Job key={j.id} job={j} />)}</ul>
          : <NothingFound find={find} what="training job">Names, descriptions, data and states are searched.</NothingFound>}
      </Panel>
    </div>
  )
}

function Job({ job }: { job: Summary }) {
  const navigate = useNavigate(), now = useNow(), to = `/models/training/${encodeURIComponent(job.id)}`
  const p = job.progress, running = isActive(job.state) || job.state === "paused", updated = when(job.updated), list = isList(job), at = list ? listProgress(job) : null
  return (
    <li onClick={(e) => { if (!(e.target as Element).closest("a, button") && !getSelection()?.toString()) void navigate(to) }}
      className="grid cursor-pointer gap-x-6 gap-y-2 px-4 py-3 hover:bg-hover md:grid-cols-[minmax(0,1fr)_minmax(14rem,20rem)]">
      <div className="min-w-0">
        <p className="flex flex-wrap items-baseline gap-x-3">
          <Link to={to} className="min-w-0 rounded-sm font-medium [overflow-wrap:anywhere]">{job.name}</Link>
          <JobState state={job.state} mode={job.mode} kind={job.kind} className="text-sm" />
          {list ? <Badge>Expert list</Badge> : null}
        </p>
        {job.about ? <p className="line-clamp-2 text-sm text-fg-2" title={job.about}>{job.about}</p> : null}
        {job.data && !job.pack ? <div className="my-1"><SmallWay stages={shortWay(job)} /></div> : null}
        <p className="num text-sm text-fg-3">
          {[job.versions ? `${job.versions} ${job.versions === 1 ? "version" : "versions"}` : "no version yet", updated ? `changed ${ago(updated, now)}` : ""].filter(Boolean).join(", ")}
          {job.adapter ? <>, adapter <Link to="/models/adapters" className="rounded-sm text-fg-2 underline underline-offset-3 hover:text-fg">{job.adapter}</Link></> : null}
          {job.list ? <>, used as the expert mode <span className="font-mono">{job.list.id}</span></> : null}
        </p>
      </div>
      <div className="min-w-0 self-center text-sm">
        {running && p?.total ? (
          <>
            <Meter total={p.total} label={job.pack ? roundText(p) : `Step ${int(p.step ?? 0)} of ${int(p.total)}`} parts={[{ label: "Done", value: stepsMade(p), className: job.state === "paused" ? "bg-warn" : "bg-ok" }]} />
            <p className="num mt-1 flex flex-wrap gap-x-3 text-fg-2">
              {p.names ? <span>{int(p.names.learnt)} of {int(p.names.all)} facts memorised</span> : <span>Step {int(p.step ?? 0)} of {int(p.total)}</span>}
              {p.eval_loss != null ? <span>Eval loss {loss(p.eval_loss)}</span> : null}
              {job.state === "running" && p.tok_s ? <span>{speedText(p)}</span> : null}
              {p.eta_s != null && job.state === "running" ? <span className="text-fg-3">{leftText(job, p.eta_s)} left</span> : null}
            </p>
          </>
        ) : running && at ? (
          <>
            <Meter total={at.all} label={at.text} parts={[{ label: "Done", value: at.done, className: job.state === "paused" ? "bg-warn" : "bg-ok" }]} />
            <p className="num mt-1 text-fg-2">{at.text}</p>
          </>
        ) : p?.eval_loss != null ? <p className="num text-fg-2">Eval loss {loss(p.eval_loss)}</p> : null}
        {job.why ? <p className={cn("[overflow-wrap:anywhere]", job.state === "failed" ? "text-err" : "text-fg-3")}>{job.why}</p> : null}
      </div>
    </li>
  )
}

function Queue({ data, refresh }: { data: Overview; refresh(): void }) {
  const [editing, setEditing] = useState(false), { act, busy } = useAct(refresh), [sending, setSending] = useState(false)
  const { window: night, queue, runner } = data
  const jobs = queue.map((id) => data.jobs.find((j) => j.id === id)).filter((j): j is Summary => !!j)
  const send = async (body: Record<string, unknown>) => {
    setSending(true)
    try { await api.train.queue(body); refresh() } catch (e) { toast(`Could not change the queue: ${errorText(e)}`, { tone: "err" }) } finally { setSending(false) }
  }
  const move = (i: number, by: number) => {
    const order = [...queue]
    const [id] = order.splice(i, 1)
    order.splice(i + by, 0, id)
    void send({ order })
  }
  let waits: ReactNode = runner.why
  const now = data.jobs.find((j) => j.id === runner.job)
  if (runner.state === "training") waits = `${now && isList(now) ? "Working on" : "Training"} ${now?.name ?? runner.job ?? ""} now.`
  return (
    <Panel title="Night queue" className="self-start" actions={
      <>
        <span aria-hidden="true" className="text-sm text-fg-2">{night.enabled ? "On" : "Off"}</span>
        <Switch label="Night queue" checked={night.enabled} disabled={sending} onCheckedChange={(enabled) => void send({ window: { enabled } })} />
      </>
    }>
      <div className="flex flex-wrap items-center gap-x-3">
        <p className="num min-w-0 flex-1 text-sm text-fg-2">
          {toOwn(night.start, night.tz)} to {toOwn(night.end, night.tz)} your time, once the engine has been idle for {night.idle_min} min
        </p>
        <Button size="sm" variant="ghost" onClick={() => setEditing(true)}>Change hours</Button>
      </div>
      <p role="status" className="mt-1 text-sm">
        <Status tone={runner.state === "training" ? "ok" : runner.state === "waiting" ? "warn" : "neutral"} live={runner.state === "training"} className="whitespace-normal">
          {waits || (night.enabled ? "Nothing is waiting." : "The queue is off: queued jobs do not start by themselves.")}
        </Status>
      </p>
      {jobs.length ? (
        <ol aria-label="Queued jobs, in the order they start" className="mt-3 divide-y divide-line border-t border-line">
          {jobs.map((j, i) => (
            <li key={j.id} className="flex items-center gap-2 py-1.5">
              <span aria-hidden="true" className="num w-4 text-sm text-fg-3">{i + 1}</span>
              <Link to={`/models/training/${encodeURIComponent(j.id)}`} className="min-w-0 flex-1 truncate rounded-sm" title={j.name}>{j.name}</Link>
              <IconButton label={`Start ${j.name} earlier`} size="sm" disabled={sending || i === 0} onClick={() => move(queue.indexOf(j.id), -1)}><IconArrowUp /></IconButton>
              <IconButton label={`Start ${j.name} later`} size="sm" disabled={sending || i === jobs.length - 1} onClick={() => move(queue.indexOf(j.id), 1)}><IconArrowDown /></IconButton>
              <IconButton label={`Remove ${j.name} from the queue`} size="sm" disabled={busy} onClick={() => void act(j, "unqueue")}><IconX /></IconButton>
            </li>
          ))}
        </ol>
      ) : <p className="mt-3 border-t border-line pt-3 text-sm text-fg-3">No job is queued. A job's page has “Queue for tonight”.</p>}
      {jobs.length > 1 && jobs.some((j) => j.pack) ? <p className="mt-2 text-sm text-fg-3">Knowledge packs are short and go before adapters, unless you move them.</p> : null}
      <Prepares />
      {editing ? <Hours night={night} onClose={() => setEditing(false)} onSaved={refresh} /> : null}
    </Panel>
  )
}

function Hours({ night, onClose, onSaved }: { night: NightWindow; onClose(): void; onSaved(): void }) {
  const [start, setStart] = useState(toOwn(night.start, night.tz)), [end, setEnd] = useState(toOwn(night.end, night.tz)), [idle, setIdle] = useState(String(night.idle_min))
  const [busy, setBusy] = useState(false), [error, setError] = useState(""), [refused, setRefused] = useState<Record<string, string>>({})
  const minutes = Number(idle), ok = !!start && !!end && start !== end && Number.isInteger(minutes) && minutes >= 1
  const save = async () => {
    setBusy(true); setError(""); setRefused({})
    try {
      await api.train.queue({ window: { start: fromOwn(start, night.tz), end: fromOwn(end, night.tz), idle_min: minutes } })
      toast("Saved the night hours")
      onSaved(); onClose()
    } catch (e) {
      setRefused(fieldErrors(e)); setError(errorText(e))
    } finally {
      setBusy(false)
    }
  }
  return (
    <Modal open onOpenChange={(o) => { if (!o && !busy) onClose() }} title="Night hours" description={`In your own time. A job still running at the end of the window pauses and goes on the next night.`}
      footer={<><Button onClick={onClose} disabled={busy}>Cancel</Button><Button variant="primary" disabled={busy || !ok} onClick={() => void save()}>Save hours</Button></>}>
      <div className="grid grid-cols-2 gap-3">
        <Field label="From" error={refused.start}>{(c) => <Input {...c} type="time" className="num" value={start} onChange={(e) => setStart(e.target.value)} />}</Field>
        <Field label="To" error={refused.end}>{(c) => <Input {...c} type="time" className="num" value={end} onChange={(e) => setEnd(e.target.value)} />}</Field>
        <Field label="Idle minutes before it starts" error={refused.idle_min} className="col-span-2">{(c) => <Input {...c} inputMode="numeric" className="num w-24" value={idle} onChange={(e) => setIdle(e.target.value)} />}</Field>
      </div>
      {error ? <p role="alert" className="mt-2 text-sm text-err">{error}</p> : null}
    </Modal>
  )
}
