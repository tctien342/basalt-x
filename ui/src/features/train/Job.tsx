/** One job: how the run goes, what it learned from, and its versions. A job not started yet, or one being set up for another run (`?step=`), shows the setup instead. */
import { useEffect, useState } from "react"
import { Link, useNavigate, useSearchParams } from "react-router"
import { IconArrowLeft, IconPlayerPause, IconPlayerPlay, IconPlayerStop, IconRefresh, IconSchool } from "@tabler/icons-react"

import { api } from "@/api/client"
import { OrTheList } from "@/app/last"
import { Page } from "@/app/page"
import { Button } from "@/components/ui/button"
import { TimeChart } from "@/components/ui/chart"
import { Legend, Meter } from "@/components/ui/meter"
import { Confirm } from "@/components/ui/overlay"
import { Empty, ErrorNote, Panel, Skeleton } from "@/components/ui/panel"
import { errorText, isMissing } from "@/features/models/domain"
import { gib, int, tokens } from "@/lib/format"
import { usePoll } from "@/lib/usePoll"
import { DataSummary, JobState, Rows, useAct, useJob, useOverview } from "./bits"
import { canSetUp, cardsText, curve, fromText, hasRun, isList, isSetup, leftText, loss, partsText, roundText, speedText, stepsMade, timeLeft, VERB_WORDS, verbsOf, wayOf, answersText, listText, type Defaults, type JobDetail, type Verb } from "./domain"
import { ListRun, NOTHING_DELETED } from "./ExpertList"
import { Unready } from "./List"
import { Way } from "@/features/script"
import { AdvisorButton } from "./Advisor"
import { BlocksWaiting } from "./Blocks"
import { Setup } from "./Setup"
import { Versions } from "./Versions"

const ICONS: Partial<Record<Verb, typeof IconPlayerPlay>> = { start: IconPlayerPlay, resume: IconPlayerPlay, pause: IconPlayerPause, stop: IconPlayerStop }

export function TrainingRoute({ name }: { name: string }) {
  const overview = useOverview()
  if (!overview.data?.available) return <Page title="Training"><Back /><Unready feed={overview} /></Page>
  if (name === "new") return <Page title="New training"><Back /><Setup job={null} refresh={overview.refresh} /></Page>
  return <JobPage key={name} id={name} />
}

const Back = ({ job }: { job?: JobDetail }) => (
  <Link to={job ? `/models/training/${encodeURIComponent(job.id)}` : "/models/training"} className="mb-3 inline-flex h-8 items-center gap-1.5 rounded-sm text-sm text-fg-2 hover:text-fg"><IconArrowLeft aria-hidden="true" className="size-4" />{job ? "Back to the job" : "All training"}</Link>
)

function JobPage({ id }: { id: string }) {
  const feed = useJob(id), job = feed.data
  // The setup is left when the run is on its way, else the finished job would open there.
  const [search, setSearch] = useSearchParams(), asked = search.has("step"), over = asked && !!job && !canSetUp(job.state)
  useEffect(() => { if (over) setSearch({}, { replace: true }) }, [over, setSearch])

  if (!job) {
    return (
      <Page title="Training">
        <Back />
        {isMissing(feed.error) ? <Panel><Empty icon={<IconSchool />} title="There is no such job"><OrTheList />It may have been deleted.</Empty></Panel>
          : feed.error ? <ErrorNote action={<Button size="sm" onClick={feed.refresh}>Try again</Button>}>Could not load the job: {errorText(feed.error)}</ErrorNote>
            : <div className="grid gap-4" aria-busy="true"><Skeleton className="h-28" /><Skeleton className="h-72" /></div>}
      </Page>
    )
  }
  if (isSetup(job) || (asked && !job.pack && canSetUp(job.state))) return <SetupPage job={job} refresh={feed.refresh} />
  const ended = ["done", "stopped", "failed"].includes(job.state) && job.versions.length > 0
  const run = <div key="run" id="run" tabIndex={-1} className="scroll-mt-4 outline-none empty:hidden">{isList(job) ? <ListRun job={job} /> : <Run job={job} />}</div>
  const versions = <div key="versions" id="versions" tabIndex={-1} className="scroll-mt-4 outline-none empty:hidden"><Versions job={job} refresh={feed.refresh} /></div>
  return (
    <Page title={job.name} note={<JobState state={job.state} mode={job.mode} kind={job.kind} />} actions={<Actions job={job} refresh={feed.refresh} />}>
      <Back />
      {feed.stale ? <div className="mb-3"><ErrorNote action={<Button size="sm" onClick={feed.refresh}>Try now</Button>}>Cannot reach the engine, so this is the last reading. {errorText(feed.error)}</ErrorNote></div> : null}
      {job.pack ? null : <BlocksWaiting job={job} refresh={feed.refresh} open />}
      {job.pack ? null : <Way label="From the data to its use" stages={wayOf(job, canSetUp(job.state) ? (step) => setSearch({ step }) : undefined)} />}
      <div className="grid gap-4 xl:grid-cols-[minmax(0,1fr)_minmax(20rem,26rem)]">
        <div className="flex min-w-0 flex-col gap-4">
          {/* what is due stands first: the run while it goes, then what came of it */}
          {ended ? [versions, run] : [run, versions]}
        </div>
        <div className="flex min-w-0 flex-col gap-4">
          <About job={job} />
          <Log job={job} />
        </div>
      </div>
    </Page>
  )
}

function SetupPage({ job, refresh }: { job: JobDetail; refresh(): void }) {
  const { act, busy } = useAct(refresh), [dropping, setDropping] = useState(false), first = isSetup(job)
  return (
    <Page title={job.name} note={<JobState state={job.state} mode={job.mode} />} actions={<>
      {first ? <Button variant="ghost" disabled={busy} onClick={() => setDropping(true)}>Delete job</Button> : null}
      {isList(job) ? null : <AdvisorButton of="job" id={job.id} name={job.name} apply={canSetUp(job.state) ? takeOver(job, refresh) : undefined} />}
    </>}>
      <Back job={first ? undefined : job} />
      <div className="mx-auto w-full max-w-220"><BlocksWaiting job={job} refresh={refresh} /></div>
      <Setup job={job} refresh={refresh} />
      {dropping ? <DeleteJob job={job} onClose={() => setDropping(false)} act={act} /> : null}
    </Page>
  )
}

function DeleteJob({ job, onClose, act }: { job: JobDetail; onClose(): void; act(job: JobDetail, verb: Verb): Promise<boolean> }) {
  return (
    <Confirm open onOpenChange={(o) => { if (!o) onClose() }} title={`Delete ${job.name}?`} action="Delete job"
      description={`Its data, checkpoints and versions are removed.${job.adapter ? ` The adapter ${job.adapter} stays in the library.` : ""}${job.list ? " Its list is in use: remove the list first." : ""}`}
      onConfirm={async () => { await act(job, "delete") }} />
  )
}

const takeOver = (job: JobDetail, refresh: () => void) => async (config: Record<string, unknown>) => { await api.train.act(job.id, "edit", { config }); refresh() }

/** A pack is trained again from its source, so a copy of its job is of no use. */
const packVerbs = (job: JobDetail): Verb[] => [...(job.state === "ready" ? ["start" as const, "queue" as const] : []), ...verbsOf(job.state, job.mode).filter((v) => v !== "duplicate")]

/** The answers that an expert list needs are written at night only, so it cannot start at once before they are there. */
const listVerbs = (job: JobDetail): Verb[] => verbsOf(job.state, job.mode).filter((v) => v !== "start" || !job.data?.answers?.left)

function Actions({ job, refresh }: { job: JobDetail; refresh(): void }) {
  const list = isList(job)
  const { act, busy } = useAct(refresh), [asking, setAsking] = useState<"stop" | "delete" | null>(null), navigate = useNavigate()
  return (
    <>
      {list ? null : <AdvisorButton of="job" id={job.id} name={job.name} apply={!job.pack && canSetUp(job.state) ? takeOver(job, refresh) : undefined} />}
      {!job.pack && canSetUp(job.state) && job.state !== "preparing" ? <Button variant="primary" onClick={() => void navigate("?step=settings&from=base")}><IconRefresh />{list ? "Measure again" : "Train again"}</Button> : null}
      {(job.pack ? packVerbs(job) : list ? listVerbs(job) : verbsOf(job.state, job.mode)).map((verb, i) => {
        const Icon = ICONS[verb]
        return (
          <Button key={verb} variant={i === 0 && verb !== "duplicate" ? "primary" : verb === "delete" ? "ghost" : "secondary"} disabled={busy}
            onClick={() => (verb === "stop" || verb === "delete" ? setAsking(verb) : void act(job, verb))}>
            {Icon ? <Icon /> : null}{VERB_WORDS[verb]}
          </Button>
        )
      })}
      {asking === "stop" ? <Confirm open onOpenChange={(o) => { if (!o) setAsking(null) }} title={`Stop ${job.name}?`} action={list ? "Stop the run" : "Stop training"}
        description={list ? "It ends here without a list. The answers that the model has written are kept for the next run." : job.pack ? "It ends here. The pack as it is now is kept, and you can put it into the library from here." : "It ends here. The best version so far is kept, and another run can go on from it."}
        onConfirm={async () => { await act(job, "stop") }} /> : null}
      {asking === "delete" ? <DeleteJob job={job} onClose={() => setAsking(null)} act={act} /> : null}
    </>
  )
}

function Run({ job }: { job: JobDetail }) {
  const s = job.trainer ?? {}, p = { ...job.progress, ...Object.fromEntries(Object.entries(s).filter(([, v]) => v != null)) } as NonNullable<JobDetail["trainer"]>
  const overview = useOverview()
  const lines = curve(job.metrics), total = p.total ?? p.total_steps
  // The trainer's reason is of its last run: it says nothing about a job that is to go on.
  const ended = job.state === "done" || job.state === "stopped" || job.state === "failed"
  const why = job.why || (ended ? p.reason : null) || (overview.data?.runner.job === job.id ? overview.data.runner.why : null)
  const step = p.step ?? 0, moving = job.state === "running" || job.state === "evaluating"
  const readings: [string, string, string?][] = job.pack ? [
    ["Facts memorised", p.names ? `${int(p.names.learnt)} of ${int(p.names.all)}` : "–"],
    ["Speed", moving ? speedText(p) : "–", moving && p.tok_s ? cardsText(p) : undefined],
    ["Time left", moving && p.eta_s != null ? leftText(job, p.eta_s) : "–", moving && p.eta_s == null ? "known after the first batch" : "it ends once all are memorised"],
  ] : [
    ["Loss", loss(p.loss ?? [...lines.train].reverse().find((v) => v != null))],
    ["Eval loss", loss(p.eval_loss ?? [...lines.eval].reverse().find((v) => v != null)), p.best ? `best ${loss(p.best.eval_loss)} at step ${int(p.best.step)}` : undefined],
    ["Speed", moving && p.tok_s ? `${tokens(p.tok_s)} tok/s` : "–"],
    ["Time left", moving ? timeLeft(p.eta_s) : "–"],
  ]
  const memory = [p.vram_mib?.length ? `cards ${p.vram_mib.map((m) => `${gib(m * 1024 ** 2)} GiB`).join(" and ")}` : "", p.ram_mib ? `${gib(p.ram_mib * 1024 ** 2)} GiB of RAM` : ""].filter(Boolean).join(", ")
  const said = why ? <p role="status" className={job.state === "failed" ? "mb-3 rounded-md bg-err/10 px-3 py-2 text-sm text-err [overflow-wrap:anywhere]" : "mb-3 text-sm text-fg-2 [overflow-wrap:anywhere]"}>{why}</p> : null
  if (!hasRun(job)) return said          // only why it waits, or why it did not start
  return (
    <Panel title="Run" note={p.epoch ? `Pass ${Math.floor(p.epoch * 10) / 10} of the data` : undefined}>
      {said}
      {total ? (
        <div className="mb-3">
          <Meter total={total} label={job.pack ? roundText(p, total) : `Step ${int(step)} of ${int(total)}`} parts={[{ label: "Done", value: stepsMade(p), className: job.state === "failed" ? "bg-err" : job.state === "paused" ? "bg-warn" : "bg-ok" }]} />
          <p className="num mt-1 text-sm text-fg-2">{job.pack ? roundText(p, total) : `Step ${int(step)} of ${int(total)}`}</p>
        </div>
      ) : null}
      <dl className="grid grid-cols-2 gap-x-4 gap-y-3 sm:grid-cols-4">
        {readings.map(([label, value, note]) => (
          <div key={label}>
            <dt className="text-sm text-fg-3">{label}</dt>
            <dd className="num text-xl font-medium">{value}</dd>
            {note ? <dd className="num text-sm text-fg-3">{note}</dd> : null}
          </div>
        ))}
      </dl>
      {memory && moving ? <p className="num mt-2 text-sm text-fg-3">Holds {memory}</p> : null}
      {lines.steps.length > 1 ? (
        <div className="mt-4">
          <TimeChart label="Loss by training step, on the examples it learns from and on those held back" height={200} area={false} format={(v) => v.toFixed(v < 10 ? 2 : 0)}
            xLabel={(i) => `step ${int(lines.steps[Math.min(i, lines.steps.length - 1)])}`}
            series={[
              { label: "Loss", values: lines.train, color: "var(--fg-3)", faint: true, connect: true },
              ...(lines.eval.some((v) => v != null) ? [{ label: "Eval loss", values: lines.eval, color: "var(--fg)", connect: true }] : []),
            ]} />
          <div className="mt-1"><Legend items={[{ label: "Loss, on what it learns from", className: "bg-fg-3" }, { label: "Eval loss, on what is held back", className: "bg-fg" }]} /></div>
        </div>
      ) : <p className="mt-4 text-sm text-fg-3">The loss chart appears with the first steps.</p>}
    </Panel>
  )
}

function About({ job }: { job: JobDetail }) {
  const cfg = job.config, data = job.data
  const defaults = usePoll("train-defaults", async () => (await api.train.defaults()) as Defaults, { intervalMs: 600_000, active: isList(job) })
  const settings: [string, string | number | undefined][] = isList(job) ? [["Chosen", listText(job.config as unknown as Record<string, unknown>, defaults.data?.list_settings)], ["Answers", answersText(data?.answers)]] : [
    ["Rank", cfg?.rank], ["Alpha", cfg?.alpha], ["Learning rate", cfg?.lr], ["Passes over the data", cfg?.epochs], ["Step limit", cfg?.max_steps],
    ["Longest example", cfg?.max_len ? `${int(cfg.max_len)} tokens` : undefined], ["Batch", cfg?.batch_tokens ? `${int(cfg.batch_tokens)} tokens` : undefined], ["Trains", partsText(job.plan?.parts)], ["Started from", cfg?.init_from ?? "the base model"],
  ]
  return (
    <Panel title="Goal" actions={job.adapter ? <Link to="/models/adapters" className="rounded-sm text-sm text-fg-2 underline underline-offset-3 hover:text-fg">Adapter {job.adapter}</Link> : null}>
      <p className="text-sm whitespace-pre-wrap [overflow-wrap:anywhere]">{job.about}</p>
      {isList(job) ? <p className="mt-2 text-sm text-pretty text-fg-3">{NOTHING_DELETED}</p> : null}
      {data?.rows ? (
        <details className="mt-3 border-t border-line pt-1">
          <summary className="min-h-9 content-center font-medium text-fg-2">Data, {int(data.rows)} rows{fromText(data)}</summary>
          <DataSummary data={data} />
          {data.preview?.length ? <div className="mt-3"><Rows label="Prepared rows" rows={data.preview.slice(0, 10)} /></div> : null}
        </details>
      ) : null}
      {job.pack ? <p className="mt-2 text-sm text-pretty text-fg-3">Trained on the learning text of <Link to={`/knowledge/${encodeURIComponent(job.data?.of ?? "")}`} className="text-fg-2 underline underline-offset-3 hover:text-fg">its source</Link>, with the trainer's own settings. Train it again from there.</p> : <details className="border-t border-line pt-1">
        <summary className="min-h-9 content-center font-medium text-fg-2">Settings</summary>
        <dl className="num divide-y divide-line text-sm">
          {settings.filter(([, v]) => v !== undefined && v !== "").map(([label, v]) => <div key={label} className="flex justify-between gap-4 py-1"><dt className="text-fg-3">{label}</dt><dd className="text-right">{v}</dd></div>)}
        </dl>
      </details>}
    </Panel>
  )
}

function Log({ job }: { job: JobDetail }) {
  const text = (Array.isArray(job.log_tail) ? job.log_tail.join("\n") : job.log_tail ?? "").trimEnd()
  return (
    <Panel title="Log" note="The newest lines">
      {text ? <pre tabIndex={0} aria-label="Training log" className="flex max-h-72 flex-col-reverse overflow-auto font-mono text-xs leading-relaxed whitespace-pre-wrap text-fg-2 [overflow-wrap:anywhere]"><code>{text}</code></pre>
        : <p className="text-sm text-fg-3">Nothing written yet.</p>}
    </Panel>
  )
}
