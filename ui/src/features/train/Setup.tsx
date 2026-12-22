/** A new training in five steps: goal, data, test set, settings, review. The job is kept on the server from step one. */
import { useState, type FormEvent, type ReactNode } from "react"
import { useNavigate, useSearchParams } from "react-router"
import { IconChevronRight } from "@tabler/icons-react"
import { cn } from "cn"

import { api } from "@/api/client"
import { Button } from "@/components/ui/button"
import { Field, Input, Textarea } from "@/components/ui/fields"
import { ErrorNote, Panel, Skeleton } from "@/components/ui/panel"
import { toast } from "@/components/ui/toast"
import { errorText } from "@/features/models/domain"
import { int, tokens } from "@/lib/format"
import { usePoll } from "@/lib/usePoll"
import { JobState, useAct, useOverview } from "./bits"
import { DataStep } from "./DataStep"
import {
  estimateSeconds, fieldErrors, FIELDS, numberOf, promptText, stepsOf, timeLeft, typedConfig,
  type Defaults, type JobDetail, type NumberKey, type TrainConfig, type Typed,
} from "./domain"
import { TestStep } from "./TestStep"
import { useUnsaved } from "./unsaved"

const STEPS = [["goal", "Goal"], ["data", "Data"], ["test", "Test set"], ["settings", "Settings"], ["review", "Review"]] as const
export type Step = (typeof STEPS)[number][0]

export function Setup({ job, refresh }: { job: JobDetail | null; refresh(): void }) {
  const [search, setSearch] = useSearchParams(), asked = search.get("step")
  const fallback: Step = !job ? "goal" : job.state === "ready" ? "review" : "data"
  const step: Step = job ? (STEPS.find(([id]) => id === asked)?.[0] ?? fallback) : "goal"
  const go = (to: Step) => setSearch({ step: to })
  return (
    <div className="mx-auto flex w-full max-w-220 flex-col gap-4">
      <nav aria-label="Setup steps">
        <ol className="flex flex-wrap gap-1">
          {STEPS.map(([id, label], i) => (
            <li key={id}>
              <button type="button" disabled={!job && id !== "goal"} aria-current={id === step ? "step" : undefined} onClick={() => go(id)}
                className={cn("flex h-9 items-center gap-2 rounded-md px-3 text-sm font-medium transition-colors disabled:opacity-45", id === step ? "bg-raised text-fg" : "text-fg-2 hover:bg-hover")}>
                <span aria-hidden="true" className={cn("num flex size-5 items-center justify-center rounded-full border text-xs", id === step ? "border-fg text-fg" : "border-line-strong text-fg-3")}>{i + 1}</span>
                {label}
              </button>
            </li>
          ))}
        </ol>
      </nav>
      {step === "goal" ? <Goal key={job?.id ?? "new"} job={job} refresh={refresh} /> : null}
      {job && step === "data" ? <DataStep key={job.id} job={job} refresh={refresh} next={() => go("test")} /> : null}
      {job && step === "test" ? <TestStep key={job.id} job={job} refresh={refresh} next={() => go("settings")} /> : null}
      {job && step === "settings" ? <Settings key={job.id} job={job} refresh={refresh} next={() => go("review")} /> : null}
      {job && step === "review" ? <Review job={job} refresh={refresh} go={go} /> : null}
    </div>
  )
}

function Goal({ job, refresh }: { job: JobDetail | null; refresh(): void }) {
  const [name, setName] = useState(job?.name ?? ""), [about, setAbout] = useState(job?.about ?? "")
  const [busy, setBusy] = useState(false), [error, setError] = useState(""), [refused, setRefused] = useState<Record<string, string>>({})
  const navigate = useNavigate()
  const dirty = name !== (job?.name ?? "") || about !== (job?.about ?? "")
  const { saved, dialog } = useUnsaved(dirty)
  const ready = !!name.trim() && !!about.trim() && !busy
  const submit = async (e: FormEvent) => {
    e.preventDefault()
    if (!ready) return
    setBusy(true); setError(""); setRefused({})
    try {
      const body = { name: name.trim(), about: about.trim() }
      let id = job?.id
      if (!id) id = ((await api.train.create({ ...body, data: { source: "none" }, config: {} })) as { id: string }).id
      else if (dirty) { await api.train.act(id, "edit", body); refresh() }
      await saved(() => navigate(`/models/training/${encodeURIComponent(id)}?step=data`, { replace: !job }))
    } catch (x) {
      setRefused(fieldErrors(x)); setError(errorText(x)); setBusy(false)
    }
  }
  return (
    <Panel title="Goal" note="What the adapter is for">
      <form onSubmit={(e) => void submit(e)} className="flex flex-col gap-4">
        <Field label="Name" error={refused.name} hint="A short name for this job, such as support-tone.">
          {(c) => <Input {...c} autoFocus={!job} autoComplete="off" maxLength={80} value={name} onChange={(e) => setName(e.target.value)} />}
        </Field>
        <Field label="What should the adapter do?" error={refused.about} hint="A few sentences in plain words. The model reads them to write the test prompts and to judge the result.">
          {(c) => <Textarea {...c} rows={5} maxLength={2000} value={about} onChange={(e) => setAbout(e.target.value)} />}
        </Field>
        {error && !Object.keys(refused).length ? <ErrorNote>{error}</ErrorNote> : null}
        <div className="flex justify-end"><Button type="submit" variant="primary" disabled={!ready}>{job ? "Next: data" : "Create and go on"}<IconChevronRight /></Button></div>
      </form>
      {dialog}
    </Panel>
  )
}

export function useDefaults() {
  return usePoll("train-defaults", async () => (await api.train.defaults()) as Defaults, { intervalMs: 600_000 })
}
/** The job's settings over the server's defaults. */
export const settled = (job: JobDetail, defaults: Defaults): TrainConfig => ({ ...defaults.config, ...job.config, early_stop: { ...defaults.config.early_stop, ...job.config?.early_stop } })

export function Estimate({ cfg, job, tokS }: { cfg: TrainConfig; job: JobDetail; tokS: number | null | undefined }) {
  const steps = stepsOf(cfg, job.data?.train_tokens ?? job.data?.tokens), seconds = estimateSeconds(cfg, job.data?.train_tokens ?? job.data?.tokens, tokS)
  return (
    <p className="num text-sm text-fg-2">
      {seconds !== null ? <>About <strong className="font-semibold text-fg">{timeLeft(Math.max(60, seconds))}</strong> of training on this machine</> : "No time estimate yet"}
      {steps !== null ? <span className="text-fg-3">, {int(steps)} steps{seconds !== null ? ` at ${tokens(tokS)} tokens a second` : ""}</span> : null}
      <span className="block text-fg-3">Without the checks on the way and the test at the end. Pauses for your requests come on top.</span>
    </p>
  )
}

const TARGETS = [["attention", "Attention layers"], ["gdn", "Recurrent (GDN) layers"]] as const

function Settings({ job, refresh, next }: { job: JobDetail; refresh(): void; next(): void }) {
  const defaults = useDefaults()
  const [typed, setTyped] = useState<Typed>({}), [targets, setTargets] = useState<string[] | null>(null)
  const [busy, setBusy] = useState(false), [error, setError] = useState(""), [refused, setRefused] = useState<Record<string, string>>({})
  const dirty = Object.keys(typed).length > 0 || targets !== null
  const { saved, dialog } = useUnsaved(dirty)
  if (!defaults.data) {
    return <Panel title="Settings">{defaults.error ? <ErrorNote action={<Button size="sm" onClick={defaults.refresh}>Retry</Button>}>The defaults could not be read: {errorText(defaults.error)}</ErrorNote> : <Skeleton className="h-40" />}</Panel>
  }
  const now = settled(job, defaults.data), picked = targets ?? now.targets ?? []
  const { config, errors } = typedConfig(now, typed, picked)
  const wrong = Object.keys(errors).length > 0
  const save = async () => {
    setBusy(true); setError(""); setRefused({})
    try {
      await api.train.act(job.id, "edit", { config })
      refresh()
      await saved(next)
    } catch (e) {
      setRefused(fieldErrors(e)); setError(errorText(e))
    } finally {
      setBusy(false)
    }
  }
  const number = (key: NumberKey, label: string, hint: string, className?: string) => (
    <Field key={key} label={label} hint={hint} error={errors[key] ?? refused[key]} className={className}>
      {(c) => <Input {...c} inputMode="decimal" className="num w-40" value={typed[key] ?? String(numberOf(now, key) ?? "")} onChange={(e) => setTyped({ ...typed, [key]: e.target.value })} />}
    </Field>
  )
  return (
    <Panel title="Settings" note="The defaults suit this machine">
      <form onSubmit={(e) => { e.preventDefault(); if (!wrong && !busy) void save() }} className="flex flex-col gap-4">
        {number("epochs", "Passes over the data", "More passes learn the examples better, and can learn them too well. It stops by itself when it gets no better.")}
        <Estimate cfg={wrong ? now : config} job={job} tokS={defaults.data.estimates?.tok_s} />
        <details className="group border-t border-line pt-1">
          <summary className="flex min-h-9 items-center gap-2 font-medium text-fg-2"><IconChevronRight aria-hidden="true" className="size-4 text-fg-3 transition-transform group-open:rotate-90" />Advanced</summary>
          <div className="grid gap-4 pt-2 sm:grid-cols-2">
            {FIELDS.map((f) => number(f.key, f.label, f.hint))}
            <fieldset className="min-w-0">
              <legend className="text-sm font-medium text-fg-2">What the adapter changes</legend>
              {TARGETS.map(([id, label]) => (
                <label key={id} className="flex min-h-7.5 items-center gap-2">
                  <input type="checkbox" className="size-4 accent-fg" checked={picked.includes(id)} onChange={(e) => setTargets(e.target.checked ? [...picked, id] : picked.filter((t) => t !== id))} />
                  {label}
                </label>
              ))}
              {errors.targets ?? refused.targets ? <p role="alert" className="text-sm text-err">{errors.targets ?? refused.targets}</p> : null}
            </fieldset>
          </div>
        </details>
        {error ? <ErrorNote>{error}</ErrorNote> : null}
        <div className="flex justify-end gap-2">
          {dirty ? <Button onClick={() => { setTyped({}); setTargets(null); setRefused({}); setError("") }}>Discard</Button> : null}
          <Button type="submit" variant="primary" disabled={wrong || busy}>{dirty ? "Save and review" : "Next: review"}<IconChevronRight /></Button>
        </div>
      </form>
      {dialog}
    </Panel>
  )
}

function Review({ job, refresh, go }: { job: JobDetail; refresh(): void; go(step: Step): void }) {
  const defaults = useDefaults(), overview = useOverview(), { act, busy } = useAct(refresh)
  const cfg = defaults.data ? settled(job, defaults.data) : job.config
  const rows = job.data?.rows ?? 0, prompts = (job.prompts ?? []).map(promptText).filter(Boolean).length
  const night = overview.data?.window, ready = job.state === "ready"
  const facts: [string, ReactNode, Step][] = [
    ["Name", job.name, "goal"],
    ["Goal", <span className="whitespace-pre-wrap">{job.about}</span>, "goal"],
    ["Data", rows ? `${int(rows)} rows, ${tokens(job.data?.tokens)} tokens${job.data?.repo ? `, from ${job.data.repo}` : ""}` : "Not prepared yet", "data"],
    ["Test set", prompts ? `${int(prompts)} prompts` : "No prompts of its own", "test"],
    ["Settings", cfg?.rank ? `${cfg.epochs} passes, rank ${cfg.rank}, learning rate ${cfg.lr}` : "The defaults", "settings"],
  ]
  return (
    <Panel title="Review" actions={<JobState state={job.state} className="text-sm" />}>
      <dl className="divide-y divide-line">
        {facts.map(([label, value, step]) => (
          <div key={label} className="flex flex-wrap items-baseline gap-x-4 py-2">
            <dt className="w-24 shrink-0 text-sm text-fg-3">{label}</dt>
            <dd className="min-w-0 flex-1 [overflow-wrap:anywhere]">{value}</dd>
            <dd><Button size="sm" variant="ghost" aria-label={`Change ${label.toLowerCase()}`} onClick={() => go(step)}>Change</Button></dd>
          </div>
        ))}
      </dl>
      {cfg?.rank ? <div className="mt-3"><Estimate cfg={cfg} job={job} tokS={defaults.data?.estimates?.tok_s} /></div> : null}
      <p className="mt-3 text-sm text-pretty text-fg-3">
        While it trains, the engine sleeps. A request wakes it: training pauses and goes on once the engine has been idle again.
        {night ? ` Queued jobs start between ${night.start} and ${night.end} (${night.tz}).${night.enabled ? "" : " The night queue is off at the moment."}` : ""}
      </p>
      {ready ? null : <p className="mt-2 text-sm text-warn">{job.state === "preparing" ? "The job is still preparing." : "Prepare the data before it can start."}</p>}
      <div className="mt-3 flex flex-wrap justify-end gap-2 pr-14 md:pr-0">
        <Button disabled={!ready || busy} onClick={() => void act(job, "queue")}>Queue for tonight</Button>
        <Button variant="primary" disabled={!ready || busy} onClick={() => void act(job, "start").then((ok) => { if (ok) toast("It starts once the engine is idle") })}>Start now</Button>
      </div>
    </Panel>
  )
}
