/** A training run in five steps: goal, data, test set, settings, review. The job is kept on the server from step one, and its next runs
 * are set up here too: `?from=vN` or `?from=base` picks what the settings step starts from. */
import { useState, type FormEvent, type ReactNode } from "react"
import { useNavigate, useSearchParams } from "react-router"
import { IconChevronRight } from "@tabler/icons-react"
import { cn } from "cn"

import { api } from "@/api/client"
import { Button } from "@/components/ui/button"
import { Field, Input, Textarea } from "@/components/ui/fields"
import { Segmented } from "@/components/ui/segmented"
import { Select } from "@/components/ui/select"
import { ErrorNote, Panel, Skeleton } from "@/components/ui/panel"
import { Sideways } from "@/components/ui/sideways"
import { errorText } from "@/features/models/domain"
import { useChanged, useOpenPage } from "@/features/script"
import { int, tokens } from "@/lib/format"
import { usePoll } from "@/lib/usePoll"
import { JobState, useAct, useOverview } from "./bits"
import { DataStep } from "./DataStep"
import { NOTHING_DELETED } from "./ExpertList"
import {
  answersText, canSetUp, changesOf, fieldErrors, flatConfig, fromText, isList, listText, loss, partsText, planText, promptText, settingsText,
  type Defaults, type JobDetail, type Plan, type Setting, type TrainConfig, toOwn,
} from "./domain"
import { TestStep } from "./TestStep"
import { useUnsaved } from "./unsaved"

const STEPS = [["goal", "Goal"], ["data", "Data"], ["test", "Test set"], ["settings", "Settings"], ["review", "Review"]] as const
export type Step = (typeof STEPS)[number][0]
/** An expert list is checked on its held-back rows, not by a test set of questions. */
const stepsOf = (job: JobDetail | null, kind: string | null) => (job ? isList(job) : kind === "experts") ? STEPS.filter(([id]) => id !== "test") : STEPS

export function Setup({ job, refresh }: { job: JobDetail | null; refresh(): void }) {
  const [search, setSearch] = useSearchParams(), asked = search.get("step")
  // opened without a step: at the first that is not done. It stays there; a step that gets done does not carry the owner past the next
  const [fallback] = useState<Step>(() => (!job ? "goal" : !job.data?.train ? "data" : job.prompts?.length ? "review" : isList(job) ? "settings" : "test"))
  const steps = stepsOf(job, search.get("kind")), list = !!job && isList(job)
  const step: Step = job ? (steps.find(([id]) => id === asked)?.[0] ?? fallback) : "goal"
  const go = (to: Step) => setSearch({ step: to })
  useChanged((c) => { if (job && c.job === job.id) refresh() })
  useOpenPage(job && step !== "data" ? { place: { for: "lora", job: job.id }, name: `the ${step} step of the training job ${job.id}` } : null)
  return (
    <div className="mx-auto flex w-full max-w-220 flex-col gap-4">
      <nav aria-label="Setup steps">
        <Sideways at={step}>
          <ol className="flex gap-1">
            {steps.map(([id, label], i) => (
              <li key={id}>
                <button type="button" disabled={!job && id !== "goal"} aria-current={id === step ? "step" : undefined} onClick={() => go(id)}
                  className={cn("flex h-9 items-center gap-2 rounded-md px-3 text-sm font-medium transition-colors disabled:opacity-45", id === step ? "bg-raised text-fg" : "text-fg-2 hover:bg-hover")}>
                  <span aria-hidden="true" className={cn("num flex size-5 items-center justify-center rounded-full border text-xs", id === step ? "border-fg text-fg" : "border-line-strong text-fg-3")}>{i + 1}</span>
                  {label}
                </button>
              </li>
            ))}
          </ol>
        </Sideways>
      </nav>
      {step === "goal" ? <Goal key={job?.id ?? "new"} job={job} refresh={refresh} /> : null}
      {job && step === "data" ? <DataStep key={job.id} job={job} refresh={refresh} next={() => go(list ? "settings" : "test")} /> : null}
      {job && step === "test" ? <TestStep key={job.id} job={job} refresh={refresh} next={() => go("settings")} /> : null}
      {job && step === "settings" ? <Settings key={job.id} job={job} from={search.get("from")} refresh={refresh} next={() => go("review")} /> : null}
      {job && step === "review" ? <Review job={job} refresh={refresh} go={go} /> : null}
    </div>
  )
}

function Goal({ job, refresh }: { job: JobDetail | null; refresh(): void }) {
  const [name, setName] = useState(job?.name ?? ""), [about, setAbout] = useState(job?.about ?? "")
  const [busy, setBusy] = useState(false), [error, setError] = useState(""), [refused, setRefused] = useState<Record<string, string>>({})
  const navigate = useNavigate(), [search, setSearch] = useSearchParams(), defaults = useDefaults()
  const list = job ? isList(job) : search.get("kind") === "experts"
  const dirty = name !== (job?.name ?? "") || about !== (job?.about ?? "")
  const { saved, dialog } = useUnsaved(dirty)
  const ready = !!name.trim() && !!about.trim() && !busy
  const submit = async (e: FormEvent) => {
    e.preventDefault()
    if (!ready) return
    setBusy(true); setError(""); setRefused({})
    try {
      const body = { name: name.trim(), about: about.trim() }, kind = list ? { kind: "experts" } : {}
      let id = job?.id
      if (!id) id = ((await api.train.create({ ...body, ...kind, data: { source: "none" }, config: {} })) as { id: string }).id
      else if (dirty) { await api.train.act(id, "edit", body); refresh() }
      await saved(() => navigate(`/models/training/${encodeURIComponent(id)}?step=data`, { replace: !job }))
    } catch (x) {
      setRefused(fieldErrors(x)); setError(errorText(x)); setBusy(false)
    }
  }
  return (
    <Panel title="Goal" note={list ? "What the list is for" : "What the adapter is for"}>
      <form onSubmit={(e) => void submit(e)} className="flex flex-col gap-4">
        {!job && defaults.data?.list_settings?.length ? (
          <Segmented label="What to make" className="self-start" value={list ? "experts" : "lora"} onChange={(v) => setSearch(v === "experts" ? { kind: v } : {}, { replace: true })}
            options={[{ value: "lora", label: "Adapter" }, { value: "experts", label: "Expert list" }]} />
        ) : null}
        {list ? <p className="text-sm text-pretty text-fg-2">The model answers with a part of its experts at a time. This measures which of them your texts need. An alias that uses only those answers faster, as more of them are on the cards. {NOTHING_DELETED}</p> : null}
        <Field label="Name" error={refused.name} hint="A short name for this job, such as support-tone.">
          {(c) => <Input {...c} autoFocus={!job} autoComplete="off" maxLength={80} value={name} onChange={(e) => setName(e.target.value)} />}
        </Field>
        <Field label={list ? "What is it for?" : "What should the adapter do?"} error={refused.about} hint={list ? "A sentence in plain words, such as writing Python for our own tools. It stands beside the list where an alias chooses it." : "A few sentences in plain words. The model reads them to write the test prompts and to judge the result."}>
          {(c) => <Textarea {...c} rows={5} maxLength={2000} value={about} onChange={(e) => setAbout(e.target.value)} />}
        </Field>
        {error && !Object.keys(refused).length ? <ErrorNote>{error}</ErrorNote> : null}
        <div className="flex justify-end"><Button type="submit" variant="primary" disabled={!ready}>{job ? "Next: data" : "Create and go on"}<IconChevronRight /></Button></div>
      </form>
      {dialog}
    </Panel>
  )
}

function useDefaults() {
  return usePoll("train-defaults", async () => (await api.train.defaults()) as Defaults, { intervalMs: 600_000 })
}
/** The job's settings over the server's defaults. */
const settled = (job: JobDetail, defaults: Defaults | undefined): TrainConfig => isList(job) ? job.config : ({ ...defaults?.config, ...job.config, early_stop: { ...defaults?.config.early_stop, ...job.config?.early_stop } })

/** How long the run is, and what in its settings asks for a second look. */
export function PlanView({ plan }: { plan: Plan | null | undefined }) {
  if (!plan) return null
  return (
    <div className="flex flex-col gap-1 text-sm">
      <p className="num text-fg-2">{planText(plan)}<span className="block text-fg-3">Without the checks on the way and the test at the end. Pauses for your requests come on top.</span></p>
      {plan.warnings.length ? <ul aria-label="Worth a look" className="flex flex-col gap-1 text-warn">{plan.warnings.map((w) => <li key={w.key}>{w.message}</li>)}</ul> : null}
    </div>
  )
}

function Settings({ job, from, refresh, next }: { job: JobDetail; from: string | null; refresh(): void; next(): void }) {
  const defaults = useDefaults()
  const [typed, setTyped] = useState<Record<string, string>>({}), [targets, setTargets] = useState<string[] | null>(null)
  const [busy, setBusy] = useState(false), [error, setError] = useState(""), [refused, setRefused] = useState<Record<string, string>>({})
  const [asked] = useState(from === "base" ? null : from ?? undefined), [start, setStart] = useState(asked)      // undefined: as saved
  const saved = flatConfig(settled(job, defaults.data)), begin = (start === undefined ? saved.init_from : start) as string | null
  // The trainer loads a version only into the parts and the rank it was trained with: those two are not a choice then.
  const version = job.versions.find((v) => `v${v.v}` === begin), was = version?.trained?.config, fixed = was?.rank != null && was.targets ? { rank: String(was.rank), targets: was.targets } : null
  const picked = fixed?.targets ?? targets ?? (saved.targets as string[] | undefined) ?? []
  const changes = { ...changesOf(saved, fixed ? { ...typed, rank: fixed.rank } : typed, fixed?.targets ?? targets), ...(begin !== (saved.init_from ?? null) ? { init_from: begin } : {}) }
  const dirty = Object.keys(changes).length > 0
  // The server knows the ranges, what fits together and how long it takes: it is asked with every change.
  const tried = usePoll(`train-check-${job.id}`, async () => (await api.train.act(job.id, "check", { config: changes })) as { plan?: Plan },
    { key: JSON.stringify([job.updated, changes]), intervalMs: 600_000, active: !!defaults.data })
  const { saved: leave, dialog } = useUnsaved(dirty && (start !== asked || targets !== null || Object.keys(typed).length > 0))
  if (!defaults.data) {
    return <Panel title="Settings">{defaults.error ? <ErrorNote action={<Button size="sm" onClick={defaults.refresh}>Retry</Button>}>The defaults could not be read: {errorText(defaults.error)}</ErrorNote> : <Skeleton className="h-40" />}</Panel>
  }
  const errors = { ...refused, ...fieldErrors(tried.error) }, wrong = Object.keys(fieldErrors(tried.error)).length > 0
  const list = isList(job), described = (list ? defaults.data.list_settings : defaults.data.settings) ?? [], parts = described.find((s) => s.key === "targets")
  const save = async () => {
    setBusy(true); setError(""); setRefused({})
    try {
      if (dirty) { await api.train.act(job.id, "edit", { config: changes }); refresh() }
      await leave(next)
    } catch (e) {
      setRefused(fieldErrors(e)); setError(errorText(e))
    } finally {
      setBusy(false)
    }
  }
  const hint = (s: Setting) => s.key === "rank" && fixed ? `Fixed at ${fixed.rank}: version ${version!.v} was trained with it.`
    : saved[s.key] === s.default && !(s.key in changes) ? s.help : `${s.help} Default ${String(s.default)}.`
  const fields = (group: Setting["group"]) => (
    <div className="grid gap-4 sm:grid-cols-2">
      {described.filter((s) => s.group === group).map((s) => (
        <Field key={s.key} label={s.label} error={errors[s.key] && errors[s.key][0].toUpperCase() + errors[s.key].slice(1)} hint={hint(s)}>
          {(c) => s.type === "experts" || s.type === "choice" ? (
            <Select {...c} className="w-full" value={typed[s.key] ?? String(saved[s.key] ?? s.default)} onChange={(v) => { setTyped({ ...typed, [s.key]: v }); setRefused({}) }}
              options={(s.choices ?? []).map((x) => ({ value: x.value, title: x.label, about: x.help }))} />
          ) : <Input {...c} inputMode="decimal" className="num w-40" disabled={s.key === "rank" && !!fixed} value={(s.key === "rank" && fixed?.rank) || (typed[s.key] ?? String(saved[s.key] ?? ""))} onChange={(e) => { setTyped({ ...typed, [s.key]: e.target.value }); setRefused({}) }} />}
        </Field>
      ))}
    </div>
  )
  return (
    <Panel title="Settings" note="The defaults are a sound start">
      <form onSubmit={(e) => { e.preventDefault(); if (!wrong && !busy) void save() }} className="flex flex-col gap-4">
        {!list && (job.versions.length || begin) ? (
          <Field label="Start from" className="border-b border-line pb-4" error={errors.init_from && errors.init_from[0].toUpperCase() + errors.init_from.slice(1)}
            hint={!begin ? "A new adapter. Or go on from the weights of a version." : fixed ? "It goes on from these weights. A different alpha from before rescales what it learned."
              : "Its report does not say what it was trained with: keep the parts and the rank it had."}>
            {(c) => (
              <Select {...c} value={begin ?? ""} onChange={(v) => { setStart(v || null); setRefused({}) }} options={[
                { value: "", title: "The base model", about: "A new adapter from nothing." },
                ...job.versions.map((v) => ({ value: `v${v.v}`, title: `Version ${v.v}`, about: v.eval_loss != null ? `Eval loss ${loss(v.eval_loss)}. Goes on from what it learned.` : "Goes on from what it learned." })),
                ...(begin && !version ? [{ value: begin, title: `${begin}, deleted` }] : []),
              ]} />
            )}
          </Field>
        ) : null}
        {parts ? (
          <fieldset className="min-w-0" disabled={!!fixed}>
            <legend className="text-sm font-medium text-fg-2">{parts.label}</legend>
            <div className="mt-1 grid gap-x-4 sm:grid-cols-2">
              {(parts.choices ?? []).map((c) => (
                <label key={c.value} className="flex min-h-9 items-start gap-2 py-1.5">
                  <input type="checkbox" className="mt-0.5 size-4 shrink-0 accent-fg" checked={picked.includes(c.value)} onChange={(e) => { setTargets(e.target.checked ? [...picked, c.value] : picked.filter((t) => t !== c.value)); setRefused({}) }} />
                  <span>{c.label}<span className="block text-sm text-fg-3">{c.help}</span></span>
                </label>
              ))}
            </div>
            {fixed ? <p className="text-sm text-fg-3">Fixed: version {version!.v} was trained with these parts.</p> : null}
            {errors.targets ? <p role="alert" className="text-sm text-err">{picked.length ? errors.targets : "Pick at least one part"}</p> : null}
          </fieldset>
        ) : null}
        <div className="border-t border-line pt-4">{fields("common")}</div>
        <details className="group border-t border-line pt-1">
          <summary className="flex min-h-9 items-center gap-2 font-medium text-fg-2"><IconChevronRight aria-hidden="true" className="size-4 text-fg-3 transition-transform group-open:rotate-90" />Advanced</summary>
          <div className="pt-2">{fields("advanced")}</div>
        </details>
        {wrong ? null : <PlanView plan={tried.data?.plan ?? job.plan} />}
        {error ? <ErrorNote>{error}</ErrorNote> : null}
        <div className="flex justify-end gap-2">
          {dirty ? <Button onClick={() => { setTyped({}); setTargets(null); setStart(undefined); setRefused({}); setError("") }}>Discard</Button> : null}
          <Button type="submit" variant="primary" disabled={wrong || busy}>{dirty ? "Save and review" : "Next: review"}<IconChevronRight /></Button>
        </div>
      </form>
      {dialog}
    </Panel>
  )
}

function Review({ job, refresh, go }: { job: JobDetail; refresh(): void; go(step: Step): void }) {
  const overview = useOverview(), { act, busy } = useAct(refresh), cfg = job.config, back = useSearchParams()[0].get("back") === "queue"
  const rows = job.data?.rows ?? 0, prompts = (job.prompts ?? []).map(promptText).filter(Boolean).length
  const list = isList(job), waits = list && !!job.data?.answers?.left, defaults = useDefaults(), night = overview.data?.window, ready = canSetUp(job.state) && job.state !== "draft" && job.state !== "preparing" && !!job.data?.train
  const hours = night ? `between ${toOwn(night.start, night.tz)} and ${toOwn(night.end, night.tz)} your time` : "at night"
  const facts: [string, ReactNode, Step][] = [
    ["Name", job.name, "goal"],
    ["Goal", <span className="whitespace-pre-wrap">{job.about}</span>, "goal"],
    ["Data", rows ? `${int(rows)} rows, ${tokens(job.data?.tokens)} tokens${fromText(job.data) && `,${fromText(job.data)}`}` : "Not prepared yet", "data"],
    ...(list ? [["Answers", answersText(job.data?.answers), "data"], ["Settings", <span className="num">{listText(cfg as unknown as Record<string, unknown>, defaults.data?.list_settings)}</span>, "settings"]] as [string, ReactNode, Step][] : [
    ["Test set", prompts ? `${int(prompts)} ${prompts === 1 ? "prompt" : "prompts"}` : "No prompts of its own", "test"],
    ...(job.versions.length || cfg.init_from ? [["Starts from", cfg.init_from ? `Version ${cfg.init_from.slice(1)}` : "The base model", "settings"] as [string, ReactNode, Step]] : []),
    ["Trains", partsText(job.plan?.parts), "settings"],
    ["Settings", <span className="num block first-letter:uppercase">{settingsText(cfg)}</span>, "settings"],
    ] as [string, ReactNode, Step][]),
  ]
  return (
    <Panel title="Review" actions={<JobState state={job.state} mode={job.mode} className="text-sm" />}>
      <dl className="divide-y divide-line">
        {facts.map(([label, value, step]) => (
          <div key={label} className="flex flex-wrap items-baseline gap-x-4 py-2">
            <dt className="w-24 shrink-0 text-sm text-fg-3">{label}</dt>
            <dd className="min-w-0 flex-1 [overflow-wrap:anywhere]">{value}</dd>
            <dd><Button size="sm" variant="ghost" aria-label={`Change ${label.toLowerCase()}`} onClick={() => go(step)}>Change</Button></dd>
          </div>
        ))}
      </dl>
      <div className="mt-3"><PlanView plan={job.plan} /></div>
      <p className="mt-3 text-sm text-pretty text-fg-3">
        {waits ? `The model first answers your prompts with all its experts, only ${hours}, and your chats go before it. Then the measuring starts in the same night. What does not fit into one night goes on in the next.`
          : <>It starts once the engine is idle, and while it {list ? "measures" : "trains"} the engine sleeps. A request wakes it, which took 23 to 93 seconds when measured: {list ? "the run" : "training"} pauses, and goes on once the engine has been idle again.
        {night ? ` Queued jobs start ${hours}.` : ""}</>}{night && !night.enabled ? " The night queue is off at the moment." : ""}
      </p>
      {ready ? null : <p role="status" className="mt-2 text-sm text-warn">{job.state === "preparing" ? back ? "The data is being prepared with the new blocks. Then put the job back in the queue here; it does not go back by itself." : "The job is still preparing." : "Prepare the data before it can start."}</p>}
      <div className="mt-3 flex flex-wrap justify-end gap-2 pr-14 md:pr-0">
        <Button variant={back || waits ? "primary" : "secondary"} disabled={!ready || busy} onClick={() => void act(job, "queue")}>Queue for tonight</Button>
        {waits ? null : <Button variant={back ? "secondary" : "primary"} disabled={!ready || busy} onClick={() => void act(job, "start")}>Start now</Button>}
      </div>
    </Panel>
  )
}
