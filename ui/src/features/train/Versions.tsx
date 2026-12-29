/** The versions a job made, and for one of them the test report and what to do with it. */
import { useState } from "react"
import { Link, useNavigate } from "react-router"
import { IconDots } from "@tabler/icons-react"
import { cn } from "cn"

import { api } from "@/api/client"
import { Badge } from "@/components/ui/badge"
import { Button, IconButton } from "@/components/ui/button"
import { Legend, Meter } from "@/components/ui/meter"
import { Confirm, Menu } from "@/components/ui/overlay"
import { Empty, ErrorNote, Panel, Skeleton } from "@/components/ui/panel"
import { Segmented } from "@/components/ui/segmented"
import { toast } from "@/components/ui/toast"
import { errorText } from "@/features/models/domain"
import { ago, int, isNum, percent } from "@/lib/format"
import { usePoll } from "@/lib/usePoll"
import { useNow } from "@/lib/useNow"
import { ListVersion } from "./ExpertList"
import { canSetUp, isActive, isList, loss, originText, partsText, settingsText, when, type JobDetail, type Judge, type Report, type Version } from "./domain"

export function Versions({ job, refresh }: { job: JobDetail; refresh(): void }) {
  const [picked, setPicked] = useState<number | null>(null)
  const newest = job.versions.at(-1), version = job.versions.find((v) => v.v === picked) ?? newest
  return (
    <Panel title="Versions" note="Each run ends in one" actions={job.versions.length > 1
      ? <Segmented label="Version" value={String(version!.v)} onChange={(v) => setPicked(Number(v))} options={job.versions.map((v) => ({ value: String(v.v), label: `v${v.v}` }))} />
      : null}>
      {version && isList(job) ? <ListVersion key={version.v} job={job} version={version} refresh={refresh} /> : version && job.pack ? <PackVersion key={version.v} job={job} version={version} refresh={refresh} /> : version ? <One key={version.v} job={job} version={version} refresh={refresh} />
        : <Empty title="No version yet" className="py-6">{isList(job) ? "The lists and their check are here once a run has finished." : isActive(job.state) || job.state === "paused" ? job.pack ? "The pack is made when this run ends." : "The first one is made and tested when this run ends." : "A run that finishes or is stopped after a check makes one."}</Empty>}
    </Panel>
  )
}

/** A pack goes into the library by itself when its run ends; the button is for when that failed, and for a run that was stopped. */
function PackVersion({ job, version: { v, step, eval_loss, created, adapter_state: kept }, refresh }: { job: JobDetail; version: Version; refresh(): void }) {
  const [busy, setBusy] = useState(false), made = when(created), now = useNow()
  const keep = async () => {
    setBusy(true)
    try { await api.train.version(job.id, v, "publish"); toast("The pack is in the library"); refresh() } catch (e) { toast(`Could not put it there: ${errorText(e)}`, { tone: "err" }) }
    setBusy(false)
  }
  return (
    <>
      <p className="num text-sm text-fg-2">Version {v}{step != null ? `, step ${int(step)}` : ""}{eval_loss != null ? `, eval loss ${loss(eval_loss)}` : ""}{made ? `, made ${ago(made, now)}` : ""}</p>
      <p className="mt-2 text-sm text-pretty text-fg-2">{!kept ? "It is not in the pack library." : <>It is in the <Link to={`/models/knowledge?pack=${encodeURIComponent(job.data?.of ?? "")}`} className="underline underline-offset-3 hover:text-fg">pack library</Link>, switched off until you switch it on for an alias. Nothing has tested it.</>}</p>
      {!kept ? <Button size="sm" className="mt-2" disabled={busy || isActive(job.state)} onClick={() => void keep()}>Put it into the library</Button> : null}
    </>
  )
}

function One({ job, version, refresh }: { job: JobDetail; version: Version; refresh(): void }) {
  const v = version.v, state = version.adapter_state, made = when(version.created)
  const older = v < (job.versions.find((x) => x.adapter_state)?.v ?? 0)      // than the one the library holds
  const now = useNow()
  const feed = usePoll(`train-report-${job.id}-${v}`, async () => (await api.train.report(job.id, v)) as Report, { intervalMs: () => 15_000 })
  const report = feed.data ?? version.report
  const [busy, setBusy] = useState(false), [asking, setAsking] = useState<"rollback" | "delete" | null>(null), navigate = useNavigate()
  const act = async (verb: "publish" | "rollback" | "delete", said: string) => {
    await api.train.version(job.id, v, verb)
    toast(said)
    refresh()
  }
  const publish = async () => {
    setBusy(true)
    try { await act("publish", job.adapter ? `Updating ${job.adapter} to version ${v}; it stays testing or live as it is` : `Adding version ${v} to the adapter library, hidden while testing`) } catch (e) { toast(`Could not publish version ${v}: ${errorText(e)}`, { tone: "err" }) } finally { setBusy(false) }
  }
  const locked = busy || isActive(job.state)
  return (
    <div className="flex flex-col gap-4">
      <div className="flex flex-wrap items-center gap-2">
        <p className="num mr-auto text-sm text-fg-2">
          Version {v}{version.step != null ? `, step ${int(version.step)}` : ""}{version.eval_loss != null ? `, eval loss ${loss(version.eval_loss)}` : ""}{made ? `, made ${ago(made, now)}` : ""}
          {state ? <Badge tone={state === "testing" ? "warn" : "ok"} className="ml-2">In the library: {state}</Badge> : null}
        </p>
        {!state && !job.adapter ? <Button size="sm" variant="primary" disabled={locked} onClick={() => void publish()}>Publish as testing adapter</Button> : null}
        {!state && job.adapter && !older ? <Button size="sm" variant="primary" disabled={locked} onClick={() => void publish()}>Update the adapter to this</Button> : null}
        <Button size="sm" disabled={!canSetUp(job.state) || job.state === "preparing"} onClick={() => void navigate(`?step=settings&from=v${v}`)}>Go on from v{v}</Button>
        {!state && older ? <Button size="sm" disabled={locked} onClick={() => setAsking("rollback")}>Roll back to this</Button> : null}
        {state ? null : <Menu trigger={<IconButton label={`More for version ${v}`} size="sm"><IconDots /></IconButton>} items={[{ label: "Delete version", danger: true, disabled: locked, onSelect: () => setAsking("delete") }]} />}
      </div>
      {state === "testing" ? <p className="text-sm text-pretty">It is hidden from clients while it is tested. Next: try it and set it live under <Link to="/models/adapters" className="underline underline-offset-3 hover:text-fg-2">Adapters</Link>.</p> : null}
      {version.trained ? <p className="num text-sm text-fg-2">Trained: {partsText(version.trained.parts)}, with {settingsText(version.trained.config)}.</p> : null}
      {report ? <ReportView report={report} />
        : feed.error ? <ErrorNote action={<Button size="sm" onClick={feed.refresh}>Retry</Button>}>No report: {errorText(feed.error)}</ErrorNote>
          : <Skeleton className="h-32" />}
      {asking === "rollback" ? <Confirm open onOpenChange={(o) => { if (!o) setAsking(null) }} title={`Roll back to version ${v}?`} action="Roll back" danger={false}
        description={`The adapter ${job.adapter} goes back to this version's weights. The newer version is kept here.`} onConfirm={() => act("rollback", `Rolling the adapter back to version ${v}`)} /> : null}
      {asking === "delete" ? <Confirm open onOpenChange={(o) => { if (!o) setAsking(null) }} title={`Delete version ${v}?`} action="Delete version"
        description="Its weights and report are removed from this job." onConfirm={() => act("delete", `Deleted version ${v}`)} /> : null}
    </div>
  )
}

/** A version's test beside the model without it. `what`: the thing that was tested. */
export function ReportView({ report, what = "adapter" }: { report: Report; what?: "adapter" | "list" }) {
  const beside = what === "list" ? "With all experts" : "Without the adapter"
  const notes = Array.isArray(report.notes) ? report.notes : report.notes ? [report.notes] : []
  const losses = report.eval_loss && typeof report.eval_loss === "object" ? report.eval_loss : null
  const empty = !report.judge && !report.samples?.length && !report.regression?.length && !report.recommendation
  if (empty) return <p className="text-sm text-fg-3">{notes.join(" ") || "The test of this version has not run yet."}</p>
  return (
    <>
      {report.recommendation ? <p className="border-l border-ember pl-3 font-medium text-pretty [overflow-wrap:anywhere]">{report.recommendation}</p> : null}
      {notes.length ? <ul className="text-sm text-fg-2">{notes.map((n, i) => <li key={i}>{n}</li>)}</ul> : null}
      {report.data?.length ? (
        <p className="text-sm text-fg-2 [overflow-wrap:anywhere]">
          {what === "list" ? "Measured on" : "Learned from"} {report.data.map((d) => d.repo ? `${d.repo}${d.revision ? ` at ${d.revision.slice(0, 8)}` : ""} (${int(d.rows)} rows, licence ${d.licence || "not stated"}, ${originText(d.origin)})`
            : d.written_by ? `${int(d.rows)} rows written by ${d.written_by}` : `the file ${d.file ?? ""} (${int(d.rows)} rows)`).join("; ")}.
        </p>
      ) : null}
      {report.judge ? <JudgeView judge={report.judge} what={what} /> : null}
      {report.faults?.length ? (
        <table className="w-full text-left text-sm">
          <caption className="pb-1 text-left font-medium">Faults <span className="font-normal text-fg-3">counted without a judge, fewer is better</span></caption>
          <thead className="text-fg-3"><tr className="border-b border-line"><th scope="col" className="py-1.5 pr-3 font-normal">Fault</th><th scope="col" className="py-1.5 pr-3 font-normal">{beside}</th><th scope="col" className="py-1.5 font-normal">With the {what}</th></tr></thead>
          <tbody className="num divide-y divide-line">
            {report.faults.map((f) => <tr key={f.name}><th scope="row" className="py-1.5 pr-3 font-normal">{f.name}</th><td className="py-1.5 pr-3">{int(f.base)} of {int(f.total)}</td><td className={cn("py-1.5", f.adapter > f.base && "font-medium text-warn")}>{int(f.adapter)} of {int(f.total)}{f.adapter > f.base ? " (more)" : ""}</td></tr>)}
          </tbody>
        </table>
      ) : null}
      {losses && what === "adapter" ? <p className="num text-sm text-fg-2">Eval loss {loss(losses.base)} without the adapter, {loss(losses.adapter)} with it.</p> : null}
      {report.regression?.length ? (
        <div className="min-w-0 overflow-x-auto">
          <table className="w-full text-left text-sm">
            <caption className="pb-1 text-left font-medium">Regression checks <span className="font-normal text-fg-3">what it must not break</span></caption>
            <thead className="text-fg-3"><tr className="border-b border-line"><th className="py-1.5 pr-3 font-normal">Check</th><th className="py-1.5 pr-3 font-normal">{what === "list" ? beside : "Without"}</th><th className="py-1.5 font-normal">With the {what}</th></tr></thead>
            <tbody className="num divide-y divide-line">
              {report.regression.map((r) => <tr key={r.name}><th scope="row" className="py-1.5 pr-3 font-normal">{r.name}</th><td className="py-1.5 pr-3">{score(r.base)}</td><td className={cn("py-1.5", worse(r.base, r.adapter) && "font-medium text-warn")}>{score(r.adapter)}{worse(r.base, r.adapter) ? (isNum(r.base) ? " (lower)" : " (worse)") : ""}</td></tr>)}
            </tbody>
          </table>
        </div>
      ) : null}
      {report.samples?.length ? (
        <details>
          <summary className="min-h-9 content-center font-medium">Side by side, {report.samples.length} {report.samples.length === 1 ? "sample" : "samples"}</summary>
          <ol className="divide-y divide-line">
            {report.samples.map((s, i) => (
              <li key={i} className="py-3">
                <p className="mb-2 flex items-start gap-2"><span className="min-w-0 flex-1 font-medium whitespace-pre-wrap [overflow-wrap:anywhere]">{s.prompt}</span>{s.verdict ? <Badge>{s.verdict === "tie" ? "About the same" : s.verdict === "win" ? `${named(what)} better` : s.verdict === "loss" ? `${named(what)} worse` : s.verdict}</Badge> : null}</p>
                <div className="grid gap-3 md:grid-cols-2">
                  {([[beside, s.base], [`With the ${what}`, s.adapter]] as const).map(([label, text]) => (
                    <div key={label} className="min-w-0">
                      <p className="text-sm text-fg-3">{label}</p>
                      <p tabIndex={0} aria-label={`${label}, sample ${i + 1}`} className="max-h-60 overflow-y-auto text-sm whitespace-pre-wrap [overflow-wrap:anywhere]">{text}</p>
                    </div>
                  ))}
                </div>
              </li>
            ))}
          </ol>
        </details>
      ) : null}
    </>
  )
}

const named = (what: string) => what[0].toUpperCase() + what.slice(1)
const score = (v: unknown): string => (typeof v === "boolean" ? (v ? "Passes" : "Fails") : isNum(v) ? String(+v.toFixed(3)) : String(v ?? "–"))
const worse = (base: unknown, adapter: unknown): boolean => (typeof base === "boolean" || isNum(base)) && typeof adapter === typeof base && Number(adapter) < Number(base)

function JudgeView({ judge, what }: { judge: Judge; what: string }) {
  const total = judge.win + judge.tie + judge.loss
  const parts = [
    { label: `${named(what)} better`, value: judge.win, className: "bg-ok" },
    { label: "About the same", value: judge.tie, className: "bg-fg-3" },
    { label: `${named(what)} worse`, value: judge.loss, className: "bg-err" },
  ]
  return (
    <div className="flex flex-col gap-1.5">
      <p className="font-medium">Blind judge <span className="num text-sm font-normal text-fg-3">{int(total)} prompts, each pair read in both orders</span></p>
      <Meter total={total} label={parts.map((p) => `${p.label} ${p.value}`).join(", ")} parts={parts} />
      <Legend items={parts.map((p) => ({ label: p.label, className: p.className, value: `${int(p.value)} (${percent(p.value, total)})` }))} />
      {judge.ci ? <p className="num text-sm text-fg-3">95% interval of the {what}'s score: {interval(judge.ci[0])} to {interval(judge.ci[1])}{judge.ci[0] <= 0.5 && judge.ci[1] >= 0.5 ? ". 50% lies within it, so neither better nor worse is proven" : ""}.</p> : null}
    </div>
  )
}
const interval = (v: number) => (Math.abs(v) <= 1 ? `${Math.round(v * 100)}%` : String(v))
