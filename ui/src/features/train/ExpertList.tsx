/** A job that makes an expert list: how its measuring goes, the table of what was measured, and the list's way into use. */
import { useState } from "react"
import { Link } from "react-router"
import { cn } from "cn"

import { api } from "@/api/client"
import { Badge } from "@/components/ui/badge"
import { Button } from "@/components/ui/button"
import { Meter } from "@/components/ui/meter"
import { Confirm } from "@/components/ui/overlay"
import { Panel } from "@/components/ui/panel"
import { Segmented } from "@/components/ui/segmented"
import { toast } from "@/components/ui/toast"
import { errorText } from "@/features/models/domain"
import { ago, int } from "@/lib/format"
import { useNow } from "@/lib/useNow"
import { countsOf, hasRun, isActive, listProgress, outside, setName, speedText, timeLeft, when, type Found, type JobDetail, type Version } from "./domain"
import { ReportView } from "./Versions"

export const NOTHING_DELETED = "Nothing is deleted. The model keeps all its experts; this makes a list that an alias can use."

export function ListRun({ job }: { job: JobDetail }) {
  const p = { ...job.progress, ...(job.state === "running" ? job.trainer : null) }, at = listProgress(job), moving = job.state === "running"
  const said = job.why ? <p role="status" className={cn("text-sm [overflow-wrap:anywhere]", job.state === "failed" ? "rounded-md bg-err/10 px-3 py-2 text-err" : "text-fg-2")}>{job.why}</p> : null
  if (job.state === "done" || (!hasRun(job) && !at)) return said          // what came of it is in the version
  return (
    <Panel title="Run">
      <div className="flex flex-col gap-3">
        {said}
        {at ? (
          <div>
            <Meter total={at.all} label={at.text} parts={[{ label: "Done", value: at.done, className: job.state === "failed" ? "bg-err" : job.state === "paused" ? "bg-warn" : "bg-ok" }]} />
            <p className="num mt-1 text-sm text-fg-2">{at.text}</p>
          </div>
        ) : null}
        {moving && (p.tok_s || p.eta_s != null) ? <p className="num text-sm text-fg-3">{[p.tok_s ? speedText(p) : "", p.eta_s != null ? `${timeLeft(p.eta_s)} left` : ""].filter(Boolean).join(", ")}</p> : null}
        {job.state === "answering" ? <p className="text-sm text-pretty text-fg-3">The model answers your prompts with all its experts, because the list is measured on what it writes itself. Your chats go first. The answers stay on this machine.</p> : null}
      </div>
    </Panel>
  )
}

export function ListVersion({ job, version, refresh }: { job: JobDetail; version: Version; refresh(): void }) {
  const v = version.v, found = version.found, used = job.list?.v === v ? job.list : null, made = when(version.created), counts = countsOf(found), now = useNow()
  const [picked, setPicked] = useState<number | null>(null), count = picked ?? used?.count ?? found?.proposed ?? counts[0]
  const [asking, setAsking] = useState<"use" | "remove" | "delete" | null>(null), [busy, setBusy] = useState(false)
  if (!found) return <p className="text-sm text-fg-3">Its table could not be read.</p>
  const send = async (verb: Parameters<typeof api.train.version>[2], said: string, body?: object) => {
    await api.train.version(job.id, v, verb, body)
    toast(said)
    refresh()
  }
  const run = async (what: string, go: () => Promise<void>) => {
    setBusy(true)
    try { await go() } catch (e) { toast(`Could not ${what}: ${errorText(e)}`, { tone: "err" }) } finally { setBusy(false) }
  }
  const use = (confirm: boolean) => send("publish", `The list of ${count} can be used by aliases now`, { count, ...(confirm ? { confirm } : {}) })
  const fits = !!found.fits[count], locked = busy || isActive(job.state) || job.state === "queued"
  return (
    <div className="flex flex-col gap-4">
      <div>
        <p className="font-medium text-pretty">{found.proposed ? `Proposed: ${found.proposed} of ${int(found.n_expert ?? 512)} experts in each layer.` : "No list of these sizes stays close enough to the full model, so none is proposed."}</p>
        {found.why ? <p className="mt-1 text-sm text-pretty text-fg-2 [overflow-wrap:anywhere]">{found.why}</p> : null}
        <p className="num mt-1 text-sm text-fg-3">Version {v}{made ? `, made ${ago(made, now)}` : ""}</p>
      </div>
      <FoundTable found={found} proposed={found.proposed} />
      <div className="flex flex-col gap-3 border-t border-line pt-4">
        {used ? (
          <p className="text-sm text-pretty">
            <Badge tone="ok" className="mr-2">In use: {used.count}</Badge>
            Aliases can use it as the expert mode <span className="font-mono">{used.id}</span>. <Link to="/models" className="underline underline-offset-3 hover:text-fg-2">Choose it for an alias</Link>, under Experts.
          </p>
        ) : null}
        <div className="flex flex-wrap items-center gap-2">
          <span aria-hidden="true" className="text-sm text-fg-2">Experts in each layer</span>
          <Segmented label="Experts in each layer" value={String(count)} onChange={(n) => setPicked(Number(n))} options={counts.map((n) => ({ value: String(n), label: n }))} />
          {used?.count === count ? null : <Button size="sm" variant="primary" disabled={locked} onClick={() => (fits ? void run("use the list", () => use(false)) : setAsking("use"))}>Use the list of {count}</Button>}
          {used ? <>
            <Button size="sm" disabled={locked} onClick={() => void run("start the comparison", () => send("compare", "It is compared once the engine is idle"))}>Try it beside the full model</Button>
            <Button size="sm" variant="ghost" disabled={locked} onClick={() => setAsking("remove")}>Remove the list</Button>
          </> : <Button size="sm" variant="ghost" disabled={locked} onClick={() => setAsking("delete")}>Delete version</Button>}
        </div>
        <p className="text-sm text-pretty text-fg-3">{NOTHING_DELETED}</p>
      </div>
      {version.report ? <div className="flex flex-col gap-4 border-t border-line pt-4"><ReportView report={version.report} what="list" /></div> : null}
      {asking === "use" ? <Confirm open onOpenChange={(o) => { if (!o) setAsking(null) }} title={`Use the list of ${count} all the same?`} action="Use it all the same"
        description={`It did not pass the check. These would suffer: ${outside(found, count).map((s) => setName(s).toLowerCase()).join(", ")}.`} onConfirm={() => use(true)} /> : null}
      {asking === "remove" ? <Confirm open onOpenChange={(o) => { if (!o) setAsking(null) }} title="Remove the list?" action="Remove the list"
        description="Aliases can no longer choose it. What was measured stays here, and you can use it again." onConfirm={() => send("withdraw", "The list is removed")} /> : null}
      {asking === "delete" ? <Confirm open onOpenChange={(o) => { if (!o) setAsking(null) }} title={`Delete version ${v}?`} action="Delete version"
        description="Its lists and its table are removed from this job." onConfirm={() => send("delete", `Deleted version ${v}`)} /> : null}
    </div>
  )
}

/** Each set of texts by each size of list. */
function FoundTable({ found, proposed }: { found: Found; proposed: number | null }) {
  const counts = countsOf(found), sets = Object.keys(found.counts[counts[0]] ?? {}), { kl, top1 } = found.limits, half = found.halves?.own
  return (
    <div>
      <table className="w-full text-left text-sm">
        <caption className="pb-1 text-left font-medium">Same next word as the full model <span className="block text-sm font-normal text-pretty text-fg-3">How often the model picks the same next word with the list as with all experts, on texts it was not measured on. Below it, how far its choice of words drifts: 0 is not at all.</span></caption>
        <thead className="num text-fg-3">
          <tr className="border-b border-line"><th scope="col" className="py-1.5 pr-3 font-normal">Texts<span className="sm:hidden">, by experts in each layer</span></th>{counts.map((n) => <th key={n} scope="col" className={cn("py-1.5 pr-3 font-normal", n === proposed && "font-medium text-fg")}>{n}<span className="max-sm:hidden"> experts</span></th>)}</tr>
        </thead>
        <tbody className="num divide-y divide-line">
          {sets.map((s) => (
            <tr key={s}>
              <th scope="row" className="py-1.5 pr-3 font-normal">{setName(s)}</th>
              {counts.map((n) => {
                const m = found.counts[n]?.[s], bad = outside(found, n).includes(s)
                return <td key={n} className={cn("py-1.5 pr-3", bad && "font-medium text-warn")}>{m ? <>{(m.top1 * 100).toFixed(1)} %<span className={cn("block text-xs font-normal whitespace-nowrap", bad ? "text-warn" : "text-fg-3")}>drift {m.kl.toFixed(3)}{bad ? <span className="max-sm:block"><span className="max-sm:hidden">, </span>too far</span> : null}</span></> : "–"}</td>
              })}
            </tr>
          ))}
          <tr><th scope="row" className="py-1.5 pr-3 font-medium">Close enough</th>{counts.map((n) => <td key={n} className={cn("py-1.5 pr-3 font-medium", found.fits[n] ? "text-ok" : "text-warn")}>{found.fits[n] ? "Yes" : "No"}</td>)}</tr>
        </tbody>
      </table>
      <p className="num mt-2 text-sm text-pretty text-fg-3">
        Close enough is at least {Math.round(top1 * 100)} % the same word and a drift of at most {kl}, on every kind of text.{half != null ? ` Two halves of your texts, each measured alone, agree on ${Math.round(half * 100)} % of the list.` : ""}
      </p>
    </div>
  )
}
