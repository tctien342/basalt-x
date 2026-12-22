import { useState } from "react"
import { useNavigate } from "react-router"

import { api } from "@/api/client"
import { Status } from "@/components/ui/badge"
import { toast } from "@/components/ui/toast"
import { errorText } from "@/features/models/domain"
import { int, tokens } from "@/lib/format"
import { usePoll } from "@/lib/usePoll"
import { issueText, rowLines, stateWord, VERB_WORDS, type DataInfo, type Overview, type Verb } from "./domain"

let training = false        // one feed, several readers: the cadence follows its last answer

/** The job list and the runner: every second while a job runs, else every three. */
export function useOverview() {
  return usePoll("train", async () => {
    const got = (await api.train.overview()) as Overview
    training = got.runner?.state === "training"
    return got
  }, { intervalMs: () => (training ? 1000 : 3000) })
}

export function JobState({ state, mode, className }: { state: string; mode?: string | null; className?: string }) {
  const { word, tone, live } = stateWord(state, mode)
  return <Status tone={tone} live={live} className={className}>{word}</Status>
}

const DONE: Partial<Record<Verb, string>> = {
  start: "Starting", pause: "Pausing", resume: "Going on with", stop: "Stopped", queue: "Queued", unqueue: "Removed from the queue:", duplicate: "Duplicated", delete: "Deleted",
}

/** Runs one job action, says how it went and reads again. Returns whether it worked. */
export function useAct(refresh: () => void) {
  const [busy, setBusy] = useState(false), navigate = useNavigate()
  const act = async (job: { id: string; name: string }, verb: Verb): Promise<boolean> => {
    setBusy(true)
    try {
      const got = (await api.train.act(job.id, verb)) as { id?: string } | null
      toast(`${DONE[verb]} ${job.name}`)
      refresh()
      if (verb === "delete") void navigate("/models/training")
      if (verb === "duplicate" && got?.id) void navigate(`/models/training/${encodeURIComponent(got.id)}`)
      return true
    } catch (e) {
      toast(`Could not ${VERB_WORDS[verb].toLowerCase()} ${job.name}: ${errorText(e)}`, { tone: "err" })
      return false
    } finally {
      setBusy(false)
    }
  }
  return { act, busy }
}

/** Rows as their chat turns (or columns), a few lines each. */
export function Rows({ rows, label }: { rows: Record<string, unknown>[]; label: string }) {
  if (!rows.length) return <p className="text-sm text-fg-3">No rows to show.</p>
  return (
    <ol aria-label={label} className="max-h-96 divide-y divide-line overflow-y-auto rounded-md border border-line" tabIndex={0}>
      {rows.map((row, i) => (
        <li key={i} className="px-3 py-2">
          <dl className="grid grid-cols-[auto_minmax(0,1fr)] gap-x-3 gap-y-1 text-sm">
            {rowLines(row).map(([who, text], k) => (
              <div key={k} className="contents">
                <dt className="max-w-32 truncate text-fg-3">{who}</dt>
                <dd className="line-clamp-4 whitespace-pre-wrap [overflow-wrap:anywhere]">{text || <span className="text-err">empty</span>}</dd>
              </div>
            ))}
          </dl>
        </li>
      ))}
    </ol>
  )
}

/** How long the examples are, in tokens. */
export function Histogram({ bars }: { bars: [number, number][] }) {
  const most = Math.max(1, ...bars.map((b) => b[1]))
  return (
    <figure>
      <div role="img" aria-label={`Example lengths in tokens: ${bars.map(([to, n]) => `${int(n)} up to ${tokens(to)}`).join(", ")}`} className="flex h-20 items-end gap-px">
        {bars.map(([to, n]) => <div key={to} title={`${int(n)} rows up to ${tokens(to)} tokens`} className="min-h-px flex-1 bg-fg-3" style={{ height: `${(n / most) * 100}%` }} />)}
      </div>
      <figcaption className="num mt-1 flex justify-between text-xs text-fg-3"><span>Short</span><span>{tokens(bars.at(-1)?.[0])} tokens</span></figcaption>
    </figure>
  )
}

/** What the prepared data holds and what is wrong with it. */
export function DataSummary({ data }: { data: DataInfo }) {
  const facts: [string, string][] = [["Rows", int(data.rows)], ["Learns from", int(data.train)], ["Checked against", int(data.eval)], ["Tokens", tokens(data.tokens)]]
  const issues = data.issues ?? []
  return (
    <div className="flex flex-col gap-3">
      <dl className="grid grid-cols-2 gap-x-4 gap-y-2 sm:grid-cols-4">
        {facts.map(([label, value]) => <div key={label}><dt className="text-sm text-fg-3">{label}</dt><dd className="num text-lg font-medium">{value}</dd></div>)}
      </dl>
      {issues.length ? (
        <ul aria-label="Problems found in the data" className="rounded-md bg-warn/10 px-3 py-2 text-sm text-warn">
          {issues.map((i, k) => <li key={k} className="[overflow-wrap:anywhere]">{issueText(i)}</li>)}
        </ul>
      ) : data.rows ? <p className="text-sm text-fg-3">No problems found.</p> : null}
      {data.histogram?.length ? <Histogram bars={data.histogram} /> : null}
    </div>
  )
}
