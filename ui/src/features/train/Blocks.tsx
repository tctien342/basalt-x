/** What the chat changed in a job's blocks and nobody took yet, told on the job's own page: to be read, tried and used from there, also while the job waits in the queue. */
import { useState } from "react"
import { useSearchParams } from "react-router"

import { api } from "@/api/client"
import { Badge } from "@/components/ui/badge"
import { Button } from "@/components/ui/button"
import { BLOCK_CHANGE, blocksWaiting, FlowSheet, sent, useChanged, useOpenPage, type Draft, type Script } from "@/features/script"
import { int } from "@/lib/format"
import { usePoll } from "@/lib/usePoll"
import { canSetUp, hasRun, type JobDetail } from "./domain"

/** `open`: the page has no other place for blocks, so what the chat writes shows here at once. */
export function BlocksWaiting({ job, refresh, open = false }: { job: JobDetail; refresh(): void; open?: boolean }) {
  const place = { for: "lora" as const, job: job.id }, [reading, setReading] = useState(false), [, setSearch] = useSearchParams()
  const feed = usePoll(`train-blocks-${job.id}`, async () => (await api.scripts.read(place)) as Draft, { intervalMs: 10_000 })
  useChanged((c) => { if (c.job === job.id || c.place?.job === job.id) feed.refresh() })
  const queued = job.state === "queued" && !hasRun(job), can = queued || (canSetUp(job.state) && job.state !== "preparing")
  useOpenPage(open && can ? { place, name: `the page of the training job ${job.id}`, showScript: () => setReading(true) } : null)

  const use = async (script: Script | null) => {
    const make = () => api.train.act(job.id, "data", { ...(script ? { script: sent(script) } : {}), ...(job.data?.eval_share ? { eval_share: job.data.eval_share } : {}), ...(job.data?.source !== "mix" && job.data?.limit ? { limit: job.data.limit } : {}) })
    if (queued) {
      await api.train.act(job.id, "unqueue")
      try { await make() } catch (e) { await api.train.act(job.id, "queue"); throw e }     // as it was
    } else await make()
    refresh(); feed.refresh()
    setSearch(queued ? { step: "review", back: "queue" } : { step: "review" })
  }
  const waiting = feed.data ? blocksWaiting(feed.data, job.data?.script?.sha) : null
  const sheet = reading ? <FlowSheet place={place} rows={job.data?.prepared?.in ?? job.data?.rows ?? undefined} action="Use and prepare" use={use} onClose={() => { setReading(false); feed.refresh() }} /> : null
  if (!waiting || job.state === "preparing") return sheet
  const { changes, taken } = waiting, n = changes.length, one = n === 1
  return (
    <>
      <section aria-label="Changes to the blocks" className="mb-4 flex flex-wrap items-center gap-x-4 gap-y-3 rounded-md border border-warn/50 bg-raised px-4 py-3">
        <div className="flex min-w-0 flex-1 basis-80 flex-col gap-2">
          <p role="status" className="font-medium">{taken ? "Your block changes are not in the data yet" : `The assistant made ${int(n)} ${one ? "change" : "changes"} to the blocks. ${one ? "It waits" : "They wait"} for your OK`}</p>
          {taken ? null : <ul className="flex flex-col gap-1 text-sm text-fg-2">{changes.map((c, i) => <li key={i} className="flex items-center gap-2"><Badge tone={c.what === "gone" ? "err" : c.what === "new" ? "ok" : "neutral"}>{BLOCK_CHANGE[c.what]}</Badge><span className="min-w-0 [overflow-wrap:anywhere]">{c.name}</span></li>)}</ul>}
          <p className="text-sm text-pretty text-fg-3">{!can ? "This run goes on with the data it has. You can use them when it is over."
            : queued ? "Without them the run uses the data as it is now. To prepare it again the job leaves the queue; one click puts it back."
              : "Try them on a few rows, then prepare the data again."}</p>
        </div>
        {can ? <Button variant="primary" onClick={() => setReading(true)}>{taken ? "Try and use them" : one ? "Look at the change" : "Look at the changes"}</Button> : null}
      </section>
      {sheet}
    </>
  )
}
