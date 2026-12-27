import { useState } from "react"

import { api } from "@/api/client"
import { Badge } from "@/components/ui/badge"
import { Button } from "@/components/ui/button"
import { Confirm } from "@/components/ui/overlay"
import { ErrorNote, Panel } from "@/components/ui/panel"
import { usePoll } from "@/lib/usePoll"
import { message } from "./copy"
import { asks, progress, readChoice, type Choice } from "./model-choice-data"

/** Which of the installed models the engine runs; nothing on a server with only one. */
export function ModelChoicePanel({ live, loading }: { live: boolean; loading: boolean }) {
  const feed = usePoll("model-choice", async () => readChoice(await api.modelChoice.state().catch((e) => { if ((e as { status?: number }).status === 404) return null; throw e })), { intervalMs: 3000 })
  const [ask, setAsk] = useState<Choice | null>(null), [error, setError] = useState("")
  const c = feed.data
  if (!c || c.models.length < 2) return null
  const choose = (name: string) => { setError(""); api.modelChoice.set(name).then(() => feed.refresh()).catch((e) => setError(message(e))) }
  const busy = !live || loading || c.trial || !!c.switching, says = progress(c)
  return (
    <Panel title="Choose a model" note="One runs at a time">
      {error ? <div className="mb-3"><ErrorNote action={<Button size="sm" onClick={() => setError("")}>Dismiss</Button>}>The model was not changed: {error}</ErrorNote></div> : null}
      {c.failed ? <div className="mb-3"><ErrorNote action={<Button size="sm" onClick={() => choose(c.model)}>Dismiss</Button>}>{c.failed.model} did not start, so {c.model} is back: {c.failed.why}</ErrorNote></div> : null}
      {says ? (
        <div role="status" className="mb-3 flex flex-wrap items-center justify-between gap-3">
          <p className="min-w-0 text-base text-fg">{says}</p>
          {c.switching && !c.switching.stopping ? <Button size="sm" onClick={() => choose(c.model)}>Keep {c.model}</Button> : null}
        </div>
      ) : null}
      <ul className="divide-y divide-line">
        {c.models.map((m) => (
          <li key={m.name} className="flex flex-wrap items-center gap-x-4 gap-y-2 py-3 first:pt-1 last:pb-0">
            <div className="min-w-0 flex-1 basis-64">
              <p className="text-lg font-medium break-all">{m.name}</p>
              <p className="text-sm break-all text-fg-3">{m.file}{m.bytes === null ? ", the file is not there" : `, ${(m.bytes / 1024 ** 3).toFixed(1)} GiB`}</p>
              {m.lacks.length ? <p className="mt-1 text-sm text-fg-2">Not available with it: {m.lacks.join(", ")}</p> : null}
            </div>
            {m.name === c.model ? <Badge tone="ok">In use</Badge> : <Button disabled={busy || m.bytes === null} onClick={() => setAsk(m)}>Use this model</Button>}
          </li>
        ))}
      </ul>
      <Confirm open={!!ask} onOpenChange={(o) => { if (!o) setAsk(null) }} title={`Change to ${ask?.name}?`} danger={false} action="Change model"
        description={<>{asks(c.model)}{ask?.lacks.length ? <span className="mt-2 block">Not available with {ask.name}: {ask.lacks.join(", ")}</span> : null}</>}
        onConfirm={() => { if (ask) choose(ask.name) }} />
    </Panel>
  )
}
