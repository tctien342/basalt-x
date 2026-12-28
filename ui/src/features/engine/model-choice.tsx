import { useState } from "react"

import { api } from "@/api/client"
import { Progress } from "@/components/motion"
import { Badge } from "@/components/ui/badge"
import { Button } from "@/components/ui/button"
import { Confirm } from "@/components/ui/overlay"
import { ErrorNote, Panel } from "@/components/ui/panel"
import { bytes } from "@/lib/format"
import { usePoll } from "@/lib/usePoll"
import { message } from "./copy"
import { asks, asksFetch, fetching, progress, readChoice, type Choice } from "./model-choice-data"

/** Which of the models of the config file the engine runs, fetched first when its file is not on the disk; nothing on a server with only one. */
export function ModelChoicePanel({ live, loading }: { live: boolean; loading: boolean }) {
  const feed = usePoll("model-choice", async () => readChoice(await api.modelChoice.state().catch((e) => { if ((e as { status?: number }).status === 404) return null; throw e })), { intervalMs: 3000 })
  const [ask, setAsk] = useState<Choice | null>(null), [error, setError] = useState("")
  const c = feed.data
  if (!c || c.models.length < 2) return null
  const send = (ask: Promise<unknown>) => { setError(""); ask.then(() => feed.refresh()).catch((e) => setError(message(e))) }
  const choose = (name: string, fetch?: boolean) => send(api.modelChoice.set(name, fetch)), discard = () => send(api.modelChoice.discard())
  const f = c.fetch, under = !!f && f.phase !== "failed", busy = !live || loading || c.trial || !!c.switching || under, says = progress(c)
  return (
    <Panel title="Choose a model" note="One runs at a time">
      {error ? <div className="mb-3"><ErrorNote action={<Button size="sm" onClick={() => setError("")}>Dismiss</Button>}>The model was not changed: {error}</ErrorNote></div> : null}
      {c.failed ? <div className="mb-3"><ErrorNote action={<Button size="sm" onClick={() => choose(c.model)}>Dismiss</Button>}>{c.failed.model} did not start, so {c.model} is back: {c.failed.why}</ErrorNote></div> : null}
      {says ? (
        <div role="status" className="mb-3 flex flex-wrap items-center justify-between gap-3">
          <p className="min-w-0 text-base text-fg">{says}</p>
          {c.switching && !["stopping", "changing"].includes(c.switching.phase) ? <Button size="sm" onClick={() => choose(c.model)}>Keep {c.model}</Button> : null}
        </div>
      ) : null}
      {f && under ? (
        <div className="mb-3">
          <div className="flex flex-wrap items-center justify-between gap-3">
            <p className="num min-w-0 flex-1 basis-64 text-base text-fg">{fetching(f)}</p>
            <Button size="sm" disabled={f.phase === "stopping"} onClick={discard}>Cancel download</Button>
          </div>
          <Progress value={f.bytes ? f.have / f.bytes : null} label={`Download of ${f.model}`} className="mt-2" />
        </div>
      ) : null}
      {f && !under ? (
        <div className="mb-3"><ErrorNote action={<><Button size="sm" disabled={busy} onClick={() => choose(f.model, true)}>{f.have ? "Go on" : "Try again"}</Button><Button size="sm" onClick={discard}>{f.have ? "Delete what is there" : "Dismiss"}</Button></>}>
          {f.model} was not fetched: {f.why}.{f.have ? ` ${bytes(f.have)} of it are still on the disk.` : ""}
        </ErrorNote></div>
      ) : null}
      <ul className="divide-y divide-line">
        {c.models.map((m) => (
          <li key={m.name} className="flex flex-wrap items-center gap-x-4 gap-y-2 py-3 first:pt-1 last:pb-0">
            <div className="min-w-0 flex-1 basis-64">
              <p className="text-lg font-medium break-words">{m.name}</p>
              {m.about ? <p className="text-base text-pretty text-fg-2">{m.about}</p> : null}
              <p className="text-sm break-all text-fg-3">{m.file}, <span className="break-normal">{m.bytes !== null ? bytes(m.bytes) : m.source ? `not on the disk, ${bytes(m.source.bytes)} to fetch` : "the file is not there"}</span></p>
              {m.alias && m.alias !== m.name ? <p className="text-sm break-all text-fg-3">Requests call it {m.alias}</p> : null}
              {m.lacks.length ? <p className="mt-1 text-sm text-fg-2">Not available with it: {m.lacks.join(", ")}</p> : null}
            </div>
            {m.name === c.model ? <Badge tone="ok">In use</Badge> : <Button disabled={busy || (m.bytes === null && !m.source)} onClick={() => setAsk(m)}>{m.source ? "Fetch and use" : "Use this model"}</Button>}
          </li>
        ))}
      </ul>
      <Confirm open={!!ask} onOpenChange={(o) => { if (!o) setAsk(null) }} title={ask?.source ? `Fetch ${ask.name}, ${bytes(ask.source.missing)}?` : `Change to ${ask?.name}?`} danger={false} action={ask?.source ? "Fetch and change" : "Change model"}
        description={<>{ask?.source ? asksFetch(c.model, ask.source) : asks(c.model, ask)}{ask?.lacks.length ? <span className="mt-2 block">Not available with {ask.name}: {ask.lacks.join(", ")}</span> : null}</>}
        onConfirm={() => { if (ask) choose(ask.name, !!ask.source) }} />
    </Panel>
  )
}
