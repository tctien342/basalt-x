/** "Auto generate": the dialog that starts the job, and the strip that follows it (serve/engine/lora_writer.py). */
import { useState } from "react"
import { Link } from "react-router"
import { IconCheck, IconX } from "@tabler/icons-react"
import { cn } from "cn"

import { api } from "@/api/client"
import { WhoDoes } from "@/features/engine/helper-panel"
import { Outcome, Progress, Rows } from "@/components/motion"
import { Status } from "@/components/ui/badge"
import { Button, IconButton } from "@/components/ui/button"
import { Textarea } from "@/components/ui/fields"
import { Confirm, Modal } from "@/components/ui/overlay"
import { toast } from "@/components/ui/toast"
import { StillTesting } from "./bits"
import { errorText, MAX_DESCRIPTION, testingAmong, type Adapter, type AliasesData, type AutoJob } from "./domain"

export function AutoDialog({ first = "", onClose, onStarted }: { first?: string; onClose(): void; onStarted(): void }) {
  const [text, setText] = useState(first), [busy, setBusy] = useState(false), [error, setError] = useState("")
  const start = async () => {
    setBusy(true); setError("")
    try { await api.lora.startAuto({ description: text.trim() }); onStarted() } catch (e) { setError(errorText(e)); setBusy(false) }
  }
  return (
    <Modal size="medium" open onOpenChange={(o) => { if (!o && !busy) onClose() }} title="Auto generate an alias"
      description="Say what the alias is for. The model picks adapters, writes the instructions and tries it. The result is a testing alias, which clients do not see until you make it live."
      footer={<><Button onClick={onClose} disabled={busy}>Cancel</Button><Button variant="primary" disabled={busy || !text.trim()} onClick={() => void start()}>Confirm</Button></>}>
      <Textarea aria-label="What the alias is for" autoFocus rows={5} maxLength={MAX_DESCRIPTION} className="field-sizing-content max-h-72 min-h-32"
        placeholder="For example: a patient maths tutor for secondary school pupils who answers in the pupil's language." value={text} onChange={(e) => setText(e.target.value)} />
      <div className="mt-2"><WhoDoes jobs={["lora-alias"]} /></div>
      {error ? <p role="alert" className="mt-2 text-sm text-err">{error}</p> : null}
    </Modal>
  )
}

export function AutoStrip({ job, aliases, adapters, onChange, onRetry }: {
  job: AutoJob; aliases: AliasesData | undefined; adapters: Adapter[] | undefined; onChange(): void; onRetry(description: string): void
}) {
  const [discard, setDiscard] = useState(false)
  const running = job.state === "running", failed = job.state === "failed"
  const row = aliases?.aliases.find((a) => a.name === job.alias)
  const dismiss = async () => {
    try { await api.lora.dismissAuto(); onChange() } catch (e) { toast(`Could not dismiss: ${errorText(e)}`, { tone: "err" }) }
  }
  const makeLive = async () => {
    try { await api.lora.updateAlias(job.alias!, { status: "live" }); toast(`${job.alias} is live`); onChange() } catch (e) { toast(`Could not make it live: ${errorText(e)}`, { tone: "err" }) }
  }
  return (
    <section aria-label="Auto generate" className={cn("arrive hud hud-solid px-4 py-3", failed ? "border-err/50" : "border-line-strong")}>
      <div className="flex items-center gap-3">
        {running ? <Status tone="read" live className="font-medium">Auto generate</Status> : <span className="flex items-center gap-2 font-medium"><Outcome ok={!failed} />Auto generate</span>}
        <span className="text-sm text-fg-3" role="status">{running ? job.step : failed ? "Failed" : "Done"}</span>
        {running ? null : <IconButton label="Dismiss" size="sm" className="ml-auto" onClick={() => void dismiss()}><IconX /></IconButton>}
      </div>
      <p className="mt-1 line-clamp-2 text-sm text-fg-2 [overflow-wrap:anywhere]" title={job.description}>{job.description}</p>
      {running ? (
        <>
        <div className="mt-2.5"><Progress value={null} label="Generating the alias" className="bg-read" /></div>
        <Rows as="ol" className="mt-2 flex flex-col gap-0.5 text-sm">
          {job.steps.map((step, i) => (
            <li key={i} className={cn("flex items-start gap-2", i === job.steps.length - 1 ? "text-fg" : "text-fg-3")}>
              <span aria-hidden="true" className="mt-0.5 w-4 shrink-0 text-center">{i === job.steps.length - 1 ? "›" : <IconCheck className="size-4" />}</span>{step}
            </li>
          ))}
        </Rows>
        </>
      ) : null}
      {running ? <p className="mt-1.5 text-sm text-fg-3">It waits for other requests to finish first. You can leave this page.</p> : null}
      {failed ? <p role="alert" className="mt-2 text-sm text-err [overflow-wrap:anywhere]">{job.error}</p> : null}
      {job.state === "done" ? (
        <>
          <p className="mt-2 font-medium [overflow-wrap:anywhere]">{job.alias}{row ? <span className="ml-2 text-sm font-normal text-fg-3">{row.status === "live" ? "Live" : "Testing, hidden"}</span> : null}</p>
          {job.why ? <p className="text-sm text-pretty text-fg-2">{job.why}</p> : null}
          {job.warnings.map((w) => <p key={w} className="text-sm text-warn [overflow-wrap:anywhere]">{w}</p>)}
        </>
      ) : null}
      {!running && job.tests.length ? (
        <details className="mt-2 text-sm">
          <summary className="cursor-pointer text-fg-2 hover:text-fg">{job.tests.length} test {job.tests.length === 1 ? "prompt" : "prompts"} and replies</summary>
          <dl className="mt-1.5 flex max-h-72 flex-col gap-2 overflow-y-auto">
            {job.tests.map((t, i) => (
              <div key={i}>
                <dt className="font-medium [overflow-wrap:anywhere]">{t.prompt}</dt>
                <dd className="whitespace-pre-wrap text-fg-2 [overflow-wrap:anywhere]">{t.reply || "(empty)"}</dd>
              </div>
            ))}
          </dl>
        </details>
      ) : null}
      {row?.status === "live" ? <StillTesting ids={testingAmong(row.adapters, adapters)} aliases={aliases?.aliases} adapters={adapters} onChange={onChange} className="mt-2" /> : null}
      {job.state === "done" && aliases && !row ? <p className="mt-2 text-sm text-fg-3">The alias has been deleted.</p> : null}
      {running ? null : (
        <div className="mt-3 flex flex-wrap gap-2">
          {failed ? <Button size="sm" onClick={() => onRetry(job.description)}>Try again</Button> : null}
          {row ? <>
            <Link to={`/models/aliases/${encodeURIComponent(row.name)}`} className="inline-flex h-7 items-center rounded-md border border-line-strong bg-surface px-2.5 text-sm font-medium hover:bg-hover">Open</Link>
            {row.status === "testing" ? <>
              <Button size="sm" variant="primary" onClick={() => void makeLive()}>Make live</Button>
              <Button size="sm" variant="danger" onClick={() => setDiscard(true)}>Discard</Button>
            </> : null}
          </> : null}
        </div>
      )}
      {discard && job.alias ? <Confirm open onOpenChange={setDiscard} title={`Discard ${job.alias}?`} description="The generated alias is deleted." action="Discard alias"
        onConfirm={async () => { await api.lora.deleteAlias(job.alias!); await api.lora.dismissAuto(); onChange() }} /> : null}
    </section>
  )
}
