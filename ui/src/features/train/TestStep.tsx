/** Step 3: the prompts the finished adapter is judged on. The model writes them; the operator may change them. */
import { useState } from "react"
import { IconChevronRight, IconPlus, IconTrash } from "@tabler/icons-react"

import { api } from "@/api/client"
import { WhoDoes } from "@/features/engine/helper-panel"
import { Status } from "@/components/ui/badge"
import { Button, IconButton } from "@/components/ui/button"
import { Field, Input, Textarea } from "@/components/ui/fields"
import { Confirm } from "@/components/ui/overlay"
import { Empty, ErrorNote, Panel } from "@/components/ui/panel"
import { toast } from "@/components/ui/toast"
import { errorText } from "@/features/models/domain"
import { promptText, type JobDetail } from "./domain"
import { useUnsaved } from "./unsaved"

export function TestStep({ job, refresh, next }: { job: JobDetail; refresh(): void; next(): void }) {
  const kept = (job.prompts ?? []).map(promptText)
  const [edited, setEdited] = useState<string[] | null>(null), [count, setCount] = useState("40")
  const [busy, setBusy] = useState(false), [error, setError] = useState(""), [again, setAgain] = useState(false)
  const { dialog } = useUnsaved(edited !== null)
  const list = edited ?? kept, n = Number(count), writing = job.state === "preparing"
  const run = async (go: () => Promise<void>) => {
    setBusy(true); setError("")
    try { await go() } catch (e) { setError(errorText(e)) } finally { setBusy(false) }
  }
  const build = async () => {
    await api.train.act(job.id, "testset", { count: n })
    setEdited(null); refresh()
  }
  const save = () => run(async () => {
    await api.train.act(job.id, "testset", { prompts: list.map((p) => p.trim()).filter(Boolean) })
    toast("Saved the test prompts")
    setEdited(null); refresh()
  })
  const counter = (
    <Field label="How many prompts">
      {(c) => <Input {...c} inputMode="numeric" className="num w-28" value={count} onChange={(e) => setCount(e.target.value)} />}
    </Field>
  )
  const countOk = Number.isInteger(n) && n >= 1
  return (
    <>
      <Panel title="Test set" note="Prompts it is judged on, and never learns from" actions={writing ? <Status tone="read" live className="text-sm">Writing</Status> : null}>
        <div className="flex flex-col gap-3">
          <p className="text-sm text-pretty text-fg-3">
            After training, the model without and with the adapter answers each of these, and the model judges the pairs without knowing which is which.
            A fixed set of general, code and tool-call checks runs beside them.
          </p>
          <WhoDoes jobs={["train-prompts", "train-judge"]} />
          {writing ? <p role="status" className="text-sm text-fg-2">{job.why || "The model is writing. It gives way to your requests; you can leave this page."}</p> : null}
          {list.length ? (
            <>
              <ol aria-label="Test prompts" className="max-h-120 divide-y divide-line overflow-y-auto rounded-md border border-line">
                {list.map((p, i) => (
                  <li key={i} className="flex items-start gap-2 px-2 py-2">
                    <span aria-hidden="true" className="num w-6 pt-2 text-right text-sm text-fg-3">{i + 1}</span>
                    <Textarea aria-label={`Test prompt ${i + 1}`} rows={2} className="field-sizing-content min-h-12 flex-1 resize-none" value={p} onChange={(e) => setEdited(list.map((x, k) => (k === i ? e.target.value : x)))} />
                    <IconButton label={`Remove prompt ${i + 1}`} size="sm" onClick={() => setEdited(list.filter((_, k) => k !== i))}><IconTrash /></IconButton>
                  </li>
                ))}
              </ol>
              <div className="flex flex-wrap items-end gap-2">
                <Button onClick={() => setEdited([...list, ""])}><IconPlus />Add a prompt</Button>
                {edited ? <><Button variant="primary" disabled={busy} onClick={() => void save()}>Save prompts</Button><Button disabled={busy} onClick={() => setEdited(null)}>Discard</Button></> : null}
                <Button variant="ghost" className="ml-auto" disabled={busy || writing} onClick={() => setAgain(true)}>Write them again</Button>
              </div>
            </>
          ) : writing ? null : (
            <Empty title="No test prompts yet" className="py-6">The model writes them from your goal and a sample of the data.</Empty>
          )}
          {!list.length && !writing ? (
            <form onSubmit={(e) => { e.preventDefault(); if (countOk && !busy) void run(build) }} className="flex flex-wrap items-end justify-center gap-2">
              {counter}
              <Button type="submit" variant="primary" disabled={!countOk || busy}>Build with the model</Button>
              <Button onClick={() => setEdited([""])}>Write my own</Button>
            </form>
          ) : null}
          {error ? <ErrorNote>{error}</ErrorNote> : null}
        </div>
      </Panel>
      <div className="flex justify-end pr-14 md:pr-0"><Button variant={kept.length ? "primary" : "secondary"} onClick={next} disabled={edited !== null}>Next: settings<IconChevronRight /></Button></div>
      {again ? <Confirm open onOpenChange={setAgain} title="Write the prompts again?" description={`The ${list.length} prompts shown here are replaced.`} action="Replace prompts" danger={false} onConfirm={build} /> : null}
      {dialog}
    </>
  )
}
