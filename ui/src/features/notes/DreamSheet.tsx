import { useState } from "react"
import { IconChevronRight } from "@tabler/icons-react"

import { ApiError } from "@/api/client"
import type { DreamRun, DreamState, DreamStep, NoteRevision } from "@/api/types"
import { Badge, Status } from "@/components/ui/badge"
import { Button } from "@/components/ui/button"
import { Confirm, Sheet } from "@/components/ui/overlay"
import { ErrorNote, Skeleton } from "@/components/ui/panel"
import { WhoDoes } from "@/features/engine/helper-panel"
import { toOwn } from "@/features/train/domain"
import { duration, int, isNum } from "@/lib/format"
import { message, useLoad } from "./data"
import { changes, counts, dateTime, nextRun, plural, runEpoch, runResult, total } from "./model"
import { ChangeList, OPS } from "./Life"
import { useNotes } from "./space"

interface Props {
  open: boolean
  onOpenChange(open: boolean): void
  dream: DreamState
  runs: DreamRun[] | undefined
  runsError: unknown
  /** Something was written: fetch again. */
  onChanged(): void
}

const summary = "flex list-none items-center gap-2 rounded-sm [&::-webkit-details-marker]:hidden"
const chevron = <IconChevronRight aria-hidden="true" className="size-4 shrink-0 text-fg-3 transition-transform group-open:rotate-90" />

export function DreamSheet({ open, onOpenChange, dream, runs, runsError, onChanged }: Props) {
  const notes = useNotes()
  const [said, setSaid] = useState<{ text: string; bad?: boolean } | null>(null), [busy, setBusy] = useState(false)
  const [undoing, setUndoing] = useState<DreamRun | null>(null)

  const act = async (ask: () => Promise<string>) => {
    setBusy(true); setSaid(null)
    try { setSaid({ text: await ask() }) } catch (e) {
      // 409 says why in `skipped`
      const skipped = e instanceof ApiError ? (e.data as { skipped?: string } | null)?.skipped : undefined
      setSaid({ text: skipped ? `Not started: ${skipped}.` : message(e), bad: true })
    } finally { setBusy(false); onChanged() }
  }
  const run = () => act(async () => { await notes.dream.run({}); return "Dream started." })
  const cancel = () => act(async () => ((await notes.dream.cancel()).cancelled ? "Cancelling the run." : "There is no run to cancel."))
  const next = nextRun(dream), hours = dream.window?.split("-").map((h) => toOwn(h, dream.tz ?? ""))

  return (
    <Sheet open={open} onOpenChange={(o) => { if (!o) setSaid(null); onOpenChange(o) }} title="Dream" description="At night a model tidies the notes: it merges duplicates, rewrites, moves them to the right project." className="max-w-140">
      <p className="flex flex-wrap items-center gap-x-3">
        <Status tone={dream.active ? "ember" : "neutral"} live={dream.active} className="font-medium">{dream.active ? "Running" : "Idle"}</Status>
        <span className="text-fg-2">{dream.active ? [dream.step, isNum(dream.started) ? `since ${dateTime(dream.started)}` : ""].filter(Boolean).join(", ") : next ? `Next run ${next}` : ""}</span>
      </p>
      <p className="mt-1 text-sm text-fg-3">Runs {hours ? `between ${hours.join(" and ")} your time` : "at night"} after {int(dream.idle_min)} minutes without requests; the helper does not wait for the engine.</p>
      <WhoDoes jobs={["notes-dream"]} />
      <div className="mt-3 flex gap-2">
        {dream.active ? <Button autoFocus variant="danger" onClick={() => void cancel()} disabled={busy}>Cancel run</Button> : <Button autoFocus onClick={() => void run()} disabled={busy}>Run now</Button>}
      </div>
      {said ? <p role="status" className={said.bad ? "mt-2 text-sm text-err" : "mt-2 text-sm text-fg-2"}>{said.text}</p> : null}

      <h3 className="mt-6 mb-1 font-semibold">Past runs</h3>
      {runsError ? <ErrorNote>Past runs could not be read: {message(runsError)}</ErrorNote> : null}
      {!runs ? (runsError ? null : <Skeleton className="h-20" />) : runs.length === 0 ? <p className="text-sm text-fg-3">No run yet. The first one appears here after tonight, or press Run now.</p> : (
        <ul className="divide-y divide-line border-t border-line">{runs.map((r) => <Run key={r.run} run={r} onUndo={() => setUndoing(r)} />)}</ul>
      )}
      <Confirm open={undoing !== null} onOpenChange={(o) => { if (!o) setUndoing(null) }} title="Undo this dream run" action="Undo run"
        description={undoing ? `The ${plural(total(undoing.applied), "change")} of ${dateTime(runEpoch(undoing.run))} are taken back.` : ""}
        onConfirm={async () => {
          const out = await notes.undo({ batch: undoing!.run })
          setSaid({ text: `Run undone: ${plural(out.reverted ?? 0, "change")} taken back.` })
          onChanged()
        }} />
    </Sheet>
  )
}

function Run({ run: r, onUndo }: { run: DreamRun; onUndo(): void }) {
  const [open, setOpen] = useState(false)
  const applied = total(r.applied) > 0
  const facts = [
    [
      r.steps ? `${r.steps.filter((s) => s.status !== "skipped").length} of ${r.steps.length} steps ran` : "",
      r.left_alone ? `${int(r.left_alone)} ${r.left_alone === 1 ? "category" : "categories"} left alone, nothing had changed` : "",
      r.calls ? plural(r.calls, "model call") : "",
      r.tokens_in || r.tokens_out ? `${int(r.tokens_in ?? 0)} tokens in, ${int(r.tokens_out ?? 0)} out` : "",
      isNum(r.seconds) ? `${duration(r.seconds)} in all` : "",
    ].filter(Boolean).join(", "),
    [
      isNum(r.notes_before) && isNum(r.notes_after) ? `Notes ${int(r.notes_before)} → ${int(r.notes_after)}` : "",
      isNum(r.global_before) && isNum(r.global_after) ? `global block ${int(r.global_before)} → ${int(r.global_after)} tokens` : "",
    ].filter(Boolean).join(", "),
    counts(r.applied) ? `Applied: ${counts(r.applied)}` : "",
    counts(r.refused) ? `Refused: ${counts(r.refused)}` : "",
  ].filter(Boolean)
  return (
    <li>
      <details className="group" onToggle={(e) => setOpen(e.currentTarget.open)}>
        <summary className={`${summary} min-h-11 py-1.5`}>
          {chevron}
          <span className="min-w-0 flex-1"><span className="num block font-medium">{dateTime(runEpoch(r.run))}</span><span className="block text-sm text-fg-3">{runResult(r)}</span></span>
          {r.undone ? <Badge>Undone</Badge> : null}
          {r.cancelled ? <Badge tone="warn">Cancelled</Badge> : null}
        </summary>
        {open ? (
          <div className="pb-3 pl-6">
            <div className="num text-sm text-fg-2">{facts.map((f) => <p key={f}>{f}</p>)}</div>
            {r.steps?.length ? <ul className="mt-2 divide-y divide-line">{r.steps.map((s, i) => <Step key={i} step={s} />)}</ul> : null}
            {applied ? <Button size="sm" variant="danger" className="mt-3" disabled={r.undone} onClick={onUndo}>{r.undone ? "Undone" : "Undo run"}</Button> : null}
            {applied ? <Ops run={r.run ?? ""} /> : null}
          </div>
        ) : null}
      </details>
    </li>
  )
}

const STEP: Record<string, { word: string; tone: "ok" | "neutral" | "warn" | "err" }> = {
  done: { word: "Done", tone: "ok" }, skipped: { word: "Skipped", tone: "neutral" }, cancelled: { word: "Cancelled", tone: "warn" }, failed: { word: "Failed", tone: "err" },
}

function Step({ step: s }: { step: DreamStep }) {
  const st = STEP[s.status ?? ""] ?? { word: s.status ?? "", tone: "neutral" as const }
  const facts = [
    s.why, s.calls ? plural(s.calls, "call") : "", s.tokens_in || s.tokens_out ? `${int(s.tokens_in ?? 0)} tokens in, ${int(s.tokens_out ?? 0)} out` : "",
    s.calls && isNum(s.ms) ? duration(s.ms / 1000) : "", counts(s.applied) ? `applied ${counts(s.applied)}` : "", counts(s.refused) ? `refused ${counts(s.refused)}` : "",
  ].filter(Boolean)
  return (
    <li className="py-1.5 text-sm">
      <p className="flex items-center justify-between gap-3"><span className="min-w-0 break-words">{s.name}</span><Status tone={st.tone} className="text-fg-2">{st.word}</Status></p>
      {facts.length ? <p className="num text-fg-3">{facts.join(", ")}</p> : null}
    </li>
  )
}

/** What one run changed, fetched when the run is first opened. */
function Ops({ run }: { run: string }) {
  const notes = useNotes()
  const [open, setOpen] = useState(false)
  const { data, error } = useLoad(open ? run : null, run, () => notes.batch(run))
  const title = (r: NoteRevision) => String(r.after?.title ?? r.before?.title ?? r.after?.slug ?? r.before?.slug ?? "")
  return (
    <details className="group/ops mt-2" onToggle={(e) => setOpen(e.currentTarget.open)}>
      <summary className="flex min-h-9 list-none items-center gap-1.5 rounded-sm text-sm font-medium [&::-webkit-details-marker]:hidden">
        <IconChevronRight aria-hidden="true" className="size-4 text-fg-3 transition-transform group-open/ops:rotate-90" />Every change
      </summary>
      {error ? <ErrorNote>{message(error)}</ErrorNote> : null}
      {!data ? (error ? null : <Skeleton className="h-10" />) : !data.revs?.length ? <p className="text-sm text-fg-3">No changes recorded.</p> : (
        <ol className="divide-y divide-line">
          {data.revs.map((r) => (
            <li key={r.rev} className="py-2.5">
              <p className="flex flex-wrap items-baseline gap-x-2 text-sm"><Badge>{OPS[r.op ?? ""] ?? r.op}</Badge><span className="font-mono text-fg-3">{r.note_id}</span><span className="font-medium break-words">{title(r)}</span></p>
              <ChangeList list={changes(r.before, r.after)} />
            </li>
          ))}
        </ol>
      )}
    </details>
  )
}
