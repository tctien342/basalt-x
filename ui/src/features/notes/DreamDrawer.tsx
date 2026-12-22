/**
 * DreamDrawer — the dream panel (vanilla renderDrawer / renderRuns / renderBatch,
 * on the kit's right Sheet per DESIGN.md §7): the state line with the computed
 * next start, Run now / Cancel, and the run history — one row per run with its
 * summary line, per-step log (status word + glyph, never colour alone), the
 * Undo run action and the batch's revisions, fetched on the first open only.
 */
import { useState } from "react"

import type { DreamRun, DreamState, DreamStep } from "@/api/types"
import { FormSheet } from "@/components/FormSheet"
import { t } from "@/lib/strings"

import { ActionButton } from "./NoteView"
import { NoteBadge } from "./notesUi"
import { RevDiffRows } from "./NoteView"
import { STEP_MARK, dreamLabel, revDiff, runLine, stepBits, stepsOf, total } from "./notesModel"

export interface DreamDrawerProps {
  open: boolean
  onOpenChange(open: boolean): void
  dream: DreamState | null
  runs: DreamRun[]
  msg: { text: string; bad?: boolean } | null
  onRun(): void
  onCancel(): void
  onUndoRun(run: string): void
  /** The batch's revisions — fetched lazily when a run row first opens. */
  loadBatch(run: string): Promise<{ revs?: { op?: string; note_id?: string | null; before?: unknown; after?: unknown; at?: number | null; source?: string }[] }>
  now: number
}

export function DreamDrawer(props: DreamDrawerProps) {
  const { open, onOpenChange, dream, runs, msg } = props
  const d = dream
  return (
    <FormSheet open={open} onOpenChange={onOpenChange} title={t("notes.dream")}>
      <div className="flex flex-col gap-3">
        <p className="font-mono text-xs break-words text-fg-2">
          {t("notes.dreamState", { state: dreamLabel(d, props.now) })}
        </p>
        <div className="flex items-center gap-2">
          <ActionButton variant="primary" disabled={!d || !!d.active} onClick={props.onRun}>
            {t("notes.runNow")}
          </ActionButton>
          <ActionButton variant="danger" disabled={!d || !d.active} onClick={props.onCancel}>
            {t("ui.cancel")}
          </ActionButton>
        </div>
        {msg && (
          <p className={msg.bad ? "font-mono text-xs break-words text-err" : "font-mono text-xs break-words text-fg-2"}>
            {msg.text}
          </p>
        )}
        <p className="text-sm font-semibold text-fg">{t("notes.runs")}</p>
        {runs.length === 0 ? (
          <p className="text-sm text-fg-3">{t("notes.noRuns")}</p>
        ) : (
          <div className="flex flex-col gap-2">
            {runs.map((r) => (
              <RunRow key={r.run} run={r} onUndo={() => props.onUndoRun(String(r.run))} loadBatch={props.loadBatch} />
            ))}
          </div>
        )}
      </div>
    </FormSheet>
  )
}

function RunRow({
  run,
  onUndo,
  loadBatch,
}: {
  run: DreamRun
  onUndo(): void
  loadBatch: DreamDrawerProps["loadBatch"]
}) {
  const [ops, setOps] = useState<Awaited<ReturnType<DreamDrawerProps["loadBatch"]>> | null>(null)
  const [opsError, setOpsError] = useState<string | null>(null)
  const [loaded, setLoaded] = useState(false)
  const steps = stepsOf(run)
  const canUndo = total(run.applied) > 0

  const onToggle = async (open: boolean) => {
    if (open && !loaded) {
      setLoaded(true)
      try {
        setOps(await loadBatch(String(run.run)))
      } catch (e) {
        setOpsError(e instanceof Error ? e.message : String(e))
      }
    }
  }

  return (
    <details onToggle={(e) => void onToggle((e.target as HTMLDetailsElement).open)} className="rounded-[6px] border border-border-line bg-surface-2 px-3 py-2">
      <summary className="flex cursor-pointer flex-wrap items-baseline gap-2 select-none">
        <span className="font-mono text-sm text-fg-2">{runLine(run)}</span>
        {run.cancelled && <NoteBadge tone="warn">cancelled</NoteBadge>}
        {run.undone && <NoteBadge>undone</NoteBadge>}
      </summary>
      {steps && steps.length > 0 && (
        <div className="mt-2 flex flex-col border-t border-border-line">
          {steps.map((s, i) => (
            <StepRow key={i} step={s} />
          ))}
        </div>
      )}
      {canUndo && (
        <div className="mt-2">
          <ActionButton variant="danger" disabled={run.undone} onClick={onUndo}>
            {t("notes.undoRun")}
          </ActionButton>
        </div>
      )}
      <div className="mt-2 flex flex-col gap-2 empty:hidden">
        {opsError && <p className="font-mono text-xs text-err">{opsError}</p>}
        {ops && (ops.revs ?? []).length === 0 && <p className="text-sm text-fg-3">{t("notes.noOps")}</p>}
        {(ops?.revs ?? []).map((r, i) => (
          <div key={i} className="flex min-w-0 flex-col gap-1 rounded-[6px] border border-border-line bg-surface p-2">
            <div className="flex min-w-0 flex-wrap items-baseline gap-2 font-mono text-sm">
              <b className="text-fg">{r.op}</b>
              <span className="min-w-0 break-words text-[11px] text-fg-3">{slugOf(r)}</span>
            </div>
            <RevDiffRows rows={revDiff(r)} />
          </div>
        ))}
      </div>
    </details>
  )
}

function StepRow({ step }: { step: DreamStep }) {
  const bits = stepBits(step)
  return (
    <div data-s={step.status} className="flex flex-wrap items-baseline gap-x-2 border-b border-border-line py-1 font-mono text-[11px] text-fg-3 last:border-b-0">
      <span className="font-medium text-fg">{step.name}</span>
      <span className={step.status === "failed" ? "text-err" : step.status === "cancelled" ? "text-warn" : "text-fg-2"}>
        {STEP_MARK[step.status ?? ""] ?? String(step.status ?? "")}
      </span>
      {bits.length > 0 && <span className="flex-1 basis-full break-words sm:basis-auto">{bits.join(" · ")}</span>}
    </div>
  )
}

/** A batch row's subject: the note id, or the category slug for rename/describe rows. */
function slugOf(r: { note_id?: string | null; before?: unknown; after?: unknown }): string {
  if (r.note_id) return r.note_id
  for (const side of [r.after, r.before]) {
    if (side && typeof side === "object" && "slug" in side) {
      const slug = (side as { slug?: unknown }).slug
      if (slug != null) return String(slug)
    }
  }
  return ""
}
