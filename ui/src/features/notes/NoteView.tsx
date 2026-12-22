/**
 * NoteView — the note reader pane (vanilla renderDetail): title with search
 * highlights, Edit / Delete (with the inline why-ask) / Restore actions, the
 * meta line, the note text, the similar + stale hints, deleted state with its
 * replaced-by link, and the revision history with per-revision Revert.
 */
import { useState } from "react"

import type { NoteDetail } from "@/api/types"
import { t } from "@/lib/strings"

import { Highlight, NoteBadge } from "./notesUi"
import { STALE_DAYS, isStale, relTime, revDiff, when } from "./notesModel"

export interface NoteViewProps {
  note: NoteDetail
  /** The committed search query — the reader highlights it (vanilla h.q). */
  q: string
  msg: { text: string; bad?: boolean } | null
  onEdit(): void
  onDelete(why: string): void
  onRestore(): void
  onRevert(rev: number): void
  /** Open another note (a similar note or a replaced-by target). */
  onOpen(id: string): void
  now: number
}

export function NoteView({ note, q, msg, onEdit, onDelete, onRestore, onRevert, onOpen, now }: NoteViewProps) {
  const [asking, setAsking] = useState(false)
  const [why, setWhy] = useState("")
  const gone = note.deleted != null
  const stale = isStale(note, now)
  const history = note.history ?? []

  return (
    <div className="flex flex-col gap-3">
      <div className="flex flex-wrap items-start gap-4">
        <h2 className="min-w-0 flex-1 text-[15px] leading-snug font-semibold break-words text-fg">
          <Highlight text={note.title} query={q} />
        </h2>
        <div className="flex shrink-0 flex-wrap items-center gap-2">
          {gone ? (
            <ActionButton variant="primary" onClick={onRestore}>
              {t("notes.restore")}
            </ActionButton>
          ) : (
            <>
              <ActionButton variant="primary" onClick={onEdit}>
                {t("notes.edit")}
              </ActionButton>
              <ActionButton variant="danger" onClick={() => setAsking(!asking)}>
                {t("notes.delete")}
              </ActionButton>
            </>
          )}
        </div>
      </div>

      {asking && !gone && (
        <div className="flex flex-wrap items-center gap-2 rounded-[6px] bg-err/10 p-2">
          <input
            value={why}
            onChange={(e) => setWhy(e.target.value)}
            placeholder={t("notes.whyDelete")}
            aria-label={t("notes.whyDeleteAria")}
            maxLength={200}
            className="h-8 min-w-0 flex-1 basis-[200px] rounded-lg border border-input bg-transparent px-2.5 text-sm text-fg"
          />
          <ActionButton
            variant="danger"
            onClick={() => {
              setAsking(false)
              onDelete(why.trim())
            }}
          >
            {t("notes.confirmDelete")}
          </ActionButton>
          <ActionButton variant="ghost" onClick={() => setAsking(false)}>
            {t("ui.cancel")}
          </ActionButton>
        </div>
      )}

      {msg && (
        <p className={msg.bad ? "font-mono text-xs break-words text-err" : "font-mono text-xs break-words text-fg-2"}>
          {msg.text}
        </p>
      )}

      {gone && (
        <p className="flex flex-wrap items-baseline gap-1 text-sm text-fg-2">
          <span>
            {t("notes.deletedLine", { when: when(note.deleted) })}
            {note.replaced_by ? "," : "."}
          </span>
          {note.replaced_by && (
            <>
              <span>{t("notes.replacedBy")}</span>
              <NoteLink onClick={() => onOpen(String(note.replaced_by))}>{String(note.replaced_by)}</NoteLink>
            </>
          )}
        </p>
      )}

      <p className="font-mono text-[11px] leading-relaxed break-words text-fg-3">
        {[
          note.id,
          note.kind,
          `created ${when(note.created)}`,
          `updated ${when(note.updated)}`,
          t("notes.hits", { n: note.hits ?? 0 }),
          `${note.revs ?? 0} revs`,
        ]
          .filter(Boolean)
          .join(" · ")}
      </p>

      <div className="max-w-[72ch] text-sm leading-relaxed whitespace-pre-wrap break-words text-fg">
        <Highlight text={note.text} query={q} />
      </div>

      {note.near && (
        <p className="flex max-w-[72ch] flex-wrap items-baseline gap-1 rounded-[6px] border border-border-line bg-surface-2 p-2 text-sm text-fg-2">
          <span>
            {t("notes.similarTo", { id: String(note.near.id ?? ""), title: String(note.near.title ?? ""), score: note.near.score ?? 0 })}
          </span>
          <NoteLink onClick={() => onOpen(String(note.near!.id))}>{t("notes.open")}</NoteLink>
        </p>
      )}
      {stale && (
        <p className="max-w-[72ch] rounded-[6px] border border-border-line bg-surface-2 p-2 text-sm text-fg-2">
          {t("notes.staleHint", { days: STALE_DAYS })}
        </p>
      )}

      <details className="max-w-[72ch]">
        <summary className="cursor-pointer text-sm font-medium text-fg-2 select-none">
          {t("notes.history", { n: history.length })}
        </summary>
        <div className="mt-2 flex flex-col gap-2">
          {history.length === 0 && <p className="text-xs text-fg-3">{t("notes.noRevisions")}</p>}
          {history.map((h) => (
            <div key={h.rev} className="flex min-w-0 flex-col gap-1 rounded-[6px] border border-border-line bg-surface-2 p-2">
              <div className="flex min-w-0 flex-wrap items-baseline gap-2 font-mono text-sm">
                <b className="text-fg">{t("notes.revLabel", { n: h.rev ?? 0 })}</b>
                <NoteBadge>{h.op}</NoteBadge>
                <span className="min-w-0 break-words text-[11px] text-fg-3">
                  {h.source} · {when(h.at)}
                </span>
              </div>
              <RevDiffRows rows={revDiff(h)} />
              <div>
                <ActionButton variant="ghost" onClick={() => onRevert(h.rev ?? 0)}>
                  {t("notes.revert")}
                </ActionButton>
              </div>
            </div>
          ))}
        </div>
      </details>
    </div>
  )
}

export function RevDiffRows({ rows }: { rows: { kind: "del" | "add"; text: string }[] }) {
  return (
    <div className="flex flex-col gap-0.5">
      {rows.map((r, i) => (
        <div
          key={i}
          className={
            r.kind === "del"
              ? "border-s-2 border-s-err pl-2 font-mono text-sm whitespace-pre-wrap break-words text-fg-3"
              : "border-s-2 border-s-ok pl-2 font-mono text-sm whitespace-pre-wrap break-words text-fg-2"
          }
        >
          {r.text}
        </div>
      ))}
    </div>
  )
}

export function ActionButton({
  variant,
  onClick,
  disabled,
  children,
  className,
}: {
  variant: "primary" | "danger" | "ghost" | "outline"
  onClick(): void
  disabled?: boolean
  children: React.ReactNode
  className?: string
}) {
  const styles =
    variant === "primary"
      ? "bg-primary text-primary-foreground hover:bg-primary/80"
      : variant === "danger"
        ? "bg-err/10 text-err hover:bg-err/20"
        : variant === "outline"
          ? "border border-border-line text-fg-2 hover:bg-surface-2 hover:text-fg"
          : "text-fg-2 hover:bg-surface-2 hover:text-fg"
  return (
    <button
      type="button"
      onClick={onClick}
      disabled={disabled}
      className={`inline-flex h-7 shrink-0 items-center justify-center rounded-lg px-2.5 text-sm font-medium whitespace-nowrap transition-colors disabled:pointer-events-none disabled:opacity-50 ${styles} ${className ?? ""}`}
    >
      {children}
    </button>
  )
}

export function NoteLink({ onClick, children }: { onClick(): void; children: React.ReactNode }) {
  return (
    <button
      type="button"
      onClick={onClick}
      className="text-accent underline underline-offset-2 hover:decoration-2"
    >
      {children}
    </button>
  )
}

/** The relative-time cell shared by the reader's meta hints. */
export function StaleTag({ note, now }: { note: { created?: number | null; hits?: number; deleted?: number | null }; now: number }) {
  return isStale(note, now) ? <NoteBadge tone="warn">{relTime(note.created, now)}</NoteBadge> : null
}