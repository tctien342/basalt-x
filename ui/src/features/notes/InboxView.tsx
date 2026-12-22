/**
 * InboxView — the inbox reader (vanilla renderInboxDetail): the raw note as the
 * model wrote it, the curator's final fields as a raw-vs-final diff, the status
 * badge with its reason, the final-note link, and the Restore / Dismiss actions
 * (Restore writes the raw note into the store as an undoable ui batch).
 */
import type { InboxItem } from "@/api/types"
import { t } from "@/lib/strings"

import { ActionButton, NoteLink } from "./NoteView"
import { NoteBadge } from "./notesUi"
import { inboxBadge, inboxChanges, inboxOpen, inboxStatusText, when } from "./notesModel"

export interface InboxViewProps {
  item: InboxItem
  msg: { text: string; bad?: boolean } | null
  onRestore(): void
  onDismiss(): void
  /** Open the final note (or the note a merged row points at). */
  onOpen(id: string): void
}

export function InboxView({ item, msg, onRestore, onDismiss, onOpen }: InboxViewProps) {
  const changes = inboxChanges(item)
  const meta = [
    item.id,
    item.category,
    item.kind,
    item.created != null ? `created ${when(item.created)}` : null,
    item.alias ? `${t("notes.alias")} ${item.alias}` : null,
    item.conv ? `${t("notes.conv")} ${item.conv}` : null,
    item.replaces ? `${t("notes.replaces")} ${item.replaces}` : null,
  ].filter(Boolean)

  return (
    <div className="flex flex-col gap-3">
      <div className="flex flex-wrap items-start gap-4">
        <h2 className="min-w-0 flex-1 text-[15px] leading-snug font-semibold break-words text-fg">
          {item.title || t("notes.untitled")}
        </h2>
        <div className="flex shrink-0 flex-wrap items-center gap-2">
          {inboxOpen(item) && (
            <ActionButton variant="primary" onClick={onRestore}>
              {t("notes.restore")}
            </ActionButton>
          )}
          <ActionButton variant="danger" onClick={onDismiss}>
            {t("notes.dismiss")}
          </ActionButton>
        </div>
      </div>

      {msg && (
        <p className={msg.bad ? "font-mono text-xs break-words text-err" : "font-mono text-xs break-words text-fg-2"}>
          {msg.text}
        </p>
      )}

      <p className="font-mono text-[11px] leading-relaxed break-words text-fg-3">{meta.join(" · ")}</p>

      <p className="flex max-w-[72ch] flex-wrap items-baseline gap-1 text-sm text-fg-2">
        <NoteBadge tone={inboxBadge(item.status)}>{inboxStatusText(item.status)}</NoteBadge>
        {item.status === "rejected" && item.reason && <span>{t("notes.reasonLine", { reason: item.reason })}</span>}
        {item.status === "merged" && item.reason && <span>{item.reason}</span>}
        {item.note && (
          <>
            <span>{t("notes.finalNote")}:</span>
            <NoteLink onClick={() => onOpen(String(item.note))}>{String(item.note)}</NoteLink>
          </>
        )}
      </p>

      <p className="text-sm font-semibold text-fg">{t("notes.rawNote")}</p>
      <p className="font-mono text-[11px] break-words text-fg-3">
        {[item.category, item.kind, item.title].filter(Boolean).join(" · ")}
      </p>
      <div className="max-w-[72ch] text-sm leading-relaxed whitespace-pre-wrap break-words text-fg">{item.text}</div>

      {item.revised && typeof item.revised === "object" && (
        <>
          <p className="text-sm font-semibold text-fg">{t("notes.finalFields")}</p>
          {changes.length ? (
            <div className="flex max-w-[72ch] flex-col gap-0.5">
              {changes.map((c, i) => (
                <div key={i} className="contents">
                  <div className="border-s-2 border-s-err pl-2 font-mono text-sm break-words text-fg-3">
                    {c.field}: {String(c.raw ?? "")}
                  </div>
                  <div className="border-s-2 border-s-ok pl-2 font-mono text-sm break-words text-fg-2">
                    {c.field}: {String(c.final ?? "")}
                  </div>
                </div>
              ))}
            </div>
          ) : (
            <p className="text-xs text-fg-3">{t("notes.unchanged")}</p>
          )}
        </>
      )}

      <p className="max-w-[72ch] text-xs text-fg-3">{t("notes.inboxHint")}</p>
    </div>
  )
}