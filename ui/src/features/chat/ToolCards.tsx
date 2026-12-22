// The chat's result cards (port of serve/web/chat.js noteCard + the alias
// cards): a note write offers Undo (posts /notes/undo with its ui- batch); an
// alias create/update/delete states what happened.
import { useState } from "react"
import { IconAlertTriangle } from "@tabler/icons-react"

import { Button } from "@/components/ui/button"
import { api } from "@/api/client"
import { t } from "@/lib/strings"

import type { PendingApproval } from "./tools"
import { decideApproval } from "./tools"

/** The Approve card (DESIGN.md §7): --warn border until Approve/Reject; the
 * tool sends nothing before the user decides (vanilla ask()). */
export function ApproveCard({ approval }: { approval: PendingApproval }) {
  return (
    <div data-slot="approve-card" className="chat-ask-card">
      <span className="chat-card-info">
        <IconAlertTriangle aria-hidden="true" className="size-3.5 shrink-0" />
        {approval.prompt}
      </span>
      <pre className="chat-pre">
        {`POST ${approval.path}\n${JSON.stringify(approval.body)}`}
      </pre>
      <span className="chat-card-row">
        <Button size="sm" onClick={() => decideApproval(approval.toolCallId, true)}>
          {t("chat.approve")}
        </Button>
        <Button size="sm" variant="outline" onClick={() => decideApproval(approval.toolCallId, false)}>
          {t("chat.reject")}
        </Button>
      </span>
    </div>
  )
}

const isObj = (v: unknown): v is Record<string, unknown> => !!v && typeof v === "object" && !Array.isArray(v)

/** The Undo card for a note write (vanilla noteCard): Undo posts the batch. */
export function NoteUndoCard({ output }: { output: Record<string, unknown> }) {
  const [note, setNote] = useState<string | null>(null)
  const [failed, setFailed] = useState(false)
  const batch = typeof output.batch === "string" ? output.batch : ""
  const result = isObj(output.result) ? output.result : {}
  const id = String(result.id ?? output.id ?? "")
  const undo = async () => {
    setFailed(false)
    try {
      const u = await api.notes.undo({ batch })
      const reverted = isObj(u) && typeof u.reverted === "number" ? u.reverted : 0
      setNote(t("chat.undone", { id, n: reverted }))
    } catch (e) {
      setFailed(true)
      setNote(t("chat.undoFailed", { error: e instanceof Error ? e.message : String(e) }))
    }
  }
  return (
    <div data-slot="note-undo-card" className="chat-card">
      <span className="chat-card-info">
        {t("chat.noteSaved")} {id}
        {note ? ` · ${note}` : ""}
      </span>
      {!failed && (
        <Button size="sm" variant="outline" onClick={undo}>
          {t("chat.undo")}
        </Button>
      )}
    </div>
  )
}

/** The alias state cards (vanilla toolView alias cards). */
export function AliasCard({ name, kind }: { name: string; kind: "created" | "updated" | "deleted" }) {
  const key = kind === "created" ? "chat.aliasCreated" : kind === "updated" ? "chat.aliasUpdated" : "chat.aliasDeleted"
  return (
    <div data-slot="alias-card" className="chat-card">
      <span className="chat-card-info">{t(key, { name })}</span>
    </div>
  )
}
