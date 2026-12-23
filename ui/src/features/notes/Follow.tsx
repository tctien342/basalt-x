/** A global preference written by a model is followed only after the owner said so here; until then it is data like any other note. */
import { useState } from "react"

import type { NoteSummary } from "@/api/types"
import { Button } from "@/components/ui/button"
import { Panel } from "@/components/ui/panel"
import { int } from "@/lib/format"

/** The open questions, one at a time. */
export function FollowQuestion({ asked, onDecide, onDelete }: { asked: NoteSummary[]; onDecide(n: NoteSummary, follow: boolean): Promise<void>; onDelete(n: NoteSummary): Promise<void> }) {
  const [busy, setBusy] = useState(false), n = asked[0]
  if (!n) return null
  const run = async (answer: Promise<void>) => { setBusy(true); try { await answer } finally { setBusy(false) } }
  return (
    <Panel title="Follow this?" note={asked.length > 1 ? `1 of ${int(asked.length)}` : undefined} className="shrink-0">
      <p className="max-h-32 max-w-[70ch] overflow-y-auto break-words whitespace-pre-wrap">{n.text}</p>
      <p className="mt-1 text-sm text-fg-3">{n.id}, a preference for every conversation. Until you say yes, the model reads it as data and does not have to follow it.</p>
      <div className="mt-3 flex flex-wrap gap-2">
        <Button size="sm" variant="primary" disabled={busy} onClick={() => void run(onDecide(n, true))}>Yes, follow it</Button>
        <Button size="sm" disabled={busy} onClick={() => void run(onDecide(n, false))}>Keep as data</Button>
        <Button size="sm" variant="ghost" disabled={busy} onClick={() => void run(onDelete(n))}>Delete</Button>
      </div>
    </Panel>
  )
}

/** On the note itself: what was said, and the other answer. */
export function Followed({ note, onDecide }: { note: NoteSummary; onDecide(follow: boolean): void }) {
  if (!note.preference || note.deleted) return null
  const follow = note.preference === "follow"
  return (
    <p className="mt-3 flex flex-wrap items-center gap-x-3 gap-y-1 text-sm text-fg-2">
      {follow ? "The model follows this where it fits the task." : note.preference === "data" ? "Kept as data: the model does not have to follow it." : "Waiting for your answer: the model reads it as data."}
      <Button size="sm" onClick={() => onDecide(!follow)}>{follow ? "Keep as data" : "Follow it"}</Button>
    </p>
  )
}
