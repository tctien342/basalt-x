/** A global preference written by a model is followed only after the owner said so here; until then it is data like any other note. */
import { useState } from "react"
import { cn } from "cn"

import type { NoteSummary } from "@/api/types"
import { Button } from "@/components/ui/button"
import { int } from "@/lib/format"

/** The open questions, one at a time. */
export function FollowQuestion({ asked, className, onDecide, onDelete }: { asked: NoteSummary[]; className?: string; onDecide(n: NoteSummary, follow: boolean): Promise<void>; onDelete(n: NoteSummary): Promise<void> }) {
  const [busy, setBusy] = useState(false), n = asked[0]
  if (!n) return null
  const run = async (answer: Promise<void>) => { setBusy(true); try { await answer } finally { setBusy(false) } }
  return (
    <section aria-label="Follow this?" className={cn("arrive-plate hud flex shrink-0 flex-wrap items-center gap-x-5 gap-y-2 px-4 py-2.5", className)}>
      <div className="min-w-0 flex-1 basis-80">
        <h2 className="text-sm text-fg-3"><span className="font-medium text-warn">Follow this?</span> {asked.length > 1 ? <span className="num mx-1.5">1 of {int(asked.length)}</span> : null}<span className="max-md:hidden">Until you say yes, {n.id} is only data to the model.</span></h2>
        <p className="mt-0.5 max-h-16 overflow-y-auto break-words whitespace-pre-wrap">{n.text}</p>
      </div>
      <div className="flex flex-wrap gap-2">
        <Button size="sm" disabled={busy} onClick={() => void run(onDecide(n, true))}>Yes, follow it</Button>
        <Button size="sm" disabled={busy} onClick={() => void run(onDecide(n, false))}>Keep as data</Button>
        <Button size="sm" variant="ghost" disabled={busy} onClick={() => void run(onDelete(n))}>Delete</Button>
      </div>
    </section>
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
