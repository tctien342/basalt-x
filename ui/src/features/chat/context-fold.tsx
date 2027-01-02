// Where the server folded the old part of a conversation (an alias with context size Infinity, serve/infinity): a thin line over the reply, and what the model is given now. The messages on the page stay as they are.
import { useState } from "react"
import { IconChevronRight, IconFold } from "@tabler/icons-react"
import { cn } from "cn"

import { api, ApiError } from "@/api/client"
import type { ContextFold, ContextNode, ContextView } from "@/api/types"
import { Badge, type Tone } from "@/components/ui/badge"
import { Meter } from "@/components/ui/meter"
import { Sheet } from "@/components/ui/overlay"
import { Empty, ErrorNote, Skeleton } from "@/components/ui/panel"
import { LANES } from "@/features/models/context"
import { int, tokens } from "@/lib/format"
import { usePoll } from "@/lib/usePoll"
import { useThreads } from "./threads"

/** `swapped`: this reply had the folded context; `sync`: it had to wait for the fold. The others are on their way to it. */
export function foldWords({ state, before, after }: ContextFold): string {
  const sizes = before && after ? `, ${tokens(before)} to ${tokens(after)}` : ""
  return state === "swapped" ? `Context folded${sizes}` : state === "sync" ? `Context folded before this reply${sizes}` : state === "ready" ? `Folded context ready for the next message${sizes}` : "Older messages are being folded"
}

export function FoldLine({ fold }: { fold: ContextFold }) {
  const [open, setOpen] = useState(false)
  return (
    <div className="flex items-center gap-3 py-1">
      <button type="button" onClick={() => setOpen(true)} className="num flex min-h-7 min-w-0 items-center gap-2 rounded-sm text-left text-sm text-fg-3 transition-colors hover:text-fg [&>svg]:size-4 [&>svg]:shrink-0">
        <IconFold aria-hidden="true" />{foldWords(fold)}<IconChevronRight aria-hidden="true" />
      </button>
      <span aria-hidden="true" className="h-px min-w-4 flex-1 bg-line" />
      <Sheet open={open} onOpenChange={setOpen} title="What the model has of this chat" description="The chat on the page stays whole. The model gets the newest part word for word and the rest folded."><Contents /></Sheet>
    </div>
  )
}

export function Contents() {
  const id = useThreads((s) => s.current), feed = usePoll(`context-${id}`, () => api.context(id))
  if (feed.error instanceof ApiError && feed.error.status === 404) return <Empty title="Nothing is folded in this chat now">The server keeps folded chats for a limited time. It is folded anew when the chat has grown long.</Empty>
  if (feed.data) return <ContextLanes view={feed.data} />
  return feed.error ? <ErrorNote>Could not read the context: {feed.error instanceof Error ? feed.error.message : String(feed.error)}</ErrorNote> : <Skeleton className="h-60" />
}

const PARTS = [...LANES, { id: "out", name: "Room for the reply", color: "var(--fg-3)" } as const]
const STATES: Record<ContextNode["status"], [string, Tone]> = { verified: ["Checked", "ok"], claimed: ["Said to be done", "neutral"], failed: ["Failed", "err"], open: ["Open", "ember"], paused: ["Paused", "warn"] }

export function ContextLanes({ view: { budget, used, nodes, archived } }: { view: ContextView }) {
  return (
    <div className="grid gap-5">
      <section>
        <p className="num mb-3 text-fg-2">{tokens(used.total)} of {tokens(budget.total)} tokens in use</p>
        <ul className="grid gap-3">
          {PARTS.map((p) => (
            <li key={p.id}>
              <p className="flex items-center gap-2"><i aria-hidden="true" className="size-2 rounded-full" style={{ background: p.color }} />{p.name}<span className="num ml-auto text-sm text-fg-3">{tokens(used[p.id])} of {tokens(budget[p.id])}</span></p>
              {/* over its budget: the pinned rules may be, and then say so */}
              <div style={{ color: p.color }}><Meter className="mt-1.5" total={budget[p.id]} label={`${p.name}: ${tokens(used[p.id])} of ${tokens(budget[p.id])} tokens`} parts={[{ label: p.name, value: used[p.id], className: "bg-current" }]} /></div>
              {used[p.id] > budget[p.id] ? <p className="mt-1 text-sm text-warn">More than its share: it takes room from the new messages.</p> : null}
            </li>
          ))}
        </ul>
      </section>
      <section>
        <h3 className="font-medium">Older work, from the oldest</h3>
        {archived ? <p className="mt-1 text-sm text-pretty text-fg-3">{archived === 1 ? "1 older label is" : `${int(archived)} older labels are`} in the archive and take one line. The model can look them up.</p> : null}
        {nodes.length ? (
          <ol className="mt-2 divide-y divide-line">
            {[...nodes].sort((a, b) => a.lo - b.lo).map((n) => {
              const [word, tone] = STATES[n.status] ?? [n.status, "neutral"]
              return (
                <li key={n.id} className="py-2.5">
                  <p className={cn("text-pretty [overflow-wrap:anywhere]", n.level > 1 && "font-medium")}>{n.title}</p>
                  <p className="num mt-1 flex flex-wrap items-center gap-x-3 gap-y-1 text-sm text-fg-3"><Badge tone={tone}>{word}</Badge><span>Level {n.level}</span><span>Messages {int(n.lo)} to {int(n.hi)}</span><span>{tokens(n.tokens)} tokens</span></p>
                </li>
              )
            })}
          </ol>
        ) : <p className="mt-1 text-sm text-fg-3">No labels yet.</p>}
      </section>
    </div>
  )
}
