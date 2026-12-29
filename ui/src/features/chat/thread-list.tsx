/** The list of conversations: a column beside the open one on a very wide window, else behind a button. */
import { useEffect, useState } from "react"
import { Popover } from "radix-ui"
import { IconMessages, IconPlus, IconTrash } from "@tabler/icons-react"
import { cn } from "cn"

import { Button, IconButton } from "@/components/ui/button"
import { ago } from "@/lib/format"
import { useNow } from "@/lib/useNow"
import { ORB_WORDS, type OrbState } from "./status"
import { threads, useThreads, type Row } from "./threads"

const DOT: Partial<Record<OrbState, string>> = { approval: "bg-warn", failed: "bg-err", done: "bg-ok" }

function Line({ row, on, then }: { row: Row; on: boolean; then?(): void }) {
  const opening = useThreads((t) => t.opening === row.id), busy = row.state !== "idle", now = useNow(10)
  return (
    <li className="group relative">
      <button type="button" aria-current={on || undefined} onClick={() => { void threads.open(row.id); then?.() }} className={cn("w-full rounded-md py-1.5 pr-9 pl-2.5 text-left transition-colors hover:bg-raised", on && "bg-raised")}>
        <span className="block truncate text-base">{row.title}</span>
        <span className="flex items-center gap-1.5 text-sm text-fg-3">
          {busy ? <i aria-hidden="true" className={cn("size-1.5 shrink-0 rounded-full", DOT[row.state] ?? "animate-pulse bg-read")} /> : null}
          {opening ? "Opening" : busy ? ORB_WORDS[row.state] : ago(row.updated, now)}
        </span>
      </button>
      <IconButton label={`Delete ${row.title}`} size="sm" className="absolute top-2 right-1 opacity-0 group-focus-within:opacity-100 group-hover:opacity-100 pointer-coarse:opacity-100" onClick={() => void threads.remove(row.id)}><IconTrash /></IconButton>
    </li>
  )
}

function List({ then }: { then?(): void }) {
  const rows = useThreads((t) => t.rows), current = useThreads((t) => t.current), unsaved = useThreads((t) => t.unsaved), none = useThreads((t) => t.kept === false)
  useEffect(() => { void threads.load() }, [])
  return (
    <>
      {rows.length ? <ul className="min-h-0 flex-1 overflow-y-auto">{rows.map((r) => <Line key={r.id} row={r} on={r.id === current} then={then} />)}</ul> : <p className="px-2.5 py-2 text-sm text-fg-3">No chats yet.</p>}
      {unsaved ? <p role="status" className="px-2.5 pt-2 text-sm text-pretty text-warn">Not all is saved: the server does not answer. It is tried again.</p>
        : none ? <p className="px-2.5 pt-2 text-sm text-pretty text-fg-3">This server keeps no chats: only the open one stays, in this browser.</p> : null}
    </>
  )
}

export function ThreadColumn() {
  return <nav aria-label="Chats" className="flex w-56 shrink-0 flex-col"><h2 className="px-2.5 pb-2 text-sm font-medium text-fg-2">Chats</h2><List /></nav>
}

/** The same list behind a button, which says when another chat needs a look. */
export function ThreadsButton({ short = false }: { short?: boolean }) {
  const [open, setOpen] = useState(false), rows = useThreads((t) => t.rows), current = useThreads((t) => t.current)
  const others = rows.filter((r) => r.id !== current && r.state !== "idle"), waits = others.find((r) => r.state === "approval") ?? others.find((r) => DOT[r.state]) ?? others[0]
  useEffect(() => { void threads.load() }, [])
  const dot = waits ? <i aria-hidden="true" className={cn("size-1.5 rounded-full", DOT[waits.state] ?? "animate-pulse bg-read")} /> : null, label = waits ? `Chats, another one: ${ORB_WORDS[waits.state].toLowerCase()}` : "Chats"
  return (
    <Popover.Root open={open} onOpenChange={setOpen}>
      <Popover.Trigger asChild><Button size="sm" variant={short ? "ghost" : "secondary"} aria-label={label}><IconMessages />{short ? null : "Chats"}{dot}</Button></Popover.Trigger>
      <Popover.Portal>
        <Popover.Content align="end" sideOffset={6} collisionPadding={8} className="arrive-plate z-50 flex max-h-[min(28rem,var(--radix-popover-content-available-height))] w-80 max-w-[calc(100vw-1rem)] flex-col hud hud-solid p-2 shadow-float outline-none">
          <List then={() => setOpen(false)} />
        </Popover.Content>
      </Popover.Portal>
    </Popover.Root>
  )
}

export const NewChat = () => {
  const empty = useThreads((t) => !t.rows.some((r) => r.id === t.current))
  return <Button size="sm" onClick={threads.fresh} disabled={empty}><IconPlus />New chat</Button>
}
