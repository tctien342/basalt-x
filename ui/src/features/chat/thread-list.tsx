/** The list of conversations: a column beside the open one on a very wide window, else behind a button. */
import { useEffect, useState } from "react"
import { Popover } from "radix-ui"

import { Comes } from "@/components/motion/comes"
import { IconChevronRight, IconMessages, IconPlus, IconTrash } from "@tabler/icons-react"
import { cn } from "cn"

import { Button, IconButton } from "@/components/ui/button"
import { ListSearch, NothingFound, useFind } from "@/components/ui/find"
import { Confirm, keepForSearch } from "@/components/ui/overlay"
import { ago } from "@/lib/format"
import { useNow } from "@/lib/useNow"
import { ORB_WORDS, type OrbState } from "./status"
import { families, threads, useThreads, type Row } from "./threads"

const DOT: Partial<Record<OrbState, string>> = { approval: "bg-warn", failed: "bg-err", done: "bg-ok" }

/** So many forks of a chat stand under it, the newest. */
const FORKS = 5

function Family({ row, forks, current, then }: { row: Row; forks: Row[]; current: string; then?(): void }) {
  const [all, setAll] = useState(false)
  // one that is open or at work is never hidden
  const near = forks.filter((f, i) => i < FORKS || f.id === current || f.state !== "idle"), older = forks.length - near.length
  return (
    <li>
      <Line row={row} on={row.id === current} forks={forks.length} then={then} />
      {forks.length ? (
        <ul aria-label={`Forks of ${row.title}`} className="mb-1.5 ml-4 border-l border-line pl-1.5">
          {(all ? forks : near).map((f) => <li key={f.id}><Line row={f} on={f.id === current} fork then={then} /></li>)}
          {older ? <li><button type="button" aria-expanded={all} onClick={() => setAll(!all)} className="flex min-h-7 w-full items-center gap-1 rounded-md pl-2 text-left text-sm text-fg-3 transition-colors hover:bg-raised hover:text-fg-2"><span className="num">{older}</span> older<IconChevronRight aria-hidden="true" className={cn("size-3.5 transition-transform", all && "rotate-90")} /></button></li> : null}
        </ul>
      ) : null}
    </li>
  )
}

/** `forks`: so many go with it when it is deleted. */
function Line({ row, on, fork = false, forks = 0, then }: { row: Row; on: boolean; fork?: boolean; forks?: number; then?(): void }) {
  const opening = useThreads((t) => t.opening === row.id), busy = row.state !== "idle", now = useNow(10), [sure, setSure] = useState(false)
  return (
    <div className="group relative">
      <button type="button" aria-current={on || undefined} title={row.title} onClick={() => { void threads.open(row.id); then?.() }} className={cn("w-full rounded-md text-left transition-colors hover:bg-raised", fork ? "min-h-8 py-1 pr-8 pl-2" : "py-1.5 pr-9 pl-2.5", on && "bg-raised")}>
        <span className={cn("block truncate", !fork ? "text-base" : on ? "text-sm" : "text-sm text-fg-2")}>{row.title}</span>
        <span className={cn("flex items-center gap-1.5 text-sm text-fg-3", fork && !busy && !opening && "sr-only")}>
          {busy ? <i aria-hidden="true" className={cn("size-1.5 shrink-0 rounded-full", DOT[row.state] ?? "animate-pulse bg-read")} /> : null}
          {opening ? "Opening" : busy ? ORB_WORDS[row.state] : ago(row.updated, now)}
        </span>
      </button>
      <IconButton label={`Delete ${row.title}`} size="sm" className={cn("absolute right-1 opacity-0 group-focus-within:opacity-100 group-hover:opacity-100 pointer-coarse:opacity-100", fork ? "top-0.5" : "top-2")} onClick={() => (forks ? setSure(true) : void threads.remove(row.id))}><IconTrash /></IconButton>
      {forks ? <Confirm open={sure} onOpenChange={setSure} title={`Delete “${row.title}”?`} description={`Its ${forks === 1 ? "fork goes" : `${forks} forks go`} with it. They cannot be brought back.`} action="Delete" onConfirm={() => threads.remove(row.id)} /> : null}
    </div>
  )
}

function List({ then }: { then?(): void }) {
  const rows = useThreads((t) => t.rows), current = useThreads((t) => t.current), unsaved = useThreads((t) => t.unsaved), none = useThreads((t) => t.kept === false)
  // a chat stands there with all its forks when one of them is found
  const find = useFind("chats", false), many = rows.length > 10, all = families(rows), found = many ? all.filter((f) => find.hit([f.row.title]) || f.forks.some((x) => find.hit([x.title]))) : all
  useEffect(() => { void threads.load() }, [])
  return (
    <>
      {many ? <ListSearch find={find} label="Search chats" shown={found.length} of={all.length} className="mb-2" /> : null}
      {rows.length && !found.length ? <NothingFound find={find} what="chat" className="px-2 py-6" /> : rows.length ? <ul className="min-h-0 flex-1 overflow-y-auto">{found.map((f) => <Family key={f.row.id} {...f} current={current} then={then} />)}</ul> : <p className="px-2.5 py-2 text-sm text-fg-3">No chats yet.</p>}
      {unsaved ? <p role="status" className="px-2.5 pt-2 text-sm text-pretty text-warn">Not everything is saved: the server does not answer. It is tried again.</p>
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
        <Popover.Content onEscapeKeyDown={keepForSearch} align="end" sideOffset={6} collisionPadding={8} className="z-50 origin-(--radix-popover-content-transform-origin) flex max-h-[min(28rem,var(--radix-popover-content-available-height))] w-80 max-w-[calc(100vw-1rem)] flex-col hud hud-solid p-2 shadow-float outline-none">
          <Comes kind="menu" />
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
