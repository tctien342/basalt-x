import { useRef, type ReactNode } from "react"
import { Link } from "react-router"
import { IconMoon } from "@tabler/icons-react"
import { cn } from "cn"

import type { InboxItem, NoteSummary } from "@/api/types"
import { usePulse } from "@/components/motion/hooks"
import { Badge, Status } from "@/components/ui/badge"
import { Button } from "@/components/ui/button"
import { Skeleton } from "@/components/ui/panel"
import { ago, int } from "@/lib/format"
import { useNow } from "@/lib/useNow"
import { catLabel, dateTime, inboxStatus, isStale, kindLabel, marks, snippet } from "./model"

/** Text with the search words marked. Everything is data, so it is only ever text. */
export function Marked({ text, q }: { text: string; q: string }) {
  return q ? <>{marks(text, q).map((s, i) => (i % 2 ? <mark key={i}>{s}</mark> : s))}</> : <>{text}</>
}

export interface Filter { kind?: string; tag?: string }

const chip = "relative z-10 min-h-7 rounded-sm text-sm text-fg-3 hover:text-fg hover:underline underline-offset-3"

/** A note's kind and tags; with `onFilter` each is a button that filters the list. */
export function Chips({ kind, tags, onFilter }: { kind?: string | null; tags?: string[]; onFilter?(f: Filter): void }) {
  const badge = kind ? <Badge>{kindLabel(kind)}</Badge> : null
  return (
    <>
      {badge && onFilter ? <button type="button" title={`Show only ${kindLabel(kind)}`} className="relative z-10 flex min-h-7 items-center rounded-sm hover:opacity-75" onClick={() => onFilter({ kind: kind! })}>{badge}</button> : badge}
      {tags?.map((t) => onFilter
        ? <button key={t} type="button" title={`Show only #${t}`} className={chip} onClick={() => onFilter({ tag: t })}>#{t}</button>
        : <span key={t} className="text-sm text-fg-3">#{t}</span>)}
    </>
  )
}

/** `changed`: whenever it is another one, the row lights up: somebody has written to it. */
function Row({ to, on, title, text, q, age, ageTitle, changed, children }: { changed?: unknown; to: string; on: boolean; title: string; text: string; q: string; age: string; ageTitle: string; children: ReactNode }) {
  const light = useRef<HTMLElement>(null)
  usePulse(light, changed)
  return (
    <li className={cn("relative px-4 py-2.5 transition-colors", on ? "bg-raised" : "hover:bg-hover")}>
      <i ref={light} aria-hidden="true" className="pointer-events-none absolute inset-0 bg-ember/20 opacity-0" />
      <div className="flex items-baseline gap-3">
        <Link to={to} aria-current={on ? "true" : undefined} className="min-w-0 flex-1 font-medium break-words after:absolute after:inset-0 focus-visible:outline-none focus-visible:after:outline-2 focus-visible:after:-outline-offset-2 focus-visible:after:outline-ember">
          <Marked text={title} q={q} />
        </Link>
        <span className="num shrink-0 text-xs text-fg-3" title={ageTitle}>{age}</span>
      </div>
      <p className="mt-0.5 line-clamp-2 text-sm break-words text-fg-2"><Marked text={snippet(text, q)} q={q} /></p>
      <p className="mt-0.5 flex min-h-7 flex-wrap items-center gap-x-2.5">{children}</p>
    </li>
  )
}

const meta = "text-sm text-fg-3"

export function NoteRow({ note: n, on, to, q, showProject, dreamed, onFilter }: { note: NoteSummary; /** The last dream changed it. */ dreamed?: boolean; on: boolean; to: string; q: string; showProject: boolean; onFilter(f: Filter): void }) {
  const now = useNow(10)
  return (
    <Row to={to} on={on} q={q} changed={n.updated} title={n.title || "(untitled)"} text={n.text ?? ""} age={ago(n.updated, now)} ageTitle={`Updated ${dateTime(n.updated)}, used ${int(n.hits ?? 0)} times`}>
      <Chips kind={n.kind} tags={n.tags} onFilter={onFilter} />
      {showProject ? <span className={meta}>in {catLabel(n.category)}</span> : null}
      {n.deleted && showProject ? <Badge tone="err">Deleted</Badge> : null}
      {isStale(n, now) ? <Badge tone="warn" title="Never used in 14 days or more">Unused</Badge> : null}
      {dreamed ? <Badge title="Changed by the last dream"><IconMoon aria-hidden="true" className="size-3" />Dreamed</Badge> : null}
      {n.near ? <Badge title={`Similar to ${n.near.id}`}>Similar</Badge> : null}
    </Row>
  )
}

/** `checking`: it stands among the notes, where it has to say what it is. */
export function InboxRow({ item, on, to, checking }: { item: InboxItem; on: boolean; to: string; checking?: boolean }) {
  const s = inboxStatus(item.status), now = useNow(10)
  return (
    <Row to={to} on={on} q="" changed={item.status} title={item.title || (item.text ?? "").split("\n")[0]} text={item.text ?? ""} age={ago(item.created, now)} ageTitle={`Written ${dateTime(item.created)}`}>
      {item.status === "processing" ? <Status tone="ember" live>{checking ? "The curator is checking it" : s.word}</Status> : <Badge tone={s.tone}>{s.word}</Badge>}
      {checking ? null : <><span className={meta}>{catLabel(item.category)}</span><Chips kind={item.kind} tags={item.tags} /></>}
    </Row>
  )
}

export function ListSkeleton() {
  return <div className="grid gap-5 p-4">{[0, 1, 2, 3].map((i) => <div key={i} className="grid gap-2"><Skeleton className="h-4 w-3/4" /><Skeleton className="h-8" /></div>)}</div>
}

export function Pager({ total, offset, size, onGo }: { total: number; offset: number; size: number; onGo(offset: number): void }) {
  if (total <= size && !offset) return null
  return (
    <div className="flex items-center justify-between gap-2 border-t border-line px-4 py-2">
      <Button size="sm" disabled={offset <= 0} onClick={() => onGo(Math.max(0, offset - size))}>Previous</Button>
      <span className="num text-sm text-fg-3">{int(offset + 1)}–{int(Math.min(total, offset + size))} of {int(total)}</span>
      <Button size="sm" disabled={offset + size >= total} onClick={() => onGo(offset + size)}>Next</Button>
    </div>
  )
}
