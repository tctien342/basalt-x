import { useState } from "react"
import { Link } from "react-router"
import { IconChevronRight, IconPencil, IconTrash } from "@tabler/icons-react"

import type { NoteDetail, NoteRevision } from "@/api/types"
import { Badge } from "@/components/ui/badge"
import { Button } from "@/components/ui/button"
import { Field, Input } from "@/components/ui/fields"
import { Modal } from "@/components/ui/overlay"
import { ErrorNote } from "@/components/ui/panel"
import { ago, int } from "@/lib/format"
import { message } from "./data"
import { Followed } from "./Follow"
import { Chips, Marked, type Filter } from "./List"
import { changes, dateTime, isStale, noteNum, plural, STALE_DAYS, type Change } from "./model"

interface Props {
  note: NoteDetail
  q: string
  /** Where another note ("general#9") is read. */
  href(id: string): string
  onFilter(f: Filter): void
  onEdit(): void
  onDelete(why: string): Promise<void>
  onRestore(): void
  onRevert(rev: number): void
  onDecide(follow: boolean): void
}

const link = "rounded-sm text-fg underline underline-offset-3 hover:opacity-75"

export function Reader({ note: n, q, href, onFilter, onEdit, onDelete, onRestore, onRevert, onDecide }: Props) {
  const [deleting, setDeleting] = useState(false)
  const facts = [n.id, `updated ${ago(n.updated)}`, `created ${dateTime(n.created)}`, `used ${plural(n.hits ?? 0, "time")}`]
  return (
    <article className="max-w-[70ch]">
      <div className="flex flex-wrap items-start gap-x-4 gap-y-2">
        <h2 className="min-w-0 flex-1 basis-60 text-xl font-semibold tracking-tight text-balance break-words"><Marked text={n.title || "(untitled)"} q={q} /></h2>
        <div className="flex gap-2">
          {n.deleted ? <Button size="sm" onClick={onRestore}>Restore</Button> : (
            <>
              <Button size="sm" onClick={onEdit}><IconPencil />Edit</Button>
              <Button size="sm" variant="ghost" onClick={() => setDeleting(true)}><IconTrash />Delete</Button>
            </>
          )}
        </div>
      </div>
      <div className="mt-2 flex flex-wrap items-center gap-x-3"><Chips kind={n.kind} tags={n.tags} onFilter={onFilter} /></div>
      {n.deleted ? (
        <p className="mt-3 text-sm text-err">
          Deleted {ago(n.deleted)}{n.replaced_by ? <>, replaced by <Link className={link} to={href(n.replaced_by)}>{n.replaced_by}</Link></> : null}.
        </p>
      ) : null}
      <p className="mt-4 text-base leading-7 break-words whitespace-pre-wrap"><Marked text={n.text ?? ""} q={q} /></p>
      <Followed note={n} onDecide={onDecide} />
      <p className="num mt-4 flex flex-wrap gap-x-4 text-sm text-fg-3" title={`Updated ${dateTime(n.updated)}`}>{facts.map((f) => <span key={f}>{f}</span>)}</p>
      {n.near?.id && noteNum(n.near.id) ? (
        <p className="mt-2 text-sm text-fg-2">Similar to <Link className={link} to={href(n.near.id)}>{n.near.id}: {n.near.title}</Link> <span className="num text-fg-3">({int((n.near.score ?? 0) * 100)}% alike)</span></p>
      ) : null}
      {isStale(n) ? <p className="mt-2 text-sm text-warn">No agent has used this note in {STALE_DAYS} days or more. Is it still right?</p> : null}
      <History revisions={n.history} onRevert={onRevert} />
      <DeleteDialog open={deleting} onOpenChange={setDeleting} title={n.title ?? n.id ?? ""} onDelete={onDelete} />
    </article>
  )
}

const WHO: Record<string, string> = { ui: "you", dream: "the dream", curator: "the curator", model: "an agent" }
export const OPS: Record<string, string> = { add: "Added", edit: "Edited", delete: "Deleted", restore: "Restored", merge: "Merged", move: "Moved", revert: "Reverted", retag: "Retagged", rename: "Renamed", project: "Project changed", describe: "Described", follow: "Followed", data: "Kept as data" }

export function ChangeList({ list }: { list: Change[] }) {
  return (
    <dl className="mt-1.5 grid gap-2 text-sm">
      {list.map((c) => (
        <div key={c.field}>
          <dt className="text-fg-3">{c.field}</dt>
          {c.before ? <dd className="break-words whitespace-pre-wrap text-fg-3 line-through decoration-fg-3/60"><span className="sr-only">Before: </span>{c.before}</dd> : null}
          <dd className="break-words whitespace-pre-wrap text-fg-2"><span className="sr-only">After: </span>{c.after || "(empty)"}</dd>
        </div>
      ))}
    </dl>
  )
}

function History({ revisions, onRevert }: { revisions?: NoteRevision[]; onRevert(rev: number): void }) {
  if (!revisions) return null
  return (
    <details className="group mt-5 border-t border-line pt-3">
      <summary className="flex min-h-9 list-none items-center gap-1.5 rounded-sm font-medium [&::-webkit-details-marker]:hidden">
        <IconChevronRight aria-hidden="true" className="size-4 text-fg-3 transition-transform group-open:rotate-90" />History<span className="num font-normal text-fg-3">{revisions.length}</span>
      </summary>
      {revisions.length === 0 ? <p className="py-2 text-sm text-fg-3">No earlier versions.</p> : null}
      <ol className="divide-y divide-line">
        {revisions.map((r) => {
          const list = changes(r.before, r.after)
          return (
            <li key={r.rev} className="py-3">
              <p className="flex flex-wrap items-center gap-x-3 text-sm">
                <Badge>{OPS[r.op ?? ""] ?? r.op}</Badge>
                <span className="text-fg-3" title={dateTime(r.at)}>by {WHO[r.source ?? ""] ?? r.source}, {ago(r.at)}</span>
                {r.rev ? <Button size="sm" variant="ghost" className="ml-auto" aria-label={`Revert revision ${r.rev}`} onClick={() => onRevert(r.rev!)}>Revert</Button> : null}
              </p>
              <ChangeList list={list} />
            </li>
          )
        })}
      </ol>
    </details>
  )
}

function DeleteDialog({ open, onOpenChange, title, onDelete }: { open: boolean; onOpenChange(o: boolean): void; title: string; onDelete(why: string): Promise<void> }) {
  const [why, setWhy] = useState(""), [busy, setBusy] = useState(false), [error, setError] = useState("")
  const run = async () => {
    setBusy(true); setError("")
    try { await onDelete(why.trim()); onOpenChange(false); setWhy("") } catch (e) { setError(message(e)) } finally { setBusy(false) }
  }
  return (
    <Modal open={open} onOpenChange={(o) => { setError(""); onOpenChange(o) }} title="Delete note" description={`“${title}” moves to Deleted. Agents stop seeing it; you can restore it.`}
      footer={<><Button onClick={() => onOpenChange(false)} disabled={busy}>Cancel</Button><Button variant="danger" onClick={() => void run()} disabled={busy}>Delete note</Button></>}>
      <form onSubmit={(e) => { e.preventDefault(); void run() }}>
        <Field label="Reason (optional)">{(c) => <Input {...c} autoFocus maxLength={200} value={why} onChange={(e) => setWhy(e.target.value)} />}</Field>
      </form>
      {error ? <div className="mt-3"><ErrorNote>{error}</ErrorNote></div> : null}
    </Modal>
  )
}
