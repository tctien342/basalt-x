import { useState } from "react"
import { Link } from "react-router"
import { cn } from "cn"
import { IconPencil, IconTrash } from "@tabler/icons-react"

import type { NoteDetail } from "@/api/types"
import { Button } from "@/components/ui/button"
import { Field, Input } from "@/components/ui/fields"
import { Modal } from "@/components/ui/overlay"
import { ErrorNote } from "@/components/ui/panel"
import { ago } from "@/lib/format"
import { useNow } from "@/lib/useNow"
import { Around } from "./Around"
import { message } from "./data"
import { NoteFactList } from "./Facts"
import { Followed } from "./Follow"
import { Life } from "./Life"
import { Chips, Marked, type Filter } from "./List"
import { dateTime, isStale, plural, STALE_DAYS } from "./model"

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
  /** When to read its facts again, and what to do when one was changed. */
  version: string
  onChanged(): void
}

const link = "rounded-sm text-fg underline underline-offset-3 hover:opacity-75"

export function Reader({ note: n, q, href, onFilter, onEdit, onDelete, onRestore, onRevert, onDecide, version, onChanged }: Props) {
  const [deleting, setDeleting] = useState(false), now = useNow(10)
  const facts = [n.id, `updated ${ago(n.updated, now)}`, `created ${dateTime(n.created)}`, `used ${plural(n.hits ?? 0, "time")}`]
  return (
    <article className="@container">
      <div className={cn("grid gap-x-10 gap-y-6", n.around?.length && "@4xl:grid-cols-[minmax(0,70ch)_minmax(15rem,20rem)] @4xl:grid-rows-[auto_1fr]")}>
        <div className="min-w-0 max-w-[70ch]">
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
              Deleted {ago(n.deleted, now)}{n.replaced_by ? <>, replaced by <Link className={link} to={href(n.replaced_by)}>{n.replaced_by}</Link></> : null}.
            </p>
          ) : null}
          <p className="mt-4 text-base leading-7 break-words whitespace-pre-wrap"><Marked text={n.text ?? ""} q={q} /></p>
          <Followed note={n} onDecide={onDecide} />
          <p className="num mt-4 flex flex-wrap gap-x-4 text-sm text-fg-3" title={`Updated ${dateTime(n.updated)}`}>{facts.map((f) => <span key={f}>{f}</span>)}</p>
          {n.deleted ? null : <NoteFactList note={n.id!} version={version} onChanged={onChanged} />}
          {isStale(n, now) ? <p className="mt-2 text-sm text-warn">No agent has used this note in {STALE_DAYS} days or more. Is it still right?</p> : null}
        </div>
        {n.around?.length ? <Around around={n.around} similar={n.near?.id} href={href} className="border-t border-line pt-4 @4xl:row-span-2 @4xl:border-0 @4xl:pt-0" /> : null}
        {n.history?.length ? <div className="min-w-0 max-w-[70ch] border-t border-line pt-4"><Life key={n.history[0].rev} revisions={n.history} alias={n.alias} onRevert={onRevert} /></div> : null}
      </div>
      <DeleteDialog open={deleting} onOpenChange={setDeleting} title={n.title ?? n.id ?? ""} onDelete={onDelete} />
    </article>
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
