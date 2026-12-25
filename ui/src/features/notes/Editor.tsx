import { useEffect, useState, type KeyboardEvent } from "react"

import type { NoteSummary } from "@/api/types"
import { Button } from "@/components/ui/button"
import { Field, Input, Textarea } from "@/components/ui/fields"
import { Select } from "@/components/ui/select"
import { ErrorNote } from "@/components/ui/panel"
import { int } from "@/lib/format"
import { message } from "./data"
import { changedElsewhere, fieldsOf, KIND_ABOUT, kindLabel, KINDS, TEXT_MAX, TITLE_MAX, type Fields } from "./model"

interface Props {
  /** Undefined writes a new note. */
  note?: NoteSummary
  /** The same note as the server has it now. */
  current?: NoteSummary
  defaults: { category: string; kind: string }
  categories: string[]
  tags: string[]
  onDirty(dirty: boolean): void
  /** Rejecting keeps the form and shows the message. */
  onSave(fields: Fields, before: Fields): Promise<void>
  onCancel(): void
  onReload(): void
}

export function Editor({ note, current, defaults, categories, tags, onDirty, onSave, onCancel, onReload }: Props) {
  const [base] = useState(() => ({ note, fields: fieldsOf(note, defaults) }))
  const [f, setF] = useState(base.fields), [busy, setBusy] = useState(false), [error, setError] = useState("")
  const dirty = JSON.stringify(f) !== JSON.stringify(base.fields)
  useEffect(() => { onDirty(dirty); return () => onDirty(false) }, [dirty, onDirty])
  const set = (patch: Partial<Fields>) => { setF((v) => ({ ...v, ...patch })); setError("") }

  const save = async () => {
    const problem = !f.text.trim() ? "Write the note text first." : !f.category.trim() ? "Pick a project, or general or global." : note && !f.title.trim() ? "Give the note a title." : ""
    if (problem) return setError(problem)
    setBusy(true); setError("")
    try { await onSave(f, base.fields) } catch (e) { setError(message(e)) } finally { setBusy(false) }
  }
  const keys = (e: KeyboardEvent) => {
    if (e.nativeEvent.isComposing) return
    if (e.key === "Escape") { e.preventDefault(); e.stopPropagation(); onCancel() }
    else if (e.key === "Enter" && (e.ctrlKey || e.metaKey)) { e.preventDefault(); if (!busy) void save() }
  }

  return (
    <form aria-label={note ? `Edit ${note.id}` : "New note"} className="flex max-w-160 flex-col gap-4" onKeyDown={keys} onSubmit={(e) => { e.preventDefault(); void save() }}>
      <h2 className="text-xl font-semibold tracking-tight">{note ? "Edit note" : "New note"}</h2>
      {note && current && changedElsewhere(base.note!, current) ? (
        <ErrorNote action={<Button size="sm" onClick={onReload}>Reload</Button>}>This note changed elsewhere while you were editing. Reload shows the new version.</ErrorNote>
      ) : null}
      <Field label="Title">{(c) => <Input {...c} autoFocus maxLength={TITLE_MAX} value={f.title} placeholder={note ? undefined : "Optional: the first words of the text are used"} onChange={(e) => set({ title: e.target.value })} />}</Field>
      <div className="grid gap-4 sm:grid-cols-[minmax(0,1fr)_10rem]">
        <Field label="Project">{(c) => <><Input {...c} list="note-projects" autoComplete="off" value={f.category} onChange={(e) => set({ category: e.target.value })} /><datalist id="note-projects">{categories.map((p) => <option key={p} value={p} />)}</datalist></>}</Field>
        <Field label="Kind">{(c) => <Select {...c} className="w-full" value={f.kind} onChange={(kind) => set({ kind })} options={KINDS.map((k) => ({ value: k, title: kindLabel(k), about: KIND_ABOUT[k] }))} />}</Field>
      </div>
      <fieldset>
        <legend className="mb-1.5 text-sm font-medium text-fg-2">Tags, up to 3</legend>
        <div className="grid grid-cols-3 gap-2">
          {f.tags.map((t, i) => <Input key={i} aria-label={`Tag ${i + 1}`} list="note-tags" autoComplete="off" value={t} onChange={(e) => set({ tags: f.tags.map((x, j) => (j === i ? e.target.value : x)) })} />)}
        </div>
        <datalist id="note-tags">{tags.map((t) => <option key={t} value={t} />)}</datalist>
      </fieldset>
      <Field label="Text" hint={<span className="num block text-right">{int(f.text.length)} of {int(TEXT_MAX)} characters</span>}>
        {(c) => <Textarea {...c} rows={13} maxLength={TEXT_MAX} value={f.text} onChange={(e) => set({ text: e.target.value })} />}
      </Field>
      {error ? <ErrorNote>{error}</ErrorNote> : null}
      <div className="flex flex-wrap items-center gap-2">
        <Button type="submit" variant="primary" disabled={busy}>Save</Button>
        <Button onClick={onCancel} disabled={busy}>Cancel</Button>
        <span className="ml-auto text-sm text-fg-3 max-md:hidden">Ctrl+Enter saves, Esc cancels</span>
      </div>
    </form>
  )
}
