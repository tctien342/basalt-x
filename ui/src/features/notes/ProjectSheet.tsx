import { useEffect, useState, type KeyboardEvent } from "react"

import type { NoteCategoryStat } from "@/api/types"
import { Button } from "@/components/ui/button"
import { Field, Input, Textarea } from "@/components/ui/fields"
import { Sheet } from "@/components/ui/overlay"
import { ErrorNote } from "@/components/ui/panel"
import { message } from "./data"
import { ABOUT_MAX, catLabel, projectBody } from "./model"

interface Props {
  project: NoteCategoryStat
  onDirty(dirty: boolean): void
  onSave(body: Record<string, unknown>): Promise<void>
  onClose(): void
}

/** A project's line and aliases. */
export function ProjectSheet({ project, onDirty, onSave, onClose }: Props) {
  const [base] = useState(() => ({ about: project.about ?? "", aliases: project.aliases ?? [] }))
  const [about, setAbout] = useState(base.about), [aliases, setAliases] = useState(base.aliases.join(", "))
  const [busy, setBusy] = useState(false), [error, setError] = useState("")
  const dirty = about !== base.about || aliases !== base.aliases.join(", ")
  useEffect(() => { onDirty(dirty); return () => onDirty(false) }, [dirty, onDirty])

  const save = async () => {
    const body = projectBody(project.slug ?? "", base, about, aliases)
    if (!body) return onClose()
    setBusy(true); setError("")
    try { await onSave(body) } catch (e) { setError(message(e)) } finally { setBusy(false) }
  }
  const keys = (e: KeyboardEvent) => { if (e.key === "Enter" && (e.ctrlKey || e.metaKey)) { e.preventDefault(); if (!busy) void save() } }
  return (
    <Sheet open onOpenChange={(o) => { if (!o) onClose() }} title={`Project ${catLabel(project.slug)}`} description="What agents read about this project, and the other names it answers to."
      footer={<><Button onClick={onClose} disabled={busy}>Cancel</Button><Button variant="primary" onClick={() => void save()} disabled={busy}>Save project</Button></>}>
      <form className="flex flex-col gap-4" onKeyDown={keys} onSubmit={(e) => { e.preventDefault(); void save() }}>
        <Field label="Line" hint={`One line about the project, at most ${ABOUT_MAX} characters.`}>{(c) => <Textarea {...c} autoFocus rows={3} className="min-h-0" maxLength={ABOUT_MAX} value={about} onChange={(e) => { setAbout(e.target.value.replace(/\n/g, " ")); setError("") }} />}</Field>
        <Field label="Aliases" hint="Other names, separated by commas. A note filed under one of them lands in this project.">{(c) => <Input {...c} autoCapitalize="none" value={aliases} onChange={(e) => { setAliases(e.target.value); setError("") }} />}</Field>
        {error ? <ErrorNote>{error}</ErrorNote> : null}
        <button type="submit" hidden />
      </form>
    </Sheet>
  )
}
