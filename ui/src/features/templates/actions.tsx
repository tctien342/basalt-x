/** What is done with a whole template: make one, rename, delete, give it to an alias, write it to a file. */
import { useState, type ReactNode } from "react"
import { IconFileImport } from "@tabler/icons-react"

import { ApiError, api } from "@/api/client"
import { Button } from "@/components/ui/button"
import { Field, Input, Textarea } from "@/components/ui/fields"
import { Confirm, Modal } from "@/components/ui/overlay"
import { ErrorNote } from "@/components/ui/panel"
import { Select } from "@/components/ui/select"
import { toast } from "@/components/ui/toast"
import { errorText, type Defaults } from "@/features/models/domain"
import { idFrom, MOST, ORIGINAL, type Check, type Row, type TemplatesData, type Whole } from "./domain"
import { keepDraft } from "./drafts"
import type { Put } from "./feed"

export interface Body { name: string; about: string; source: string; note?: string; rev: number | null }
/** Why a save was refused: it moved on (`newer`: as it is now), or an alias uses it and a check stops it. */
export interface Refused { newer?: Row | null; checks?: Check[] }
export function refusal(e: unknown): Refused | null {
  if (!(e instanceof ApiError) || e.status !== 409) return null
  const d = e.data as { template?: Row | null; checks?: Check[] } | null
  return d?.checks ? { checks: d.checks } : { newer: d?.template ?? null }
}
export async function saveTemplate(id: string, body: Body): Promise<Row> {
  const got = (await api.chatTemplates.save(id, { ...body })) as { template?: Row } & Row
  return got.template ?? got
}
export const sourceOf = async (id: string, data: TemplatesData): Promise<string> => (id === ORIGINAL ? data.original.source : ((await api.chatTemplates.get(id)) as Whole).source)

/** What a new one begins with. `source`: a text of the page's; else that of the template `from`. */
export interface Start { from?: string; source?: string; name?: string; about?: string; /** What `source` is, in a few words. */ what?: string }
export function NewTemplate({ start, data, put, onClose, made }: { start: Start; data: TemplatesData; put: Put; onClose(): void; made(row: Row): void }) {
  const [name, setName] = useState(start.name ?? ""), [about, setAbout] = useState(start.about ?? ""), [from, setFrom] = useState(start.source === undefined ? start.from ?? ORIGINAL : "given"), [file, setFile] = useState<{ name: string; text: string } | null>(null), [failed, setFailed] = useState(""), [busy, setBusy] = useState(false), [pressed, setPressed] = useState(false)
  const id = idFrom(name, data.templates.map((t) => t.id)), wrong = pressed && !name.trim() ? "Give it a name: the lists show it." : undefined
  const create = async () => {
    setPressed(true)
    if (!name.trim() || busy) return
    setBusy(true); setFailed("")
    try {
      const source = from === "file" ? file!.text : from === "given" ? start.source! : from === "empty" ? "" : await sourceOf(from, data)
      const row = await saveTemplate(id, { name: name.trim(), about: about.trim(), source, rev: null })
      put(row.id, row); toast(`Made ${row.name}`); made(row)
    } catch (e) { setFailed(errorText(e)) }
    setBusy(false)
  }
  return (
    <Modal size="medium" open onOpenChange={(o) => { if (!o && !busy) onClose() }} title="New template" description="A copy to change. Nothing uses it before you say so."
      footer={<><Button onClick={onClose} disabled={busy}>Cancel</Button><Button variant="primary" type="submit" form="new-template" disabled={busy}>{busy ? "Creating…" : "Create template"}</Button></>}>
      <form id="new-template" noValidate className="flex flex-col gap-4 pt-1" onSubmit={(e) => { e.preventDefault(); void create() }}>
        <Field label="Name" error={wrong} hint={name.trim() ? <>A request calls it <span className="font-mono">{id}</span>.</> : undefined}>{(c) => <Input {...c} maxLength={MOST.name} value={name} placeholder="Shorter tool rules" onChange={(e) => setName(e.target.value)} />}</Field>
        <Field label="Begin with">{(c) => <Select {...c} className="w-full" value={from} onChange={setFrom} options={[
          ...(start.source === undefined ? [] : [{ value: "given", title: start.what ?? "This text" }]), ...(file ? [{ value: "file", title: file.name }] : []),
          { value: ORIGINAL, title: "The original", about: "Works as it is. The safest start." }, ...data.templates.map((t) => ({ value: t.id, title: t.name, about: t.about })), { value: "empty", title: "An empty text", about: "For one that is written from nothing." }]} />}</Field>
        <label className="-mt-2 inline-flex min-h-7.5 cursor-pointer items-center gap-1.5 self-start rounded-md text-sm text-fg-2 hover:text-fg has-focus-visible:outline-2 has-focus-visible:outline-ember"><IconFileImport aria-hidden="true" className="size-4" />Take it from a file
          <input type="file" accept=".jinja,.jinja2,.j2,.txt" className="sr-only" onChange={(e) => {
            const f = e.target.files?.[0]
            if (f) void f.text().then((text) => { setFile({ name: f.name, text }); setFrom("file"); if (!name.trim()) setName(f.name.replace(/\.[^.]+$/, "").replace(/[-_]+/g, " ")) })
          }} /></label>
        <Field label="What is it for?">{(c) => <Textarea {...c} rows={2} maxLength={MOST.about} className="min-h-14" value={about} onChange={(e) => setAbout(e.target.value)} />}</Field>
        {failed ? <ErrorNote>Not created: {failed}</ErrorNote> : null}
      </form>
    </Modal>
  )
}

export function RenameTemplate({ row, source, put, onClose, done }: { row: Row; /** The saved one. */ source: string; put: Put; onClose(): void; done(row: Row): void }) {
  const [name, setName] = useState(row.name), [about, setAbout] = useState(row.about), [failed, setFailed] = useState(""), [busy, setBusy] = useState(false)
  const save = async () => {
    if (!name.trim() || busy) return
    setBusy(true); setFailed("")
    try { const now = await saveTemplate(row.id, { name: name.trim(), about: about.trim(), source, note: "Renamed", rev: row.rev }); put(now.id, now); done(now); onClose() }
    catch (e) { setFailed(refusal(e)?.newer !== undefined ? "It was saved somewhere else in the meantime. Close this and try again." : errorText(e)) }
    setBusy(false)
  }
  return (
    <Modal open onOpenChange={(o) => { if (!o && !busy) onClose() }} title={`Rename ${row.name}`} description={<>Requests go on calling it <span className="font-mono">{row.id}</span>.</>}
      footer={<><Button onClick={onClose} disabled={busy}>Cancel</Button><Button variant="primary" type="submit" form="rename-template" disabled={busy || !name.trim()}>Rename</Button></>}>
      <form id="rename-template" noValidate className="flex flex-col gap-4 pt-1" onSubmit={(e) => { e.preventDefault(); void save() }}>
        <Field label="Name">{(c) => <Input {...c} maxLength={MOST.name} value={name} onChange={(e) => setName(e.target.value)} />}</Field>
        <Field label="What is it for?">{(c) => <Textarea {...c} rows={2} maxLength={MOST.about} className="min-h-14" value={about} onChange={(e) => setAbout(e.target.value)} />}</Field>
        {failed ? <ErrorNote>Not renamed: {failed}</ErrorNote> : null}
      </form>
    </Modal>
  )
}

/** The other defaults of the alias stay. null: the original. */
export async function setTemplateOf(alias: { name: string; defaults?: Defaults | null }, id: string | null) {
  const { chat_template: _, ...rest } = alias.defaults ?? {}
  await api.lora.updateAlias(alias.name, { defaults: id ? { ...rest, chat_template: id } : rest })
}

export function DeleteTemplate({ row, put, onClose, gone }: { row: Row; put: Put; onClose(): void; gone?(): void }) {
  const n = row.used_by.length
  const about: ReactNode = n ? <>{row.used_by.join(", ")} {n === 1 ? "uses" : "use"} it. From the next request on {n === 1 ? "it gets" : "they get"} the original again. The template and all its versions are lost.</> : "It is lost with all its versions. Export it first to keep it."
  return (
    <Confirm open onOpenChange={(o) => { if (!o) onClose() }} title={`Delete ${row.name}?`} action={n ? "Take it back and delete" : "Delete template"} description={about} onConfirm={async () => {
      if (n) {
        const { aliases = [] } = await api.lora.aliases()
        for (const name of row.used_by) { const alias = aliases.find((a) => a.name === name) as Parameters<typeof setTemplateOf>[0] | undefined; if (alias) await setTemplateOf(alias, null) }
      }
      await api.chatTemplates.remove(row.id)
      put(row.id, null); keepDraft(row.id, null); toast(`Deleted ${row.name}`); gone?.()
    }} />
  )
}

export function exportFile(id: string, source: string) {
  const a = document.createElement("a"), href = URL.createObjectURL(new Blob([source], { type: "text/plain;charset=utf-8" }))
  a.href = href; a.download = `${id}.jinja`; a.click()
  setTimeout(() => URL.revokeObjectURL(href), 1000)
}
