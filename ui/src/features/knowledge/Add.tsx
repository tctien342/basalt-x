/** A new source: a link, looked at before it is added, or files. */
import { useState, type FormEvent } from "react"
import { Link, useNavigate } from "react-router"
import { IconPlus } from "@tabler/icons-react"

import { api } from "@/api/client"
import { Button } from "@/components/ui/button"
import { Field, Input, Select } from "@/components/ui/fields"
import { Modal } from "@/components/ui/overlay"
import { ErrorNote } from "@/components/ui/panel"
import { Segmented } from "@/components/ui/segmented"
import { errorText } from "@/features/models/domain"
import { ScriptSheet, sent, type Script } from "@/features/script"
import { fieldErrors } from "@/features/train/domain"
import { useOverview } from "./bits"
import { DatasetChoice, type Choice } from "./Dataset"
import { FilePicker, sendFiles } from "./Files"
import { INTERVALS, lookText, type Look } from "./domain"

export function AddSource() {
  const { data, refresh } = useOverview(), [open, setOpen] = useState(false)
  return (
    <>
      <Button variant="primary" disabled={!data?.available} onClick={() => setOpen(true)}><IconPlus />Add source</Button>
      {open ? <AddDialog accepted={data?.files ?? []} onClose={() => { setOpen(false); refresh() }} /> : null}
    </>
  )
}

function AddDialog({ accepted, onClose }: { accepted: string[]; onClose(): void }) {
  const navigate = useNavigate(), [from, setFrom] = useState<"link" | "files">("link")
  const [link, setLink] = useState(""), [look, setLook] = useState<Look | null>(null), [name, setName] = useState(""), [every, setEvery] = useState(24)
  const [rows, setRows] = useState(""), [script, setScript] = useState<Script | null>(null), [writing, setWriting] = useState(false)
  const [files, setFiles] = useState<File[]>([]), [busy, setBusy] = useState(""), [error, setError] = useState(""), [refused, setRefused] = useState<Record<string, string>>({})
  const run = async (what: string, go: () => Promise<void>) => {
    setBusy(what); setError(""); setRefused({})
    try { await go() } catch (e) { setRefused(fieldErrors(e)); setError(errorText(e)) } finally { setBusy("") }
  }
  const shown = (id: string) => { onClose(); void navigate(`/models/knowledge/${encodeURIComponent(id)}`) }
  const submit = (e: FormEvent) => {
    e.preventDefault()
    if (busy) return
    if (from === "files") return void run("add", async () => {
      const { id } = (await api.knowledge.create({ name: name.trim() })) as { id: string }
      await sendFiles(id, files)
      shown(id)
    })
    if (!look) return void run("look", async () => {
      const got = (await api.knowledge.look(link.trim())) as Look
      setLook(got); setName(got.name); setRows(String(got.dataset?.rows ?? ""))
    })
    void run("add", async () => {
      const own = name.trim() !== look.name, d = look.dataset
      shown(((await api.knowledge.create({ link: look.link, every_h: every, ...(own ? { name: name.trim() } : {}), ...(d ? { dataset: { config: d.config, split: d.split, ...(script ? {} : { columns: d.columns }), rows: Number(rows) }, ...(script ? { script: sent(script) } : {}) } : {}) })) as { id: string }).id)
    })
  }
  const again = (choice: Choice) => void run("look", async () => { setLook((await api.knowledge.look(link.trim(), { ...choice })) as Look); setScript(null) })
  const fits = !look?.dataset || ((!!script || !look.dataset.why) && Number.isInteger(Number(rows)) && Number(rows) >= 1 && Number(rows) <= look.limit)
  const ready = from === "files" ? !!name.trim() && files.length > 0 : look ? !look.same && !!name.trim() && fits : !!link.trim()
  const nameField = <Field label="Name" error={refused.name}>{(c) => <Input {...c} maxLength={80} value={name} onChange={(e) => setName(e.target.value)} />}</Field>
  return (
    <Modal open onOpenChange={(o) => { if (!o && busy !== "add") onClose() }} title="Add source" description="A source is read again by itself, so what it holds stays current."
      footer={<><Button onClick={onClose} disabled={busy === "add"}>Cancel</Button><Button type="submit" form="add-source" variant="primary" disabled={!ready || !!busy}>
        {busy === "look" ? "Looking…" : busy === "add" ? "Adding…" : from === "link" && !look ? "Look at the link" : "Add source"}</Button></>}>
      <form id="add-source" onSubmit={submit} className="flex flex-col gap-4">
        <Segmented<"link" | "files"> label="Where it comes from" className="self-start" value={from} onChange={(v) => { setFrom(v); setError(""); setRefused({}); if (v === "files") setLook(null) }}
          options={[{ value: "link", label: "A link" }, { value: "files", label: "Files" }]} />
        {from === "link" ? (
          <Field label="Link" error={refused.link} hint="A documentation site, a GitHub folder, one page or file, or a dataset on Hugging Face. Everything below the link is read.">
            {(c) => <Input {...c} type="url" autoFocus placeholder="https://nextjs.org/docs" spellCheck={false} value={link} onChange={(e) => { setLink(e.target.value); setLook(null); setScript(null); setRefused({}) }} />}
          </Field>
        ) : <>{nameField}<FilePicker accepted={accepted} files={files} onChange={setFiles} disabled={!!busy} /></>}
        {from === "link" && look ? (
          <>
            <div role="status" className="border-t border-line pt-3 text-sm">
              <p className="text-pretty">{lookText(look)}.</p>
              {look.sample.length > 1 ? <p className="mt-1 line-clamp-2 text-fg-3 [overflow-wrap:anywhere]">{look.sample.join(", ")}</p> : null}
              <p className="mt-1 text-fg-3">{look.licence ? `Licence: ${look.licence}` : "No licence is stated: check that you may use it."}</p>
              {look.same ? <p className="mt-1 text-warn">This link is <Link to={`/models/knowledge/${encodeURIComponent(look.same)}`} onClick={onClose} className="underline underline-offset-3">a source already</Link>.</p> : null}
            </div>
            {look.dataset ? <DatasetChoice key={`${look.dataset.config} ${look.dataset.split}`} of={look.dataset} limit={look.limit} rows={rows} setRows={setRows} busy={!!busy} refused={refused} again={again} script={!!script} write={() => setWriting(true)} /> : null}
            {nameField}
            <Field label="Read it again">
              {(c) => <Select {...c} className="self-start" value={every} onChange={(e) => setEvery(Number(e.target.value))}>{INTERVALS.map((i) => <option key={i.h} value={i.h}>{i.label[0].toUpperCase() + i.label.slice(1)}</option>)}</Select>}
            </Field>
          </>
        ) : null}
        {error && !Object.keys(refused).length ? <ErrorNote>{error}</ErrorNote> : null}
      </form>
      {writing && look?.dataset ? <ScriptSheet place={{ for: "pack", repo: look.dataset.repo, config: look.dataset.config, split: look.dataset.split }} rows={Number(rows) || undefined} action="Use this script" use={setScript} onClose={() => setWriting(false)} /> : null}
    </Modal>
  )
}
