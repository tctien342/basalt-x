/** A new source: a link, looked at before it is added, or files. */
import { useState, type FormEvent } from "react"
import { Link, useNavigate } from "react-router"
import { IconPlus } from "@tabler/icons-react"

import { api } from "@/api/client"
import { Button } from "@/components/ui/button"
import { Failure, failed, type Failed } from "@/components/ui/failure"
import { Field, Input } from "@/components/ui/fields"
import { Select } from "@/components/ui/select"
import { Modal } from "@/components/ui/overlay"
import { ErrorNote } from "@/components/ui/panel"
import { int } from "@/lib/format"
import { Segmented } from "@/components/ui/segmented"
import { FlowSheet, MovedFields, sent, startBlock, useOpenPage, type OpenField, type Script, type Values } from "@/features/script"
import { fieldErrors } from "@/features/train/domain"
import { useLookUp, useOverview } from "./bits"
import { DatasetChoice, type Choice } from "./Dataset"
import { FilePicker, sendFiles } from "./Files"
import { ONLY_LOOKED_UP, PACK_COSTS } from "./Uses"
import { ABOUT_MAX, asked, COLUMN_NAMES, count, INTERVALS, lookText, type Columns, type Library, type LibraryDocs, type Look } from "./domain"

export function AddSource() {
  const { data, refresh } = useOverview(), [open, setOpen] = useState(false)
  return (
    <>
      <Button variant="primary" disabled={!data?.available} onClick={() => setOpen(true)}><IconPlus />Add source</Button>
      {open ? <AddDialog accepted={data?.files ?? []} onClose={() => { setOpen(false); refresh() }} /> : null}
    </>
  )
}

/** A list of which one is taken, by a click. */
function Choices({ title, hint, rows, busy, pick }: { title: string; hint: string; rows: { key: string; name: string; about: string }[]; busy: boolean; pick(key: string): void }) {
  return (
    <section aria-label={title} className="border-t border-line pt-3">
      <h3 className="text-sm font-medium">{title}</h3><p className="mt-0.5 text-sm text-pretty text-fg-3">{hint}</p>
      <ul className="-mx-2 mt-2 max-h-72 overflow-y-auto">{rows.map((r) => (
        <li key={r.key}><button type="button" disabled={busy} onClick={() => pick(r.key)} className="w-full rounded-md px-2 py-1.5 text-left hover:bg-raised disabled:opacity-60">
          <span className="block text-base [overflow-wrap:anywhere]">{r.name}</span>{r.about ? <span className="num line-clamp-2 text-sm text-fg-3">{r.about}</span> : null}
        </button></li>
      ))}</ul>
    </section>
  )
}

function AddDialog({ accepted, onClose }: { accepted: string[]; onClose(): void }) {
  const navigate = useNavigate(), [from, setFrom] = useState<"link" | "files">("link")
  const [link, setLink] = useState(""), [look, setLook] = useState<Look | null>(null), [name, setName] = useState(""), [every, setEvery] = useState(24)
  const [libraries, setLibraries] = useState<Library[] | null>(null), [docs, setDocs] = useState<LibraryDocs | null>(null)
  const [rows, setRows] = useState(""), [script, setScript] = useState<Script | null>(null), [writing, setWriting] = useState(false)
  const [files, setFiles] = useState<File[]>([]), looks = useLookUp(), [about, setAbout] = useState(""), [byClaude, setByClaude] = useState(false), [teach, setTeach] = useState(false), [busy, setBusy] = useState(""), [error, setError] = useState<Failed | null>(null), [refused, setRefused] = useState<Record<string, string>>({})
  const run = async (what: string, go: () => Promise<void>) => {
    setBusy(what); setError(null); setRefused({})
    try { await go() } catch (e) { setRefused(fieldErrors(e)); setError(failed(e)) } finally { setBusy("") }
  }
  const lookAt = async (at: string, called?: string) => {
    const got = (await api.knowledge.look(at)) as Look
    setLink(at); setLibraries(null); setDocs(null)
    setLook(got); setName(called ?? got.name); setRows(String(got.dataset?.rows ?? ""))
  }
  /** A library's own documentation: read at once when it stands in one place, else the user says which part. */
  const docsOf = async (library: string) => {
    const got = (await api.knowledge.find({ library })) as LibraryDocs
    if (got.links.length === 1) return lookAt(got.links[0].link, got.name)
    setDocs(got)
  }
  const shown = (id: string) => { onClose(); void navigate(`/models/knowledge/${encodeURIComponent(id)}`) }
  const more = { ...(about.trim() ? { about: about.trim() } : {}), ...(byClaude ? { origin_note: "claude" } : teach ? { wants_pack: true } : {}) }
  const submit = (e: FormEvent) => {
    e.preventDefault()
    if (busy) return
    if (from === "files") return void run("add", async () => {
      const { id } = (await api.knowledge.create({ name: name.trim(), ...more })) as { id: string }
      await sendFiles(id, files)
      shown(id)
    })
    if (!look) return void run("look", async () => {
      const of = asked(link)
      if ("link" in of) return lookAt(of.link)
      setDocs(null); setLibraries(null)
      if ("library" in of) return docsOf(of.library)
      setLibraries(((await api.knowledge.find(of)) as { libraries: Library[] }).libraries)
    })
    void run("add", async () => {
      const own = name.trim() !== look.name, d = look.dataset
      shown(((await api.knowledge.create({ link: look.link, every_h: every, ...more, ...(own ? { name: name.trim() } : {}), ...(d ? { dataset: { config: d.config, split: d.split, ...(script ? {} : { columns: d.columns }), rows: Number(rows) }, ...(script ? { script: sent(script) } : {}) } : {}) })) as { id: string }).id)
    })
  }
  // what the chat may change here, and how
  const d = look?.dataset, [turn, setTurn] = useState(0)
  const fields: Record<string, OpenField> = d ? {
    config: { label: "Configuration", value: d.config, choices: d.configs }, split: { label: "Split", value: d.split, choices: d.splits },
    rows: { label: "Rows at most", value: Number(rows) || null, min: 1, max: look.limit },
    ...(script ? {} : Object.fromEntries((Object.keys(COLUMN_NAMES) as (keyof Columns)[]).map((k) => [`column.${k}`, { label: `${COLUMN_NAMES[k]} column`, value: d.columns[k] ?? null, choices: d.names, optional: true }]))),
  } : {}
  const change = async (v: Values) => {
    const named = Object.keys(v).filter((k) => k.startsWith("column."))
    if (v.config !== undefined || v.split !== undefined || named.length) {
      const columns: Columns = { ...d!.columns }
      for (const k of named) columns[k.slice(7) as keyof Columns] = (v[k] as string | null) ?? undefined
      setLook((await api.knowledge.look(link.trim(), { config: String(v.config ?? d!.config), ...(v.config === undefined || v.split !== undefined ? { split: String(v.split ?? d!.split) } : {}), ...(named.length ? { columns } : {}) })) as Look)
      if (v.config !== undefined || v.split !== undefined) setScript(null)
      setTurn((n) => n + 1)
    }
    if (v.rows !== undefined) setRows(String(v.rows ?? ""))
  }
  const place = d ? { for: "pack" as const, repo: d.repo, config: d.config, split: d.split } : null
  useOpenPage(place ? { place, name: `the dialog that adds the dataset ${place.repo} as a knowledge source`, fields, change, showScript: () => setWriting(true) } : null)
  const again = (choice: Choice) => void run("look", async () => { setLook((await api.knowledge.look(link.trim(), { ...choice })) as Look); setScript(null) })
  const fits = !look?.dataset || ((!!script || !look.dataset.why) && Number.isInteger(Number(rows)) && Number(rows) >= 1 && Number(rows) <= look.limit)
  const ready = from === "files" ? !!name.trim() && files.length > 0 : look ? !look.same && !!name.trim() && fits : !!link.trim()
  const nameField = <Field label="Name" error={refused.name}>{(c) => <Input {...c} maxLength={80} value={name} onChange={(e) => setName(e.target.value)} />}</Field>
  // an older server knows neither
  const uses = looks ? (
    <>
      <Field label="What it is good for (optional)" error={refused.about} hint="One line. The model reads it to know when to search here.">{(c) => <Input {...c} maxLength={ABOUT_MAX} placeholder="How to use the debugger GDB" value={about} onChange={(e) => setAbout(e.target.value)} />}</Field>
      <fieldset className="grid gap-2">
        <legend className="mb-1.5 text-sm font-medium">Use it for</legend>
        <label className="flex items-start gap-2"><input type="checkbox" className="mt-1 size-4 shrink-0 accent-fg" checked disabled /><span>Look up<span className="block text-sm text-pretty text-fg-3">Always on. Ready soon after it is read.</span></span></label>
        <label className="flex items-start gap-2"><input type="checkbox" className="mt-1 size-4 shrink-0 accent-fg" checked={teach && !byClaude} disabled={byClaude} onChange={(e) => setTeach(e.target.checked)} /><span>Also teach it to the model (pack)<span className="block text-sm text-pretty text-fg-3">{byClaude ? "Not with text by Claude in it." : PACK_COSTS}</span></span></label>
      </fieldset>
      <label className="flex items-start gap-2"><input type="checkbox" className="mt-1 size-4 shrink-0 accent-fg" checked={byClaude} onChange={(e) => setByClaude(e.target.checked)} /><span>Text by Claude is in it<span className="block text-sm text-pretty text-fg-3">{ONLY_LOOKED_UP}</span></span></label>
    </>
  ) : null
  return (
    <Modal beside open onOpenChange={(o) => { if (!o && busy !== "add") onClose() }} title="Add source" description="A source is read again by itself, so what it holds stays current."
      footer={<>{look?.dataset?.why && !script ? <p role="alert" className="mr-auto min-w-0 text-sm text-pretty text-warn">Not for a pack as it is: {look.dataset.why}. <Link to="/models/training" onClick={onClose} className="underline underline-offset-3">Training</Link></p> : null}<Button onClick={onClose} disabled={busy === "add"}>Cancel</Button><Button type="submit" form="add-source" variant="primary" disabled={!ready || !!busy}>
        {busy === "look" ? "Looking…" : busy === "add" ? "Adding…" : from === "link" && !look ? (!link.trim() || "link" in asked(link) ? "Look at the link" : "Find the library") : "Add source"}</Button></>}>
      <form id="add-source" onSubmit={submit} className="flex flex-col gap-4">
        <Segmented<"link" | "files"> label="Where it comes from" className="self-start" value={from} onChange={(v) => { setFrom(v); setError(null); setRefused({}); if (v === "files") setLook(null) }}
          options={[{ value: "link", label: "A link" }, { value: "files", label: "Files" }]} />
        {from === "link" ? (
          <Field label="Link or library name" error={refused.link ?? refused.name} hint="A documentation site, a GitHub folder, one page or file, or a dataset on Hugging Face: everything below the link is read. Or a library’s name, such as tailwind.">
            {(c) => <Input {...c} autoFocus autoCapitalize="none" placeholder="https://nextjs.org/docs" spellCheck={false} value={link} onChange={(e) => { setLink(e.target.value); setLook(null); setScript(null); setRefused({}); setLibraries(null); setDocs(null) }} />}
          </Field>
        ) : <>{nameField}<FilePicker accepted={accepted} files={files} onChange={setFiles} disabled={!!busy} />{uses}</>}
        {from === "link" && !look && docs ? (
          <Choices title={`${docs.name}: which part?`} hint="A part becomes a source and a pack of its own. You can add others later." rows={docs.links.map((l) => ({
            key: l.link, name: l.label, about: l.files === null ? "" : count(l.files, "document") }))} busy={!!busy}
            pick={(at) => void run("look", () => lookAt(at, `${docs.name}: ${at.split("/").at(-1)}`))} />
        ) : from === "link" && !look && libraries ? (
          libraries.length ? <Choices title="Which library?" hint="Found with Context7. What is read is the library’s own documentation, not Context7’s excerpts." rows={libraries.map((l) => ({
            key: l.id, name: l.name, about: [l.site ? "website" : l.id, l.stars === null ? "" : `${int(l.stars)} stars`, l.about].filter(Boolean).join(", ") }))} busy={!!busy} pick={(id) => void run("look", () => docsOf(id))} />
            : <p role="status" className="text-sm text-fg-3">No library of this name was found. Paste the link of its documentation instead.</p>
        ) : null}
        {from === "link" && look ? (
          <>
            <div role="status" className="border-t border-line pt-3 text-sm">
              <p className="text-pretty">{lookText(look)}.</p>
              {look.sample.length > 1 ? <p className="mt-1 line-clamp-2 text-fg-3 [overflow-wrap:anywhere]">{look.sample.join(", ")}</p> : null}
              <p className="mt-1 text-fg-3">{look.licence ? `Licence: ${look.licence}` : "No licence is stated: check that you may use it."}</p>
              {look.same ? <p className="mt-1 text-warn">This link is <Link to={`/models/knowledge/${encodeURIComponent(look.same)}`} onClick={onClose} className="underline underline-offset-3">a source already</Link>.</p> : null}
            </div>
            <MovedFields fields={fields} />
            {look.dataset ? <DatasetChoice key={`${look.dataset.config} ${look.dataset.split} ${turn}`} of={look.dataset} limit={look.limit} rows={rows} setRows={setRows} busy={!!busy} refused={refused} again={again} script={!!script} write={() => setWriting(true)} /> : null}
            {nameField}
            {uses}
            <Field label="Read it again">
              {(c) => <Select {...c} className="min-w-56 self-start" value={String(every)} onChange={(h) => setEvery(Number(h))} options={INTERVALS.map((i) => ({ value: String(i.h), title: i.label[0].toUpperCase() + i.label.slice(1), about: i.h ? undefined : "It stays as it is until you press the button." }))} />}
            </Field>
          </>
        ) : null}
        {error && !Object.keys(refused).length ? <ErrorNote><Failure {...error} /></ErrorNote> : null}
      </form>
      {writing && place ? <FlowSheet key={`${place.config} ${place.split}`} place={place} rows={Number(rows) || undefined} action="Use these blocks" start={startBlock("pack", { ...look?.dataset?.columns })} use={setScript} onClose={() => setWriting(false)} /> : null}
    </Modal>
  )
}
