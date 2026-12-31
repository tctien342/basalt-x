/** The facts: short rows made from the notes, one of which is put behind a question that names its thing. The list of all, those of one note, and who gets them. */
import { useState } from "react"
import { Link } from "react-router"
import { cn } from "cn"

import { api } from "@/api/client"
import type { FactFields, NoteFact } from "@/api/types"
import { Badge, Status } from "@/components/ui/badge"
import { Button } from "@/components/ui/button"
import { Field, Input, SearchInput } from "@/components/ui/fields"
import { escEmpties } from "@/components/ui/find"
import { Sheet } from "@/components/ui/overlay"
import { Empty, ErrorNote, Skeleton } from "@/components/ui/panel"
import { Segmented } from "@/components/ui/segmented"
import { Select } from "@/components/ui/select"
import { toast } from "@/components/ui/toast"
import { useTools } from "@/features/tools/feed"
import type { Tool } from "@/features/tools/domain"
import { int } from "@/lib/format"
import { message, useLoad } from "./data"
import { Pager } from "./List"
import { WhoDoes } from "@/features/engine/helper-panel"
import { FACTS, FACTS_WHO, factChange, factForm, factsWho, plural, type FactForm } from "./model"
import { useNotes } from "./space"

const SIZE = 50

function Edit({ fact, relations, onDone }: { fact: NoteFact; relations: Record<string, string>; onDone(changed: boolean): void }) {
  const notes = useNotes()
  const [form, setForm] = useState(() => factForm(fact)), [busy, setBusy] = useState(false), [error, setError] = useState("")
  const put = (k: keyof FactForm) => (e: { target: { value: string } }) => { setForm({ ...form, [k]: e.target.value }); setError("") }
  const save = async () => {
    const change: Partial<FactFields> | null = factChange(fact, form)
    if (!change) return onDone(false)
    setBusy(true)
    try { await notes.factEdit({ id: fact.id, ...change }); toast("Saved the fact"); onDone(true) } catch (e) { setError(message(e)); setBusy(false) }
  }
  return (
    <form className="grid gap-3 py-3 sm:grid-cols-2" onSubmit={(e) => { e.preventDefault(); if (!busy) void save() }}
      onKeyDown={(e) => { if (e.key === "Escape") { e.preventDefault(); e.stopPropagation(); onDone(false) } }}>
      <Field label="Name">{(c) => <Input {...c} autoFocus maxLength={60} value={form.name} onChange={put("name")} />}</Field>
      <Field label="What it says of it">{(c) => <Select {...c} className="w-full" value={form.relation} onChange={(relation) => setForm({ ...form, relation })} options={Object.entries(relations).map(([value, about]) => ({ value, title: value, about }))} />}</Field>
      <Field label="Answer" className="sm:col-span-2">{(c) => <Input {...c} maxLength={160} value={form.answer} onChange={put("answer")} />}</Field>
      <Field label="Other names" hint="In English or Vietnamese, separated by commas.">{(c) => <Input {...c} value={form.names} onChange={put("names")} />}</Field>
      <Field label="Words of the question" hint="A question must have one of them besides the name.">{(c) => <Input {...c} value={form.words} onChange={put("words")} />}</Field>
      {error ? <div className="sm:col-span-2"><ErrorNote>{error}</ErrorNote></div> : null}
      <div className="flex gap-2 sm:col-span-2"><Button size="sm" type="submit" variant="primary" disabled={busy}>Save fact</Button><Button size="sm" onClick={() => onDone(false)}>Cancel</Button></div>
    </form>
  )
}

/** `href`: where its note is read; without it the rows are those of the open note. */
export function FactRows({ facts, relations, href, onOpen, onChanged }: { facts: NoteFact[]; relations: Record<string, string>; href?(id: string): string; onOpen?(): void; onChanged(): void }) {
  const notes = useNotes(), [editing, setEditing] = useState<number | null>(null)
  const act = async (run: () => Promise<unknown>, done: () => void) => { try { await run(); done() } catch (e) { toast(message(e), { tone: "err" }) } finally { onChanged() } }
  const remove = (f: NoteFact) => void act(() => notes.factDelete(f.id), () => toast(`Deleted the fact about ${f.name}`, { action: { label: "Undo", run: () => void act(() => notes.factRestore(f.id), () => toast("The fact is back")) } }))
  return (
    <ul className="divide-y divide-line">
      {facts.map((f) => (
        <li key={f.id}>
          {editing === f.id ? <Edit fact={f} relations={relations} onDone={(changed) => { setEditing(null); if (changed) onChanged() }} /> : (
            <div className="flex flex-wrap items-start gap-x-4 gap-y-1 py-2.5">
              <div className="min-w-0 flex-1 basis-60">
                <p className="[overflow-wrap:anywhere]"><span className="font-medium">{f.name}</span> <span className="text-fg-3">{f.relation}</span> {f.answer}</p>
                <p className="flex flex-wrap items-center gap-x-2.5 text-sm text-fg-3">
                  {href ? <Link to={href(f.note)} onClick={onOpen} title={f.title} className="rounded-sm underline underline-offset-3 hover:text-fg">{f.note}</Link> : null}
                  {f.names.length ? <span>also {f.names.join(", ")}</span> : null}
                  {f.by === "ui" ? <Badge>Yours</Badge> : null}
                  {f.clash.length ? <Badge tone="warn" title="Another note says something else. Neither is used until you delete or correct one.">Contradicts another</Badge> : null}
                </p>
              </div>
              <div className="flex gap-1"><Button size="sm" variant="ghost" aria-label={`Edit the fact about ${f.name}`} onClick={() => setEditing(f.id)}>Edit</Button><Button size="sm" variant="ghost" aria-label={`Delete the fact about ${f.name}`} onClick={() => remove(f)}>Delete</Button></div>
            </div>
          )}
        </li>
      ))}
    </ul>
  )
}

/** Those of the open note, under it. */
export function NoteFactList({ note, version, onChanged }: { note: string; version: string; onChanged(): void }) {
  const notes = useNotes(), got = useLoad(`facts|${note}`, version, () => notes.facts({ note })).data
  return got?.facts.length ? (
    <section aria-label="Facts" className="mt-6 border-t border-line pt-4">
      <h3 className="font-semibold">Facts</h3>
      <FactRows facts={got.facts} relations={got.relations} onChanged={onChanged} />
    </section>
  ) : null
}

function Who({ tool, onSaved }: { tool: Tool; onSaved(t: Tool): void }) {
  const who = factsWho(tool), on = tool.aliases
  const pick = async (to: keyof typeof FACTS_WHO) => {
    try { onSaved(((await api.tools.save(FACTS, FACTS_WHO[to].set)) as { tool: Tool }).tool) } catch (e) { toast(`Not saved. ${message(e)}`, { tone: "err" }) }
  }
  return (
    <div>
      <h3 className="mb-1.5 font-medium">Who gets them</h3>
      <Segmented label="Who gets them" value={who} onChange={(v) => void pick(v as keyof typeof FACTS_WHO)} options={Object.entries(FACTS_WHO).map(([value, w]) => ({ value, label: w.label }))} />
      <p className="mt-1.5 text-sm text-pretty text-fg-3">{FACTS_WHO[who].about}{who === "off" ? "" : on.length ? ` On now for ${on.length > 4 ? `${on.length} aliases` : on.join(", ")}.` : " No alias has them yet."}</p>
      {who === "off" ? null : <WhoDoes jobs={["notes-facts"]} />}
    </div>
  )
}

export function FactsSheet({ open, onOpenChange, version, href, onChanged }: { open: boolean; onOpenChange(open: boolean): void; version: string; href(ref: string): string; onChanged(): void }) {
  const notes = useNotes(), tools = useTools(), tool = tools.data?.tools.find((t) => t.name === FACTS)
  const [q, setQ] = useState(""), [offset, setOffset] = useState(0)
  const { data, error } = useLoad(open ? `facts|${q}|${offset}` : null, version, () => notes.facts({ q, offset, limit: SIZE }))
  const read = async () => { try { await notes.factsRead(); onChanged() } catch (e) { toast(message(e), { tone: "err" }) } }
  return (
    <Sheet open={open} onOpenChange={onOpenChange} title="Facts" description="Short answers made from the notes. A question that names a thing gets at most three of them, without the model having to search." className="max-w-180">
      {tool ? <Who tool={tool} onSaved={(t) => tools.put(FACTS, t)} /> : null}
      {data?.waiting ? (
        <div className="mt-4 flex flex-wrap items-center gap-x-4 gap-y-2 text-sm text-fg-2">
          {data.reading ? <Status tone="ember" live>Reading the notes, {plural(data.waiting, "note")} to go. Your requests come first.</Status>
            : <><span>{plural(data.waiting, "note")} not read for facts yet.</span><Button size="sm" onClick={() => void read()}>Read them now</Button></>}
        </div>
      ) : null}
      <SearchInput label="Search the facts" count={q.trim() && data ? `${int(data.total)} found` : ""} className="mt-4" value={q} onChange={(e) => { setQ(e.target.value); setOffset(0) }} onKeyDown={escEmpties(q, () => { setQ(""); setOffset(0) })} />
      {error ? <div className="mt-3"><ErrorNote>The facts could not be read: {message(error)}</ErrorNote></div> : null}
      {data?.clashes ? <p className="mt-3 text-sm text-warn">{plural(data.clashes, "fact")} contradict each other. None of them is used until you delete or correct one.</p> : null}
      <div className={cn("mt-2 border-t border-line", !data && !error && "border-0")}>
        {!data ? (error ? null : <Skeleton className="h-40" />)
          : data.facts.length ? <FactRows facts={data.facts} relations={data.relations} href={href} onOpen={() => onOpenChange(false)} onChanged={onChanged} />
          : <Empty title={q ? `No fact matches “${q}”` : "No facts yet"}>{q ? undefined : data.reading ? "They appear here as the notes are read." : "They are made once an alias uses them, or when you have the notes read."}</Empty>}
      </div>
      {data ? <Pager total={data.total} offset={offset} size={SIZE} onGo={setOffset} /> : null}
    </Sheet>
  )
}
