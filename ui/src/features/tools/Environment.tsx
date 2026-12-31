/** The owner's environment variables, API keys among them: one store for all. `EnvironmentButton` opens the manager; `EnvField` picks the ones that a tool, a skill or
 *  the working folder gets (serve/tool_env.py). */
import { useState, type FormEvent } from "react"
import { Link } from "react-router"
import { IconClipboardText, IconCopy, IconEye, IconEyeOff, IconKey, IconPencil, IconPlus, IconTrash } from "@tabler/icons-react"

import { ApiError, api } from "@/api/client"
import { Button, IconButton } from "@/components/ui/button"
import { Field, Input, SearchInput, Switch, Textarea } from "@/components/ui/fields"
import { countOf, escEmpties } from "@/components/ui/find"
import { Confirm, Modal } from "@/components/ui/overlay"
import { ErrorNote, Skeleton } from "@/components/ui/panel"
import { Segmented } from "@/components/ui/segmented"
import { SelectMany } from "@/components/ui/select"
import { toast } from "@/components/ui/toast"
import { copyText } from "@/features/engine/copy"
import { errorText, isMissing } from "@/features/models/domain"
import { finder } from "@/lib/find"
import { usePoll } from "@/lib/usePoll"
import { fromDotenv } from "./dotenv"

interface User { kind: "tool" | "skill" | "folder" | "storage"; id: string; label: string }
export interface Variable { name: string; hidden: boolean; about: string; updated: number; value?: string; used_by: User[] }
interface EnvData { entries: Variable[]; limits: { entries: number; value: number; about: number; hidden_min: number } }
/** `was`: the variable that is changed; none: a new one. `value` null: it stays as it is. */
interface Draft { was?: Variable; name: string; value: string | null; hidden: boolean; about: string }
type Show = "all" | "hidden" | "open" | "unused"

/** Where the sandbox puts the folder that a variable names, when not where it says (serve/tool_env.py `in_jail`). */
export const inSandbox = (name: string, value: string): string | null =>
  /(?:^|_)(?:DIR|DIRECTORY|FOLDER)$/i.test(name) && /^\/[^/\n][^\n]*$/.test(value) && !/^\/(?:tmp|usr|etc|proc|sys|dev|bin|sbin|lib|lib64)(?:\/|$)/.test(value) ? `/tmp/${value.replace(/^\/+|\/+$/g, "")}` : null

const valueOf = async (name: string) => ((await api.tools.env(name)) as { value: string }).value
export const useEnv = () => usePoll("tools-env", async () => (await api.tools.env()) as EnvData, { intervalMs: 60_000 })
const linkOf = (u: User): string => (u.kind === "tool" ? `/tools/${encodeURIComponent(u.id)}` : u.kind === "skill" ? `/skills/${encodeURIComponent(u.id)}` : u.kind === "storage" ? "/engine/settings" : "/tools")

function Manager({ open, setOpen }: { open: boolean; setOpen(on: boolean): void }) {
  const [typing, setTyping] = useState(false), [leaving, setLeaving] = useState(false)
  const close = () => { setTyping(false); setOpen(false) }
  return (
    <>
      <Modal open={open} onOpenChange={(o) => { if (o) setOpen(true); else if (typing) setLeaving(true); else close() }} className="max-w-200" title="Environment"
        description="One store of API keys and settings for all tools and skills. Each of them picks the ones it gets, as environment variables in Python, Node and shell alike.">
        {open ? <Variables typing={setTyping} leave={close} /> : null}
      </Modal>
      <Confirm open={leaving} onOpenChange={setLeaving} title="Close without saving?" description="What you typed is not saved yet." action="Close" onConfirm={close} />
    </>
  )
}

export function EnvironmentButton() {
  const [open, setOpen] = useState(false)
  return <><Button aria-label="Environment" onClick={() => setOpen(true)}><IconKey /><span className="max-sm:hidden">Environment</span></Button><Manager open={open} setOpen={setOpen} /></>
}

/** The variables that one thing gets, out of the store. A server without the store shows nothing. */
export function EnvField({ value, onChange, disabled, className }: { value: string[]; onChange(env: string[]): void; disabled?: boolean; className?: string }) {
  const feed = useEnv(), [open, setOpen] = useState(false), entries = feed.data?.entries
  if (!entries) return null
  const gone = value.filter((n) => !entries.some((e) => e.name === n))
  const options = [...entries.map((e) => ({ value: e.name, title: e.name, about: e.about || (e.hidden ? "Hidden from the model" : e.value) })), ...gone.map((n) => ({ value: n, title: n, about: "Not in the store any more" }))]
  return (
    <>
      <Field className={className} label="Environment variables" hint={gone.length ? undefined : "It gets these and no others."} error={gone.length ? `${gone.join(", ")}: not in the store. Add ${gone.length === 1 ? "it" : "them"} under Manage, or take ${gone.length === 1 ? "it" : "them"} out here.` : undefined}>
        {(c) => <span className="flex gap-2">
          {options.length ? <SelectMany {...c} className="min-w-0 flex-1" options={options} value={value} onChange={onChange} disabled={disabled} placeholder="None" /> : <span className="flex min-w-0 flex-1 items-center text-sm text-fg-3">The store is empty.</span>}
          <Button onClick={() => setOpen(true)}><IconKey />Manage</Button>
        </span>}
      </Field>
      <Manager open={open} setOpen={setOpen} />
    </>
  )
}

function Variables({ typing, leave }: { typing(on: boolean): void; leave(): void }) {
  const feed = useEnv(), [query, setQuery] = useState(""), [show, setShow] = useState<Show>("all")
  const [just, setJust] = useState<{ of?: EnvData; now?: EnvData }>({}), data = just.now && just.of === feed.data ? just.now : feed.data
  const [draft, setDraft] = useState<Draft | null>(null), [gone, setGone] = useState<Variable | null>(null), [paste, setPaste] = useState<string | null>(null)
  const edit = (to: Draft | null) => { setDraft(to); typing(!!to) }
  const took = (now: unknown) => { setJust({ of: feed.data, now: now as EnvData }); feed.refresh() }
  if (!data) return feed.error ? <ErrorNote action={<Button size="sm" onClick={feed.refresh}>Try again</Button>}>{isMissing(feed.error) ? "A newer server is needed for this." : `The variables did not load: ${errorText(feed.error)}`}</ErrorNote>
    : <div aria-busy="true" className="grid gap-2"><Skeleton className="h-12" /><Skeleton className="h-12" /></div>
  if (draft) return <Editor draft={draft} set={edit} limits={data.limits} taken={data.entries.map((e) => e.name)} saved={(now) => { took(now); edit(null); toast(`Saved ${draft.name}. The next run has it.`) }} />
  if (paste !== null) return <Paste text={paste} set={(t) => { setPaste(t); typing(!!t) }} data={data} took={took} />
  const all = data.entries, full = all.length >= data.limits.entries, hit = finder(query)
  const of: Record<Show, Variable[]> = { all, hidden: all.filter((e) => e.hidden), open: all.filter((e) => !e.hidden), unused: all.filter((e) => !e.used_by.length) }
  const found = of[show].filter((e) => hit([e.name, e.about, e.value, ...e.used_by.map((u) => u.label)]))
  const add = <><Button disabled={full} title={full ? `There are ${data.limits.entries} already, the most there can be` : undefined} variant="primary" onClick={() => edit({ name: "", value: "", hidden: true, about: "" })}><IconPlus />Add variable</Button><Button disabled={full} onClick={() => setPaste("")}><IconClipboardText />Paste .env</Button></>
  return (
    <div className="flex flex-col gap-3">
      {all.length ? <>
        <div className="flex flex-wrap items-center gap-2">
          <SearchInput label="Search variables" count={countOf(!!query.trim(), found.length, all.length)} className="min-w-44 flex-1" value={query} onChange={(e) => setQuery(e.target.value)} onKeyDown={escEmpties(query, () => setQuery(""))} />
          {add}
        </div>
        <Segmented<Show> label="Which variables" className="self-start" value={show} onChange={(v) => setShow(v)} options={[{ value: "all", label: "All", count: all.length }, { value: "hidden", label: "Hidden", count: of.hidden.length }, { value: "open", label: "Readable", count: of.open.length }, { value: "unused", label: "Not used", count: of.unused.length }]} />
        {found.length ? <ul aria-label="Variables" className="divide-y divide-line border-y border-line">{found.map((e) => <Row key={`${e.name} ${e.updated}`} e={e} leave={leave} edit={() => edit({ was: e, name: e.name, value: e.value ?? null, hidden: e.hidden, about: e.about })} remove={() => setGone(e)} />)}</ul>
          : <p className="py-6 text-center text-fg-3">{query.trim() ? `Nothing here contains “${query.trim()}”.` : "None of this sort."}</p>}
      </> : <>
        <p className="text-pretty text-fg-3">There are none yet. Add an API key here and pick it in a tool or skill. Its script reads it with <code className="font-mono text-sm">os.environ["NAME"]</code>, <code className="font-mono text-sm">process.env.NAME</code> or <code className="font-mono text-sm">$NAME</code>.</p>
        <div className="flex flex-wrap gap-2">{add}</div>
      </>}
      <p className="text-sm text-pretty text-fg-3">A hidden value is taken out of what a tool or command gives back, so the model and the logs do not get it by accident. It is no wall: a script with a network can still send it away, so give keys with few rights and a spending limit. Values lie on the server in a file only its owner can read, not encrypted.</p>
      <Confirm open={!!gone} onOpenChange={(o) => { if (!o) setGone(null) }} title={`Delete ${gone?.name ?? ""}?`} description={gone?.used_by.length ? `${gone.used_by.map((u) => u.label).join(", ")} will not get it from the next run on. The value cannot be brought back.` : "Nothing uses it. The value cannot be brought back."} action="Delete variable"
        onConfirm={async () => { if (gone) { took(await api.tools.dropEnv(gone.name)); toast(`Deleted ${gone.name}`) } }} />
    </div>
  )
}

/** Many at once, as a .env file has them. One after the other: what was refused stays in the field. */
function Paste({ text, set, data, took }: { text: string; set(t: string | null): void; data: EnvData; took(now: unknown): void }) {
  const [busy, setBusy] = useState(false), [refused, setRefused] = useState<string[]>([]), { rows, wrong } = fromDotenv(text), known = rows.filter((r) => data.entries.some((e) => e.name === r.name))
  const save = async (ev: FormEvent) => {
    ev.preventDefault(); ev.stopPropagation()
    setBusy(true)
    const bad: string[] = [], left: string[] = []
    for (const r of rows) {
      try { took(await api.tools.setEnv({ name: r.name, value: r.value, ...(known.includes(r) ? {} : { hidden: r.value.trim().length >= data.limits.hidden_min }) })) } catch (e) {
        const by = e instanceof ApiError ? (e.data as { errors?: Record<string, string> } | null)?.errors : undefined
        bad.push(`${r.name}: ${by ? Object.values(by).join(", ") : errorText(e)}`); left.push(r.line)
      }
    }
    setBusy(false); setRefused(bad)
    if (rows.length > bad.length) toast(`Saved ${rows.length - bad.length} variables`)
    set(left.length ? left.join("\n") : null)
  }
  return (
    <form noValidate autoComplete="off" onSubmit={(ev) => void save(ev)} className="flex flex-col gap-3">
      <Field label="Lines of a .env file" hint={`NAME=value, one a line. Values of ${data.limits.hidden_min} characters and more are hidden from the model; you can change that for each.`} error={wrong.length ? `Not read: ${wrong.join(", ")}` : undefined}>
        {(c) => <Textarea {...c} autoFocus rows={8} spellCheck={false} className="font-mono text-sm" value={text} onChange={(e) => { set(e.target.value); setRefused([]) }} />}
      </Field>
      {rows.length ? <p className="text-sm text-pretty text-fg-2">{rows.length === 1 ? "1 variable" : `${rows.length} variables`}: {rows.map((r) => r.name).join(", ")}.{known.length ? ` ${known.map((r) => r.name).join(", ")} ${known.length === 1 ? "gets" : "get"} a new value.` : ""}</p> : null}
      {refused.map((r) => <p key={r} role="alert" className="text-sm text-err">{r}</p>)}
      <div className="flex justify-end gap-2"><Button disabled={busy} onClick={() => set(null)}>Cancel</Button><Button type="submit" variant="primary" disabled={busy || !rows.length || !!wrong.length}>{busy ? "Saving…" : "Save them"}</Button></div>
    </form>
  )
}

function Row({ e, edit, remove, leave }: { e: Variable; edit(): void; remove(): void; leave(): void }) {
  const [value, setValue] = useState<string | null>(e.value ?? null), [failed, setFailed] = useState("")
  const get = async (then: (v: string) => void | Promise<void>) => { setFailed(""); try { await then(value ?? await valueOf(e.name)) } catch (x) { setFailed(errorText(x)) } }
  return (
    <li className="flex items-start gap-3 py-2.5">
      <div className="min-w-0 flex-1">
        <p className="font-mono text-sm font-medium break-all">{e.name}{e.hidden ? null : <span className="whitespace-nowrap ml-2 font-sans font-normal text-fg-3">the model may read it</span>}</p>
        <p className="max-h-32 overflow-y-auto font-mono text-sm break-all whitespace-pre-wrap text-fg-2">{value ?? <span aria-label="hidden value">••••••••••••</span>}</p>
        {e.about ? <p className="mt-0.5 text-sm text-pretty text-fg-3">{e.about}</p> : null}
        <p className="mt-0.5 text-sm text-fg-3">{e.used_by.length ? <>Used by {e.used_by.map((u, i) => <span key={`${u.kind} ${u.id}`}>{i ? ", " : ""}<Link to={linkOf(u)} onClick={leave} className="rounded-sm underline underline-offset-3 hover:text-fg">{u.label}</Link></span>)}</> : "Not used"}</p>
        {failed ? <p role="alert" className="text-sm text-err">{failed}</p> : null}
      </div>
      <div className="-my-1 flex shrink-0">
        {e.hidden ? value === null ? <IconButton label={`Show ${e.name}`} onClick={() => void get((v) => setValue(v))}><IconEye /></IconButton> : <IconButton label={`Hide ${e.name}`} onClick={() => setValue(null)}><IconEyeOff /></IconButton> : null}
        <IconButton label={`Copy ${e.name}`} onClick={() => void get((v) => copyText(v, `Copied ${e.name}`))}><IconCopy /></IconButton>
        <IconButton label={`Change ${e.name}`} onClick={edit}><IconPencil /></IconButton>
        <IconButton label={`Delete ${e.name}`} onClick={remove}><IconTrash /></IconButton>
      </div>
    </li>
  )
}

function Editor({ draft: d, set, limits, taken, saved }: { draft: Draft; set(d: Draft | null): void; limits: EnvData["limits"]; taken: string[]; saved(now: unknown): void }) {
  const [wrong, setWrong] = useState<Record<string, string>>({}), [failed, setFailed] = useState(""), [busy, setBusy] = useState(false)
  const there = inSandbox(d.name, d.value ?? "")
  const type = (to: Partial<Draft>) => { set({ ...d, ...to }); setWrong({}); setFailed("") }
  const save = async (ev: FormEvent) => {
    ev.preventDefault(); ev.stopPropagation()             // the page below may be a form too
    if (!d.was && taken.includes(d.name)) { setWrong({ name: "There is a variable with this name already." }); return }
    setBusy(true); setFailed("")
    try {
      saved(await api.tools.setEnv({ name: d.name, hidden: d.hidden, about: d.about.trim(), ...(d.value === null ? {} : { value: d.value }) }))
    } catch (e) {
      const by = e instanceof ApiError ? (e.data as { errors?: Record<string, string> } | null)?.errors : undefined
      if (by) setWrong(by)
      else setFailed(errorText(e))
      setBusy(false)
    }
  }
  return (
    <form noValidate autoComplete="off" onSubmit={(ev) => void save(ev)} className="flex flex-col gap-4">
      <Field label="Name" error={wrong.name} hint={d.was ? undefined : "As scripts read it, such as OPENAI_API_KEY."}>
        {(c) => <Input {...c} autoFocus={!d.was} className="font-mono" spellCheck={false} disabled={!!d.was} value={d.name} onChange={(e) => type({ name: e.target.value.trim() })} />}
      </Field>
      <Field label="Value" error={wrong.value} hint={d.value === null ? "Leave it empty to keep the value it has." : there ? `In the sandbox this is ${there}: scripts can write only below /tmp there, and it is cleared after hours without use.` : undefined}>
        {(c) => <Textarea {...c} rows={2} className="font-mono" spellCheck={false} autoComplete="off" value={d.value ?? ""} placeholder={d.value === null ? "••••••••••••" : undefined} onChange={(e) => type({ value: e.target.value || (d.was?.hidden ? null : "") })} />}
      </Field>
      <Field label="What it is for" error={wrong.about} hint="Only for you.">{(c) => <Input {...c} maxLength={limits.about} value={d.about} onChange={(e) => type({ about: e.target.value })} />}</Field>
      <div className="flex items-start gap-3">
        <Switch label="Hide the value from the model" checked={d.hidden} onCheckedChange={(hidden) => type({ hidden })} />
        <div className="min-w-0"><p className="text-base">Hide the value from the model</p><p className="text-sm text-pretty text-fg-3">For keys and passwords, at least {limits.hidden_min} characters. Turn it off for a plain setting, such as an address or a region.</p></div>
      </div>
      {failed ? <p role="alert" className="text-sm text-err">{failed}</p> : null}
      <div className="flex justify-end gap-2"><Button disabled={busy} onClick={() => set(null)}>Cancel</Button><Button type="submit" variant="primary" disabled={busy || !d.name || d.value === ""}>{busy ? "Saving…" : "Save variable"}</Button></div>
    </form>
  )
}
