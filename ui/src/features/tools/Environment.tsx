/** The owner's environment variables, API keys among them: one place for all tools and skills, opened from the pages of both (serve/tool_env.py). */
import { useState, type FormEvent } from "react"
import { IconCopy, IconEye, IconEyeOff, IconKey, IconPencil, IconPlus, IconTrash } from "@tabler/icons-react"

import { ApiError, api } from "@/api/client"
import { Button, IconButton } from "@/components/ui/button"
import { Field, Input, Switch, Textarea } from "@/components/ui/fields"
import { Confirm, Modal } from "@/components/ui/overlay"
import { ErrorNote, Skeleton } from "@/components/ui/panel"
import { toast } from "@/components/ui/toast"
import { copyText } from "@/features/engine/copy"
import { errorText, isMissing } from "@/features/models/domain"
import { usePoll } from "@/lib/usePoll"

interface Variable { name: string; hidden: boolean; about: string; updated: number; value?: string }
interface EnvData { entries: Variable[]; limits: { entries: number; value: number; about: number; hidden_min: number } }
/** `was`: the variable that is changed; none: a new one. `value` null: it stays as it is. */
interface Draft { was?: Variable; name: string; value: string | null; hidden: boolean; about: string }

const valueOf = async (name: string) => ((await api.tools.env(name)) as { value: string }).value

export function EnvironmentButton({ size }: { size?: "sm" }) {
  const [open, setOpen] = useState(false), [typing, setTyping] = useState(false), [leaving, setLeaving] = useState(false)
  const close = () => { setTyping(false); setOpen(false) }
  return (
    <>
      <Button size={size} onClick={() => setOpen(true)}><IconKey />Environment</Button>
      <Modal open={open} onOpenChange={(o) => { if (o) setOpen(true); else if (typing) setLeaving(true); else close() }} className="max-w-160" title="Environment"
        description="API keys and settings that every tool and skill gets as environment variables, in Python, Node and shell alike.">
        {open ? <Variables typing={setTyping} /> : null}
      </Modal>
      <Confirm open={leaving} onOpenChange={setLeaving} title="Close without saving?" description="What you typed is not saved yet." action="Close" onConfirm={close} />
    </>
  )
}

function Variables({ typing }: { typing(on: boolean): void }) {
  const feed = usePoll("tools-env", async () => (await api.tools.env()) as EnvData, { intervalMs: 60_000 })
  const [just, setJust] = useState<{ of?: EnvData; now?: EnvData }>({}), data = just.now && just.of === feed.data ? just.now : feed.data
  const [draft, setDraft] = useState<Draft | null>(null), [gone, setGone] = useState<Variable | null>(null)
  const edit = (to: Draft | null) => { setDraft(to); typing(!!to) }
  const took = (now: unknown) => { setJust({ of: feed.data, now: now as EnvData }); feed.refresh() }
  if (!data) return feed.error ? <ErrorNote action={<Button size="sm" onClick={feed.refresh}>Try again</Button>}>{isMissing(feed.error) ? "A newer server is needed for this." : `The variables did not load: ${errorText(feed.error)}`}</ErrorNote>
    : <div aria-busy="true" className="grid gap-2"><Skeleton className="h-12" /><Skeleton className="h-12" /></div>
  if (draft) return <Editor draft={draft} set={edit} limits={data.limits} taken={data.entries.map((e) => e.name)} saved={(now) => { took(now); edit(null); toast(`Saved ${draft.name}. The next run has it.`) }} />
  const full = data.entries.length >= data.limits.entries
  return (
    <div className="flex flex-col gap-3">
      {data.entries.length ? <ul aria-label="Variables" className="divide-y divide-line border-y border-line">{data.entries.map((e) => <Row key={`${e.name} ${e.updated}`} e={e} edit={() => edit({ was: e, name: e.name, value: e.value ?? null, hidden: e.hidden, about: e.about })} remove={() => setGone(e)} />)}</ul>
        : <p className="text-base text-pretty text-fg-3">There are none yet. Add an API key here, and a script reads it with <code className="font-mono text-sm">os.environ["NAME"]</code>, <code className="font-mono text-sm">process.env.NAME</code> or <code className="font-mono text-sm">$NAME</code>.</p>}
      <div><Button disabled={full} title={full ? `There are ${data.limits.entries} already, the most there can be` : undefined} onClick={() => edit({ name: "", value: "", hidden: true, about: "" })}><IconPlus />Add variable</Button></div>
      <p className="text-sm text-pretty text-fg-3">A hidden value is taken out of what a tool or command gives back, so the model and the logs do not get it by accident. It is no wall: a script with a network can still send it away, so give keys with few rights and a spending limit. Values lie on the server in a file only its owner can read, not encrypted.</p>
      <Confirm open={!!gone} onOpenChange={(o) => { if (!o) setGone(null) }} title={`Delete ${gone?.name ?? ""}?`} description="Tools and skills that need it fail from the next run on. The value cannot be brought back." action="Delete variable"
        onConfirm={async () => { if (gone) { took(await api.tools.dropEnv(gone.name)); toast(`Deleted ${gone.name}`) } }} />
    </div>
  )
}

function Row({ e, edit, remove }: { e: Variable; edit(): void; remove(): void }) {
  const [value, setValue] = useState<string | null>(e.value ?? null), [failed, setFailed] = useState("")
  const get = async (then: (v: string) => void | Promise<void>) => { setFailed(""); try { await then(value ?? await valueOf(e.name)) } catch (x) { setFailed(errorText(x)) } }
  return (
    <li className="flex items-start gap-3 py-2.5">
      <div className="min-w-0 flex-1">
        <p className="font-mono text-sm font-medium break-all">{e.name}{e.hidden ? null : <span className="ml-2 font-sans font-normal text-fg-3">the model may see it</span>}</p>
        <p className="max-h-32 overflow-y-auto font-mono text-sm break-all whitespace-pre-wrap text-fg-2">{value ?? <span aria-label="hidden value">••••••••••••</span>}</p>
        {e.about ? <p className="mt-0.5 text-sm text-pretty text-fg-3">{e.about}</p> : null}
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
      <Field label="Value" error={wrong.value} hint={d.value === null ? "Leave it empty to keep the value it has." : undefined}>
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
