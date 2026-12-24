/** One own tool: what the model reads about it, its parameters and its code, with a try beside it. */
import { useMemo, useState, type FormEvent } from "react"
import { flushSync } from "react-dom"
import { Link, useNavigate } from "react-router"
import { IconHistory, IconListDetails, IconPlus, IconTrash, IconX } from "@tabler/icons-react"
import { cn } from "cn"

import { ApiError, api } from "@/api/client"
import { Page } from "@/app/page"
import { Outcome, Progress, Rows } from "@/components/motion"
import { Button, IconButton } from "@/components/ui/button"
import { Field, Input, Select, Switch, Textarea } from "@/components/ui/fields"
import { Empty, ErrorNote, Panel } from "@/components/ui/panel"
import { toast } from "@/components/ui/toast"
import { errorText } from "@/features/models/domain"
import { Editor } from "@/features/script/Code"
import { useOpenPage } from "@/features/script/open"
import { useUnsaved } from "@/features/train/unsaved"
import { Differences, toTools } from "./bits"
import { DeleteTool } from "./DeleteTool"
import {
  argsOf, bodyOf, draftOf, HOW, isOwn, KINDS, paramDraft, paramsOf, PREFIX, problems, sameDraft, systemWarning, valuesOf,
  type Kind, type ParamDraft, type ParamType, type Place, type SystemState, type Tool, type ToolDraft, type ToolsData, type Tried, LABEL_MAX, PARAMS_MAX,
} from "./domain"
import { HistorySheet, Versions } from "./History"
import { toolLink, type Put } from "./List"
import { TryTool, type Shown } from "./TryTool"

const TYPES: Record<ParamType, string> = { string: "Text", integer: "Whole number", number: "Number", boolean: "Yes or no" }
/** What a try depends on. */
const running = (d: ToolDraft) => JSON.stringify([d.kind, d.code, d.timeout, paramsOf(d)])

export function ToolEditor({ name, data, put }: { name: string; data: ToolsData; put: Put }) {
  const tool = data.tools.find((t) => t.name === name)
  if (tool && !isOwn(tool)) return <Page title={tool.label || name} note={toTools}><Panel><Empty title="This tool is built in" action={<Link to={`/tools/runs?name=${encodeURIComponent(name)}`} className="underline underline-offset-3">Show its runs</Link>}>{tool.about} It can be switched on and off, but not changed.</Empty></Panel></Page>
  return <Form name={name} tool={tool} data={data} put={put} />
}

function Gone({ name, put }: { name: string; put: Put }) {
  return (
    <Page title={name} note={toTools}>
      <Panel title="There is no tool with this name"><p className="mb-3 text-fg-2">If it was deleted, a version of it can be brought back.</p><Versions name={name} put={put} /></Panel>
    </Page>
  )
}

function Form({ name, tool, data, put }: { name: string; tool?: Tool; data: ToolsData; put: Put }) {
  const navigate = useNavigate(), isNew = name === "new", { system } = data
  // `base`: the entry that the text was made from. `edited`: the text, once it was touched. `before`: the text that a change of the assistant's replaced.
  const [base, setBase] = useState<Tool | null>(tool ?? null), saved = useMemo(() => draftOf(base ?? undefined), [base])
  const [edited, setEdited] = useState<ToolDraft | null>(null), [before, setBefore] = useState<ToolDraft | null>(null), draft = edited ?? saved, dirty = !!edited && !sameDraft(edited, saved)
  const [busy, setBusy] = useState(false), [failed, setFailed] = useState(""), [done, setDone] = useState(false), [pressed, setPressed] = useState(false), [open, setOpen] = useState<"history" | "delete" | null>(null)
  const [values, setValues] = useState<Record<string, string>>({}), [missing, setMissing] = useState<Record<string, string>>({}), [shown, setShown] = useState<(Shown & { as: string }) | null>(null), [trying, setTrying] = useState(false), [notTried, setNotTried] = useState("")
  const unsaved = useUnsaved(dirty)
  // A newer entry takes the place of the older one, unless there is text of the user's that was made from that; its switches alone are no other text.
  const newer = !!tool && (tool.rev ?? 0) > (base?.rev ?? 0), conflict = newer && dirty && !(base && sameDraft(draftOf(tool), saved))
  if (newer && !conflict) setBase(tool)
  const gone = !!base && !tool

  const set = (to: Partial<ToolDraft>) => { setEdited((d) => ({ ...(d ?? saved), ...to })); setDone(false); setFailed("") }
  const takeSaved = (of: ToolDraft, now: Tool) => {
    put(now.name, now)
    setBase(now); setBefore(null); setFailed(""); setDone(true)
    setEdited((d) => (!d || sameDraft(d, of) ? null : d))         // typed on in the meantime
    if (isNew) void unsaved.saved(() => navigate(toolLink(now.name), { replace: true }))
  }
  const showTry = (of: ToolDraft, args: Record<string, unknown>, got: Tried) => { setValues(valuesOf(args)); setMissing({}); setNotTried(""); setShown({ got, of: of.code, as: running(of) }) }
  useOpenPage({
    name: isNew ? "the editor of a new tool" : `the editor of the tool ${name}`,
    tool: {
      draft, saved: gone ? null : base, system, waits: !!before, tried: shown?.as === running(draft) ? shown.got : null, showTry, showSaved: takeSaved,
      // at once, so that the chat's next call finds it
      change: (to) => flushSync(() => { setBefore((b) => b ?? draft); setEdited(to); setDone(false); setFailed("") }),
    },
  })
  if (gone && !dirty) return <Gone name={name} put={put} />

  const wrong = problems(draft, isNew ? data.tools.map((t) => t.name) : [], data.limits), params = paramsOf(draft), count = Object.keys(wrong).length
  /** A new form says nothing about what is still empty until the person tries to save it. */
  const said = (at: Place) => (pressed || !isNew || (at === "name" && draft.name) || at.startsWith("param") ? wrong[at] : undefined)
  const save = async (over = false) => {
    setPressed(true)
    if (busy || before || count) return
    setBusy(true); setDone(false); setFailed("")
    const of = draft, from = over ? tool ?? null : base
    try {
      const { tool: now } = (await api.tools.save(PREFIX + of.name.trim(), bodyOf(of, gone ? null : from))) as { tool: Tool }
      toast(`Saved ${now.label || now.name}`)
      takeSaved(of, now)
    } catch (e) {
      const other = e instanceof ApiError && e.status === 409 ? (e.data as { tool?: Tool | null } | null)?.tool : undefined
      if (other !== undefined && !isNew) put(name, other)
      else setFailed(other ? "There is a tool with this name already. Give yours another one." : errorText(e))
    } finally {
      setBusy(false)
    }
  }
  const tryIt = async () => {
    const { args, errors } = argsOf(params, values), of = draft
    setMissing(errors)
    if (Object.keys(errors).length) return
    setTrying(true); setNotTried("")
    try { showTry(of, args, (await api.tools.try({ kind: of.kind, code: of.code, params, args, timeout_s: Number(of.timeout) })) as Tried) } catch (e) { setNotTried(errorText(e)) } finally { setTrying(false) }
  }
  const blocked = draft.kind === "system" && !system.ready ? `System tools cannot run here: ${system.why ?? "the server does not say why"}` : wrong.timeout || wrong.code || Object.keys(wrong).some((k) => k.startsWith("param")) ? "Put right what is marked first." : ""

  return (
    <Page title={isNew ? "New tool" : base?.label || name} note={toTools} actions={<>
      <Button size="sm" className="lg:hidden" onClick={() => document.getElementById("try")?.scrollIntoView({ behavior: "smooth" })}>Try it</Button>
      {base && !gone ? <>
        <Button className="max-sm:hidden" onClick={() => void navigate(`/tools/runs?name=${encodeURIComponent(name)}`)}><IconListDetails />Runs</Button>
        <Button onClick={() => setOpen("history")}><IconHistory />Versions</Button>
        <Button variant="danger" onClick={() => setOpen("delete")}><IconTrash />Delete tool</Button>
      </> : null}
    </>}>
      <div className="grid items-start gap-4 lg:grid-cols-[minmax(0,1fr)_22rem] xl:grid-cols-[minmax(0,1fr)_28rem]">
        <form noValidate onSubmit={(e: FormEvent) => { e.preventDefault(); void save() }} className="flex min-w-0 flex-col gap-4">
          {conflict ? (
            <Panel title="Saved somewhere else in the meantime">
              <p className="text-pretty text-fg-2">Version {tool!.rev} is newer than the one your text was made from. Yours is still here, nothing of it was saved.</p>
              <div className="my-3 flex flex-wrap gap-2"><Button size="sm" onClick={() => { setEdited(null); setBefore(null); setBase(tool!) }}>Take the newer one, drop mine</Button><Button size="sm" disabled={busy || !!before || !!count} onClick={() => void save(true)}>Save mine as the next version</Button></div>
              <details><summary className="min-h-7 rounded-sm text-sm text-fg-3 hover:text-fg">What is different in mine</summary><div className="pt-2"><Differences from={draftOf(tool)} to={draft} /></div></details>
            </Panel>
          ) : null}
          {gone ? <ErrorNote>This tool was deleted somewhere else. Your text is still here; saving makes the tool again.</ErrorNote> : null}
          {before ? (
            <Panel title="Change by the assistant" actions={<><Button size="sm" variant="primary" onClick={() => setBefore(null)}>Accept</Button><Button size="sm" onClick={() => { setEdited(before); setBefore(null) }}>Undo</Button></>}>
              <p role="status" className="mb-3 text-sm text-fg-2">Read it before you take it. It is not saved yet.</p>
              <Differences from={before} to={draft} />
            </Panel>
          ) : <>
            <About draft={draft} set={set} isNew={isNew} said={said} system={system} />
            <Params list={draft.params} set={(next) => set({ params: next })} said={said} />
            <Panel title="Code" note="Python">
              <Editor text={draft.code} setText={(code) => set({ code })} />
              {said("code") ? <p role="alert" className="mt-1.5 text-sm text-err">{said("code")}</p> : null}
              <p className="mt-2 text-sm text-pretty text-fg-3">{HOW[draft.kind]}</p>
              <Field label="Time limit in seconds" hint="The run is stopped then, and the model is told." error={said("timeout")} className="mt-4 max-w-64">{(c) => <Input {...c} inputMode="numeric" className="num w-28" value={draft.timeout} onChange={(e) => set({ timeout: e.target.value })} />}</Field>
            </Panel>
          </>}
          <div className={cn("flex flex-wrap items-center gap-x-3 gap-y-2 hud hud-solid px-4 py-2.5", dirty || isNew ? "sticky bottom-0 z-10 border-line-strong shadow-float max-md:pr-16" : "border-line")}>
            {busy ? <div className="w-full"><Progress value={null} label="Saving the tool" /></div> : null}
            <div className="min-w-0 flex-1 text-sm">
              {failed ? <p role="alert" className="text-err [overflow-wrap:anywhere]">Not saved: {failed}</p>
                : before ? <p className="text-fg-3">Accept or undo the change of the assistant first.</p>
                : conflict ? <p className="text-warn">Not saved: choose above which text goes on.</p>
                : count && (pressed || !isNew) ? <p className="text-err">{count === 1 ? "1 problem" : `${count} problems`} to fix, marked above.</p>
                : done && !dirty ? <p className="arrive flex items-center gap-2 text-ok"><Outcome ok />Saved.</p>
                : <p className="text-pretty text-fg-3">{isNew ? "A new tool is on in no alias until you switch it on there or by default." : dirty ? "Not saved yet." : "No unsaved changes."}</p>}
            </div>
            {dirty && !isNew && !before ? <Button variant="ghost" onClick={() => { setEdited(null); setFailed("") }}>Discard changes</Button> : null}
            <Button type="submit" variant="primary" disabled={busy || !!before || conflict || (!isNew && !dirty)}>{busy ? "Saving…" : isNew ? "Create tool" : "Save tool"}</Button>
          </div>
        </form>
        <aside id="try" className="flex min-w-0 scroll-mt-4 flex-col lg:sticky lg:top-4 lg:max-h-[calc(100dvh-2rem)]">
          <TryTool params={params} values={values} set={(k, v) => setValues((all) => ({ ...all, [k]: v }))} errors={missing} shown={shown} stale={shown?.as !== running(draft)} busy={trying} failed={notTried} blocked={blocked} run={() => void tryIt()} />
        </aside>
      </div>
      {open === "history" && tool ? <HistorySheet name={name} tool={tool} put={put} unsaved={dirty} onRestored={(now) => { setEdited(null); setBefore(null); setBase(now) }} onClose={() => setOpen(null)} /> : null}
      {open === "delete" && tool ? <DeleteTool tool={tool} put={put} onClose={() => setOpen(null)} gone={() => void unsaved.saved(() => navigate("/tools", { replace: true }))} /> : null}
      {unsaved.dialog}
    </Page>
  )
}

type Part = { set(to: Partial<ToolDraft>): void; said(at: Place): string | undefined }
function About({ draft, set, said, isNew, system }: Part & { draft: ToolDraft; isNew: boolean; system: SystemState }) {
  return (
    <Panel title="Tool">
      <div className="grid gap-4 sm:grid-cols-2">
        <Field label="Name" hint={isNew ? "What the model calls. It cannot be changed later." : "It cannot be changed: runs and aliases name it."} error={isNew ? said("name") : undefined}>
          {(c) => <span className="flex items-center gap-1.5"><span className="font-mono text-fg-3">{PREFIX}</span><Input {...c} autoFocus={isNew} disabled={!isNew} autoComplete="off" autoCapitalize="off" spellCheck={false} className="font-mono" value={draft.name} onChange={(e) => set({ name: e.target.value })} /></span>}
        </Field>
        <Field label="Display name (optional)" hint="How this page lists it.">{(c) => <Input {...c} maxLength={LABEL_MAX} value={draft.label} onChange={(e) => set({ label: e.target.value })} />}</Field>
        <Field label="Description for the model" hint="What it does, and when to use it." error={said("description")} className="sm:col-span-2">{(c) => <Textarea {...c} rows={2} className="field-sizing-content min-h-16" value={draft.description} onChange={(e) => set({ description: e.target.value })} />}</Field>
        <fieldset className="min-w-0 sm:col-span-2">
          <legend className="mb-1.5 text-sm font-medium text-fg-2">Where it runs</legend>
          <div className="grid gap-2 sm:grid-cols-2">
            {(Object.keys(KINDS) as Kind[]).map((k) => {
              const off = k === "system" && !system.ready && draft.kind !== k
              return (
                <label key={k} className={cn("flex cursor-pointer items-start gap-3 rounded-md border border-line px-3 py-2.5 transition-colors hover:bg-raised", draft.kind === k && "border-line-strong bg-raised", off && "cursor-not-allowed opacity-60")}>
                  <input type="radio" name="kind" checked={draft.kind === k} disabled={off} onChange={() => set({ kind: k })} className="mt-1 size-4 shrink-0 accent-(--fg)" />
                  <span className="min-w-0"><span className="block font-medium">{KINDS[k].name}</span><span className="block text-sm text-pretty text-fg-3">{KINDS[k].reach(system.user)}</span>
                    {k === "system" ? <span className="mt-1 block text-sm text-pretty text-warn">{system.ready ? systemWarning(system.user) : `Not available: ${system.why ?? "the server does not say why"}`}</span> : null}</span>
                </label>
              )
            })}
          </div>
        </fieldset>
      </div>
    </Panel>
  )
}

function Params({ list, set, said }: { list: ParamDraft[]; set(next: ParamDraft[]): void; said: Part["said"] }) {
  const edit = (id: number, to: Partial<ParamDraft>) => set(list.map((p) => (p.id === id ? { ...p, ...to } : p)))
  return (
    <Panel title="Parameters" note="What the model fills in">
      {list.length ? (
        <Rows className="divide-y divide-line border-b border-line">
          {list.map((p, i) => {
            const at = p.name || `parameter ${i + 1}`, why = said(`param ${p.id}`)
            return (
              <li key={p.id} className="grid grid-cols-[minmax(0,1fr)_auto] gap-x-3 gap-y-2 py-3 first:pt-0 sm:grid-cols-[minmax(0,1fr)_9rem_auto_auto]">
                <Input aria-label={`Name of parameter ${i + 1}`} aria-invalid={why ? true : undefined} placeholder="name" autoComplete="off" autoCapitalize="off" spellCheck={false} className="font-mono" value={p.name} onChange={(e) => edit(p.id, { name: e.target.value })} />
                <Select aria-label={`Type of ${at}`} className="max-sm:order-1" value={p.type} onChange={(e) => edit(p.id, { type: e.target.value as ParamType })}>{Object.entries(TYPES).map(([v, label]) => <option key={v} value={v}>{label}</option>)}</Select>
                <label className="flex items-center gap-2 text-sm max-sm:order-1"><Switch label={`${at} is required`} checked={p.required} onCheckedChange={(required) => edit(p.id, { required })} />Required</label>
                <IconButton label={`Remove ${at}`} onClick={() => set(list.filter((x) => x.id !== p.id))}><IconX /></IconButton>
                <div className="col-span-full grid gap-2 max-sm:order-2 sm:grid-cols-2">
                  <Input aria-label={`What ${at} is`} placeholder="What it is, for the model" value={p.about} onChange={(e) => edit(p.id, { about: e.target.value })} />
                  {p.type === "boolean" ? null : <Input aria-label={`Choices of ${at}`} placeholder="Only these values, with commas (optional)" value={p.choices} onChange={(e) => edit(p.id, { choices: e.target.value })} />}
                </div>
                {why ? <p role="alert" className="col-span-full text-sm text-err max-sm:order-3">{why}</p> : null}
              </li>
            )
          })}
        </Rows>
      ) : <p className="text-sm text-fg-3">None: the model calls it without anything.</p>}
      <Button size="sm" className="mt-3" disabled={list.length >= PARAMS_MAX} title={list.length >= PARAMS_MAX ? `At most ${PARAMS_MAX}` : undefined} onClick={() => set([...list, paramDraft()])}><IconPlus />Add parameter</Button>
    </Panel>
  )
}
