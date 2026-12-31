/** One template: its phases and budget, how it will lead the thinking, who thinks by it, and a try beside a reply without it. */
import { useMemo, useState, type FormEvent, type ReactNode } from "react"
import { Link, useLocation, useNavigate } from "react-router"
import { IconArrowDown, IconArrowLeft, IconArrowUp, IconChevronRight, IconCopyPlus, IconPlayerPlayFilled, IconPlus, IconTrash, IconX } from "@tabler/icons-react"
import { cn } from "cn"

import { ApiError } from "@/api/client"
import { OrTheList } from "@/app/last"
import { Page } from "@/app/page"
import { Outcome, Progress, Rows } from "@/components/motion"
import { Button, IconButton } from "@/components/ui/button"
import { Field, Input, Textarea } from "@/components/ui/fields"
import { Empty, ErrorNote, Panel } from "@/components/ui/panel"
import { toast } from "@/components/ui/toast"
import { errorText } from "@/features/models/domain"
import { useOpenPage } from "@/features/script/open"
import { int } from "@/lib/format"
import { deleteAtOnce, DeleteUsed, duplicate, saveTemplate } from "./actions"
import { PhaseMark, ShareBar } from "./Bar"
import { addPhase, bodyOf, budget, draftOf, dropPhase, EMPTY, freeName, movePhase, nameFrom, PHASES_MAX, problems, SAFETY, SAFETY_KEYS, sameDraft, setShare, TEXT_MAX, times, type Draft, type Problems, type Row, type ThinkData, TARGET, withTarget } from "./domain"
import { keepDraft, useDrafts } from "./drafts"
import { templateLink, type Put } from "./feed"
import { Num } from "./Num"
import { Preview } from "./Preview"
import { Try } from "./Try"
import { UsedBy } from "./UsedBy"

const toList = <Link to="/thinking" className="inline-flex items-center gap-1 rounded-sm text-fg-2 underline-offset-3 hover:text-fg hover:underline"><IconArrowLeft className="size-4" />All templates</Link>
const NEW = EMPTY()

export function Editor({ name, data, put }: { name: string; data: ThinkData; put: Put }) {
  const row = data.templates.find((t) => t.name === name), drafts = useDrafts()
  if (name !== "new" && !row && !drafts[name]) return <Page title={name} note={toList}><Panel><Empty title="There is no template with this name" action={<Link to="/thinking" className="underline underline-offset-3">Back to all templates</Link>}><OrTheList />It may have been deleted.</Empty></Panel></Page>
  return <Form name={name} row={row} data={data} put={put} />
}

function Form({ name, row, data, put }: { name: string; row?: Row; data: ThinkData; put: Put }) {
  const isNew = name === "new", navigate = useNavigate(), made = !!(useLocation().state as { made?: boolean } | null)?.made, unsaved = useDrafts()[name]
  const print = row && JSON.stringify(bodyOf(draftOf(row))), saved = useMemo(() => (row ? draftOf(row) : NEW), [print]) // eslint-disable-line react-hooks/exhaustive-deps
  const draft = unsaved?.draft ?? saved, dirty = !!unsaved && !sameDraft(unsaved.draft, saved), newer = dirty && !!row && row.updated > unsaved.of
  const [busy, setBusy] = useState(false), [failed, setFailed] = useState(""), [done, setDone] = useState(false), [pressed, setPressed] = useState(false), [refused, setRefused] = useState<Problems>({}), [remove, setRemove] = useState(false), [named, setNamed] = useState(false)
  /** The draft that a change of the assistant's replaced. */
  const [before, setBefore] = useState<Draft | null>(null)
  const names = data.templates.map((t) => t.name), wrong = { ...problems(draft, isNew ? names : []), ...refused }, count = Object.keys(wrong).length
  /** An empty field of a new template is no mistake before one tries to save it. */
  const said = (at: string) => { const [, i, part] = at.split("."); return pressed || !isNew || refused[at] || (at === "title" ? false : at === "name" ? !!draft.title.trim() : part === "text" ? !!draft.phases[Number(i)]?.text.trim() : true) ? wrong[at] : undefined }
  const change = (to: Draft) => { keepDraft(name, { draft: to, of: unsaved?.of ?? row?.updated ?? 0 }); setDone(false); setFailed(""); setRefused({}) }
  const set = (to: Partial<Draft>) => change({ ...draft, ...to })
  const retitle = (title: string) => set({ title, ...(isNew && !named ? { name: nameFrom(title) && freeName(nameFrom(title), [...names, "free", "new"]) } : {}) })
  const drop = () => { const was = unsaved; keepDraft(name, null); setBefore(null); setFailed(""); setPressed(false); setNamed(false); setRefused({}); if (was) toast(isNew ? "Back at the start" : "Changes discarded", { action: { label: "Undo", run: () => keepDraft(name, was) } }) }
  useOpenPage({ name: isNew ? "a new thinking template" : `the thinking template ${name}`, thinking: { draft, saved: !!row, problems: Object.entries(problems(draft, isNew ? names : [])).map(([k, v]) => `${k}: ${v}`), change: (to) => { setBefore((b) => b ?? draft); change(to) } } })

  const save = async (e?: FormEvent) => {
    e?.preventDefault()
    setPressed(true)
    if (count) requestAnimationFrame(() => document.querySelector<HTMLElement>('#template [aria-invalid="true"]')?.focus())
    if (busy || count) return
    setBusy(true); setDone(false); setFailed("")
    try {
      const now = await saveTemplate(draft.name, bodyOf(draft), row)
      put(now.name, now); keepDraft(name, null); setBefore(null); setDone(true)
      toast(`Saved ${now.title || now.name}`)
      if (isNew) void navigate(templateLink(now.name), { replace: true, state: { made: true } })
    } catch (x) {
      const at = x instanceof ApiError ? (x.data as { error?: { field?: string } } | null)?.error?.field : undefined
      if (at) setRefused({ [at]: errorText(x) })
      setFailed(errorText(x))
    } finally { setBusy(false) }
  }
  const toTry = () => document.getElementById("try")?.scrollIntoView()
  return (
    <Page title={isNew ? draft.title.trim() || "New template" : row?.title || name} note={toList} actions={<>
      <Button onClick={toTry}><IconPlayerPlayFilled />Try it</Button>
      {row ? <>
        <Button onClick={() => void duplicate(row, names, put).then((n) => { if (n) void navigate(templateLink(n)) })}><IconCopyPlus />Duplicate</Button>
        <Button variant="danger" onClick={() => { if (row.used_by.length) setRemove(true); else void deleteAtOnce(row, put).then((ok) => { if (ok) void navigate("/thinking", { replace: true }) }) }}><IconTrash />Delete template</Button>
      </> : null}
    </>}>
      <div className="grid items-start gap-4 lg:grid-cols-[minmax(0,1fr)_20rem] xl:grid-cols-[minmax(0,1fr)_24rem]">
        <form id="template" noValidate onSubmit={(e) => void save(e)} className="flex min-w-0 flex-col gap-4">
          {made && row ? <UsedBy row={row} rows={data.templates} put={put} fresh unsaved={dirty} /> : null}
          {newer ? <ErrorNote action={<Button size="sm" onClick={drop}>Take the newer one</Button>}>This template was saved somewhere else in the meantime. Your changes are still here; saving them replaces the newer one.</ErrorNote> : null}
          {!row && !isNew ? <ErrorNote action={<Button size="sm" onClick={() => { keepDraft(name, null); void navigate("/thinking") }}>Drop them</Button>}>This template was deleted. Your changes are still here; saving makes it again.</ErrorNote> : null}
          {before ? (
            <Panel title="Changed by the assistant" actions={<><Button size="sm" onClick={() => setBefore(null)}>Accept</Button><Button size="sm" onClick={() => { change(before); setBefore(null) }}>Undo</Button></>}>
              <p role="status" className="text-sm text-fg-3">The new draft stands below. Nothing is saved yet.</p>
            </Panel>
          ) : null}
          <Panel title="Phases" note="What to think about, and how long">
            <ShareBar phases={draft.phases} target={draft.target} onChange={(phases) => set({ phases })} />
            <Dial target={draft.target} usual={row?.stats?.thinking_tokens_median ?? null} error={said("target_tokens")} onChange={(target) => set(withTarget(draft, target))} />
            <Headings draft={draft} set={set} said={said} />
          </Panel>
          <Panel title="About it">
            <div className="grid gap-4 sm:grid-cols-2">
              <Field label="Title" error={said("title")}>{(c) => <Input {...c} maxLength={80} placeholder="Fix a bug" value={draft.title} onChange={(e) => retitle(e.target.value)} />}</Field>
              <Field label="Name" hint={isNew ? "What a request calls it. It stays once saved." : "What a request calls it."} error={said("name")}>{(c) => <Input {...c} disabled={!isNew} autoComplete="off" autoCapitalize="off" spellCheck={false} className="font-mono" placeholder="fix-bug" value={draft.name} onChange={(e) => { setNamed(true); set({ name: e.target.value }) }} />}</Field>
              <Field label="When should it be used?" hint="With several templates on an alias, the engine reads this line to pick one for each message." className="sm:col-span-2">{(c) => <Textarea {...c} rows={1} maxLength={400} className="field-sizing-content min-h-9 resize-none py-1.5" placeholder="Something in a program fails, and the cause has to be found." value={draft.about} onChange={(e) => set({ about: e.target.value })} />}</Field>
            </div>
            <Safety draft={draft} set={set} said={said} handover={data.handover} />
          </Panel>
        </form>
        <aside className="flex min-w-0 flex-col gap-4">
          <Preview draft={draft} />
          {row && !made ? <UsedBy row={row} rows={data.templates} put={put} fresh={false} unsaved={dirty} /> : null}
        </aside>
      </div>
      <Try draft={draft} usedBy={row?.used_by ?? []} blocked={count ? "Put right what is marked in the template first." : ""} setTarget={(target) => set({ target })} setDraft={(to) => { change({ ...to, name: draft.name, title: draft.title, about: draft.about }) }} />
      <div className={cn("mt-4 flex flex-wrap items-center gap-x-3 gap-y-2 hud hud-solid px-4 py-2.5", dirty || isNew ? "sticky bottom-0 z-10 border-line-strong shadow-float max-md:pr-16 md:mr-20" : "border-line")}>
        {busy ? <div className="w-full"><Progress value={null} label="Saving the template" /></div> : null}
        <div className="min-w-0 flex-1 text-sm">
          {failed ? <p key="failed" role="alert" className="text-err [overflow-wrap:anywhere]">Not saved: {failed}</p>
            : count && (pressed || !isNew) ? <p className="text-err">{count === 1 ? "1 problem" : `${count} problems`} to put right, marked above.</p>
            : done && !dirty ? <p key="saved" className="arrive flex items-center gap-2 text-ok"><Outcome ok />Saved.</p>
            : <p className="text-pretty text-fg-3">{dirty ? <>Not saved yet.<span className="max-sm:hidden"> It is kept here while you look around, and a try uses it as it is.</span></> : isNew ? "Change what you like, try it, then save it." : "No unsaved changes."}</p>}
        </div>
        {dirty ? <Button variant="ghost" onClick={drop}>{isNew ? "Start over" : "Discard changes"}</Button> : null}
        <Button type="submit" form="template" variant="primary" disabled={busy || (!isNew && !dirty)}>{busy ? "Saving…" : isNew ? "Create template" : "Save template"}</Button>
      </div>
      {remove && row ? <DeleteUsed template={row} put={put} onClose={() => setRemove(false)} gone={() => void navigate("/thinking", { replace: true })} /> : null}
    </Page>
  )
}

type Part = { draft: Draft; set(to: Partial<Draft>): void; said(at: string): string | undefined }

/** Even steps for the eye: the slider goes by the logarithm, and takes round numbers. */
const LOW = 100, HIGH = TARGET.max, STEPS = 280
const toPos = (v: number) => Math.round((Math.log(Math.min(HIGH, Math.max(LOW, v)) / LOW) / Math.log(HIGH / LOW)) * STEPS)
const fromPos = (p: number) => { const v = LOW * (HIGH / LOW) ** (p / STEPS), to = v < 500 ? 10 : v < 2000 ? 50 : v < 8000 ? 100 : v < 32_000 ? 500 : 1000; return Math.round(v / to) * to }
const TICKS = [100, 250, 500, 1000, 2000, 4000, 8000, 16_000, 32_000, 64_000]

function Dial({ target, usual, error, onChange }: { target: number; usual: number | null; error?: string; onChange(v: number): void }) {
  return (
    <div className="mt-5 grid gap-x-6 gap-y-3 sm:grid-cols-[minmax(0,1fr)_9rem]">
      <div className="min-w-0">
        <label htmlFor="target" className="text-sm font-medium text-fg-2">Tokens of thinking to aim for</label>
        <input id="target" type="range" min={0} max={STEPS} value={toPos(target)} aria-valuetext={`${int(target)} tokens`} onChange={(e) => onChange(fromPos(Number(e.target.value)))} className="mt-1.5 block h-7 w-full cursor-pointer accent-(--fg)" />
        <div aria-hidden="true" className="num relative mx-2 h-5 text-xs text-fg-3">
          {TICKS.map((t) => <span key={t} className="absolute -translate-x-1/2" style={{ left: `${(toPos(t) / STEPS) * 100}%` }}>{t < 1000 ? t : `${t / 1000}K`}</span>)}
        </div>
      </div>
      <Field label="Exactly" error={error}>{(c) => <Num {...c} value={target} onValue={onChange} />}</Field>
      <p className="text-sm text-pretty text-fg-3 sm:col-span-2">A soft aim: a phase that is over its share still ends its paragraph first.{usual ? <> Replies with this template usually think for <span className="num text-fg-2">{int(usual)}</span> tokens.</> : null}</p>
    </div>
  )
}

function Headings({ draft, set, said }: Part) {
  const n = draft.phases.length
  const text = (i: number, to: string) => set({ phases: draft.phases.map((p, k) => (k === i ? { ...p, text: to } : p)) })
  return (
    <div className="mt-5 border-t border-line pt-4">
      <h3 className="font-medium">Headings</h3>
      <p className="mt-0.5 mb-3 max-w-2xl text-sm text-pretty text-fg-3">A heading names what to think about, not how to solve it: steps to follow make the answers worse. Two to four are enough. The first one is only a name and is never put in: the model begins in its own words.</p>
      <Rows as="ol" className="flex flex-col gap-3 sm:gap-2" label="Phases in their order">
        {draft.phases.map((p, i) => {
          const at = `phases.${i}.text`, wrong = said(at) ?? said(`phases.${i}.share`)
          return (
            <li key={p.id}>
              <div className="flex items-center gap-2 max-sm:flex-wrap">
                <PhaseMark i={i} />
                <Input aria-label={`Heading ${i + 1}`} aria-invalid={wrong ? true : undefined} aria-describedby={wrong ? `wrong-${p.id}` : undefined} maxLength={TEXT_MAX + 50} placeholder={i ? "Now the evidence for it:" : "Symptom:"} className="min-w-0 flex-1 max-sm:basis-[calc(100%-2rem)]" value={p.text} onChange={(e) => text(i, e.target.value)} />
                <span className="flex items-center gap-1 max-sm:ml-7">
                  <span className="relative"><Num lazy aria-label={`Share of phase ${i + 1} in percent`} disabled={n < 2} value={Math.round(p.share * 100)} onValue={(v) => set({ phases: setShare(draft.phases, i, v / 100) })} className="w-16 pr-6 text-right" /><span aria-hidden="true" className="pointer-events-none absolute top-2 right-2.5 text-fg-3">%</span></span>
                  <span className="num w-12 text-right text-sm text-fg-3" title={`${int(budget(draft.target, p.share))} tokens`}>{int(budget(draft.target, p.share))}</span>
                </span>
                <span className="flex max-sm:ml-auto">
                  <IconButton size="sm" label={`Move phase ${i + 1} up`} disabled={!i} onClick={() => set({ phases: movePhase(draft.phases, i, i - 1) })}><IconArrowUp /></IconButton>
                  <IconButton size="sm" label={`Move phase ${i + 1} down`} disabled={i === n - 1} onClick={() => set({ phases: movePhase(draft.phases, i, i + 1) })}><IconArrowDown /></IconButton>
                  <IconButton size="sm" label={`Remove phase ${i + 1}`} disabled={n < 2} onClick={() => { const was = draft.phases; set({ phases: dropPhase(was, i) }); if (p.text.trim()) toast(`Removed “${p.text.trim()}”`, { action: { label: "Undo", run: () => set({ phases: was }) } }) }}><IconX /></IconButton>
                </span>
              </div>
              {wrong ? <p id={`wrong-${p.id}`} role="status" className="mt-1 ml-7 text-sm text-err">{wrong}</p> : null}
            </li>
          )
        })}
      </Rows>
      <Button size="sm" className="mt-3 sm:ml-7" disabled={n >= PHASES_MAX} title={n >= PHASES_MAX ? `${PHASES_MAX} are the most there can be` : undefined} onClick={() => set({ phases: addPhase(draft.phases) })}><IconPlus />Add a phase</Button>
      {said("phases") ? <p className="mt-2 text-sm text-err">{said("phases")}</p> : null}
    </div>
  )
}

const SAFETY_TEXT: Record<(typeof SAFETY_KEYS)[number], { label: string; hint: ReactNode }> = {
  max_defers: { label: "Put off at most", hint: "Times in a row. A heading waits while the model asks itself something, has second thoughts or writes a list." },
  total_cap: { label: "End the thinking at", hint: "Tokens. Only against a model that goes round in circles." },
  cap_grace: { label: "Then wait for a paragraph", hint: "Tokens more, at most, so that it is not cut in the middle." },
}
function Safety({ draft, set, said, handover }: Part & { handover?: string }) {
  const [open, setOpen] = useState(false), wrong = SAFETY_KEYS.some((k) => said(k)), usual = SAFETY_KEYS.every((k) => draft[k] === SAFETY[k])
  return (
    <details open={open || wrong} onToggle={(e) => setOpen(e.currentTarget.open)} className="group mt-4">
      <summary className="flex min-h-7 list-none items-center gap-1.5 rounded-sm text-sm text-fg-3 hover:text-fg [&::-webkit-details-marker]:hidden"><IconChevronRight aria-hidden="true" className="size-4 shrink-0 transition-transform group-open:rotate-90" />More<span className="truncate text-fg-2">{usual ? "the usual safety limits" : `ends at ${int(draft.total_cap)} tokens, put off up to ${times(draft.max_defers)}`}</span></summary>
      <div className="grid gap-4 pt-3 sm:grid-cols-3">
        {SAFETY_KEYS.map((k) => <Field key={k} label={SAFETY_TEXT[k].label} hint={SAFETY_TEXT[k].hint} error={said(k)}>{(c) => <Num {...c} value={draft[k]} onValue={(v) => set({ [k]: v })} />}</Field>)}
      </div>
      {handover ? <p className="mt-3 text-sm text-pretty text-fg-3">At the limit the server writes “{handover}” and closes the thinking.</p> : null}
    </details>
  )
}
