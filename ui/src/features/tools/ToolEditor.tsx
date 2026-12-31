/** One own tool, in the order one thinks of it: what it does, what the model fills in, the code, a try, and who has it. A new one begins with the question what it should do. */
import { AsyncField } from "./AsyncField"
import { useEffect, useMemo, useRef, useState, type FormEvent, type ReactNode } from "react"
import { flushSync } from "react-dom"
import { Link, useLocation, useNavigate } from "react-router"
import { IconChevronRight, IconHistory, IconListDetails, IconMessageCircle, IconTrash } from "@tabler/icons-react"
import { cn } from "cn"

import { ApiError, api } from "@/api/client"
import { OrTheList } from "@/app/last"
import { Page } from "@/app/page"
import { Outcome, Progress } from "@/components/motion"
import { Button } from "@/components/ui/button"
import { Field, Input, Textarea } from "@/components/ui/fields"
import { Empty, ErrorNote, Panel } from "@/components/ui/panel"
import { toast } from "@/components/ui/toast"
import { errorText } from "@/features/models/domain"
import { Editor } from "@/features/script/Code"
import { useOpenPage } from "@/features/script/open"
import { useUnsaved } from "@/features/train/unsaved"
import { AssistantLine, openAssistant, Says, useAssistant, useAway } from "./assistant"
import { EnvField } from "./Environment"
import { Differences, toTools } from "./bits"
import { DeleteTool } from "./DeleteTool"
import {
  argsOf, bodyOf, coming, draftOf, FINDS, HOW, isOwn, KINDS, LABEL_MAX, LIMITS, lacksShared, LACKS_SHARED, limitsText, NET_WARNING, paramsOf, PREFIX, problems, sameDraft, SHARED, soFar, systemWarning, tryBody, usual, valuesOf, whyNot,
  ALL, type Kind, type Limit, type Place, type Shared, type SystemState, type Tool, type ToolDraft, type ToolsData, type Tried,
} from "./domain"
import { HistorySheet, Versions } from "./History"
import { toolLink, type Put } from "./List"
import { Params } from "./Params"
import { Preview } from "./Preview"
import { StartView } from "./Start"
import { example, markOf, StatePanel } from "./State"
import { freeName, type Start } from "./starts"
import { TryTool, type Shown } from "./TryTool"
import { WhoHasIt } from "./WhoHasIt"

/** What a try depends on. */
const running = (d: ToolDraft) => JSON.stringify(tryBody(d))
const REPAIR = "The last try failed. Find out why, repair the tool and try it again."

export function ToolEditor({ name, data, put }: { name: string; data: ToolsData; put: Put }) {
  const tool = data.tools.find((t) => t.name === name)
  if (tool && !isOwn(tool)) return <Page title={tool.label || name} note={toTools}><Panel><Empty title="This tool is built in" action={<Link to={`/tools/runs?name=${encodeURIComponent(name)}`} className="underline underline-offset-3">Show its runs</Link>}>{tool.about} It can be switched on and off, but not changed.</Empty></Panel></Page>
  return <Form name={name} tool={tool} data={data} put={put} />
}

function Gone({ name, put }: { name: string; put: Put }) {
  return (
    <Page title={name} note={toTools}>
      <Panel title="There is no tool with this name"><OrTheList /><p className="mb-3 text-fg-2">If it was deleted, a version of it can be brought back.</p><Versions name={name} put={put} /></Panel>
    </Page>
  )
}

function Form({ name, tool, data, put }: { name: string; tool?: Tool; data: ToolsData; put: Put }) {
  const navigate = useNavigate(), made = !!(useLocation().state as { made?: boolean } | null)?.made, isNew = name === "new", { system } = data, away = useAway()
  // `base`: the entry that the text was made from. `edited`: the text, once it was touched. `before`: the text that a change of the assistant's replaced. `arriving`: what it is writing right now.
  const [base, setBase] = useState<Tool | null>(tool ?? null), saved = useMemo(() => draftOf(base ?? undefined), [base])
  const [edited, setEdited] = useState<ToolDraft | null>(null), [before, setBefore] = useState<ToolDraft | null>(null), [arriving, setArriving] = useState<ToolDraft | null>(null)
  const draft = arriving ?? edited ?? saved, [wish, setWish] = useState(""), dirty = edited ? !sameDraft(edited, saved) : isNew && !!wish.trim()
  const [busy, setBusy] = useState(false), [failed, setFailed] = useState(""), [done, setDone] = useState(false), [pressed, setPressed] = useState(false), [open, setOpen] = useState<"history" | "delete" | null>(null)
  const [values, setValues] = useState<Record<string, string>>({}), [missing, setMissing] = useState<Record<string, string>>({}), [shown, setShown] = useState<(Shown & { as: string; args: Record<string, unknown> }) | null>(null)
  const [since, setSince] = useState<number | null>(null), [notTried, setNotTried] = useState(""), trying = useRef<AbortController | null>(null)
  const { asked, ask, forget, stop } = useAssistant(), [typing, setTyping] = useState(false), unsaved = useUnsaved(dirty || typing)          // `typing`: in the state, which is saved by itself
  useEffect(() => () => trying.current?.abort(), [])          // leaving ends the run on the server
  const answered = !!asked && !asked.running
  useEffect(() => { if (answered && !document.activeElement?.closest("#tool, #try, #quick-chat")) document.getElementById("tool")?.scrollIntoView() }, [answered])          // to what it says, unless the person is at work
  const writes = !!arriving?.code
  useEffect(() => { if (writes) document.getElementById("code")?.scrollIntoView({ block: "end" }) }, [writes])
  // A newer entry takes the place of the older one, unless there is text of the user's that was made from that; its switches alone are no other text.
  const newer = !!tool && (tool.rev ?? 0) > (base?.rev ?? 0), conflict = newer && !!edited && dirty && !(base && sameDraft(draftOf(tool), saved))
  if (newer && !conflict) setBase(tool)
  const gone = !!base && !tool
  // The first draft of the assistant's stands in the editor itself: there was nothing before it that a comparison could show.
  const started = !isNew || !!edited || !!arriving, first = isNew && !!before && sameDraft(before, saved)

  const set = (to: Partial<ToolDraft>) => { setEdited((d) => ({ ...(d ?? saved), ...to })); setDone(false); setFailed("") }
  const takeSaved = (of: ToolDraft, now: Tool) => {
    put(now.name, now)
    setBase(now); taken(); setFailed(""); setDone(true)
    setEdited((d) => (!d || sameDraft(d, of) ? null : d))         // typed on in the meantime
    if (isNew) void unsaved.saved(() => navigate(toolLink(now.name), { replace: true, state: { made: true } }))
  }
  /** Its change is dealt with, and so are its words, unless it goes on. */
  const taken = () => { setBefore(null); if (!asked?.running) forget() }
  const showTry = (of: ToolDraft, args: Record<string, unknown>, got: Tried) => { setValues(valuesOf(args)); setMissing({}); setNotTried(""); setShown({ got, of: of.code, as: running(of), args }) }
  const onPage = edited ?? saved, triedIt = shown?.as === running(onPage)          // worked out here: the compiler cannot read a `??` inside a choice's test
  useOpenPage({
    name: isNew ? "the editor of a new tool" : `the editor of the tool ${name}`,
    tool: {
      draft: edited ?? saved, saved: gone ? null : base, system, waits: !!before, tried: triedIt ? { ...shown!.got, args: shown!.args } : null, showTry, showSaved: takeSaved,
      // at once, so that the chat's next call finds it
      change: (to) => flushSync(() => { setBefore((b) => b ?? edited ?? saved); setEdited(to); setArriving(null); setDone(false); setFailed("") }),
      arriving: (json) => {
        const got = json && isNew && !edited ? soFar(json) : null
        if (got) setArriving(coming(saved, got)); else if (!json) setArriving(null)
      },
    },
  })
  if (gone && !dirty) return <Gone name={name} put={put} />

  const names = data.tools.map((t) => t.name), wrong = problems(draft, isNew ? names : [], data.limits), params = paramsOf(draft), count = Object.keys(wrong).length
  /** A new form says nothing about what is still empty until the person tries to save it. */
  const said = (at: Place) => (arriving ? undefined : pressed || !isNew || (at === "name" && draft.name) || (at === "code" && draft.code) || at in LIMITS || at.startsWith("param") ? wrong[at] : undefined)
  const save = async (over = false) => {
    setPressed(true)
    if (count) requestAnimationFrame(() => document.querySelector<HTMLElement>('#tool [aria-invalid="true"]')?.focus())
    if (busy || (before && !first) || count) return
    setBusy(true); setDone(false); setFailed("")
    const of = draft, from = over ? tool ?? null : base, body = bodyOf(of, gone ? null : from)
    // no `finally` and no choice inside `try`: the compiler reads neither, and would leave the whole editor uncompiled
    const stored = (now: Tool) => { toast(`Saved ${now.label || now.name}`); takeSaved(of, now) }
    const refused = (e: unknown) => {
      const other = e instanceof ApiError && e.status === 409 ? (e.data as { tool?: Tool | null } | null)?.tool : undefined
      if (other !== undefined && !isNew) put(name, other)
      else setFailed(other ? "There is a tool with this name already. Give yours another one." : errorText(e))
    }
    try {
      const got = (await api.tools.save(PREFIX + of.name.trim(), body)) as { tool: Tool }
      stored(got.tool)
    } catch (e) {
      refused(e)
    }
    setBusy(false)
  }
  const tryIt = async () => {
    const { args, errors } = argsOf(params, values), of = draft, ctl = new AbortController(), began = Date.now()
    setMissing(errors)
    if (Object.keys(errors).length) return
    trying.current = ctl
    setSince(began); setNotTried("")
    const body = { ...tryBody(of, gone ? null : base), args }
    const lost = (e: unknown) => setNotTried(ctl.signal.aborted ? `Stopped after ${((Date.now() - began) / 1000).toFixed(1)} s.` : `It could not be tried: ${errorText(e)}`)
    try { showTry(of, args, (await api.tools.try(body, ctl.signal)) as Tried) }
    catch (e) { lost(e) }
    setSince(null); requestAnimationFrame(() => document.getElementById("outcome")?.scrollIntoView({ block: "nearest" }))
  }
  const pick = (s: Start | null) => {
    forget(); setBefore(null); setPressed(false); setShown(null); setNotTried(""); setValues(s?.values ?? {})
    setEdited(s ? { ...draftOf({ ...s.tool, name: PREFIX + freeName(s.tool.name, names.map((t) => t.replace(PREFIX, ""))) }) } : { ...saved, description: wish.trim() })
  }
  const drop = () => {
    const was = { edited, before, values, shown }
    setEdited(null); setBefore(null); setFailed(""); setPressed(false); setShown(null); setNotTried(""); forget()
    if (was.edited && isNew) toast("Back at the start", { action: { label: "Undo", run: () => { setEdited(was.edited); setBefore(was.before); setValues(was.values); setShown(was.shown) } } })
  }
  /** Asked from the editor, the first draft counts as taken: what comes next is shown against it. */
  const askHere = (text: string) => { if (first) setBefore(null); void ask(text); document.getElementById("tool")?.scrollIntoView() }
  const line = asked ? <AssistantLine asked={asked} shown={!!before} again={() => void ask(asked.text)} stop={() => void stop()} className={asked.running && started ? "sticky top-2 z-10" : undefined} /> : null
  if (!started) return (
    <Page title="New tool" note={toTools}>
      <StartView wish={wish} setWish={setWish} busy={!!asked?.running} away={away} system={system} ask={() => void ask(`Write this tool for me: ${wish.trim()}`)} pick={pick}>{line}</StartView>
      {unsaved.dialog}
    </Page>
  )

  const blocked = whyNot(draft.kind, system) ? `${KINDS[draft.kind].name} cannot run here: ${whyNot(draft.kind, system)}` : Object.keys(wrong).some((k) => k === "code" || k in LIMITS || k.startsWith("param")) ? "Put right what is marked first." : ""
  const has = base && !gone ? <WhoHasIt tool={tool ?? base} put={put} fresh={made} /> : null
  return (
    <Page title={isNew ? draft.label || "New tool" : base?.label || name} note={toTools} actions={<>
      <Button size="sm" className="lg:hidden" onClick={() => document.getElementById("try")?.scrollIntoView({ behavior: "smooth" })}>Go to the try</Button>
      {base && !gone ? <>
        <Button className="max-sm:hidden" onClick={() => void navigate(`/tools/runs?name=${encodeURIComponent(name)}`)}><IconListDetails />Runs</Button>
        <Button onClick={() => setOpen("history")}><IconHistory />Versions</Button>
        <Button variant="danger" onClick={() => setOpen("delete")}><IconTrash />Delete tool</Button>
      </> : null}
    </>}>
      <div className="grid items-start gap-4 lg:grid-cols-[minmax(0,1fr)_22rem] xl:grid-cols-[minmax(0,1fr)_28rem]">
        <div className="flex min-w-0 flex-col gap-4">
        <form id="tool" noValidate inert={!!arriving} aria-busy={!!arriving} onSubmit={(e: FormEvent) => { e.preventDefault(); void save() }} className="flex min-w-0 scroll-mt-4 flex-col gap-4">
          {made ? has : null}
          {conflict ? (
            <Panel title="Saved somewhere else in the meantime">
              <p className="text-pretty text-fg-2">Version {tool!.rev} is newer than the one your text was made from. Yours is still here, nothing of it was saved.</p>
              <div className="my-3 flex flex-wrap gap-2"><Button size="sm" onClick={() => { setEdited(null); setBefore(null); setBase(tool!) }}>Take the newer one, drop mine</Button><Button size="sm" disabled={busy || !!before || !!count} onClick={() => void save(true)}>Save mine as the next version</Button></div>
              <details><summary className="min-h-7 rounded-sm text-sm text-fg-3 hover:text-fg">What is different in mine</summary><div className="pt-2"><Differences from={draftOf(tool)} to={draft} /></div></details>
            </Panel>
          ) : null}
          {gone ? <ErrorNote>This tool was deleted somewhere else. Your text is still here; saving makes the tool again.</ErrorNote> : null}
          {line}
          {before && !arriving ? (
            <Panel title={first ? "Written by the assistant" : "Change by the assistant"} actions={<><Button size="sm" variant={first ? "secondary" : "primary"} onClick={taken}>Accept</Button><Button size="sm" onClick={() => { if (first) drop(); else { setEdited(before); taken() } }}>Undo</Button></>}>
              <p role="status" className={cn("text-sm text-fg-3", !first && "mb-3")}>{first ? "Read it and try it. Nothing is saved yet." : "Read it before you take it. It is not saved yet."}</p>
              {asked?.said ? <div className={first ? "mt-2" : "mb-3"}><Says>{asked.said}</Says></div> : null}
              {first ? null : <Differences from={before} to={draft} />}
            </Panel>
          ) : null}
          {before && !first ? null : <>
            <What draft={draft} set={set} isNew={isNew} said={said} />
            <Params list={draft.params} set={(next) => set({ params: next })} code={draft.code} setCode={(code) => set({ code })} said={said} />
            <div id="code" className="scroll-mb-20"><Code draft={draft} set={set} said={said} system={system} follow={!!arriving} away={away} /></div>
          </>}
        </form>
        {base && !gone ? <StatePanel of={name} title="State" mark={markOf(tool ?? base)} typing={setTyping} empty={<>It keeps nothing so far. In run(), {example} would count its runs.</>} /> : null}
        </div>
        <aside id="try" className="flex min-w-0 scroll-mt-4 flex-col gap-4 lg:sticky lg:top-4 lg:max-h-[calc(100dvh-2rem)] lg:overflow-y-auto" inert={!!arriving}>
          <TryTool params={params} values={values} set={(k, v) => setValues((all) => ({ ...all, [k]: v }))} errors={missing} shown={shown} stale={shown?.as !== running(draft)} since={since} failed={notTried} blocked={blocked}
            run={() => void tryIt()} stop={() => trying.current?.abort()} repair={away || asked?.running ? null : () => askHere(REPAIR)} />
          <Preview draft={draft} values={values} />
          {made ? null : has}
        </aside>
      </div>
      <div className={cn("mt-4 flex flex-wrap items-center gap-x-3 gap-y-2 hud hud-solid px-4 py-2.5 lg:mr-[23rem] xl:mr-[29rem]", dirty || isNew ? "sticky bottom-0 z-10 border-line-strong shadow-float max-md:pr-16" : "border-line")}>
        {busy ? <div className="w-full"><Progress value={null} label="Saving the tool" /></div> : null}
        <div className={cn("min-w-0 flex-1 text-sm max-sm:basis-full", isNew && !failed && (!before || first) && !(count && pressed) && "max-sm:hidden")}>
          {failed ? <p key="failed" role="alert" className="text-err [overflow-wrap:anywhere]">Not saved: {failed}</p>
            : before && !first ? <p className="text-fg-3">Accept or undo the change of the assistant first.</p>
            : conflict ? <p className="text-warn">Not saved: choose above which text goes on.</p>
            : count && (pressed || !isNew) ? <p className="text-err">{count === 1 ? "1 problem" : `${count} problems`} to fix, marked above.</p>
            : done && !dirty ? <p key="saved" className="arrive flex items-center gap-2 text-ok"><Outcome ok />Saved.</p>
            : <p className="text-pretty text-fg-3">{isNew ? "Next you choose which aliases have it." : dirty ? "Not saved yet." : "No unsaved changes."}</p>}
        </div>
        {isNew ? <Button variant="ghost" disabled={!!arriving} onClick={drop}>Start over</Button> : dirty && !before ? <Button variant="ghost" onClick={() => { setEdited(null); setFailed("") }}>Discard changes</Button> : null}
        <Button type="submit" form="tool" variant={shown && !shown.got.ok && shown.as === running(draft) && !since ? "secondary" : "primary"} disabled={busy || !!arriving || (!!before && !first) || conflict || (!isNew && !dirty)}>{busy ? "Saving…" : isNew ? "Create tool" : "Save tool"}</Button>
      </div>
      {open === "history" && tool ? <HistorySheet name={name} tool={tool} put={put} unsaved={dirty} onRestored={(now) => { setEdited(null); setBefore(null); setBase(now) }} onClose={() => setOpen(null)} /> : null}
      {open === "delete" && tool ? <DeleteTool tool={tool} put={put} onClose={() => setOpen(null)} gone={() => void unsaved.saved(() => navigate("/tools", { replace: true }))} /> : null}
      {unsaved.dialog}
    </Page>
  )
}

type Part = { draft: ToolDraft; set(to: Partial<ToolDraft>): void; said(at: Place): string | undefined }
/** Something rare: its name and how it stands, and the fields behind it. */
function Quiet({ name, now, wrong, children }: { name: string; now: string; wrong?: boolean; children: ReactNode }) {
  const [open, setOpen] = useState(false)
  return (
    <details open={open || wrong} onToggle={(e) => setOpen(e.currentTarget.open)} className="group">
      <summary className="flex min-h-7 list-none items-center gap-1.5 rounded-sm text-sm text-fg-3 hover:text-fg [&::-webkit-details-marker]:hidden"><IconChevronRight aria-hidden="true" className="size-4 shrink-0 transition-transform group-open:rotate-90" />{name}<span className="truncate text-fg-2">{now}</span></summary>
      <div className="pt-2">{children}</div>
    </details>
  )
}

function What({ draft, set, said, isNew }: Part & { isNew: boolean }) {
  return (
    <Panel title="What it does">
      <div className="flex flex-col gap-4">
        <Field label="Description" hint="The model goes by this: what the tool does, and when to use it." error={said("description")}>{(c) => <Textarea {...c} rows={2} autoFocus={isNew && !draft.description} className="field-sizing-content min-h-16" value={draft.description} onChange={(e) => set({ description: e.target.value })} />}</Field>
        <Field label="Name" hint={isNew ? "Small letters, digits and _. It stays as it is once saved." : undefined} error={isNew ? said("name") : undefined}>
          {(c) => <span className="flex max-w-96 items-center gap-1.5"><span className="font-mono text-fg-3">{PREFIX}</span><Input {...c} disabled={!isNew} autoComplete="off" autoCapitalize="off" spellCheck={false} className="font-mono" value={draft.name} onChange={(e) => set({ name: e.target.value })} /></span>}
        </Field>
        <Quiet name="Display name" now={draft.label || "none"}>
          <Input aria-label="Display name" maxLength={LABEL_MAX} className="max-w-96" placeholder="How the pages list it" value={draft.label} onChange={(e) => set({ label: e.target.value })} />
        </Quiet>
      </div>
    </Panel>
  )
}

function Code({ draft, set, said, system, follow, away }: Part & { system: SystemState; follow: boolean; away: string }) {
  return (
    <Panel title="Code" note="Python" actions={<Button size="sm" disabled={!!away} title={away ? `The assistant is away (engine: ${away})` : undefined} onClick={() => void openAssistant()}><IconMessageCircle />Ask the assistant</Button>}>
      <fieldset className="mb-3 min-w-0">
        <legend className="sr-only">Where it runs</legend>
        <div className="grid gap-2 sm:grid-cols-3">
          {(Object.keys(KINDS) as Kind[]).map((k) => {
            const off = !!whyNot(k, system) && draft.kind !== k
            return (
              <label key={k} className={cn("flex cursor-pointer items-start gap-3 rounded-md border border-line px-3 py-2 transition-colors hover:bg-raised", draft.kind === k && "border-line-strong bg-raised", off && "cursor-not-allowed opacity-60")}>
                <input type="radio" name="kind" checked={draft.kind === k} disabled={off} onChange={() => set({ kind: k })} className="mt-1 size-4 shrink-0 accent-(--fg)" />
                <span className="min-w-0"><span className="block font-medium">{KINDS[k].name}</span><span className="block text-sm text-pretty text-fg-3">{KINDS[k].reach(system.user)}</span></span>
              </label>
            )
          })}
        </div>
        {(Object.keys(KINDS) as Kind[]).map((k) => (whyNot(k, system) ? <p key={k} className="mt-2 text-sm text-pretty text-warn">{KINDS[k].name} is not available: {whyNot(k, system)}</p> : null))}
        {draft.kind === "net" ? <p className="mt-2 text-sm text-pretty text-warn">{NET_WARNING}</p> : draft.kind === "system" && system.ready ? <p className="mt-2 text-sm text-pretty text-warn">{systemWarning(system.user)}</p> : null}
      </fieldset>
      <Editor text={draft.code} setText={(code) => set({ code })} follow={follow} />
      {said("code") ? <p role="alert" className="mt-1.5 text-sm text-err">{said("code")}</p> : null}
      <p className="mt-2 mb-3 text-sm text-pretty text-fg-3">{HOW} {FINDS[draft.kind]}</p>
      <EnvField className="mb-3" value={draft.env} onChange={(env) => set({ env })} />
      <AsyncField className="mb-3" on={draft.async} set={(on) => set({ async: on })} />
      <div className="flex flex-col gap-1">
        <SharedField draft={draft} set={set} />
        <LimitFields draft={draft} set={set} said={said} />
      </div>
    </Panel>
  )
}

function SharedField({ draft, set }: Pick<Part, "draft" | "set">) {
  const lacks = lacksShared(draft)
  return (
    <Quiet name="Shared state" now={SHARED[draft.shared].name} wrong={lacks}>
      <fieldset className="mb-2 min-w-0">
        <legend className="mb-1 text-sm text-pretty text-fg-3">One state that all tools share. <Link to={`/tools/${ALL}`} className="rounded-sm underline underline-offset-3 hover:text-fg">See what is in it</Link></legend>
        {(Object.keys(SHARED) as Shared[]).map((k) => (
          <label key={k} className="flex cursor-pointer items-start gap-3 rounded-md px-2 py-1.5 hover:bg-raised">
            <input type="radio" name="shared" checked={draft.shared === k} onChange={() => set({ shared: k })} className="mt-1 size-4 shrink-0 accent-(--fg)" />
            <span className="min-w-0">{SHARED[k].name}<span className="block text-sm text-pretty text-fg-3">{SHARED[k].about}</span></span>
          </label>
        ))}
      </fieldset>
      {lacks ? <p role="status" className="mb-2 text-sm text-pretty text-warn">{LACKS_SHARED}</p> : null}
    </Quiet>
  )
}

function LimitFields({ draft, set, said }: Part) {
  const keys = Object.keys(LIMITS) as Limit[]
  return (
    <Quiet name="Limits" now={limitsText(draft)} wrong={keys.some((k) => !!said(k))}>
      <div className="grid gap-3 sm:grid-cols-2">
        {keys.map((k) => (
          <Field key={k} label={`${LIMITS[k].name} (${LIMITS[k].unit})`} error={said(k)} hint={k === "timeout_s" && !draft.limits[k].trim() ? "The reply waits as long as the tool runs." : k === "state_mib" ? "The most it may keep between runs." : undefined}>
            {(c) => <Input {...c} inputMode={LIMITS[k].whole ? "numeric" : "decimal"} placeholder={String(usual(k) ?? "No limit")} className="num" value={draft.limits[k]} onChange={(e) => set({ limits: { ...draft.limits, [k]: e.target.value } })} />}
          </Field>
        ))}
      </div>
    </Quiet>
  )
}
