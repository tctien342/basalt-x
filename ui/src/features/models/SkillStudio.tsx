/** One own skill: what it is, its files, whether its scripts run, a try of a command, and the aliases that have it. */
import { AsyncField } from "@/features/tools/AsyncField"
import { useEffect, useRef, useState, type FormEvent } from "react"
import { flushSync } from "react-dom"
import { Link, useNavigate } from "react-router"
import { IconArrowLeft, IconMessageCircle, IconPlayerStopFilled, IconTrash } from "@tabler/icons-react"
import { cn } from "cn"

import { ApiError, api } from "@/api/client"
import { EnvField } from "@/features/tools/Environment"
import { OrTheList } from "@/app/last"
import { Page } from "@/app/page"
import { Outcome, Progress } from "@/components/motion"
import { Button } from "@/components/ui/button"
import { Field, Input, Switch, Textarea } from "@/components/ui/fields"
import { Confirm } from "@/components/ui/overlay"
import { Empty, ErrorNote, Panel, Skeleton } from "@/components/ui/panel"
import { toast } from "@/components/ui/toast"
import { Lines } from "@/features/script/Code"
import { useOpenPage } from "@/features/script/open"
import { AssistantLine, openAssistant, Says, useAssistant, useAway } from "@/features/tools/assistant"
import { Text, took } from "@/features/tools/bits"
import { LIMITS, NET_WARNING, systemWarning } from "@/features/tools/domain"
import { useUnsaved } from "@/features/train/unsaved"
import { bytes } from "@/lib/format"
import { errorText, type AliasesData, type SkillsData } from "./domain"
import { Files } from "./SkillFiles"
import {
  bodyOf, DESCRIPTION_MAX, differences, draftOf, fileOfProblem, hasSkill, MD, NEW, problems, RUN_LIMITS, RUN_NAMES, runReach, sameDraft, template, TEMPLATE_COMMAND, tryBody, withSkill,
  type OwnSkill, type Problems, type RunKind, type SkillDraft, type SkillTried,
} from "./skillDraft"

const back = <Link to="/skills" className="inline-flex items-center gap-1 rounded-sm text-fg-2 underline-offset-3 hover:text-fg hover:underline"><IconArrowLeft className="size-4" />All skills</Link>

const REPAIR = "The last try failed. Find out why, repair the skill and try it again."
/** What a try depends on: a new name or description changes nothing in a run. */
const running = (d: SkillDraft, command: string) => JSON.stringify({ ...tryBody(d, command), name: "", description: "" })
type Got = { result: SkillTried; command: string; of: string }

interface Props { id: string; data: SkillsData; aliases: AliasesData | undefined; onChange(): void }

export function SkillStudio(props: Props) {
  const { id, data } = props, title = data.skills.find((s) => s.id === id)?.name ?? id
  const [fresh] = useState(id === NEW), [read, setRead] = useState<{ skill?: OwnSkill; error?: string; status?: number } | null>(null), [again, setAgain] = useState(0)
  useEffect(() => {
    if (fresh) return
    let gone = false
    api.skills.get(id).then((got) => { if (!gone) setRead({ skill: got as OwnSkill }) },
      (e) => { if (!gone) setRead({ error: errorText(e), status: e instanceof ApiError ? e.status : undefined }) })
    return () => { gone = true }
  }, [id, fresh, again])
  // one that was made here stays the same studio when its address gets its id; once read, so does one that is deleted elsewhere
  if (fresh) return <Studio {...props} />
  if (read?.skill?.source?.own) return <Studio {...props} read={read.skill} />
  const none = read?.skill ? { title: "This skill was fetched", text: "It cannot be changed here. Copy it as your own on the list of skills, then edit the copy." }
    : read?.status === 404 ? { title: "There is no skill with this name", text: "It may have been removed." } : null
  return (
    <Page title={title} note={back}>
      {none ? <Panel><Empty title={none.title}><OrTheList />{none.text}</Empty></Panel>
        : read?.error ? <ErrorNote action={<Button size="sm" onClick={() => { setRead(null); setAgain(again + 1) }}>Try again</Button>}>The skill did not load: {read.error}</ErrorNote>
        : <div aria-busy="true" className="flex flex-col gap-4"><Skeleton className="h-36" /><Skeleton className="h-144" /></div>}
    </Page>
  )
}

function Studio({ id, data, aliases, onChange, read }: Props & { read?: OwnSkill }) {
  const navigate = useNavigate(), isNew = id === NEW, user = data.user ?? "basalt-tools"
  const taken = data.skills.filter((s) => s.id !== id).flatMap((s) => [s.id, s.name ?? s.id])
  // `base`: the entry that the text was made from. `edited`: the text, once it was touched.
  const [base, setBase] = useState<OwnSkill | null>(read ?? null), [start] = useState<SkillDraft>(() => (read ? draftOf(read) : template(taken)))
  const [edited, setEdited] = useState<SkillDraft | null>(null), saved = base ? draftOf(base) : start, draft = edited ?? saved, dirty = !!edited && !sameDraft(edited, saved)
  const [open, setOpen] = useState(MD), [busy, setBusy] = useState(false), [failed, setFailed] = useState(""), [done, setDone] = useState(false), [pressed, setPressed] = useState(false)
  const [refused, setRefused] = useState<Problems>({}), [newer, setNewer] = useState<OwnSkill | null>(null), [remove, setRemove] = useState(false)
  const [gone, setGone] = useState(false)          // a save found that it was deleted elsewhere
  // `before`: the text that a change of the assistant's replaced
  const [before, setBefore] = useState<SkillDraft | null>(null), [wish, setWish] = useState(""), first = isNew && !!before && sameDraft(before, saved)
  const [command, setCommand] = useState(isNew ? TEMPLATE_COMMAND : ""), [got, setGot] = useState<Got | null>(null)
  const { asked, ask, forget, stop } = useAssistant(), away = useAway()
  const unsaved = useUnsaved(dirty || (isNew && !!wish.trim()))
  const file = draft.files.find((f) => f.path === open), shown = file ? open : MD
  const wrong: Problems = { ...refused, ...problems(draft, taken) }, count = Object.keys(wrong).length
  const users = data.skills.find((s) => s.id === id)?.users ?? []

  const set = (to: Partial<SkillDraft>) => { setEdited((d) => ({ ...(d ?? saved), ...to })); setRefused({}); setDone(false); setFailed("") }
  /** The change of the assistant's is dealt with, and so are its words, unless it goes on. */
  const takeIt = () => { setBefore(null); if (!asked?.running) forget() }
  const takeSaved = (of: SkillDraft, now: OwnSkill) => {
    setBase(now); setNewer(null); setGone(false); takeIt(); setWish(""); setFailed(""); setRefused({}); setDone(true); setEdited((d) => (!d || sameDraft(d, of) ? null : d))
    onChange()
    if (now.id !== id) void unsaved.saved(() => navigate(`/skills/${encodeURIComponent(now.id)}`, { replace: true, state: { kept: true } }))
  }
  const tried = got && got.of === running(draft, got.command) ? { command: got.command, got: got.result } : null
  useOpenPage({
    name: isNew ? "the Skill studio with a new skill" : `the Skill studio with the skill ${base?.name ?? id}`,
    skill: {
      draft, saved: gone ? null : base, taken, kinds: data.kinds, user, waits: !!before, tried, showSaved: takeSaved,
      showTry: (of, cmd, result) => { setCommand(cmd); setGot({ result, command: cmd, of: running(of, cmd) }) },
      // at once, so that the chat's next call finds it
      change: (to) => flushSync(() => { setBefore((b) => b ?? draft); setEdited(to); setRefused({}); setDone(false); setFailed("") }),
    },
  })
  const askHere = (text: string) => { if (first) setBefore(null); void ask(text) }
  const save = async (over = false) => {
    if (before && !first) return
    setPressed(true)
    if (Object.keys(problems(draft, taken)).length) {
      const at = Object.keys(problems(draft, taken)).map(fileOfProblem).find((p) => p !== null)
      if (at) setOpen(at)
      requestAnimationFrame(() => document.querySelector<HTMLElement>('#skill [aria-invalid="true"]')?.focus())
      return
    }
    if (busy) return
    setBusy(true); setDone(false); setFailed(""); setRefused({})
    const of = draft, sent = bodyOf(of), rev = over && newer ? newer.rev : base?.rev, making = !base || gone
    // no `finally` and no choice inside `try`: the React Compiler reads neither
    const stored = (now: OwnSkill) => { toast(`Saved ${now.name}`); takeSaved(of, now) }
    const rejected = (e: unknown) => {
      const got = e instanceof ApiError ? (e.data as { skill?: OwnSkill; errors?: Problems } | null) : null
      if (e instanceof ApiError && e.status === 404 && !making) setGone(true)
      else if (got?.skill) setNewer(got.skill)
      else if (got?.errors) { setRefused(got.errors); const at = Object.keys(got.errors).map(fileOfProblem).find((p) => p !== null); if (at) setOpen(at) }
      else setFailed(errorText(e))
    }
    const send = () => (making ? api.skills.make(sent) : api.skills.save(id, { ...sent, rev }))
    try {
      stored(((await send()) as { skill: OwnSkill }).skill)
    } catch (e) {
      rejected(e)
    }
    setBusy(false)
  }

  const blocked = draft.run === "none" ? "Choose under Running where its commands run."
    : data.kinds?.[draft.run] ? `${RUN_NAMES[draft.run]} cannot run here: ${data.kinds[draft.run]}`
    : Object.keys(wrong).some((k) => k !== "name" && k !== "description") ? "Put right what is marked first." : ""

  const toTry = () => document.getElementById("try")?.scrollIntoView({ behavior: "smooth" })
  return (
    <Page title={isNew ? "New skill" : base?.name ?? id} note={back} actions={<>
      <Button disabled={!!away} title={away ? `The assistant is away (engine: ${away})` : undefined} onClick={() => void openAssistant()}><IconMessageCircle />Ask the assistant</Button>
      <Button onClick={toTry}>Go to the try</Button>
      {base && !gone ? <Button variant="danger" disabled={users.length > 0} title={users.length ? "Take it from its aliases first" : undefined} onClick={() => setRemove(true)}><IconTrash />Delete skill</Button> : null}
    </>}>
      <div className="grid items-start gap-4 lg:grid-cols-2">
        {/* its parts are cells of the grid: the files take the whole width */}
        <form id="skill" noValidate onSubmit={(e: FormEvent) => { e.preventDefault(); void save() }} className="contents">
          <div className="flex min-w-0 flex-col gap-4 lg:col-span-2">
          {newer ? (
            <Panel title="Saved somewhere else in the meantime">
              <p className="text-pretty text-fg-2">Version {newer.rev} is newer than the one your text was made from. Yours is still here, nothing of it was saved.</p>
              <div className="mt-3 flex flex-wrap gap-2">
                <Button size="sm" onClick={() => { setBase(newer); setEdited(null); setNewer(null); setRefused({}) }}>Take the newer one, drop mine</Button>
                <Button size="sm" disabled={busy} onClick={() => void save(true)}>Save mine as the next version</Button>
              </div>
            </Panel>
          ) : null}
          {gone ? <ErrorNote>This skill was removed somewhere else. Your text is still here; saving makes it again.</ErrorNote> : null}
          {isNew && !before && !asked?.running ? <Wish wish={wish} setWish={setWish} away={away} ask={() => askHere(`Write this skill for me, whole: ${wish.trim()}`)} /> : null}
          {asked ? <AssistantLine asked={asked} shown={!!before} again={() => void ask(asked.text)} stop={() => void stop()} className={asked.running ? "sticky top-2 z-10" : undefined} /> : null}
          {before ? (
            <Panel title={first ? "Written by the assistant" : "Change by the assistant"} actions={<><Button size="sm" variant={first ? "secondary" : "primary"} onClick={takeIt}>Accept</Button><Button size="sm" onClick={() => { setEdited(before); takeIt() }}>Undo</Button></>}>
              <p role="status" className={cn("text-sm text-fg-3", !first && "mb-3")}>{first ? "Read it and try it. Nothing is saved yet." : "Read it before you take it. It is not saved yet."}</p>
              {asked?.said ? <div className={first ? "mt-2" : "mb-3"}><Says>{asked.said}</Says></div> : null}
              {first ? null : <Changes from={before} to={draft} />}
            </Panel>
          ) : null}
          {before && !first ? null : <>
          <Panel title="What it is">
            <div className="grid items-start gap-4 lg:grid-cols-[minmax(0,20rem)_minmax(0,1fr)]">
              <Field label="Name" hint="Small letters, digits and -. The model asks for the skill by it." error={pressed || draft.name ? wrong.name : undefined}>
                {(c) => <Input {...c} autoFocus={isNew} autoComplete="off" autoCapitalize="off" spellCheck={false} className="max-w-96 font-mono" value={draft.name} onChange={(e) => set({ name: e.target.value })} />}
              </Field>
              <Field label="Description" hint={<>The model reads it in its list of skills and loads the skill by it: say when to use it. <span className="num">{draft.description.trim().length} of {DESCRIPTION_MAX}</span> characters.</>} error={pressed || draft.description ? wrong.description : undefined}>
                {(c) => <Textarea {...c} rows={2} className="field-sizing-content min-h-16" value={draft.description} onChange={(e) => set({ description: e.target.value })} />}
              </Field>
            </div>
          </Panel>
          <Files draft={draft} saved={base ? saved : null} set={set} shown={shown} setOpen={setOpen} wrong={wrong} use={draft.run === "none" ? null : (text) => { setCommand(text); toTry(); document.querySelector<HTMLElement>("#try input, #try textarea")?.focus({ preventScroll: true }) }} />
          </>}
          </div>
          {before && !first ? null : <div className="min-w-0"><Running draft={draft} set={set} data={data} user={user} wrong={wrong} /></div>}
        </form>
        <aside id="try" className="flex min-w-0 scroll-mt-4 flex-col gap-4">
          <Try draft={draft} blocked={blocked} command={command} setCommand={setCommand} got={got} setGot={setGot} repair={away || asked?.running ? null : () => askHere(REPAIR)} />
          <Aliases id={base && !gone ? base.id : null} aliases={aliases} onChange={onChange} />
        </aside>
      </div>
      <div className={cn("mt-4 flex flex-wrap items-center gap-x-3 gap-y-2 hud hud-solid px-4 py-2.5", dirty || !base ? "sticky bottom-0 z-10 border-line-strong pr-20 shadow-float max-md:pr-16" : "border-line")}>
        {busy ? <div className="w-full"><Progress value={null} label="Saving the skill" /></div> : null}
        <div className="min-w-0 flex-1 text-sm max-sm:basis-full">
          {failed ? <p key="failed" role="alert" className="text-err [overflow-wrap:anywhere]">Not saved: {failed}</p>
            : before && !first ? <p className="text-fg-3">Accept or undo the change of the assistant first.</p>
            : newer ? <p className="text-warn">Not saved: choose above which text goes on.</p>
            : count && (pressed || Object.keys(refused).length) ? <p role="alert" className="text-err">{count === 1 ? "1 problem" : `${count} problems`} to fix, marked above.</p>
            : done && !dirty ? <p key="saved" role="status" className="arrive flex items-center gap-2 text-ok"><Outcome ok />Saved.</p>
            : <p className="text-fg-3">{!base ? "Not made yet. Give it to an alias once it is saved." : dirty ? "Not saved yet." : "No unsaved changes."}</p>}
        </div>
        {dirty && (!before || first) ? <Button variant="ghost" onClick={() => { setEdited(null); setBefore(null); forget(); setRefused({}); setFailed("") }}>Discard changes</Button> : null}
        <Button type="submit" form="skill" variant="primary" disabled={busy || !!newer || (!!before && !first) || (!!base && !gone && !dirty)}>{busy ? "Saving…" : base && !gone ? "Save skill" : "Create skill"}</Button>
      </div>
      {remove && base ? <Confirm open onOpenChange={(o) => { if (!o) setRemove(false) }} title={`Delete ${base.name}?`} description="Its files are deleted for good." action="Delete skill"
        onConfirm={async () => { await api.skills.remove(base.id); toast(`Deleted ${base.name}`); onChange(); await unsaved.saved(() => navigate("/skills", { replace: true })) }} /> : null}
      {unsaved.dialog}
    </Page>
  )
}

/** The first words of a new skill, when the assistant is to write it. */
function Wish({ wish, setWish, away, ask }: { wish: string; setWish(text: string): void; away: string; ask(): void }) {
  return (
    <Panel title="Let the assistant write it" note="Or begin with the small skill below, which works as it is">
      <Field label="What should the model be able to do with it?" hint={away ? `The assistant is away (engine: ${away}).` : "Say when it is used, where the data comes from and what should come out. The assistant writes the files and tries them; you read and save them."}>
        {(c) => <Textarea {...c} rows={2} className="field-sizing-content min-h-16" value={wish} onChange={(e) => setWish(e.target.value)} />}
      </Field>
      <Button className="mt-3" variant="primary" disabled={!!away || !wish.trim()} onClick={ask}>Write the skill</Button>
    </Panel>
  )
}

function Changes({ from, to }: { from: SkillDraft; to: SkillDraft }) {
  const list = differences(from, to)
  if (!list.length) return <p className="text-sm text-fg-3">Nothing is different.</p>
  return <div className="flex flex-col gap-3">{list.map((d) => <div key={d.label} className="flex flex-col gap-1.5"><p className="text-sm font-medium [overflow-wrap:anywhere]">{d.label}</p><Lines label={`${d.label}: what changed`} lines={d.lines} /></div>)}</div>
}

export type Part = { draft: SkillDraft; set(to: Partial<SkillDraft>): void; wrong: Problems }

function Running({ draft, set, wrong, data, user }: Part & { data: SkillsData; user: string }) {
  return (
    <Panel title="Running" note="Whether the model may run its scripts">
      <fieldset className="min-w-0">
        <legend className="sr-only">Where its commands run</legend>
        <div className="flex flex-col gap-2">
          {(Object.keys(RUN_NAMES) as RunKind[]).map((k) => (
            <label key={k} className={cn("flex cursor-pointer items-start gap-3 rounded-md border border-line px-3 py-2 transition-colors hover:bg-raised", draft.run === k && "border-line-strong bg-raised")}>
              <input type="radio" name="run" checked={draft.run === k} onChange={() => set({ run: k })} className="mt-1 size-4 shrink-0 accent-(--fg)" />
              <span className="min-w-0"><span className="block font-medium">{RUN_NAMES[k]}</span><span className="block text-sm text-pretty text-fg-3">{runReach(k, user)}</span></span>
            </label>
          ))}
        </div>
      </fieldset>
      {wrong.run ? <p role="alert" className="mt-2 text-sm text-err">{wrong.run}</p> : null}
      {draft.run === "none" ? null : <>
        {data.kinds?.[draft.run] ? <p className="mt-2 text-sm text-pretty text-warn">Not available now, so no alias is offered it: {data.kinds[draft.run]}</p>
          : draft.run === "net" ? <p className="mt-2 text-sm text-pretty text-warn">{NET_WARNING}</p>
          : draft.run === "system" ? <p className="mt-2 text-sm text-pretty text-warn">{systemWarning(user)}</p> : null}
        <EnvField className="mt-3" value={draft.env} onChange={(env) => set({ env })} />
        <AsyncField className="mt-3" on={draft.async} set={(on) => set({ async: on })} />
        <div className="mt-3 grid gap-3 sm:grid-cols-3">
          {RUN_LIMITS.map((k) => (
            <Field key={k} label={`${LIMITS[k].name} (${LIMITS[k].unit})`} error={wrong[k]}>
              {(c) => <Input {...c} inputMode={LIMITS[k].whole ? "numeric" : "decimal"} placeholder="No limit" className="num" value={draft.limits[k]} onChange={(e) => set({ limits: { ...draft.limits, [k]: e.target.value } })} />}
            </Field>
          ))}
        </div>
        <p className="mt-2 text-sm text-pretty text-fg-3">In a chat the folder stays: what a command writes there or in /tmp, packages it loads too, is there at the next one, until six hours without a run. No other chat sees it. Without a time limit the reply waits as long as it runs.</p>
      </>}
    </Panel>
  )
}

function Try({ draft, blocked, command, setCommand, got, setGot, repair }: { draft: SkillDraft; blocked: string; command: string; setCommand(text: string): void; got: Got | null; setGot(got: Got | null): void; repair: (() => void) | null }) {
  const [busy, setBusy] = useState(false), [failed, setFailed] = useState("")
  const trying = useRef<AbortController | null>(null)
  useEffect(() => () => trying.current?.abort(), [])          // leaving ends the run on the server
  const sent = tryBody(draft, command), of = running(draft, command), stale = !!got && got.of !== of
  const run = async () => {
    const ctl = new AbortController()
    trying.current = ctl
    setBusy(true); setFailed(""); setGot(null)
    const lost = (e: unknown) => setFailed(ctl.signal.aborted ? "Stopped." : `It could not be tried: ${errorText(e)}`)
    try { setGot({ result: (await api.skills.try(sent, ctl.signal)) as SkillTried, command, of }) }
    catch (e) { lost(e) }
    setBusy(false)
  }
  const t = got?.result
  return (
    <Panel title="Try a command" note="In an empty folder, with the files as they are here.">
      <form noValidate onSubmit={(e) => { e.preventDefault(); if (!busy && !blocked && command.trim()) void run() }} className="flex flex-col gap-3">
        <Field label="Command" hint="One shell command, run in the skill's folder.">
          {(c) => <Input {...c} autoComplete="off" autoCapitalize="off" spellCheck={false} className="font-mono" placeholder="python scripts/report.py" value={command} onChange={(e) => setCommand(e.target.value)} />}
        </Field>
        <div className="flex flex-wrap items-center gap-3">
          {busy ? <Button onClick={() => trying.current?.abort()}><IconPlayerStopFilled />Stop</Button> : <Button type="submit" disabled={!!blocked || !command.trim()}>Try it</Button>}
          {blocked ? <p className="min-w-0 flex-1 basis-40 text-sm text-pretty text-warn">{blocked}</p> : null}
        </div>
      </form>
      {busy || failed || t ? (
        <section aria-label="What came out" className="mt-4 flex flex-col gap-3 border-t border-line pt-3">
          {busy ? <Progress value={null} label="Running the command" /> : failed ? failed === "Stopped." ? <p role="status" className="text-fg-2">{failed}</p> : <ErrorNote>{failed}</ErrorNote> : t ? <>
            <p role="status" className="num flex flex-wrap items-center gap-2"><Outcome key={`${t.ok} ${t.ms}`} ok={t.ok} />{t.ok ? "Worked" : "Failed"}{t.exit === null ? "" : `, exit code ${t.exit}`} after {took(t.ms)}{stale ? <span className="text-sm text-warn">The skill or the command has changed since.</span> : null}</p>
            {t.exit === null && t.error ? <Text label="Error" tone="err">{t.error}</Text> : null}
            {t.output ? <Text label="Output">{t.output}</Text> : t.ok ? <p className="text-sm text-fg-3">It wrote nothing.</p> : null}
            {t.errors ? <Text label="Error output">{t.errors}</Text> : null}
            {t.cut ? <p className="text-sm text-fg-3">{bytes(t.cut)} were cut from the middle, as the model would get it.</p> : null}
            {!t.ok && !stale && repair ? <Button size="sm" className="self-start" onClick={repair}>Have the assistant repair it</Button> : null}
          </> : null}
        </section>
      ) : null}
    </Panel>
  )
}

/** `id`: null before the skill is saved. A switch is saved at once. */
function Aliases({ id, aliases, onChange }: { id: string | null; aliases: AliasesData | undefined; onChange(): void }) {
  const [busy, setBusy] = useState("")
  const rows = aliases?.aliases.filter((a) => !a.protected) ?? []
  const change = async (name: string, skills: unknown[]) => {
    setBusy(name)
    const failed = (e: unknown) => toast(`Not changed: ${errorText(e)}`, { tone: "err" })
    try { await api.lora.updateAlias(name, { skills }); onChange() } catch (e) { failed(e) }
    setBusy("")
  }
  return (
    <Panel title="Who has it" note={id ? "Saved at once" : undefined}>
      {!id ? <p className="text-sm text-pretty text-fg-3">Create the skill first, then choose its aliases here.</p>
        : !aliases ? <div aria-busy="true" className="grid gap-2"><Skeleton className="h-10" /><Skeleton className="h-10" /></div>
        : !rows.length ? <p className="text-sm text-pretty text-fg-3">There is no alias that can have skills yet. <Link to="/models/aliases/new" className="rounded-sm underline underline-offset-3 hover:text-fg">Make one</Link>.</p>
        : (
          <ul className="divide-y divide-line">
            {rows.map((a) => (
              <li key={a.name}>
                <label className="flex min-h-11 items-center gap-3 py-1.5">
                  <Switch label={`Give the skill to ${a.name}`} checked={hasSkill(a.skills, id)} disabled={!!busy} onCheckedChange={(on) => void change(a.name, withSkill(a.skills, id, on))} />
                  <span className="min-w-0"><span className="[overflow-wrap:anywhere]">{a.name}</span>{a.display ? <span className="ml-2 text-sm text-fg-3">{a.display}</span> : null}</span>
                </label>
              </li>
            ))}
          </ul>
        )}
    </Panel>
  )
}
