import { useEffect, useRef, useState, type FormEvent, type ReactNode } from "react"
import { Link, useBlocker, useLocation, useNavigate, useSearchParams } from "react-router"
import { IconArrowDown, IconArrowLeft, IconArrowUp, IconArrowsHorizontal, IconArrowsShuffle, IconBook2, IconBooks, IconCopyPlus, IconGridDots, IconId, IconMessage2, IconNote, IconPlus, IconSparkles, IconStack2, IconTool, IconTrash, IconX } from "@tabler/icons-react"
import { cn } from "cn"

import { api } from "@/api/client"
import { OrTheList } from "@/app/last"
import { Page } from "@/app/page"
import { Avatar } from "@/components/avatar"
import { Outcome, Progress, Rows, Swap } from "@/components/motion"
import { Badge } from "@/components/ui/badge"
import { Button, IconButton } from "@/components/ui/button"
import { Field, Input, Switch, Textarea } from "@/components/ui/fields"
import { Segmented } from "@/components/ui/segmented"
import { Select } from "@/components/ui/select"
import { Confirm } from "@/components/ui/overlay"
import { Meter } from "@/components/ui/meter"
import { Empty, Panel } from "@/components/ui/panel"
import { PartTabs, type Part } from "@/components/ui/part-tabs"
import { toast } from "@/components/ui/toast"
import { anotherLook, lookOf, looksOf } from "@/lib/avatar"
import { bytes, familyStem, int } from "@/lib/format"
import { usePoll } from "@/lib/usePoll"
import { readChoice } from "@/features/engine/model-choice-data"
import { namesOf, valueOf } from "@/features/thinking/domain"
import { autoOf, BY, settingsOf, titleOf, withSettings } from "@/features/thinking/modes"
import { withEdits, type PackEdits, type PacksData } from "@/features/knowledge/packData"
import { isByKnowledge, isOn, type Tool } from "@/features/tools/domain"
import { AliasKnowledge } from "./AliasKnowledge"
import { changedCount, changedTools, toolsOf, ToolsSection, withTools } from "./AliasTools"
import { AdaptersArt, Explained, ExpertsArt, SpreadArt, InstructionsArt, LoopArt, MissedArt, NotesArt, PriorArt, QualityArt, SwitchArt, SkillsArt, ToolsArt } from "./Art"
import { AutoDialog } from "./AutoAlias"
import { LoopGuard } from "./LoopGuard"
import { measuredLine, withShort, type Optimisation } from "./measured"
import { CopyButton, StillTesting } from "./bits"
import { ChatTemplate } from "./ChatTemplate"
import { Closeness } from "./Closeness"
import { contextOf, ownContext, sizeName, withContext } from "./context"
import { ContextSize } from "./ContextSize"
import { Shut, WhichModels } from "./OtherModels"
import {
  aliasLooks, awayData, changedSections, engineSettings, findAlias, inWords, modelTitle, modeRow, copyOf, defaultStrengths, draftBody, draftOf, draftWith, errorText, inUse, localChecks, LOOP_GUARD, MAX_FORCED_BYTES, MAX_INSTRUCTIONS, MODEL_DEFAULTS, TOOL_CALLS, protectedSentence,
  sameDraft, sectionOf, shortRev, shownWeight, tableBytes, targetsSummary, testingAmong, weightText, withDraft, type Adapter, type AliasesData, type AliasRow, type AdaptersData, type Draft, type OtherModel, type LoopGuardMode, type MissedQ2, type Prior, type Section, type Skill,
} from "./domain"
import { AdaptiveK, ExpertMode, ExpertPrior, LayerRuns, MissedExperts, PromptMode, countRange, expertCount, modeFigure } from "./ExpertMode"
import { PromptBlocks } from "./PromptBlocks"
import { AddSkillSheet } from "./Skills"
import { Strength } from "./Strength"
import { ThinkingModes } from "./ThinkingModes"
import { ThinkingTemplate } from "./ThinkingTemplate"
import { TryIt } from "./TryIt"

export interface EditorProps {
  /** "new" for the form of an alias that does not exist yet. */
  name: string
  data: AliasesData
  /** Undefined until read: the engine can take seconds to answer while it is generating. */
  adapters: Adapter[] | undefined
  skills: Skill[] | undefined
  /** The server's own tools; undefined until read, null on a server without them. */
  tools?: Tool[] | null
  onSaved(): void
  /** The server has "Auto generate". */
  canGenerate?: boolean
}

const toList = <Link to="/models" className="inline-flex items-center gap-1 rounded-sm text-fg-2 underline-offset-3 hover:text-fg hover:underline"><IconArrowLeft className="size-4" />All aliases</Link>
/** Beside the title: copy the id, and the way back. */
const heading = (name: string) => <span className="flex items-center gap-3"><CopyButton text={name} label="Copy model id" className="-ml-2.5" />{toList}</span>

export function AliasEditor({ name, data, adapters, skills, tools: all, onSaved, canGenerate }: EditorProps) {
  const isNew = name === "new", [params] = useSearchParams(), location = useLocation(), tools = all && all.filter((t) => !isByKnowledge(t))
  // The model it belongs to stays the one it was when the page was opened, also when another model is started meanwhile: what is saved goes there.
  const [home] = useState(() => { const asked = params.get("model") ?? undefined, at = isNew ? {} : findAlias(data, name, asked); return at.row?.home ?? at.away?.id ?? asked ?? data.model?.id })
  const { row: polled, away } = findAlias(data, name, home)
  const theirs = usePoll(`models-adapters ${away?.id ?? ""}`, async () => (await api.lora.list(away!.id)) as unknown as AdaptersData, { intervalMs: 30_000, active: !!away }).data?.adapters
  // What a save answered, until the next poll has it too.
  const [just, setJust] = useState<{ row: AliasRow; before: string } | null>(null), stamp = JSON.stringify(polled)
  const row = (just && just.before === stamp ? just.row : polled) ?? (location.state as { row?: AliasRow } | null)?.row
  if (isNew) {
    const from = data.aliases.find((a) => a.name === params.get("from")), adapter = params.get("adapter")
    return <Form key={`new ${from?.name} ${adapter}`} saved={from ? copyOf(from, data.aliases.map((a) => a.name)) : adapter ? draftWith(adapter, data, adapters) : draftOf()} isNew canGenerate={canGenerate} data={data} home={home} adapters={adapters} skills={skills} tools={tools} onSaved={onSaved} />
  }
  if (!row) {
    return <Page title={name} note={toList}><Panel><Empty title="There is no alias with this name" action={<Link to="/models" className="underline underline-offset-3">Back to the list</Link>}><OrTheList />It may have been deleted or renamed.</Empty></Panel></Page>
  }
  const seen = away ? awayData(data, away) : data, models = <WhichModels row={row} home={home} away={!!away} data={data} onChange={onSaved} />
  if (row.protected) return <ReadOnly row={row} data={seen} away={away} models={models} tools={tools} />
  return <Form key={name} row={row} saved={draftOf(row)} data={seen} home={home} away={away} models={models} adapters={away ? theirs : adapters} skills={skills} tools={tools} onSaved={(saved) => { if (saved) setJust({ row: saved, before: stamp }); onSaved() }} />
}

const tryDisabled = (row: AliasRow, away?: OtherModel) => (away ? `It can be tried while ${away.title} is in use${row.protected ? "" : ", or once it is active for this model"}.` : row.served ? undefined : `The engine does not serve this alias (${row.status}), so it cannot be tried.`)

/** The two columns: settings, and the test beside them. */
function Columns({ children, side }: { children: ReactNode; side: ReactNode }) {
  return (
    <div className="grid items-start gap-4 lg:grid-cols-[minmax(0,1fr)_22rem] xl:grid-cols-[minmax(0,1fr)_28rem]">
      <div className="min-w-0">{children}</div>
      <aside id="try" className="flex min-w-0 flex-col gap-4 lg:sticky lg:top-4 lg:max-h-[calc(100dvh-2rem)]">{side}</aside>
    </div>
  )
}
const toTry = <Button size="sm" className="lg:hidden" onClick={() => document.getElementById("try")?.scrollIntoView({ behavior: "smooth" })}>Try it</Button>

function ReadOnly({ row, data, away, models, tools }: { row: AliasRow; data: AliasesData; away?: OtherModel; models: ReactNode; tools?: Tool[] | null }) {
  const lead = row.defaults?.thinking_template as string | string[] | undefined, own = settingsOf(row.defaults ?? {}, []), facts: [string, ReactNode][] = [
    ["Display name", row.display], ["Purpose", row.purpose], ["About", row.about],
    ["Adapters", row.adapters.length ? <span className="flex flex-wrap gap-1">{row.adapters.map((id) => { const w = shownWeight(row, id); return <Badge key={id}>{id}{w !== undefined ? ` ×${weightText(w)}` : ""}</Badge> })}</span> : "None: the base model"],
    ["Instructions", row.instructions ? <span className="whitespace-pre-wrap">{row.instructions}</span> : ""],
    ["Skills", row.skills.map((s) => (typeof s === "string" ? s : `${s.id}${s.force ? " (always loaded)" : ""}`)).join(", ")],
    ["Notes", row.notes === false ? "Not used" : row.note_space ? `Its own: ${row.note_space}` : ""],
    ["Looks things up in", row.knowledge?.join(", ")],
    [Array.isArray(lead) ? "Thinking templates" : "Thinking template", Array.isArray(lead) ? `One picked for each message, or none: ${lead.join(", ")}` : lead],
    ["Thinking modes", own.modes.map(titleOf).join(", ")],
    ["Auto thinking", own.auto ? `${BY[own.auto.by].title}, ${own.auto.by === "model" ? "beginning with" : "else"} ${titleOf(own.auto.start)}` : ""],
    ["Context size", ownContext(row.defaults)],
    ["Chat template", row.defaults?.chat_template as string | undefined],
    ["Passes of the model's loop", data.layer_runs ? `${Math.min(Number(row.defaults?.layer_runs ?? data.layer_runs), data.layer_runs)} of ${data.layer_runs}` : ""],
    ["Loop guard", LOOP_GUARD[row.defaults?.loop_guard as LoopGuardMode]],
    ["Tools", changedTools(tools, row.tools)],
    ["Most tool calls in one reply", row.defaults?.max_tool_calls as number | undefined],
    ["Also served as", row.looped ? <><code className="font-mono text-sm">{row.name}:looped</code>{typeof row.looped === "number" ? `, ${row.looped} passes` : ""}</> : ""],
  ]
  return (
    <Page mark={<Avatar look={lookOf(aliasLooks(data), row.name)} size={32} />} title={row.name} note={heading(row.name)} actions={<>{toTry}{away ? null : <Link to={`/models/aliases/new?from=${encodeURIComponent(row.name)}`} className="inline-flex h-9 items-center gap-1.5 rounded-md border border-line-strong bg-surface px-3.5 font-medium hover:bg-hover"><IconCopyPlus className="size-4" />Duplicate</Link>}</>}>
      <Columns side={<><TryIt key={row.name} name={row.name} base={data.base} disabled={tryDisabled(row, away)} />{row.served && !away ? <PromptBlocks name={row.name} stamp={JSON.stringify(row)} /> : null}</>}>
        <div className="grid gap-4">{models}
        <Panel title="Settings" note="Read only">
          <p className="mb-3 text-pretty text-fg-2">{protectedSentence(row.protected!)}{away ? "" : " Duplicate it to make your own version."}</p>
          <dl className="divide-y divide-line border-t border-line">
            {facts.filter(([, v]) => v).map(([k, v]) => (
              <div key={k} className="grid gap-x-4 gap-y-0.5 py-2.5 sm:grid-cols-[9rem_minmax(0,1fr)]"><dt className="text-fg-3">{k}</dt><dd className="min-w-0 [overflow-wrap:anywhere]">{v}</dd></div>
            ))}
          </dl>
        </Panel></div>
      </Columns>
    </Page>
  )
}

type PartId = Exclude<Section, "other">

interface Check { key: string; errors: string[]; warnings: string[]; packed?: [string, number]; cap?: number }

/** The server's opinion of the draft, asked 300 ms after the last change. */
function useValidation(body: ReturnType<typeof draftBody>, isNew: boolean, model: string | undefined): Check | null {
  const key = JSON.stringify(body)
  const [check, setCheck] = useState<Check | null>(null)
  useEffect(() => {
    let gone = false
    const timer = setTimeout(async () => {
      try {
        const got = (await api.lora.validate({ ...JSON.parse(key), creating: isNew, model })) as { errors?: string[]; warnings?: string[]; packed_rank?: Record<string, number>; r_cap?: number }
        const packed = Object.entries(got.packed_rank ?? {}).sort((a, b) => b[1] - a[1])[0]
        if (!gone) setCheck({ key, errors: got.errors ?? [], warnings: got.warnings ?? [], packed, cap: got.r_cap })
      } catch (e) {
        if (!gone) setCheck({ key, errors: [], warnings: [`Could not check the alias: ${errorText(e)}. Saving checks it again.`] })
      }
    }, 300)
    return () => { gone = true; clearTimeout(timer) }
  }, [key, isNew, model])
  return check
}

function Messages({ errors, warnings, section }: { errors: string[]; warnings: string[]; section: Section }) {
  const list = [...errors.map((m) => [m, "text-err"]), ...warnings.map((m) => [m, "text-warn"])].filter(([m]) => sectionOf(m) === section)
  if (!list.length) return null
  return <ul role="status" className="arrive mt-3 flex flex-col gap-1 text-sm">{list.map(([m, color]) => <li key={m} className={cn("[overflow-wrap:anywhere]", color)}>{m.charAt(0).toUpperCase() + m.slice(1)}</li>)}</ul>
}

function Form({ row, saved, isNew = false, canGenerate = false, data, home, away, models, adapters, skills, tools, onSaved }: {
  row?: AliasRow; saved: Draft; isNew?: boolean; canGenerate?: boolean; data: AliasesData; /** The model it belongs to. */ home: string | undefined; /** The same when it is not in use: what depends on its engine is then shut. */ away?: OtherModel; /** The panel that says which models it is of. */ models?: ReactNode; adapters: Adapter[] | undefined; skills: Skill[] | undefined; tools?: Tool[] | null; onSaved(row?: AliasRow): void
}) {
  const navigate = useNavigate()
  // a strength that is the adapter's default is not sent; for several models it is, as the adapter may have another default there
  const defaults = defaultStrengths(adapters), implied = row?.models ? {} : defaults
  const [edited, setEdited] = useState<Draft | null>(null), draft = edited ?? saved, typed = !!edited && !sameDraft(edited, saved, implied)
  // the packs of an alias are kept by the engine, not in the alias: they are saved after it
  const [packs, setPacks] = useState<PackEdits>({}), dirty = typed || Object.keys(packs).length > 0
  const set = (patch: Partial<Draft>) => setEdited((d) => ({ ...(d ?? saved), ...patch }))
  const [busy, setBusy] = useState(false), [done, setDone] = useState(false), [failed, setFailed] = useState(""), [remove, setRemove] = useState(false), [noAuto, setNoAuto] = useState(false), [generate, setGenerate] = useState(false)
  // What it said of an earlier draft is not said of this one.
  const last = useValidation(draftBody(draft, implied), isNew, home), check = last?.key === JSON.stringify(draftBody(draft, implied)) ? last : null, local = localChecks(draft, isNew)
  // A new form says nothing about its empty name until the person has been at it.
  const unnamed = isNew && !draft.name.trim()
  const errors = [...local, ...(check?.errors ?? []).filter((m) => !(m.startsWith("name") && (unnamed || local.length)))], warnings = check?.warnings ?? []

  const leaving = useRef(false)
  const blocker = useBlocker(({ currentLocation, nextLocation }) => dirty && !leaving.current && currentLocation.pathname + currentLocation.search !== nextLocation.pathname + nextLocation.search)
  useEffect(() => {
    if (!dirty) return
    const warn = (e: BeforeUnloadEvent) => { e.preventDefault() }
    window.addEventListener("beforeunload", warn)
    return () => window.removeEventListener("beforeunload", warn)
  }, [dirty])

  /** Why not, or "". The changes are made to the packs it has at that moment. */
  const savePacks = async (alias: string): Promise<string> => {
    if (!Object.keys(packs).length) return ""
    if (away) return `they can be changed while ${away.title} is in use`
    try { await api.packs.setAlias(alias, withEdits((await api.packs.list()) as PacksData, alias, packs)); setPacks({}); return "" } catch (x) { return errorText(x) }
  }
  const canSave = !busy && !unnamed && errors.length === 0 && (isNew || dirty)
  const save = async (e: FormEvent) => {
    e.preventDefault()
    if (!canSave) return
    setBusy(true); setDone(false); setFailed("")
    try {
      const body = draftBody(draft, implied)
      const got = isNew ? await api.lora.createAlias({ ...body, model: home }) : typed ? await api.lora.updateAlias(row!.name, { ...body, model: home }) : {}
      const next = got.alias as AliasRow | undefined, refused = await savePacks(body.name)
      if (refused) toast(`The packs of ${body.name} are not saved: ${refused}`, { tone: "err" })
      else toast(isNew ? `Created ${body.name}` : `Saved ${body.name}`)
      onSaved(next)
      setEdited(null); setDone(!refused)
      if (isNew) { leaving.current = true; void navigate(`/models/aliases/${encodeURIComponent(body.name)}`, { replace: true, state: { row: next } }) }
    } catch (x) {
      setFailed(errorText(x))
    } finally {
      setBusy(false)
    }
  }
  const messages = { errors, warnings }
  // a server with one model does not say which pack it runs: the line then names the pack it was measured on
  const pack = usePoll("model-choice", async () => readChoice(await api.modelChoice.state().catch(() => null)), { intervalMs: 60_000 }).data?.model
  const passes = data.loop?.default || 2      // what `looped: true` stands for
  const measured = (what: Optimisation | "") => (what ? <p className="text-sm text-pretty text-fg-3">{measuredLine(what, pack)}</p> : null)
  const makeLive = async () => {
    try {
      const got = await api.lora.updateAlias(row!.name, { status: "live", model: home })
      toast(`${row!.name} is live`)
      onSaved(got.alias as AliasRow | undefined)
      setEdited(null)
    } catch (x) {
      setFailed(errorText(x))
    }
  }
  const [params] = useSearchParams(), knows = data.aliases.some((a) => a.knowledge !== undefined), [chosen, setPart] = useState<PartId>(params.get("part") === "knowledge" ? "knowledge" : "basics"), part = chosen === "knowledge" && !knows ? "basics" : chosen
  const changed = isNew ? new Set<Section>() : changedSections(draft, saved, implied), expert = String(draft.defaults.expert_mode ?? "full"), list = modeRow(data.expert_modes, expert), readsAll = draft.defaults.expert_reads === "full" && expert !== "full" && !expert.startsWith("auto-"), adaptiveK = expertCount(draft.defaults.adaptive_k), [fewest, most] = countRange(adaptiveK)
  const context = contextOf(draft.defaults), missed = String(draft.defaults.missed_q2 ?? "off") as MissedQ2, prior = String(draft.defaults.expert_prior ?? "off") as Prior, runs = Math.min(Number(draft.defaults.layer_runs ?? data.layer_runs ?? 1), data.layer_runs ?? 1)
  const count = (n: number) => (n ? int(n) : undefined)
  // what the engine in use does not have of an alias of several models: it stays in the alias, and its control gives way to one line
  const here = data.model?.title, lacks = new Set(away ? [] : row?.lacks), noLoop = !away && !!row?.models && !data.loop
  const shut = away ? engineSettings(draft.defaults, draft.looped) : engineSettings(draft.defaults, noLoop && draft.looped, [...lacks].filter((k) => k !== "context"))
  const keptFor = (what: string) => `Not on ${here}: it runs the alias without ${what}, which ${what === "this size" ? "stays" : "stay"} in the alias for ${inWords((row?.models ?? []).filter((m) => m !== data.model?.id).map((m) => modelTitle(data, m))) || "the other models"}.`
  const others = (row?.models ?? []).filter((m) => m !== home).map((m) => modelTitle(data, m)), foreign = !!row && !away && !!data.model && home !== data.model.id
  // in the head and in the form: the saved one, or the one just picked
  const named = withDraft(data, draft), look = lookOf(looksOf(named), draft.name.trim())
  const parts = ([
    { value: "basics", label: "General", icon: <IconId /> },
    { value: "model", label: "Model", icon: <IconGridDots /> },
    ...(data.context_choices ? [{ value: "context", label: "Context", icon: <IconArrowsHorizontal />, state: !draft.defaults.context ? undefined : context.size === "infinity" ? "∞" : sizeName(context.size) }] : []),
    { value: "adapters", label: "Adapters", icon: <IconStack2 />, state: count(draft.adapters.length) },
    { value: "instructions", label: "Instructions", icon: <IconMessage2 /> },
    { value: "skills", label: "Skills", icon: <IconBook2 />, state: count(draft.skills.length) },
    ...(knows ? [{ value: "knowledge", label: "Knowledge", icon: <IconBooks />, state: count(draft.knowledge?.length ?? 0) }] : []),
    { value: "notes", label: "Notes", icon: <IconNote />, state: draft.notes ? undefined : "off" },
    ...(tools === null ? [] : [{ value: "tools", label: "Tools", icon: <IconTool />, state: count(changedCount(tools, toolsOf(tools, draft))) }]),
  ] as Part<PartId>[]).map((p) => ({ ...p, changed: changed.has(p.value) || (p.value === "knowledge" && !isNew && Object.keys(packs).length > 0), bad: errors.some((m) => sectionOf(m) === p.value) }))
  const elsewhere = parts.filter((p) => p.bad)
  const arena = data.arena?.map((a) => `card ${a.dev} ${a.total_mib} MiB`).join(", ")

  return (
    <Page mark={isNew ? undefined : <Avatar look={look} size={32} />} title={isNew ? "New alias" : row!.name} note={row ? heading(row.name) : toList} actions={<>
      {toTry}
      {isNew && canGenerate ? <Button onClick={() => setGenerate(true)}><IconSparkles />Auto generate</Button> : null}
      {row ? <>
        {away ? null : <Button onClick={() => void navigate(`/models/aliases/new?from=${encodeURIComponent(row.name)}`)}><IconCopyPlus />Duplicate</Button>}
        {/* it is deleted at its own model; the panel over the form turns it off here */}
        {foreign ? null : <Button variant="danger" onClick={() => setRemove(true)}><IconTrash />Delete alias</Button>}
      </> : null}
    </>}>
      <Columns side={<><TryIt key={row?.name ?? "new"} name={row?.name ?? ""} base={data.base}
        disabled={!row ? "Create the alias first, then try it here." : tryDisabled(row, away)} note={dirty ? "This talks to the saved alias. Save to try your changes." : undefined} />
        {row?.served && !away ? <PromptBlocks name={row.name} stamp={JSON.stringify(row)} skills={skills} /> : null}</>}>
        <form noValidate onSubmit={(e) => void save(e)} className="flex flex-col gap-4">
          {models}
          {row?.generated ? (
            <Panel title="Auto generated" actions={row.status === "testing" ? <Button size="sm" disabled={dirty} title={dirty ? "Save or discard your changes first" : undefined} onClick={() => void makeLive()}>Make live</Button> : undefined}>
              <p className="text-pretty text-fg-2 [overflow-wrap:anywhere]">{row.generated.why}</p>
              <p className="mt-1 text-sm text-fg-3 [overflow-wrap:anywhere]">Asked for: {row.generated.request}</p>
            </Panel>
          ) : null}
          <PartTabs<PartId> label="Parts of the alias" panel="alias-part" value={part} onChange={setPart} parts={parts} />
          <Swap id={part} order={parts.findIndex((p) => p.value === part)}><div id="alias-part" role="tabpanel" aria-labelledby={`alias-part-${part}`} className="flex flex-col gap-4">
          {part === "basics" ? <Panel title="General" note="How clients see it">
            <div className="grid gap-4 sm:grid-cols-2">
              {data.aliases.some((a) => a.avatar !== undefined) ? (
                <div className="flex items-center gap-4 sm:col-span-2">
                  <Avatar look={look} size={64} />
                  <div className="min-w-0">
                    <p className="text-sm font-medium text-fg-2">Avatar</p>
                    <p className="mb-2 text-sm text-pretty text-fg-3">Stands beside the name, here and in the chat.</p>
                    <Button size="sm" onClick={() => set({ avatar: anotherLook(named) })}><IconArrowsShuffle />Another one</Button>
                  </div>
                </div>
              ) : null}
              {isNew ? (
                <Field label="Model id" hint="What a client asks for. Letters, digits, - _ and ." className="sm:col-span-2">
                  {(c) => <Input {...c} autoFocus autoComplete="off" spellCheck={false} placeholder={`${familyStem(data.base)}my-mix`} className="font-mono" value={draft.name} onChange={(e) => set({ name: e.target.value })} />}
                </Field>
              ) : null}
              <Field label="Display name">{(c) => <Input {...c} value={draft.display} onChange={(e) => set({ display: e.target.value })} />}</Field>
              <Field label="Listed" hint={draft.status === "testing" ? "Served, but left out of the model list." : "Clients see it in the model list."}>
                {(c) => <Select {...c} className="w-full" value={draft.status} onChange={(v) => set({ status: v === "testing" ? "testing" : "live" })} options={[
                  { value: "live", title: "Live", about: "Clients see it in the model list." }, { value: "testing", title: "Testing", about: "Served to whoever knows its name, but not in the list." }]} />}
              </Field>
              <Field label="Purpose" className="sm:col-span-2">
                {(c) => <Textarea {...c} rows={1} className="field-sizing-content min-h-9 resize-none py-1.5" value={draft.purpose} onKeyDown={(e) => { if (e.key === "Enter") e.preventDefault() }} onChange={(e) => set({ purpose: e.target.value.replace(/\n/g, " ") })} />}
              </Field>
              <Field label="About" className="sm:col-span-2">{(c) => <Textarea {...c} rows={2} className="field-sizing-content min-h-16" value={draft.about} onChange={(e) => set({ about: e.target.value })} />}</Field>
            </div>
            <Messages {...messages} section="basics" />
          </Panel> : null}

          {part === "model" ? <Panel title="Model" note="How it thinks, and how fast">
            <div className="divide-y divide-line *:py-5 *:first:pt-0 *:last:pb-0">
              {away ? <Shut why={`Experts, 2-bit copies, loops and the context size depend on the engine. They can be changed, and compared with the full model, while ${away.title} is in use.`} rows={shut} />
                : shut.length ? <Shut why={keptFor("these settings")} rows={shut} /> : null}
              {data.expert_modes?.length && !lacks.has("expert_mode") ? (
                <div className="grid gap-3">
                  <Explained art={<ExpertsArt share={list ? list.kept / list.of : 1} auto={expert.startsWith("auto-") || readsAll} />}>
                    {expert.startsWith("auto-") ? "Your message is read with every expert. The ones it calls for then write the answer." : list && readsAll ? "Your message is read with every expert. Each word of the answer then picks among the lit ones only." : list ? "Each word picks its few experts among the lit ones only." : "Each word picks its few experts among all of them."} At max thinking it picks more, still among the same ones.
                  </Explained>
                  <ExpertMode modes={data.expert_modes} pack={pack} value={expert} onChange={(id) => {
                const { expert_mode: _, expert_reads: reads, ...rest } = draft.defaults
                set({ defaults: id === "full" ? rest : { ...rest, expert_mode: id, ...(reads && !id.startsWith("auto-") ? { expert_reads: reads } : {}) } })
              }} readsAll={readsAll} onReadsAll={(on) => {
                const { expert_reads: _, ...rest } = draft.defaults
                set({ defaults: on ? { ...rest, expert_reads: "full" } : rest })
              }} />
                  {measured(expert === "full" ? "" : expert === "code" && readsAll ? "list-code-reads-all" : modeFigure(expert))}
                </div>
              ) : null}
              {/* needs no list of experts, so it is there for a model that has none too */}
              {(data.modes || data.expert_modes?.length) && !lacks.has("adaptive_k") ? (
                <div className="grid gap-3">
                  <Explained art={<SpreadArt fewest={fewest} most={most} />}>
                    {!adaptiveK ? "Every word uses ten experts in each layer, however sure it is." : `A sure word stops at ${fewest === 1 ? "one expert" : `${fewest} experts`}. One that spreads over many goes up to ${most}${most > 10 ? " in the last layers" : ""}.`}
                  </Explained>
                  <AdaptiveK value={adaptiveK} pack={pack} onChange={(k) => {
                    const { adaptive_k: _, ...rest } = draft.defaults
                    set({ defaults: k ? { ...rest, adaptive_k: k } : rest })
                  }} />
                  {measured(!adaptiveK ? "" : typeof adaptiveK === "string" ? adaptiveK : "needed")}
                </div>
              ) : null}
              {data.expert_modes?.length && !lacks.has("missed_q2") ? (
                <div className="grid gap-3">
                  <Explained art={<MissedArt use={data.missed_q2 ? missed : "off"} />}>
                    The CPU computes the experts that no graphics card holds. From a thin 2-bit copy that is less work and slightly less exact. This only helps where the CPU holds the cards up, say a 5090 beside a slower CPU. On this machine writing was not found to be faster; only prompts of about 150 tokens were read in about 13% less time. They act when several chats write at once, at max thinking too, but not in JSON and forced tool calls. Beside Faster they have next to nothing to do while writing. The copies have two switches, for writing here and for reading a prompt below: only with both off does the alias use none.
                  </Explained>
                  <MissedExperts value={missed} pack={pack} there={!!data.missed_q2} onChange={(v) => {
                    const { missed_q2: _, ...rest } = draft.defaults
                    set({ defaults: v === "off" ? rest : { ...rest, missed_q2: v } })
                  }} />
                  {measured(missed === "off" ? "" : `copies-${missed}`)}
                </div>
              ) : null}
              {data.expert_modes?.length && !lacks.has("prompt_mode") ? (
                <div className="grid gap-3">
                  <Explained art={<MissedArt use={data.missed_q2 && draft.defaults.prompt_mode === "performance" ? "all" : "off"} />}>
                    The second switch of the 2-bit copies: they also serve while a short prompt is read. What is read less exactly stays in that conversation and moves every word after it.
                  </Explained>
                  <PromptMode performance={draft.defaults.prompt_mode === "performance"} pack={pack} there={!!data.missed_q2} onChange={(on) => {
                    const { prompt_mode: _, ...rest } = draft.defaults
                    set({ defaults: on ? { ...rest, prompt_mode: "performance" } : rest })
                  }} />
                  {measured(draft.defaults.prompt_mode === "performance" ? "copies-prompt" : "")}
                </div>
              ) : null}
              <ThinkingModes defaults={draft.defaults} base={data.base} away={!!away} switchable={!!data.thinking_switch} onChange={(defaults) => set({ defaults })} />
              <ThinkingTemplate value={namesOf(draft.defaults.thinking_template)} onChange={(names) => {
                const { thinking_template: _, ...rest } = draft.defaults, value = valueOf(names)
                set({ defaults: value ? { ...rest, thinking_template: value } : rest })
              }} />
              <ChatTemplate away={!!away} value={draft.defaults.chat_template as string | undefined} problem={row?.defaults?.chat_template === draft.defaults.chat_template ? row?.chat_template_problem : null} onChange={(id) => {
                const { chat_template: _, ...rest } = draft.defaults
                set({ defaults: id ? { ...rest, chat_template: id } : rest })
              }} />
              {data.thinking_switch ? (
                <div className="grid gap-3">
                  <Explained art={<SwitchArt on={draft.defaults.thinking_switch !== "off"} />}>
                    {draft.defaults.thinking_switch !== "off" ? "A chat that changes its thinking level, or turns thinking off or on, is told so at its last message. What was read before stays read." : "The level stands at the top of the prompt, so a change makes the engine read the whole chat again."}
                  </Explained>
                  <label className="flex items-start gap-3">
                    <Switch label="Change thinking without reading again" checked={draft.defaults.thinking_switch !== "off"} onCheckedChange={(on) => {
                      if (!on && autoOf(draft.defaults)) { setNoAuto(true); return }
                      const { thinking_switch: _, ...rest } = draft.defaults
                      set({ defaults: on ? rest : { ...rest, thinking_switch: "off" } })
                    }} />
                    <span>Change thinking without reading again<span className="block text-sm text-fg-3">Replies without thinking then have the server's tools in their prompt too. A request that allows no tools is still read again when its level changes.</span></span>
                  </label>
                </div>
              ) : null}
              {data.modes ? (
                <div className="grid gap-3">
                  <Explained art={<QualityArt performance={draft.defaults.quality_mode === "performance"} />}>
                    {draft.defaults.quality_mode === "performance" ? "Experts that weigh little in a word are left out, sooner where no graphics card holds them, so the reply waits less for the CPU. Beside Faster under Experts for each word it changes nothing: Faster leaves out more." : "Every picked expert is waited for, wherever it lies."}
                  </Explained>
                <Field label="Quality mode" hint="For requests that name none. What each mode does is on the Engine page." className="sm:col-span-2">
                  {(c) => (
                    <Select {...c} className="w-full" value={String(draft.defaults.quality_mode ?? "")} onChange={(mode) => {
                      const { quality_mode: _, ...rest } = draft.defaults
                      set({ defaults: mode ? { ...rest, quality_mode: mode } : rest })
                    }} options={[
                      { value: "", title: "As the engine is set", about: "Follows the Engine page, also when that changes." },
                      { value: "quality", title: "Quality", about: "Waits for every expert that a word picks." },
                      { value: "performance", title: "Performance", about: withShort("performance", pack, "Leaves out experts that weigh little, sooner those that no card holds. Max thinking, tool calls and JSON stay in full quality.") },
                    ]} />
                  )}
                </Field>
                  {measured(draft.defaults.quality_mode === "performance" ? "performance" : "")}
                </div>
              ) : null}
              {data.modes ? (
                <div className="grid gap-3">
                  <Explained art={<PriorArt swapped={{ off: 0, light: 1, medium: 2, strong: 4 }[prior]} />}>
                    {prior === "off" ? "A word's ten experts are the ones that weigh most. Those that no graphics card holds are computed by the CPU, and the reply waits for it." : "Where the CPU would compute an expert, one on a graphics card that weighs nearly as much answers instead. A word still hears ten."} Max thinking, tool calls, JSON and looped replies are written without it, and so are other chats while a looped one writes beside them. It goes with every other setting. Performance and Faster save partly the same work, though: in a simulation the two together were hardly faster than one, and what each changes in the reply can add up. On the cards that is not measured.
                  </Explained>
                  <ExpertPrior value={prior} pack={pack} onChange={(v) => {
                    const { expert_prior: _, ...rest } = draft.defaults
                    set({ defaults: v === "off" ? rest : { ...rest, expert_prior: v } })
                  }} />
                  {measured(prior === "off" ? "" : `prior-${prior}`)}
                </div>
              ) : null}
              {data.loop_guard ? <LoopGuard value={draft.defaults.loop_guard as LoopGuardMode | undefined} engine={data.loop_guard} onChange={(mode) => {
                const { loop_guard: _, ...rest } = draft.defaults
                set({ defaults: mode ? { ...rest, loop_guard: mode } : rest })
              }} /> : null}
              {away ? null : <Closeness name={row?.name ?? ""} defaults={draft.defaults} disabled={!row ? "Create the alias first, then test it here." : tryDisabled(row)} />}
              {data.layer_runs && !lacks.has("layer_runs") ? (
                <div className="grid gap-3">
                  <Explained art={<LoopArt on={runs > 1} />}>This model loops by itself: every word goes through a block of its middle layers {data.layer_runs} times, with the same weights. Fewer passes mean less work for each word, and answers further from the model as it was made.</Explained>
                  <LayerRuns value={runs} made={data.layer_runs} onChange={(n) => {
                    const { layer_runs: _, ...rest } = draft.defaults
                    set({ defaults: n === data.layer_runs ? rest : { ...rest, layer_runs: n } })
                  }} />
                  {measured(runs === data.layer_runs ? "" : runs === 1 ? "runs-1" : "runs-2")}
                  {measured("runs-shared")}
                </div>
              ) : null}
              {/* only for a model with a loop file; an alias that was saved with one can still turn it off */}
              {data.loop || (saved.looped && !away && !noLoop) ? <div className="grid gap-3">
                <Explained art={<LoopArt on={draft.status === "live" && !!draft.looped} />}>For harder questions: in the looped form a reply that thinks goes through the middle layers more than once for each word, which is slower. Of the speed settings above only the list of experts acts there: experts for each word, 2-bit copies, Performance and experts on the cards do nothing in a looped reply. When it loops and how often is set on the Engine page.</Explained>
              <div className="grid justify-items-start gap-1.5">
                <span>Also serve a looped form</span>
                {draft.status === "live" ? (
                  <Segmented label="Also serve a looped form" value={draft.looped ? String(draft.looped === true ? passes : draft.looped) : "off"}
                    // the setting's number, picked for an alias that was saved as `true`, stays `true`
                    onChange={(v) => set({ looped: v === "off" ? false : saved.looped === true && Number(v) === passes ? true : Number(v) })}
                    options={[{ value: "off", label: "Off" }, { value: "2", label: "2 passes" }, ...((data.loop?.most ?? 3) >= 3 ? [{ value: "3", label: "3 passes" }] : [])]} />
                ) : null}
                <span className="text-sm text-pretty text-fg-3 [overflow-wrap:anywhere]">{draft.status === "live" ? <>Adds <code className="font-mono">{draft.name.trim() || "name"}:looped</code> to the model list. A looped reply is slower with each pass. 3 passes also take more graphics memory from the experts, for the whole engine, from its next start. Quality: not measured.</> : "Only a live alias can have one."}</span>
              </div>
              {measured(draft.status === "live" ? "looped" : "")}
              </div> : null}
            </div>
            {Object.keys(row?.defaults ?? {}).some((k) => !MODEL_DEFAULTS.includes(k)) ? (
              <p className="num mt-3 text-sm text-fg-3">Sampling defaults: {Object.entries(row!.defaults!).filter(([k]) => !MODEL_DEFAULTS.includes(k)).map(([k, v]) => `${k.replace(/_/g, " ")} ${v}`).join(", ")}. A request's own values win.</p>
            ) : null}
            <Messages {...messages} section="model" />
          </Panel> : null}

          {part === "context" && data.context_choices ? <Panel title="Context size" note="How much of a conversation it reads at once">
            {lacks.has("context") ? <Shut why={keptFor("this size")} rows={engineSettings(draft.defaults, false, ["context"])} />
              : <ContextSize model={draft.name.trim()} value={context} can={data.context_choices} onChange={(c) => set({ defaults: withContext(draft.defaults, c) })} />}
            <Messages {...messages} section="context" />
          </Panel> : null}

          {part === "adapters" ? <Panel title="Adapters" note="Applied in this order">
            <div className="mb-4"><Explained art={<AdaptersArt key={draft.adapters.length} strengths={draft.adapters.filter((id) => !row?.kept?.adapters.includes(id)).map((id) => draft.weights[id] ?? defaults[id] ?? 1)} />}>Each adapter lies on the model like a thin layer: a style, a language or a skill it was trained for. A stronger one shows more.</Explained></div>
            <Stack draft={draft} adapters={adapters} kept={row?.kept?.adapters ?? []} on={away?.title ?? here} set={set} />
            {draft.status === "live" && !away ? <StillTesting ids={testingAmong(draft.adapters, adapters)} aliases={data.aliases} adapters={adapters} onChange={() => onSaved()} className="mt-3" /> : null}
            <Messages {...messages} section="adapters" />
            {data.r_cap && check?.packed ? <Meter className="mt-4 h-1" total={data.r_cap} label={`This stack needs rank ${int(check.packed[1])} of ${int(data.r_cap)}`} parts={[{ label: "This stack", value: Math.min(check.packed[1], data.r_cap), className: check.packed[1] > data.r_cap ? "bg-err" : "bg-ok" }]} /> : null}
            {data.r_cap ? <p className="num mt-2 text-sm text-fg-3">Rank limit {int(data.r_cap)}{check?.packed ? `, this stack needs ${int(check.packed[1])}` : ""}{arena ? `. Table space: ${arena}.` : "."}</p> : null}
          </Panel> : null}

          {part === "instructions" ? <Panel title="Instructions" note="Added to every request">
            <div className="mb-4"><Explained art={<InstructionsArt length={draft.instructions.trim().length} />}>The model reads this before every message. The engine keeps it ready, so it is not read anew each time.</Explained></div>
            <Textarea aria-label="Instructions" rows={5} className="field-sizing-content max-h-96 min-h-32" maxLength={MAX_INSTRUCTIONS} placeholder="Written as the owner of the alias: how it should behave." value={draft.instructions} onChange={(e) => set({ instructions: e.target.value })} />
            <p className={cn("num mt-1 text-right text-sm", draft.instructions.length >= MAX_INSTRUCTIONS ? "text-warn" : "text-fg-3")}>{int(draft.instructions.length)} / {int(MAX_INSTRUCTIONS)}</p>
            <Messages {...messages} section="instructions" />
          </Panel> : null}

          {part === "skills" ? <>
            <Panel><Explained art={<SkillsArt forced={draft.skills.map((x) => !!x.force)} />}>A skill stays closed until the model needs it, and costs one line until then. One that is always loaded is read with every request.</Explained></Panel>
            <SkillsSection draft={draft} skills={skills} set={set} setDraft={setEdited} saved={saved} onLibrary={onSaved} errors={errors} warnings={warnings} />
          </> : null}

          {part === "knowledge" ? <AliasKnowledge alias={row?.name ?? ""} noPacks={away ? `Its packs can be changed while ${away.title} is in use.` : undefined} look={draft.knowledge ?? []} setLook={(knowledge) => set({ knowledge })} edits={packs} setEdits={setPacks}>{!away && row?.kept?.packs?.length ? <div className="mt-3"><Shut why={keptFor("the packs")} rows={row.kept.packs.map((id) => ({ label: id, value: "On" }))} /></div> : null}<Messages {...messages} section="knowledge" /></AliasKnowledge> : null}

          {part === "notes" ? <Panel title="Notes" note="What it remembers between chats">
            <div className="mb-5"><Explained art={<NotesArt on={draft.notes} own={!!draft.note_space?.trim()} />}>{!draft.notes ? "It remembers nothing between chats." : draft.note_space?.trim() ? "It reads and writes notes of its own, which other aliases do not see." : "It reads and writes the notes that all aliases share."}</Explained></div>
            <div className="grid gap-4 sm:grid-cols-2">
              <label className="flex items-start gap-3">
                <Switch label="Uses the notes" checked={draft.notes} onCheckedChange={(notes) => set({ notes, ...(draft.tools ? { tools: toolsOf(tools, { ...draft, notes }) } : {}) })} />
                <span>Uses the notes<span className="block text-sm text-fg-3">{draft.notes ? "Follows your preferences, and reads and writes the saved notes." : "Knows neither your preferences nor the saved notes, and saves none."}</span></span>
              </label>
              {data.aliases.some((a) => a.note_space !== undefined) ? (
                <Field label="Notes of its own" hint={draft.note_space?.trim() ? "It sees only these notes, not the shared ones or the preferences kept there. Aliases with the same name share them." : "Empty: the shared notes. A name, such as trading, keeps its notes apart from every other alias."}>
                  {(p) => <Input {...p} className="font-mono" list="note-spaces" autoCapitalize="none" autoCorrect="off" spellCheck={false} maxLength={40} placeholder="Shared" disabled={!draft.notes} value={draft.note_space ?? ""} onChange={(e) => set({ note_space: e.target.value })} />}
                </Field>
              ) : null}
              <datalist id="note-spaces">{[...new Set(data.aliases.map((a) => a.note_space).filter(Boolean))].map((n) => <option key={n} value={n} />)}</datalist>
            </div>
            <Messages {...messages} section="notes" />
          </Panel> : null}

          {part === "tools" && tools !== null ? <>
            <Panel><Explained art={<ToolsArt of={tools?.length ?? 5} on={tools ? tools.filter((t) => isOn(t, toolsOf(tools, draft))).length : 0} />}>While it writes, the model can call a tool, and goes on with what comes back.</Explained></Panel>
            <ToolsSection tools={tools} own={toolsOf(tools, draft)} set={(own) => set(withTools(tools ?? [], own))} calls={draft.defaults.max_tool_calls as number | undefined}
              setCalls={(n) => { const { max_tool_calls: _, ...rest } = draft.defaults; set({ defaults: n === TOOL_CALLS ? rest : { ...rest, max_tool_calls: n } }) }}><Messages {...messages} section="tools" /></ToolsSection>
          </> : null}
          </div></Swap>

          {/* It follows the window only while there is something to save; then, on a phone, it keeps clear of the chat button. */}
          <div className={cn("flex flex-wrap items-center gap-x-3 gap-y-2 hud hud-solid px-4 py-2.5", dirty || isNew ? "sticky bottom-0 z-10 border-line-strong shadow-float max-md:pr-16" : "border-line")}>
            {busy ? <div className="w-full"><Progress value={null} label="Saving the alias" /></div> : null}
            <div className="min-w-0 flex-1 text-sm max-sm:basis-full">
              {done && !dirty && !failed ? <p key="saved" className="arrive flex items-center gap-2 text-ok"><Outcome ok />Saved.</p>
                : failed ? <p key="failed" role="alert" className="text-err [overflow-wrap:anywhere]">Not saved: {failed}</p>
                : unnamed ? <p className="text-fg-3">Give the alias a model id to create it.</p>
                : errors.length ? <p className="text-err">{errors.length === 1 ? "1 problem" : `${errors.length} problems`} to fix{elsewhere.length ? " in " : "."}{elsewhere.map((p, i) => <span key={p.value}>{i ? ", " : ""}<button type="button" className="underline underline-offset-3" onClick={() => setPart(p.value)}>{p.label}</button></span>)}{elsewhere.length ? "." : ""}</p>
                : <p className="text-fg-3">{!check ? "Checking…" : dirty || isNew ? (warnings.length ? "Ready to save, with warnings." : "Checked and ready to save.") : "No unsaved changes."}</p>}
              <Messages {...messages} section="other" />
            </div>
            {dirty && !isNew ? <Button variant="ghost" onClick={() => { setEdited(null); setPacks({}); setFailed("") }}>Discard changes</Button> : null}
            <Button type="submit" variant="primary" disabled={!canSave}>{busy ? "Saving…" : isNew ? "Create alias" : "Save alias"}</Button>
          </div>
        </form>
      </Columns>
      {generate ? <AutoDialog onClose={() => setGenerate(false)} onStarted={() => { leaving.current = true; onSaved(); void navigate("/models") }} /> : null}
      <Confirm open={noAuto} onOpenChange={setNoAuto} title="Turn Auto off too?" danger={false} action="Turn both off" description="Auto needs this switch: it tells the model its mode inside a running chat. The alias then thinks in its fixed mode."
        onConfirm={() => set({ defaults: { ...withSettings(draft.defaults, [], "", { by: "" }), thinking_switch: "off" } })} />
      {row ? <Confirm open={remove} onOpenChange={setRemove} title={`Delete ${row.name}?`} description={`${others.length ? `It is one alias for ${inWords([modelTitle(data, home), ...others])}, and is deleted for ${others.length > 1 ? "all of them" : "both"}. ` : ""}Requests that name it stop working until the client picks another model.`} action="Delete alias"
        onConfirm={async () => { await api.lora.deleteAlias(row.name, home); leaving.current = true; toast(`Deleted ${row.name}`); onSaved(); void navigate("/models", { replace: true }) }} /> : null}
      <Confirm open={blocker.state === "blocked"} onOpenChange={(o) => { if (!o) blocker.reset?.() }} title="Leave without saving?" description="Your changes to this alias will be lost." action="Discard changes"
        onConfirm={() => { leaving.current = true; blocker.proceed?.() }} />
    </Page>
  )
}

function Stack({ draft, adapters, kept, on, set }: { draft: Draft; adapters: Adapter[] | undefined; /** Those of the alias that the model `on` does not have: they stay in it, unused. */ kept: readonly string[]; on: string | undefined; set(patch: Partial<Draft>): void }) {
  const ids = draft.adapters, rest = (adapters ?? []).filter((a) => inUse(a) && !ids.includes(a.id))
  const move = (i: number, by: number) => { const next = [...ids]; [next[i], next[i + by]] = [next[i + by], next[i]]; set({ adapters: next }) }
  const weigh = (id: string, w: number) => set({ weights: { ...draft.weights, [id]: w } })
  return (
    <>
      {ids.length === 0 ? <p className="text-sm text-fg-3">No adapters: the alias answers like the base model, apart from instructions and skills.</p> : (
        <Rows as="ol" className="divide-y divide-line border-b border-line">
          {ids.map((id, i) => {
            const a = adapters?.find((x) => x.id === id), off = !a && kept.includes(id), usual = a?.strength ?? 1, w = draft.weights[id] ?? usual
            const facts = off ? `Not on ${on}. It stays in the alias, unused there.` : a ? [a.status === "testing" && a.kind === "lora" ? "testing" : "", a.rank ? `rank ${a.rank}` : "", targetsSummary(a.targets), tableBytes(a) ? bytes(tableBytes(a)) : "", a.revision ? shortRev(a.revision) : ""].filter(Boolean).join(", ") : adapters ? "Not in the library" : "Reading the library…"
            return (
              <li key={id} className="py-2.5 first:pt-0">
                <div className="flex items-start gap-2">
                  <span className="num w-5 shrink-0 text-fg-3">{i + 1}.</span>
                  <span className="min-w-0 flex-1"><span className={cn("font-medium [overflow-wrap:anywhere]", off && "text-fg-3")}>{id}</span><span className="num block text-sm text-fg-3" title={a?.targets}>{facts}</span></span>
                  <IconButton label={`Move ${id} up`} size="sm" disabled={i === 0} onClick={() => move(i, -1)}><IconArrowUp /></IconButton>
                  <IconButton label={`Move ${id} down`} size="sm" disabled={i === ids.length - 1} onClick={() => move(i, 1)}><IconArrowDown /></IconButton>
                  <IconButton label={`Remove ${id}`} size="sm" disabled={off} onClick={() => set({ adapters: ids.filter((x) => x !== id) })}><IconX /></IconButton>
                </div>
                {off ? null : a?.kind === "ucen" ? <p className="mt-1 pl-7 text-sm text-fg-3">No strength setting.</p> : <Strength id={id} value={w} usual={usual} onChange={(v) => weigh(id, v)} className="mt-1.5 pl-7" />}
              </li>
            )
          })}
        </Rows>
      )}
      <Select aria-label="Add an adapter" className="mt-3 w-full sm:w-auto sm:max-w-full sm:min-w-64" disabled={!rest.length} value=""
        placeholder={!adapters ? "Reading the adapter library…" : rest.length ? "Add an adapter…" : "No other adapter to add"}
        onChange={(id) => { const { [id]: _was, ...weights } = draft.weights; set({ adapters: [...ids, id], weights }) }}
        options={rest.map((a) => ({ value: a.id, title: a.id, about: [a.about, targetsSummary(a.targets) && `Changes ${targetsSummary(a.targets)}.`].filter(Boolean).join(" ") || undefined, group: a.status === "testing" ? "Testing" : "Live" })).sort((a, b) => a.group.localeCompare(b.group))} />
    </>
  )
}

function SkillsSection({ draft, saved, skills, set, setDraft, onLibrary, errors, warnings }: {
  draft: Draft; saved: Draft; skills: Skill[] | undefined; set(patch: Partial<Draft>): void; setDraft(f: (d: Draft | null) => Draft): void; onLibrary(): void; errors: string[]; warnings: string[]
}) {
  const [adding, setAdding] = useState(false)
  const attached = draft.skills, of = (id: string) => skills?.find((s) => s.id === id)
  const rest = (skills ?? []).filter((s) => !attached.some((x) => x.id === s.id))
  const forced = attached.filter((x) => x.force).reduce((n, x) => n + (of(x.id)?.skill_md_bytes ?? 0), 0)
  const tokens = attached.filter((x) => x.force).reduce((n, x) => n + (of(x.id)?.tokens ?? 0), 0)
  return (
    <Panel title="Skills" note="Read by the model when it needs them">
      {attached.length === 0 ? <p className="text-sm text-fg-3">No skills attached.</p> : (
        <Rows className="divide-y divide-line border-b border-line">
          {attached.map((x) => {
            const s = of(x.id), label = s?.name || x.id
            return (
              <li key={x.id} className="grid grid-cols-[minmax(0,1fr)_auto] items-center gap-x-4 gap-y-1 py-2 first:pt-0 sm:grid-cols-[minmax(0,1fr)_auto_auto]">
                <span className="min-w-0"><span className="font-medium [overflow-wrap:anywhere]">{label}</span><span className="num block text-sm text-fg-3">{s ? `SKILL.md ${s.tokens ? `${int(s.tokens)} tokens` : bytes(s.skill_md_bytes)}` : skills ? "Not in the library" : "Reading the library…"}</span></span>
                <label className="flex items-center gap-2 text-sm max-sm:order-last max-sm:col-span-2"><Switch label={`Always load ${label}`} checked={x.force} onCheckedChange={(force) => set({ skills: attached.map((y) => (y.id === x.id ? { ...y, force } : y)) })} />Always load</label>
                <IconButton label={`Detach ${label}`} size="sm" onClick={() => set({ skills: attached.filter((y) => y.id !== x.id) })}><IconX /></IconButton>
              </li>
            )
          })}
        </Rows>
      )}
      {forced ? <p className={cn("num mt-2 text-sm", forced > MAX_FORCED_BYTES ? "text-err" : "text-fg-3")}>Always in the prompt: {int(tokens)} tokens on every request ({bytes(forced)} of {bytes(MAX_FORCED_BYTES)} allowed).</p> : null}
      <div className="mt-3 flex flex-wrap gap-2">
        <Select aria-label="Attach a skill" className="min-w-0 max-sm:w-full sm:max-w-88 sm:min-w-64" disabled={!rest.length} value="" onChange={(id) => set({ skills: [...attached, { id, force: false }] })}
          placeholder={!skills ? "Reading the skill library…" : rest.length ? "Attach a skill…" : "No other skill in the library"}
          options={rest.map((s) => ({ value: s.id, title: s.name || s.id, about: s.description }))} />
        <Button variant="ghost" onClick={() => setAdding(true)}><IconPlus />Add from skills.sh</Button>
      </div>
      <Messages errors={errors} warnings={warnings} section="skills" />
      {/* Skills added from here are attached to this draft at once. */}
      <AddSkillSheet open={adding} onOpenChange={setAdding} onAdded={(ids) => {
        onLibrary()
        setDraft((d) => { const now = d ?? saved; return { ...now, skills: [...now.skills, ...ids.filter((id) => !now.skills.some((s) => s.id === id)).map((id) => ({ id, force: false }))] } })
      }} />
    </Panel>
  )
}
