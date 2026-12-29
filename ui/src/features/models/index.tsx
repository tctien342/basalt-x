import { useRef, useState, type ReactNode } from "react"
import { useLocation, useNavigate, useParams } from "react-router"
import { IconPencil, IconPlus, IconStack2 } from "@tabler/icons-react"

import { api } from "@/api/client"
import { EnvironmentButton } from "@/features/tools/Environment"
import { Page } from "@/app/page"
import { Swap } from "@/components/motion"
import { Button } from "@/components/ui/button"
import { Empty, ErrorNote, Panel, Skeleton } from "@/components/ui/panel"
import { Segmented } from "@/components/ui/segmented"
import { AddSource, KnowledgeList, SourcePage } from "@/features/knowledge"
import { NewTraining, TrainingList, TrainingRoute } from "@/features/train"
import { useTools } from "@/features/tools/feed"
import { usePoll, type UsePollResult } from "@/lib/usePoll"
import { AdaptersView } from "./Adapters"
import { AliasEditor } from "./AliasEditor"
import { AliasList } from "./AliasList"
import { AutoDialog, AutoStrip } from "./AutoAlias"
import { errorText, isMissing, isRunning, type AdaptersData, type AliasesData, type AutoJob, type SkillsData } from "./domain"
import { SkillsView } from "./Skills"
import { SkillStudio } from "./SkillStudio"

type View = "aliases" | "adapters" | "knowledge" | "skills" | "training"

const VIEWS: View[] = ["aliases", "adapters", "knowledge", "skills", "training"]

export default function ModelsPage() {
  const { section, name } = useParams(), navigate = useNavigate(), location = useLocation()
  const view: View = section === "adapters" || section === "knowledge" || section === "skills" || section === "training" ? section : "aliases"
  const running = useRef(false), [adding, setAdding] = useState(false), [retry, setRetry] = useState<string | null>(null)
  const aliases = usePoll("models-aliases", async () => (await api.lora.aliases()) as unknown as AliasesData, { intervalMs: 10_000 })
  const adapters = usePoll("models-adapters", async () => {
    const got = (await api.lora.list()) as unknown as AdaptersData
    running.current = isRunning(got.operation) || !!got.describing?.length
    return got
  }, { intervalMs: () => (running.current ? 1000 : 5000) })
  // The job runs on the server: an older one answers 404 and there is nothing to show.
  const generating = useRef(false)
  const auto = usePoll("models-auto", async () => {
    const got = ((await api.lora.auto()) as { job: AutoJob | null }).job
    if (generating.current && got?.state !== "running") aliases.refresh()
    generating.current = got?.state === "running"
    return got
  }, { intervalMs: () => (generating.current ? 1500 : 10_000) })
  const skills = usePoll("models-skills", async () => (await api.skills.list()) as unknown as SkillsData, { intervalMs: 10_000 })
  // undefined while it is read, null on a server without them
  const tools = useTools(), catalog = isMissing(tools.error) ? null : tools.data && (tools.data.available ? tools.data.tools : null)
  // of the functions, not the feeds: they stay the same, so a reading of one feed does not hand every row a new callback
  const { refresh: readTools } = tools, { refresh: readAliases } = aliases, { refresh: readAdapters } = adapters, { refresh: readSkills } = skills, { refresh: readAuto } = auto
  const refresh = () => { readTools(); readAliases(); readAdapters(); readSkills(); readAuto() }

  if (section === "knowledge" && name) return <SourcePage key={name} id={name} />
  if (section === "training" && name) return <TrainingRoute name={name} />
  if (section === "skills" && name) {
    if (!skills.data) return <Page title={name === "new" ? "New skill" : name}><Waiting feed={skills} /></Page>
    return <SkillStudio key={(location.state as { kept?: boolean } | null)?.kept ? "new" : name} id={name} data={skills.data} aliases={aliases.data} onChange={refresh} />
  }
  if (section === "aliases" && name) {
    if (!aliases.data) return <Page title={name === "new" ? "New alias" : name}><Waiting feed={aliases} /></Page>
    return <AliasEditor key={name} name={name} data={aliases.data} adapters={adapters.data?.adapters} skills={skills.data?.skills} tools={catalog} onSaved={refresh} canGenerate={auto.data !== undefined} />
  }

  const feed: UsePollResult<unknown> = view === "adapters" ? adapters : view === "skills" ? skills : aliases
  const action = view === "aliases" ? <Button variant="primary" disabled={!aliases.data} onClick={() => void navigate("/models/aliases/new")}><IconPlus />New alias</Button>
    : view === "adapters" ? <Button variant="primary" disabled={!adapters.data} onClick={() => setAdding(true)}><IconPlus />Add adapter</Button>
    : view === "skills" ? <><EnvironmentButton /><Button disabled={!skills.data} onClick={() => setAdding(true)}><IconPlus />Add from skills.sh</Button><Button variant="primary" disabled={!skills.data} onClick={() => void navigate("/models/skills/new")}><IconPencil />New skill</Button></>
    : view === "knowledge" ? <AddSource /> : <NewTraining />
  const own = view === "training" || view === "knowledge"             // these read their own feeds
  let body: ReactNode = view === "training" ? <TrainingList /> : view === "knowledge" ? <KnowledgeList /> : <Waiting feed={feed} />
  if (view === "aliases" && aliases.data) body = <div className="flex flex-col gap-3">
    {auto.data ? <AutoStrip key={auto.data.id} job={auto.data} aliases={aliases.data} adapters={adapters.data?.adapters} onChange={refresh} onRetry={setRetry} /> : null}
    <AliasList data={aliases.data} />
  </div>
  if (view === "adapters" && adapters.data) body = <AdaptersView data={adapters.data} aliases={aliases.data} onChange={refresh} adding={adding} setAdding={setAdding} />
  if (view === "skills" && skills.data) body = <SkillsView skills={skills.data.skills} onChange={refresh} adding={adding} setAdding={setAdding} />

  return (
    <Page title="Models" note="What clients can call, and what each one is made of" actions={action}>
      <Segmented label="Models view" value={view} className="mb-4" onChange={(v) => { setAdding(false); void navigate(v === "aliases" ? "/models" : `/models/${v}`) }} options={[
        { value: "aliases", label: "Aliases", count: aliases.data?.aliases.length },
        { value: "adapters", label: "Adapters", count: adapters.data?.adapters.length },
        { value: "knowledge", label: "Knowledge" },
        { value: "skills", label: "Skills", count: skills.data?.skills.length },
        { value: "training", label: "Training" },
      ]} />
      {!own && feed.stale ? <div className="mb-3"><ErrorNote action={<Button size="sm" onClick={feed.refresh}>Try now</Button>}>Cannot reach the engine, so this is the last reading. {errorText(feed.error)}</ErrorNote></div> : null}
      <Swap id={view} order={VIEWS.indexOf(view)}>{body}</Swap>
      {retry !== null ? <AutoDialog first={retry} onClose={() => setRetry(null)} onStarted={() => { setRetry(null); auto.refresh() }} /> : null}
    </Page>
  )
}

/** Before the first reading: loading, no library on this model, or why it failed. */
function Waiting({ feed }: { feed: UsePollResult<unknown> }) {
  if (isMissing(feed.error)) return <Panel><Empty icon={<IconStack2 />} title="This model has no library">Its entry in the server configuration names no alias, adapter or skill library.</Empty></Panel>
  if (feed.error) return <ErrorNote action={<Button size="sm" onClick={feed.refresh}>Try again</Button>}>Could not load: {errorText(feed.error)}</ErrorNote>
  return (
    <div className="grid gap-4" aria-busy="true">
      <p className="text-sm text-fg-3">Reading the library. A busy engine can take half a minute to answer.</p>
      <Skeleton className="h-9 max-w-96" /><Skeleton className="h-96" />
    </div>
  )
}
