import { useRef, useState, type ReactNode } from "react"
import { useNavigate, useParams, useSearchParams } from "react-router"
import { IconPlus } from "@tabler/icons-react"

import { api } from "@/api/client"
import { Page } from "@/app/page"
import { Button } from "@/components/ui/button"
import { ErrorNote } from "@/components/ui/panel"
import { NewTraining, TrainingList, TrainingRoute } from "@/features/train"
import { useTools } from "@/features/tools/feed"
import { usePoll, type UsePollResult } from "@/lib/usePoll"
import { AdaptersView } from "./Adapters"
import { AliasEditor } from "./AliasEditor"
import { AliasList } from "./AliasList"
import { AutoDialog, AutoStrip } from "./AutoAlias"
import { errorText, isMissing, isRunning, type AdaptersData, type AliasesData, type AutoJob, type SkillsData } from "./domain"
import { Waiting } from "./Waiting"

export default function ModelsPage() {
  const { section, name } = useParams(), [params] = useSearchParams(), navigate = useNavigate()
  const view = section === "adapters" || section === "training" ? section : "aliases"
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

  if (section === "training" && name) return <TrainingRoute name={name} />
  if (section === "aliases" && name) {
    if (!aliases.data) return <Page title={name === "new" ? "New alias" : name}><Waiting feed={aliases} /></Page>
    return <AliasEditor key={`${name} ${params.get("model") ?? ""}`} name={name} data={aliases.data} adapters={adapters.data?.adapters} skills={skills.data?.skills} tools={catalog} onSaved={refresh} canGenerate={auto.data !== undefined} />
  }

  const feed: UsePollResult<unknown> = view === "adapters" ? adapters : aliases
  const action = view === "aliases" ? <Button variant="primary" disabled={!aliases.data} onClick={() => void navigate("/models/aliases/new")}><IconPlus />New alias</Button>
    : view === "adapters" ? <Button variant="primary" disabled={!adapters.data} onClick={() => setAdding(true)}><IconPlus />Add adapter</Button>
    : <NewTraining />
  let body: ReactNode = view === "training" ? <TrainingList /> : <Waiting feed={feed} />
  if (view === "aliases" && aliases.data) body = <div className="flex flex-col gap-3">
    {auto.data ? <AutoStrip key={auto.data.id} job={auto.data} aliases={aliases.data} adapters={adapters.data?.adapters} onChange={refresh} onRetry={setRetry} /> : null}
    <AliasList data={aliases.data} onChange={refresh} />
  </div>
  if (view === "adapters" && adapters.data) body = <AdaptersView data={adapters.data} aliases={aliases.data} onChange={refresh} adding={adding} setAdding={setAdding} />

  return (
    <Page title="Models" note="What clients can call, and what each one is made of" actions={action} counts={{ "/models": aliases.data?.aliases.length, "/models/adapters": adapters.data?.adapters.length }}>
      {view !== "training" && feed.stale ? <div className="mb-3"><ErrorNote action={<Button size="sm" onClick={feed.refresh}>Try now</Button>}>Cannot reach the engine, so this is the last reading. {errorText(feed.error)}</ErrorNote></div> : null}
      {body}
      {retry !== null ? <AutoDialog first={retry} onClose={() => setRetry(null)} onStarted={() => { setRetry(null); auto.refresh() }} /> : null}
    </Page>
  )
}
