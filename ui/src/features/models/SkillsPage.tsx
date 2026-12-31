/** The skills, a view of the Tools page: the library, and the Skill studio for one of them. */
import { useState } from "react"
import { useLocation, useNavigate, useParams } from "react-router"
import { IconPencil, IconPlus } from "@tabler/icons-react"

import { api } from "@/api/client"
import { Page } from "@/app/page"
import { Button } from "@/components/ui/button"
import { ErrorNote } from "@/components/ui/panel"
import { EnvironmentButton } from "@/features/tools/Environment"
import { usePoll } from "@/lib/usePoll"
import { errorText, type AliasesData, type SkillsData } from "./domain"
import { SkillsView } from "./Skills"
import { SkillStudio } from "./SkillStudio"
import { Waiting } from "./Waiting"

export default function SkillsPage() {
  const { id } = useParams(), navigate = useNavigate(), location = useLocation(), [adding, setAdding] = useState(false)
  const skills = usePoll("models-skills", async () => (await api.skills.list()) as unknown as SkillsData, { intervalMs: 10_000 }), { data } = skills
  const aliases = usePoll("models-aliases", async () => (await api.lora.aliases()) as unknown as AliasesData, { intervalMs: 10_000 })
  const refresh = () => { skills.refresh(); aliases.refresh() }

  if (id) {
    if (!data) return <Page title={id === "new" ? "New skill" : id}><Waiting feed={skills} /></Page>
    return <SkillStudio key={(location.state as { kept?: boolean } | null)?.kept ? "new" : id} id={id} data={data} aliases={aliases.data} onChange={refresh} />
  }
  return (
    <Page title="Skills" note="Instructions an alias can load, with scripts if you like" counts={{ "/skills": data?.skills.length }} actions={<>
      <EnvironmentButton />
      <Button disabled={!data} aria-label="Add from skills.sh" onClick={() => setAdding(true)}><IconPlus /><span>Add<span className="max-sm:hidden"> from skills.sh</span></span></Button>
      <Button variant="primary" disabled={!data} onClick={() => void navigate("/skills/new")}><IconPencil />New skill</Button>
    </>}>
      {skills.stale ? <div className="mb-3"><ErrorNote action={<Button size="sm" onClick={skills.refresh}>Try now</Button>}>Cannot reach the engine, so this is the last reading. {errorText(skills.error)}</ErrorNote></div> : null}
      {data ? <SkillsView skills={data.skills} onChange={refresh} adding={adding} setAdding={setAdding} /> : <Waiting feed={skills} />}
    </Page>
  )
}
