/** The Thinking view of Prompting: templates that lead the thinking of a reply, to write, to try and to give to aliases. */
import { useNavigate, useParams } from "react-router"
import { IconBulb, IconPlus } from "@tabler/icons-react"

import { Page } from "@/app/page"
import { Button } from "@/components/ui/button"
import { Empty, ErrorNote, Panel, Skeleton } from "@/components/ui/panel"
import { errorText } from "@/features/models/domain"
import { Editor } from "./Editor"
import { useTemplates } from "./feed"
import { Library } from "./Library"

export default function ThinkingPage() {
  const { name } = useParams(), navigate = useNavigate(), feed = useTemplates(), { data } = feed
  if (name && data) return <Editor key={name} name={name} data={data} put={feed.put} />
  const waiting = feed.missing ? <Panel><Empty icon={<IconBulb />} title="This server has no thinking templates">A newer server is needed for this page.</Empty></Panel>
    : feed.error && !data ? <ErrorNote action={<Button size="sm" onClick={feed.refresh}>Try again</Button>}>The templates did not load: {errorText(feed.error)}</ErrorNote> : null
  return (
    <Page title="Thinking" note="Lead how a model thinks before it answers" counts={{ "/thinking": data?.templates.length }} actions={<Button variant="primary" disabled={!data} onClick={() => void navigate("/thinking/new")}><IconPlus />New template</Button>}>
      {feed.stale ? <div className="mb-3"><ErrorNote action={<Button size="sm" onClick={feed.refresh}>Try now</Button>}>Cannot reach the engine, so this is the last reading. {errorText(feed.error)}</ErrorNote></div> : null}
      {waiting ?? (data ? <Library data={data} put={feed.put} /> : <div aria-busy="true" className="grid gap-4 md:grid-cols-[repeat(auto-fill,minmax(21rem,1fr))]">{[0, 1, 2].map((i) => <Skeleton key={i} className="h-64" />)}</div>)}
    </Page>
  )
}
