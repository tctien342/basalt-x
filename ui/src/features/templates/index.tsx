/** The Chat templates view of Prompting: the Jinja templates that make the model's prompt out of a conversation, to read, write, check, try and give to aliases. */
import { useState } from "react"
import { Link, useNavigate, useParams, useSearchParams } from "react-router"
import { IconArrowLeft, IconPlus, IconTemplate } from "@tabler/icons-react"

import { OrTheList } from "@/app/last"
import { OwnHead, Page } from "@/app/page"
import { Button } from "@/components/ui/button"
import { Empty, ErrorNote, Panel, Skeleton } from "@/components/ui/panel"
import { errorText } from "@/features/models/domain"
import { useMediaQuery } from "@/lib/useMediaQuery"
import { NewTemplate, type Start } from "./actions"
import { link, ORIGINAL } from "./domain"
import { draftOf } from "./drafts"
import { useTemplates } from "./feed"
import { Library } from "./Library"
import { Studio } from "./Studio"

const back = <Link to="/templates" className="inline-flex items-center gap-1 rounded-sm text-fg-2 underline-offset-3 hover:text-fg hover:underline"><IconArrowLeft className="size-4" />All templates</Link>
export default function TemplatesPage() {
  const { id } = useParams(), navigate = useNavigate(), feed = useTemplates(), { data, put } = feed, [params, setParams] = useSearchParams()
  const wide = useMediaQuery("(min-width: 64rem)"), roomy = useMediaQuery("(min-width: 100rem)"), [chosen, setChosen] = useState<boolean | null>(null), [start, setStart] = useState<Start | null>(null)
  // with nothing chosen the list always stands there, beside the original
  const open = !id || (chosen ?? roomy), begin = start ?? (params.has("new") ? {} : null), closeNew = () => { setStart(null); if (params.has("new")) setParams((p) => { p.delete("new"); return p }, { replace: true }) }
  const make = <Button variant="primary" disabled={!data} onClick={() => setStart({})}><IconPlus />New template</Button>
  const waiting = feed.missing ? <Panel><Empty icon={<IconTemplate />} title="This server has no templates to edit">A newer server is needed for this page.</Empty></Panel>
    : feed.error && !data ? <ErrorNote action={<Button size="sm" onClick={feed.refresh}>Try again</Button>}>The templates did not load: {errorText(feed.error)}</ErrorNote> : <div aria-busy="true" className="grid gap-4 lg:grid-cols-[18rem_minmax(0,1fr)]"><Skeleton className="h-96" /><Skeleton className="h-96 max-lg:hidden" /></div>
  const dialog = data && begin ? <NewTemplate start={begin} data={data} put={put} onClose={closeNew} made={(row) => { closeNew(); void navigate(link(row.id)) }} /> : null
  if (!data) return <Page title="Chat templates">{waiting}</Page>
  if (data.supported === false) return <Page title="Chat templates"><Panel><Empty icon={<IconTemplate />} title="This model has no template to edit">Its prompt is written by the server itself, not by a Jinja template. {data.templates.length ? "Your templates for other models are kept." : ""}</Empty></Panel></Page>
  const shown = id ?? ORIGINAL, known = shown === ORIGINAL || data.templates.some((t) => t.id === shown) || !!draftOf(shown)
  const head = { note: "How a conversation becomes the text that the model reads", actions: make, counts: { "/templates": data.templates.length } }
  const library = <Library data={data} open={wide ? shown : id} put={put} begin={setStart} leave={() => void navigate("/templates", { replace: true })} />
  if (!wide && !id) return <Page title="Chat templates" {...head}>{library}{dialog}</Page>
  const studio = known ? <Studio key={shown} id={shown} data={data} put={put} begin={setStart} back={back} list={wide && id ? { open, toggle: () => setChosen(!open) } : null} />
    : <Page title={shown} note={back}><Panel><Empty title="There is no template with this name" action={back}><OrTheList />It may have been deleted.</Empty></Panel></Page>
  const stale = feed.stale ? <ErrorNote action={<Button size="sm" onClick={feed.refresh}>Try now</Button>}>Cannot reach the engine, so this is the last reading. {errorText(feed.error)}</ErrorNote> : null
  if (!wide) return <>{stale ? <div className="px-4 pt-4">{stale}</div> : null}{studio}{dialog}</>
  return (
    <Page title="Chat templates" fill {...head} className="flex flex-col gap-3">
      {stale}
      <div className="flex min-h-0 flex-1 gap-4">
        {open ? <div className="min-h-0 w-72 shrink-0">{library}</div> : null}
        <div className="-mx-4 -mt-4 -mb-4 min-h-0 min-w-0 flex-1"><OwnHead>{studio}</OwnHead></div>
      </div>
      {dialog}
    </Page>
  )
}
