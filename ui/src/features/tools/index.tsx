/** The server's own tools: all of them with their switches, the ones made here with their editor, and what was run. */
import { useState } from "react"
import { useNavigate, useParams } from "react-router"
import { IconPlus, IconTool } from "@tabler/icons-react"

import { Page } from "@/app/page"
import { Swap } from "@/components/motion"
import { Button } from "@/components/ui/button"
import { SearchInput } from "@/components/ui/fields"
import { Empty, ErrorNote, Panel, Skeleton } from "@/components/ui/panel"
import { Segmented } from "@/components/ui/segmented"
import { errorText, isMissing } from "@/features/models/domain"
import { ALL, isOwn, OWN_MAX } from "./domain"
import { useTools } from "./feed"
import { EnvironmentButton } from "./Environment"
import { ToolList } from "./List"
import { RunsView } from "./Runs"
import { SharedView } from "./State"
import { ToolEditor } from "./ToolEditor"

export default function ToolsPage() {
  const { name } = useParams(), navigate = useNavigate(), feed = useTools(), [query, setQuery] = useState("")
  const data = feed.data?.available === false ? undefined : feed.data, view = name === "runs" || name === ALL ? name : "tools"
  const missing = isMissing(feed.error) || feed.data?.available === false
  const waiting = missing ? <Panel><Empty icon={<IconTool />} title="This server has no tools to manage">A newer server is needed for this page.</Empty></Panel>
    : feed.error && !feed.data ? <ErrorNote action={<Button size="sm" onClick={feed.refresh}>Try again</Button>}>The tools did not load: {errorText(feed.error)}</ErrorNote> : null
  if (name && view === "tools") {
    if (data) return <ToolEditor key={name} name={name} data={data} put={feed.put} />
    return <Page title={name === "new" ? "New tool" : name}>{waiting ?? <div aria-busy="true" className="grid gap-4 lg:grid-cols-[minmax(0,1fr)_22rem] xl:grid-cols-[minmax(0,1fr)_28rem]"><Skeleton className="h-144" /><Skeleton className="h-64" /></div>}</Page>
  }
  const full = (data?.tools.filter(isOwn).length ?? 0) >= OWN_MAX
  return (
    <Page title="Tools" note="What the server runs for a model while it writes" actions={<><EnvironmentButton /><Button variant="primary" disabled={!data || full} title={full ? `There are ${OWN_MAX} already, the most there can be` : undefined} onClick={() => void navigate("/tools/new")}><IconPlus />New tool</Button></>}>
      <div className="mb-4 flex flex-wrap items-center gap-3">
        <Segmented label="Tools view" value={view} onChange={(v) => void navigate(v === "tools" ? "/tools" : `/tools/${v}`)} options={[{ value: "tools", label: "Tools", count: data?.tools.length }, { value: "runs", label: "Runs" }, { value: ALL, label: "Shared state" }]} />
        {view === "tools" ? <SearchInput label="Search tools" className="min-w-48 flex-1 sm:max-w-80" value={query} onChange={(e) => setQuery(e.target.value)} /> : null}
      </div>
      {feed.stale ? <div className="mb-3"><ErrorNote action={<Button size="sm" onClick={feed.refresh}>Try now</Button>}>Cannot reach the engine, so this is the last reading. {errorText(feed.error)}</ErrorNote></div> : null}
      {waiting ?? (
        <Swap id={view} order={["tools", "runs", ALL].indexOf(view)}>
          {view === "runs" ? <RunsView tools={data?.tools} /> : view === ALL ? <SharedView data={data} /> : data ? <ToolList tools={data.tools} query={query} put={feed.put} />
            : <div aria-busy="true" className="grid gap-4 pt-7 md:grid-cols-[repeat(auto-fill,minmax(21rem,1fr))]">{[0, 1, 2, 3, 4, 5].map((i) => <Skeleton key={i} className="h-60" />)}</div>}
        </Swap>
      )}
    </Page>
  )
}
