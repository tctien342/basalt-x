/** The last calls of the tools, newest first: who called with what, how long it took and what came out. */
import { useSearchParams } from "react-router"
import { IconChevronRight } from "@tabler/icons-react"

import { Rows } from "@/components/motion"
import { Button } from "@/components/ui/button"
import { ListSearch, NothingFound, useFind } from "@/components/ui/find"
import { Select } from "@/components/ui/select"
import { Empty, ErrorNote, Panel, Skeleton } from "@/components/ui/panel"
import { errorText } from "@/features/models/domain"
import { ago } from "@/lib/format"
import { useNow } from "@/lib/useNow"
import { Ended, Text, took } from "./bits"
import { argsText, argText, runKeys, type Run, type Tool } from "./domain"
import { useRuns } from "./feed"

export function RunsView({ tools }: { tools: Tool[] | undefined }) {
  const [params, setParams] = useSearchParams(), of = params.get("name") ?? "", feed = useRuns(of)
  const label = (name: string) => tools?.find((t) => t.name === name)?.label || name, keys = runKeys(feed.data ?? [])
  const find = useFind("runs"), rows = (feed.data ?? []).map((r, i) => ({ r, key: keys[i] })).filter(({ r }) => find.hit([r.name, label(r.name), r.alias, argsText(r.args), r.error, r.result]))
  return (
    <Panel title="Last runs" note="Newest first, at most 50" actions={
      <Select aria-label="Which tool" className="max-w-56" value={of} onChange={(name) => setParams(name ? { name } : {}, { replace: true })} options={[
        { value: "", title: "All tools" }, ...(of && !tools?.some((t) => t.name === of) ? [{ value: of, title: of, about: "Not among the tools now." }] : []),
        ...(tools ?? []).map((t) => ({ value: t.name, title: t.label || t.name, about: t.about || t.description }))]} />}>
      {feed.data?.length ? <ListSearch find={find} label="Search runs" shown={rows.length} of={feed.data.length} className="mb-3" /> : null}
      {feed.error ? <div className="mb-3"><ErrorNote action={<Button size="sm" onClick={feed.refresh}>Try again</Button>}>{feed.data ? "Cannot reach the engine, so this is the last reading." : "The runs did not load:"} {errorText(feed.error)}</ErrorNote></div> : null}
      {!feed.data ? feed.error ? null : <div className="grid gap-2">{[0, 1, 2, 3].map((i) => <Skeleton key={i} className="h-12" />)}</div>
        : !feed.data.length ? <Empty title="No runs in the list">{of ? `${label(of)} has not been called lately.` : "A call appears here when a model uses a tool while it writes."}</Empty>
        : !rows.length ? <NothingFound find={find} what="run">Tools, aliases, parameters and what came out are searched.</NothingFound>
        : <Rows className="divide-y divide-line" label="Runs, newest first">{rows.map(({ r, key }) => <li key={key}><Row r={r} label={label(r.name)} /></li>)}</Rows>}
    </Panel>
  )
}

function Row({ r, label }: { r: Run; label: string }) {
  const args = argsText(r.args), now = useNow()
  return (
    <details className="group">
      <summary className="flex min-h-12 list-none items-start gap-2 rounded-sm py-2 -outline-offset-2 hover:bg-hover [&::-webkit-details-marker]:hidden">
        <IconChevronRight aria-hidden="true" className="mt-0.5 size-4 shrink-0 text-fg-3 transition-transform group-open:rotate-90" />
        <span className="grid min-w-0 flex-1 gap-x-4 gap-y-0.5 md:grid-cols-[minmax(0,13rem)_minmax(0,1fr)_auto]">
          <span className="min-w-0"><span className="block font-medium [overflow-wrap:anywhere]">{label}</span><span className="block text-sm text-fg-3 [overflow-wrap:anywhere]">{r.alias ?? "no alias"}</span></span>
          <span className="min-w-0"><span className="block truncate font-mono text-sm text-fg-2">{args || "no parameters"}</span>{r.error ? <span className="block truncate text-sm text-err">{r.error}</span> : null}</span>
          <span className="num flex items-baseline gap-x-3 text-sm text-fg-3 md:flex-col md:items-end"><Ended ok={r.ok} /><span>{took(r.ms)}, {ago(r.at, now)}</span></span>
        </span>
      </summary>
      <div className="group-open:unfold"><div className="flex min-h-0 flex-col gap-3 pt-2 pb-3 pl-6">
        {Object.keys(r.args).length ? <Text label="Parameters">{Object.entries(r.args).map(([k, v]) => `${k}: ${argText(v)}`).join("\n")}</Text> : null}
        {r.error ? <Text label="Error" tone="err">{r.error}</Text> : null}
        {r.result ? <Text label="Start of the result">{r.result}</Text> : r.error ? null : <p className="text-sm text-fg-3">It gave nothing back.</p>}
      </div></div>
    </details>
  )
}
