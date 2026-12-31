/** All tools as plates: what each does, its two switches, who has it on, and its last run. */
import { useState } from "react"
import { Link, useNavigate } from "react-router"
import { IconDots, IconHistory, IconListDetails, IconPencil, IconPlus, IconTrash } from "@tabler/icons-react"
import { cn } from "cn"

import { api } from "@/api/client"
import { Button, IconButton } from "@/components/ui/button"
import { Switch } from "@/components/ui/fields"
import { NothingFound, type Find } from "@/components/ui/find"
import { Menu } from "@/components/ui/overlay"
import { Empty, Panel } from "@/components/ui/panel"
import { toast } from "@/components/ui/toast"
import { errorText } from "@/features/models/domain"
import { Clamp } from "@/features/models/bits"
import { KindBadge, LastRunLine } from "./bits"
import { DeleteTool } from "./DeleteTool"
import { EnvField } from "./Environment"
import { isByKnowledge, isOwn, WORKSPACE, switchBody, type LastRun, type Tool } from "./domain"
import { useRuns } from "./feed"
import { HistorySheet } from "./History"

export interface Put { (name: string, tool: Tool | null): void }
export const toolLink = (name: string): string => `/tools/${encodeURIComponent(name)}`

export const foundTools = (tools: Tool[], find: Find) => tools.filter((t) => find.hit([t.label, t.name, t.about, t.description, isOwn(t) ? "made here" : "built in", ...t.aliases]))

export function ToolList({ tools, find, put }: { tools: Tool[]; find: Find; put: Put }) {
  const { data: runs } = useRuns()
  const [busy, setBusy] = useState(""), [remove, setRemove] = useState<Tool | null>(null), [history, setHistory] = useState<Tool | null>(null)
  const found = foundTools(tools, find)
  const flip = async (t: Tool, to: Partial<Pick<Tool, "enabled" | "default">>, undo = false) => {
    setBusy(t.name)
    try {
      const { tool } = (await api.tools.save(t.name, switchBody(t, to))) as { tool: Tool }
      put(t.name, tool)
      const what = to.enabled !== undefined ? (to.enabled ? "is switched on" : "is switched off for every alias") : to.default ? "is on by default for aliases" : "is off by default for aliases"
      if (!undo) toast(`${t.label || t.name} ${what}`, { action: { label: "Undo", run: () => void flip(tool, to.enabled !== undefined ? { enabled: t.enabled } : { default: t.default }, true) } })
    } catch (e) {
      const now = (e as { status?: number; data?: { tool?: Tool | null } }).status === 409 ? (e as { data?: { tool?: Tool | null } }).data?.tool : undefined
      if (now !== undefined) put(t.name, now)
      toast(now === undefined ? `Not changed: ${errorText(e)}` : `${t.label || t.name} was changed somewhere else in the meantime. Look at it and try again.`, { tone: "err" })
    } finally {
      setBusy("")
    }
  }
  const pick = async (t: Tool, env: string[]) => {
    setBusy(t.name)
    try { put(t.name, ((await api.tools.save(t.name, { env })) as { tool: Tool }).tool) } catch (e) { toast(`Not changed: ${errorText(e)}`, { tone: "err" }) }
    setBusy("")
  }
  const groups = [{ title: "Made here", rows: found.filter(isOwn) }, { title: "Built in", rows: found.filter((t) => !isOwn(t)) }]
  if (find.on && !found.length) return <Panel><NothingFound find={find} what="tool">Names, what they do and the aliases that have them are searched.</NothingFound></Panel>
  return (
    <div className="flex flex-col gap-6">
      {groups.map((g) => (g.rows.length || !find.on) ? (
        <section key={g.title} aria-label={g.title}>
          <h2 className="mb-2 text-sm font-medium text-fg-2">{g.title} <span className="num font-normal text-fg-3">{g.rows.length}</span></h2>
          {g.rows.length ? (
            <ul className="grid gap-4 md:grid-cols-[repeat(auto-fill,minmax(21rem,1fr))]">
              {g.rows.map((t) => (
                <li key={t.name} className="flex min-w-0">
                  <Card t={t} last={t.last ?? runs?.find((r) => r.name === t.name)} busy={busy === t.name} flip={(to) => void flip(t, to)} pick={(env) => void pick(t, env)} remove={() => setRemove(t)} history={() => setHistory(t)} />
                </li>
              ))}
            </ul>
          ) : <Panel><Empty title="No tools of your own yet" className="py-6" action={<Link to="/tools/new" className="inline-flex h-9 items-center gap-1.5 rounded-md border border-line-strong bg-surface px-3.5 font-medium hover:bg-hover"><IconPlus className="size-4" />New tool</Link>}>Write one in Python, try it, then switch it on for the aliases that should have it.</Empty></Panel>}
        </section>
      ) : null)}
      {remove ? <DeleteTool tool={remove} put={put} onClose={() => setRemove(null)} /> : null}
      {history ? <HistorySheet name={history.name} tool={history} put={put} onClose={() => setHistory(null)} /> : null}
    </div>
  )
}

function Card({ t, last, busy, flip, pick, remove, history }: { t: Tool; last?: LastRun | null; busy: boolean; pick(env: string[]): void; flip(to: Partial<Pick<Tool, "enabled" | "default">>): void; remove(): void; history(): void }) {
  const navigate = useNavigate(), own = isOwn(t), name = t.label || t.name, about = t.about || t.description
  const runs = { label: "Show its runs", icon: <IconListDetails />, onSelect: () => void navigate(`/tools/runs?name=${encodeURIComponent(t.name)}`) }
  return (
    <Panel className="w-full" bodyClassName="flex flex-col gap-2 pt-3" signal={t.rev}>
      <div>
        <div className="flex items-start gap-2">
          {own ? <Link to={toolLink(t.name)} className="min-w-0 rounded-sm text-lg/6 font-semibold underline-offset-3 [overflow-wrap:anywhere] hover:underline">{name}</Link>
            : <h3 className="min-w-0 text-lg/6 font-semibold [overflow-wrap:anywhere]">{name}</h3>}
          <span className="ml-auto flex shrink-0 items-center gap-1.5">
            <KindBadge kind={t.kind} />
            <Menu trigger={<IconButton label={`Actions for ${name}`} size="sm"><IconDots /></IconButton>} items={own
              ? [{ label: "Edit", icon: <IconPencil />, onSelect: () => void navigate(toolLink(t.name)) }, runs, { label: "Earlier versions", icon: <IconHistory />, onSelect: history }, null, { label: "Delete tool", icon: <IconTrash />, danger: true, onSelect: remove }] : [runs]} />
          </span>
        </div>
        <p className="font-mono text-xs text-fg-3 [overflow-wrap:anywhere]">{t.name}</p>
      </div>
      {about ? <Clamp>{about}</Clamp> : null}
      {t.leaves ? <p className="text-sm text-pretty text-warn">Sends text to a server outside your network.</p> : null}
      {t.available ? null : <p className="text-sm text-pretty text-warn">Not available: {t.why ?? "the server does not say why"}</p>}
      {t.name === WORKSPACE && t.env ? <EnvField className="mt-1" value={t.env} disabled={busy} onChange={pick} /> : null}
      <div className="mt-auto flex flex-col gap-2 pt-2">
        {isByKnowledge(t) ? <p className="text-sm text-pretty text-fg-2">Choose the sources under Knowledge in the <Link to="/models" className="rounded-sm underline underline-offset-3 hover:text-fg">alias</Link>.</p> : <>
        <label className="flex items-center justify-between gap-3">{t.enabled ? "Switched on" : "Switched off for every alias"}<Switch label={`${name}: switched on`} checked={t.enabled} disabled={busy} onCheckedChange={(enabled) => flip({ enabled })} /></label>
        <label className={cn("flex items-center justify-between gap-3", !t.enabled && "text-fg-3")}>On by default for aliases<Switch label={`${name}: on by default for aliases`} checked={t.default} disabled={busy || !t.enabled} onCheckedChange={(on) => flip({ default: on })} /></label>
        </>}
      </div>
      <div className="border-t border-line pt-2 text-sm text-fg-3">
        <Users names={t.aliases} part={isByKnowledge(t) ? "?part=knowledge" : ""} />
        <p className="num mt-1"><LastRunLine last={last} none={own ? "Not run yet" : "No run lately"} /></p>
      </div>
    </Panel>
  )
}

/** Three names, and the others on demand: a tool that is on by default is in every alias. */
function Users({ names, part }: { names: string[]; part: string }) {
  const [all, setAll] = useState(false), shown = all ? names : names.slice(0, 3)
  if (!names.length) return <p className="flex min-h-7 items-center">On for no alias</p>
  return (
    <p className="flex flex-wrap items-center gap-1"><span className="mr-1">On for</span>
      {shown.map((a) => <Link key={a} to={`/models/aliases/${encodeURIComponent(a)}${part}`} className="inline-flex min-h-7 items-center rounded-sm bg-raised px-2 text-fg-2 [overflow-wrap:anywhere] hover:text-fg">{a}</Link>)}
      {names.length > 3 ? <Button size="sm" variant="ghost" aria-expanded={all} onClick={() => setAll(!all)}>{all ? "Fewer" : `${names.length - 3} more`}</Button> : null}
    </p>
  )
}
