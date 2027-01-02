/** Which of the server's own tools an alias has: a switch each, what the default is, and what this alias has otherwise. */
import type { ReactNode } from "react"
import { Link } from "react-router"
import { cn } from "cn"

import { Badge } from "@/components/ui/badge"
import { Button } from "@/components/ui/button"
import { Field, Switch } from "@/components/ui/fields"
import { ListSearch, NothingFound, useFind } from "@/components/ui/find"
import { Panel, Skeleton } from "@/components/ui/panel"
import { Select } from "@/components/ui/select"
import { isChanged, isOn, withTool, type AliasTools, type Tool } from "@/features/tools/domain"
import { TOOL_CALLS } from "./domain"

/** The server's switch for the notes is the alias's own "Uses the notes": whichever is turned, both say the same. */
const NOTES = "notes"
export function toolsOf(tools: Tool[] | null | undefined, d: { tools?: AliasTools; notes: boolean }): AliasTools {
  const t = tools?.find((x) => x.name === NOTES), own = d.tools ?? {}
  return t ? withTool(own, t, d.notes) : own
}
export const withTools = (tools: Tool[], own: AliasTools): { tools: AliasTools; notes?: boolean } => {
  const t = tools.find((x) => x.name === NOTES)
  return { tools: own, ...(t ? { notes: own[NOTES] ?? t.default } : {}) }
}

const nameOf = (t: Tool) => t.label || t.name
/** "Python off, Price history on": for an alias that cannot be edited. "" when all is as by default. The notes have a line of their own there. */
export const changedTools = (tools: Tool[] | null | undefined, own: AliasTools = {}): string => (tools ?? []).filter((t) => t.name !== NOTES && isChanged(t, own)).map((t) => `${nameOf(t)} ${own[t.name] ? "on" : "off"}`).join(", ")

/** How many tools it has other than by default. */
export const changedCount = (tools: Tool[] | null | undefined, own: AliasTools = {}): number => (tools ?? []).filter((t) => isChanged(t, own)).length

/** Why no switch of the alias can turn it on; "" when one can. */
const blocked = (t: Tool): string => (!t.available ? `Not available: ${t.why ?? "the server does not say why"}`
  : !t.enabled ? "Switched off for every alias on the Tools page" : "")

const CALLS = [4, 8, TOOL_CALLS, 32, 64, 128, 256]

export function ToolsSection({ tools, own, set, calls = TOOL_CALLS, setCalls, children }: { /** How many calls one reply may make. */ calls?: number; setCalls(calls: number): void; tools: Tool[] | undefined; own: AliasTools; set(own: AliasTools): void; children?: ReactNode }) {
  const find = useFind("alias tools", false), many = (tools?.length ?? 0) > 10, shown = many ? (tools ?? []).filter((t) => find.hit([nameOf(t), t.name, t.about, t.description])) : tools ?? []
  const changed = (tools ?? []).filter((t) => isChanged(t, own))
  return (
    <Panel title="Tools" note="What the server runs for it while it writes">
      {many ? <ListSearch find={find} label="Search tools" shown={shown.length} of={tools!.length} className="mb-3" /> : null}
      {!tools ? <div aria-busy="true" className="grid gap-2">{[0, 1, 2, 3, 4, 5, 6, 7].map((i) => <Skeleton key={i} className="h-13" />)}</div> : !shown.length ? <NothingFound find={find} what="tool" /> : (
        <ul className="divide-y divide-line border-b border-line">
          {shown.map((t) => {
            const why = blocked(t), differs = isChanged(t, own), name = nameOf(t)
            return (
              <li key={t.name} className="flex flex-wrap items-center gap-x-4 gap-y-1 py-2.5 first:pt-0">
                <label className="flex min-w-0 flex-1 basis-60 items-start gap-3">
                  <Switch label={name} className="mt-0.5" checked={!why && isOn(t, own)} disabled={!!why} onCheckedChange={(on) => set(withTool(own, t, on))} />
                  <span className="min-w-0">
                    <span className={cn("[overflow-wrap:anywhere]", why && "text-fg-3")}>{name}</span>
                    <span className="block text-sm text-pretty text-fg-3">{t.about || t.description}</span>
                    {why ? <span className="block text-sm text-pretty text-warn">{why}</span> : t.leaves ? <span className="block text-sm text-pretty text-warn">Sends text to a server outside your network</span> : null}
                  </span>
                </label>
                {/* as high with the button as without it */}
                <span className="flex min-h-7.5 items-center gap-2 text-sm text-fg-3 max-sm:pl-12">
                  {differs ? <><Badge>Changed here</Badge><Button size="sm" variant="ghost" aria-label={`${name}: back to default, ${t.default ? "on" : "off"}`} onClick={() => set(withTool(own, t, t.default))}>Back to default ({t.default ? "on" : "off"})</Button></> : `Default: ${t.default ? "on" : "off"}`}
                </span>
              </li>
            )
          })}
        </ul>
      )}
      <div className="mt-4 max-w-sm">
        <Field label="Most tool calls in one reply" hint="Then it has to answer. The count starts again after each tool the client runs. In the web chat only another number than the default counts, and each chat can set its own.">
          {(c) => <Select {...c} className="w-full" value={String(calls)} onChange={(n) => setCalls(Number(n))} options={[...new Set([...CALLS, calls])].sort((a, b) => a - b).map((n) => ({ value: String(n), title: n === TOOL_CALLS ? `${n} (default)` : String(n) }))} />}
        </Field>
      </div>
      {children}
      <div className="mt-3 flex min-h-7.5 flex-wrap items-center gap-x-4 gap-y-2"><p className="min-w-0 flex-1 basis-60 text-sm text-fg-3">The defaults, and tools of your own, are on the <Link to="/tools" className="rounded-sm underline underline-offset-3 hover:text-fg">Tools page</Link>.</p>{changed.length ? <Button size="sm" onClick={() => set(changed.reduce((all, t) => withTool(all, t, t.default), own))}>All back to default</Button> : null}</div>
    </Panel>
  )
}
