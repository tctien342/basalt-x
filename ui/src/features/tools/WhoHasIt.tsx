/** Which aliases have a tool of one's own, with a switch for each: the step after making one. */
import { useEffect, useRef, useState } from "react"
import { Link } from "react-router"

import { api } from "@/api/client"
import { Switch } from "@/components/ui/fields"
import { ErrorNote, Panel, Skeleton } from "@/components/ui/panel"
import { toast } from "@/components/ui/toast"
import { errorText } from "@/features/models/domain"
import { isOn, switchBody, withTool, type Tool } from "./domain"
import { useAliases } from "./feed"
import type { Put } from "./List"

export function WhoHasIt({ tool, put, fresh }: { tool: Tool; put: Put; /** It was made just now. */ fresh: boolean }) {
  const feed = useAliases(), [busy, setBusy] = useState(""), name = tool.label || tool.name
  const box = useRef<HTMLDivElement>(null)
  useEffect(() => { if (fresh) { box.current!.focus({ preventScroll: true }); box.current!.scrollIntoView({ block: "center" }) } }, [fresh])
  const blocked = !tool.available ? `It cannot run now: ${tool.why ?? "the server does not say why"}` : !tool.enabled ? "It is switched off for every alias on the Tools page." : ""
  const change = async (of: string, act: () => Promise<unknown>) => {
    setBusy(of)
    try { await act() } catch (e) { toast(`Not changed: ${errorText(e)}`, { tone: "err" }) } finally { setBusy("") }
  }
  const everywhere = (on: boolean) => change("*", async () => { put(tool.name, ((await api.tools.save(tool.name, switchBody(tool, { default: on }))) as { tool: Tool }).tool); feed.refresh() })
  return (
    <div ref={box} tabIndex={-1} className="outline-none"><Panel title={fresh ? "Saved. Who should have it?" : "Who has it"} signal={fresh ? tool.name : undefined} light="var(--ok)">
      {blocked ? <p className="mb-3 text-sm text-pretty text-warn">{blocked}</p> : null}
      {feed.error && !feed.data ? <ErrorNote>The aliases did not load: {errorText(feed.error)}</ErrorNote> : !feed.data ? <div aria-busy="true" className="grid gap-2"><Skeleton className="h-10" /><Skeleton className="h-10" /><Skeleton className="h-10" /></div> : (
        <ul className="divide-y divide-line">
          <li><label className="flex min-h-11 items-center gap-3 py-1.5"><Switch label={`${name}: every alias, unless it says otherwise`} checked={tool.default} disabled={!!busy || !!blocked} onCheckedChange={(on) => void everywhere(on)} /><span>Every alias, unless it says otherwise</span></label></li>
          {feed.data.aliases.map((a) => (
            <li key={a.name}>
              <label className="flex min-h-11 items-center gap-3 py-1.5">
                <Switch label={`${name} for ${a.name}`} checked={isOn(tool, a.tools ?? {})} disabled={!!busy || !!blocked || !!a.protected}
                  onCheckedChange={(on) => void change(a.name, async () => { const { alias } = await api.lora.updateAlias(a.name, { tools: withTool(a.tools ?? {}, tool, on) }); feed.put(a.name, alias?.tools as typeof a.tools); put(tool.name, { ...tool, aliases: on ? [...tool.aliases, a.name] : tool.aliases.filter((n) => n !== a.name) }) })} />
                <span className="min-w-0"><span className="[overflow-wrap:anywhere]">{a.name}</span>{a.protected ? <span className="ml-2 text-sm text-fg-3">goes by the line above</span> : a.display ? <span className="ml-2 text-sm text-fg-3">{a.display}</span> : null}</span>
              </label>
            </li>
          ))}
        </ul>
      )}
      {fresh ? <p className="mt-3 text-sm text-pretty text-fg-3">Its next request can use the tool. Or set it later, on an <Link to="/models" className="rounded-sm underline underline-offset-3 hover:text-fg">alias</Link>.</p> : null}
    </Panel></div>
  )
}
