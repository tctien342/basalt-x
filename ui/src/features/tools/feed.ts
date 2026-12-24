/** The catalog, shared by the Tools page and the alias form. */
import { useState } from "react"

import { api } from "@/api/client"
import { usePoll } from "@/lib/usePoll"
import type { AliasesData } from "@/features/models/domain"
import type { AliasTools, Run, Tool, ToolsData } from "./domain"

/** `put`: what a change answered, shown until the next reading has it too; null: the tool is gone. */
export function useTools() {
  const feed = usePoll("tools", async () => (await api.tools.list()) as ToolsData, { intervalMs: 10_000 })
  const [just, setJust] = useState<{ of?: ToolsData; rows: Record<string, Tool | null> }>({ rows: {} }), rows = just.of === feed.data ? just.rows : {}
  const put = (name: string, tool: Tool | null) => {
    setJust((j) => ({ of: feed.data, rows: { ...(j.of === feed.data ? j.rows : {}), [name]: tool } }))
    feed.refresh()
  }
  const known = feed.data?.tools ?? [], added = Object.values(rows).filter((t): t is Tool => !!t && !known.some((x) => x.name === t.name))
  return { ...feed, put, data: feed.data && { ...feed.data, tools: [...added, ...known.flatMap((t) => (Object.hasOwn(rows, t.name) ? rows[t.name] ?? [] : [t]))] } }
}

/** The aliases, by the feed of the Models page. `put`: what an alias has since a switch was turned, until the next reading. */
export function useAliases() {
  const feed = usePoll("models-aliases", async () => (await api.lora.aliases()) as unknown as AliasesData, { intervalMs: 10_000 })
  const [just, setJust] = useState<{ of?: AliasesData; tools: Record<string, AliasTools> }>({ tools: {} }), tools = just.of === feed.data ? just.tools : {}
  const put = (name: string, now: AliasTools = {}) => { setJust((j) => ({ of: feed.data, tools: { ...(j.of === feed.data ? j.tools : {}), [name]: now } })); feed.refresh() }
  return { ...feed, put, data: feed.data && { ...feed.data, aliases: feed.data.aliases.map((a) => (tools[a.name] ? { ...a, tools: tools[a.name] } : a)) } }
}

/** Whoever reads one feed reads it with the same options: two that differ in `active` start each other for ever. */
export const useRuns = (name = "") => usePoll(`tools-runs ${name}`, async () => ((await api.tools.runs({ name, limit: 50 })) as { runs: Run[] }).runs, { intervalMs: 5000 })
