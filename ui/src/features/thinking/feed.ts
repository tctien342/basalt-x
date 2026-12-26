/** The templates, shared by the Thinking studio, the alias form and whoever else names one. */
import { useState } from "react"

import { api } from "@/api/client"
import { isMissing } from "@/features/models/domain"
import { usePoll } from "@/lib/usePoll"
import type { Row, ThinkData } from "./domain"

/** `put`: what a change answered, shown until the next reading has it too; null: the template is gone. `missing`: a server without templates. */
export function useTemplates() {
  const feed = usePoll("thinking-templates", async () => (await api.thinking.list()) as ThinkData, { intervalMs: 10_000 })
  const [just, setJust] = useState<{ of?: ThinkData; rows: Record<string, Row | null> }>({ rows: {} }), rows = just.of === feed.data ? just.rows : {}
  const put = (name: string, row: Row | null) => {
    setJust((j) => ({ of: feed.data, rows: { ...(j.of === feed.data ? j.rows : {}), [name]: row } }))
    feed.refresh()
  }
  const missing = isMissing(feed.error) || feed.data?.supported === false
  const known = feed.data?.templates ?? [], added = Object.values(rows).filter((t): t is Row => !!t && !known.some((x) => x.name === t.name))
  return { ...feed, put, missing, data: missing || !feed.data ? undefined : { ...feed.data, templates: [...known.flatMap((t) => (Object.hasOwn(rows, t.name) ? rows[t.name] ?? [] : [t])), ...added] } }
}
export type Put = ReturnType<typeof useTemplates>["put"]
export const templateLink = (name: string): string => `/thinking/${encodeURIComponent(name)}`
