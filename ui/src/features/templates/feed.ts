/** What the server has: the templates every 10 s, and what does not change while a page is open (words, samples, docs). */
import { useState } from "react"

import { api } from "@/api/client"
import { isMissing } from "@/features/models/domain"
import { usePoll } from "@/lib/usePoll"
import type { Row, Sample, TemplatesData, Words } from "./domain"

/** `put`: what a change answered, shown until the next reading has it too; null: the template is gone. `missing`: a server without templates of one's own. */
export function useTemplates() {
  const feed = usePoll("chat-templates", async () => (await api.chatTemplates.list()) as TemplatesData, { intervalMs: 10_000 })
  const [just, setJust] = useState<{ of?: TemplatesData; rows: Record<string, Row | null> }>({ rows: {} }), rows = just.of === feed.data ? just.rows : {}
  const put = (id: string, row: Row | null) => {
    setJust((j) => ({ of: feed.data, rows: { ...(j.of === feed.data ? j.rows : {}), [id]: row } }))
    feed.refresh()
  }
  const known = feed.data?.templates ?? [], added = Object.values(rows).filter((t): t is Row => !!t && !known.some((x) => x.id === t.id)), missing = isMissing(feed.error)
  return { ...feed, put, missing, data: missing || !feed.data ? undefined : { ...feed.data, templates: [...added, ...known.flatMap((t) => (Object.hasOwn(rows, t.id) ? rows[t.id] ?? [] : [t]))] } }
}
export type Put = ReturnType<typeof useTemplates>["put"]

const ONCE = { intervalMs: 3_600_000 }
export const useWords = () => usePoll("chat-template-words", async () => (await api.chatTemplates.words()) as Words, ONCE)
export const useSamples = () => usePoll("chat-template-samples", async () => (await api.chatTemplates.samples()) as Sample[], ONCE)
export const useDocs = () => usePoll("chat-template-docs", async () => ((await api.chatTemplates.docs()) as { markdown: string }).markdown, ONCE)
