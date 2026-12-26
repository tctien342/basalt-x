import { useState } from "react"
import { Link } from "react-router"

import { api } from "@/api/client"
import { Status } from "@/components/ui/badge"
import { toast } from "@/components/ui/toast"
import { errorText } from "@/features/models/domain"
import { int } from "@/lib/format"
import { usePoll } from "@/lib/usePoll"
import type { AliasRow } from "@/features/models/domain"
import { canLookUp } from "./lookUp"
import { stateText, type Overview, type Source, type SourceDetail } from "./domain"

const busy = (s: Source) => s.state !== "idle" || !!s.writing || s.index?.state === "building"
let reading = false         // several readers of one feed: the cadence follows its last answer

export function useOverview() {
  return usePoll("knowledge", async () => {
    const got = (await api.knowledge.overview()) as Overview
    reading = got.sources.some(busy)
    return got
  }, { intervalMs: () => (reading ? 1500 : 10_000) })
}

/** Whether this server can look things up in its sources; told by the aliases too, as there may be no source yet. */
export function useLookUp(): boolean {
  const { data } = useOverview()
  const names = usePoll("models-aliases", async () => (await api.lora.aliases()) as unknown as { aliases: AliasRow[] }, { intervalMs: 10_000 })
  return !!data?.sources.some(canLookUp) || !!names.data?.aliases.some((a) => a.knowledge !== undefined)
}

export function useSource(id: string) {
  const [quick, setQuick] = useState(false)
  return usePoll(`knowledge-${id}`, async () => {
    const got = (await api.knowledge.source(id)) as SourceDetail
    setQuick(busy(got))
    return got
  }, { intervalMs: quick ? 1500 : 10_000 })
}

export function SourceState({ source, className }: { source: Source; className?: string }) {
  const { text, tone, live } = stateText(source)
  return <Status tone={tone} live={live} className={className}>{text}</Status>
}

/** Runs one change, says when it failed and reads again. Returns whether it worked. */
export function useDo(refresh: () => void) {
  const [busy, setBusy] = useState(false)
  const run = async (what: string, go: () => Promise<unknown>, done?: string): Promise<boolean> => {
    setBusy(true)
    try {
      await go()
      if (done) toast(done)
      return true
    } catch (e) {
      toast(`Could not ${what}: ${errorText(e)}`, { tone: "err" })
      return false
    } finally {
      setBusy(false)
      refresh()
    }
  }
  return { run, busy }
}

/** Names of aliases, each leading to its Knowledge tab. */
export const Aliases = ({ names }: { names: string[] }) => names.map((a, i) => <span key={a}>{i ? ", " : ""}<Link to={`/models/aliases/${encodeURIComponent(a)}?part=knowledge`} className="rounded-sm underline underline-offset-3 [overflow-wrap:anywhere]">{a}</Link></span>)

/** A reason of the server as a sentence. */
export const sentence = (text: string): string => `${text[0].toUpperCase()}${text.slice(1).replace(/[.\s]+$/, "")}.`

/** The words that wake a pack: it finds a fact by the name of what the fact is about. */
export function Names({ names }: { names?: string[] }) {
  if (!names?.length) return null
  return (
    <details className="mt-2 text-sm">
      <summary className="cursor-pointer text-fg-3 hover:text-fg">Names that wake it ({int(names.length)})</summary>
      <p className="mt-1.5 text-fg-2 [overflow-wrap:anywhere]">{names.join(", ")}</p>
    </details>
  )
}
