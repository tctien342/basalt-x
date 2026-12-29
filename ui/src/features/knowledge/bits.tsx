import { useEffect, useRef, useState } from "react"
import { Link } from "react-router"
import { cn } from "cn"

import { api } from "@/api/client"
import { Status } from "@/components/ui/badge"
import { useIndexing } from "@/app/engine"
import { toast } from "@/components/ui/toast"
import { errorText } from "@/features/models/domain"
import { int } from "@/lib/format"
import { useNow } from "@/lib/useNow"
import { usePoll } from "@/lib/usePoll"
import type { AliasRow } from "@/features/models/domain"
import { canLookUp, makingOf, type Making } from "./lookUp"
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
  const { text, tone, live } = stateText(source, useNow(10))
  return <Status tone={tone} live={live} className={className}>{text}</Status>
}

/** The vectors of a source under way. Its figures move with the engine's frames; when a source is done or another has its turn, the sources are asked for once more. */
export function useMaking(source: Source, refresh?: () => void): Making | null {
  const now = useIndexing(), turn = now?.source ?? "", was = useRef(turn), again = useRef(refresh)
  useEffect(() => { again.current = refresh })
  useEffect(() => { if (was.current !== turn && (was.current === source.id || turn === source.id)) again.current?.(); was.current = turn }, [turn, source.id])
  return makingOf(source.index, source.id, now)
}

/** How far the reading or the indexing of a source is, as a line on the edge of what is about it: it takes no room, so nothing moves when it comes or goes. */
export function EdgeBar({ source: s, making, className }: { source: Source; making: Making | null; className?: string }) {
  const read = s.state === "checking" && s.progress?.total ? s.progress : null, share = read ? read.done / read.total : making?.share ?? 0
  return (
    <span aria-hidden="true" className={cn("pointer-events-none absolute inset-x-0 h-0.5 overflow-hidden transition-opacity duration-500", read || making ? "opacity-100" : "opacity-0", className)}>
      <i className={cn("block h-full origin-left transition-transform duration-1000 ease-linear", read ? "bg-read" : making?.live ? "bg-fg-2" : "bg-fg-3")} style={{ transform: `scaleX(${Math.round(share * 1000) / 1000})` }} />
    </span>
  )
}

/** Runs one change, says when it failed and reads again. Returns whether it worked. */
export function useDo(refresh: () => void) {
  const [busy, setBusy] = useState(false)
  const run = async (what: string, go: () => Promise<unknown>, done?: string): Promise<boolean> => {
    let ok = true
    setBusy(true)
    // no `finally`: the compiler cannot take one, and `run` has to stay the same or the rows draw their buttons anew with every reading
    try {
      await go()
      if (done) toast(done)
    } catch (e) {
      ok = false
      toast(`Could not ${what}: ${errorText(e)}`, { tone: "err" })
    }
    setBusy(false)
    refresh()
    return ok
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
