import { useState } from "react"

import { api } from "@/api/client"
import { Status } from "@/components/ui/badge"
import { toast } from "@/components/ui/toast"
import { errorText } from "@/features/models/domain"
import { int } from "@/lib/format"
import { usePoll } from "@/lib/usePoll"
import { stateText, type Overview, type Source, type SourceDetail } from "./domain"

const busy = (s: Source) => s.state !== "idle" || !!s.writing
let reading = false         // several readers of one feed: the cadence follows its last answer

export function useOverview() {
  return usePoll("knowledge", async () => {
    const got = (await api.knowledge.overview()) as Overview
    reading = got.sources.some(busy)
    return got
  }, { intervalMs: () => (reading ? 1500 : 10_000) })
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
