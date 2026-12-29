/** The versions of an own tool, what each one had different from now, and the way back to it. */
import { useEffect, useState } from "react"
import { IconChevronRight } from "@tabler/icons-react"

import { api } from "@/api/client"
import { Badge } from "@/components/ui/badge"
import { Button } from "@/components/ui/button"
import { Confirm, Sheet } from "@/components/ui/overlay"
import { ErrorNote, Skeleton } from "@/components/ui/panel"
import { toast } from "@/components/ui/toast"
import { errorText } from "@/features/models/domain"
import { ago } from "@/lib/format"
import { useNow } from "@/lib/useNow"
import { Differences } from "./bits"
import { draftOf, type Tool, type Version } from "./domain"
import type { Put } from "./List"

const REPLACES = "What you changed and did not save is lost."
/** `tool`: as it is now, undefined for a deleted one. `unsaved`: the editor has text that a restore would replace. */
export function Versions({ name, tool, put, unsaved = false, onRestored }: { name: string; tool?: Tool; put: Put; unsaved?: boolean; onRestored?(tool: Tool): void }) {
  const [got, setGot] = useState<{ versions?: Version[]; error?: string }>({}), [busy, setBusy] = useState(false), [failed, setFailed] = useState(""), [asking, setAsking] = useState<Version | null>(null), when = useNow()
  useEffect(() => {
    let gone = false
    api.tools.history(name).then((r) => { if (!gone) setGot(r as { versions: Version[] }) }, (e) => { if (!gone) setGot({ error: errorText(e) }) })
    return () => { gone = true }
  }, [name, tool?.rev])
  const restore = async (v: Version) => {
    setBusy(true); setFailed("")
    try {
      const { tool: now } = (await api.tools.restore(name, v.rev)) as { tool: Tool }
      put(name, now); onRestored?.(now)
      toast(`${now.label || name} is version ${v.rev} again`)
    } catch (e) { setFailed(errorText(e)) } finally { setBusy(false) }
  }
  if (got.error) return <ErrorNote>The versions could not be read: {got.error}</ErrorNote>
  if (!got.versions) return <div className="grid gap-2"><Skeleton className="h-11" /><Skeleton className="h-11" /><Skeleton className="h-11" /></div>
  const now = tool && draftOf(tool)
  return (
    <>
      {failed ? <div className="mb-3"><ErrorNote>Not restored: {failed}</ErrorNote></div> : null}
      <ul className="divide-y divide-line" aria-label="Versions, newest first">
        {got.versions.map((v) => {
          const current = !!tool && v.rev === tool.rev
          return (
            <li key={v.rev} className="py-1">
              <div className="flex flex-wrap items-center gap-x-3 gap-y-1">
                <span className="num flex min-h-9 min-w-0 flex-1 flex-wrap items-center gap-x-2">Version {v.rev}<span className="text-sm text-fg-3">{ago(v.at, when)}</span>{current ? <Badge tone="ok">In use</Badge> : v.deleted ? <Badge>Deleted</Badge> : null}</span>
                {current ? null : <Button size="sm" disabled={busy} onClick={() => (unsaved ? setAsking(v) : void restore(v))}>Restore version {v.rev}</Button>}
              </div>
              {current || !now ? null : (
                <details className="group pb-2">
                  <summary className="flex min-h-7 list-none items-center gap-1.5 rounded-sm text-sm text-fg-3 hover:text-fg [&::-webkit-details-marker]:hidden"><IconChevronRight aria-hidden="true" className="size-4 transition-transform group-open:rotate-90" />What a restore changes</summary>
                  <div className="group-open:unfold"><div className="min-h-0 min-w-0 pt-2"><Differences from={now} to={draftOf(v)} /></div></div>
                </details>
              )}
            </li>
          )
        })}
      </ul>
      <Confirm open={!!asking} onOpenChange={(o) => { if (!o) setAsking(null) }} title={`Restore version ${asking?.rev}?`} description={REPLACES} action={`Restore version ${asking?.rev}`} onConfirm={() => restore(asking!)} />
    </>
  )
}

export function HistorySheet({ onClose, ...of }: Parameters<typeof Versions>[0] & { onClose(): void }) {
  return (
    <Sheet open onOpenChange={(o) => { if (!o) onClose() }} className="max-w-160" title={`Versions of ${of.tool?.label || of.name}`} description="Every save keeps the one before it. A restore is a new version, so nothing is lost by it.">
      <Versions {...of} onRestored={(t) => { of.onRestored?.(t); onClose() }} />
    </Sheet>
  )
}
