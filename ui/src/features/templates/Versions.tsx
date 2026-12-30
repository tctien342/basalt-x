/** The versions of a template: any two of them side by side, also with the original and the text on screen, and the way back to one. */
import { useEffect, useState } from "react"

import { api } from "@/api/client"
import { Badge } from "@/components/ui/badge"
import { Button } from "@/components/ui/button"
import { Field } from "@/components/ui/fields"
import { Confirm } from "@/components/ui/overlay"
import { ErrorNote, Skeleton } from "@/components/ui/panel"
import { Select } from "@/components/ui/select"
import { errorText } from "@/features/models/domain"
import { ago } from "@/lib/format"
import { useNow } from "@/lib/useNow"
import { Diff } from "./Diff"
import { ORIGINAL, type Version, type Whole } from "./domain"

const SCREEN = "screen"
export function Versions({ whole, original, screen, dirty, restore }: { whole: Whole; original: string; /** The text in the editor. */ screen: string; dirty: boolean; restore(v: Version, source: string): Promise<void> }) {
  const versions = [...whole.versions].sort((a, b) => b.rev - a.rev), now = useNow(), [from, setFrom] = useState(""), [to, setTo] = useState(""), [asking, setAsking] = useState<Version | null>(null), [failed, setFailed] = useState(""), [busy, setBusy] = useState(false)
  const a = from || (dirty ? String(whole.rev) : versions[1] ? String(versions[1].rev) : ORIGINAL), b = to || (dirty ? SCREEN : String(whole.rev))
  const back = async (v: Version) => {
    setBusy(true); setFailed("")
    try { await restore(v, ((await api.chatTemplates.version(whole.id, v.rev)) as { source: string }).source) } catch (e) { setFailed(errorText(e)) }
    setBusy(false)
  }
  const options = [...(dirty ? [{ value: SCREEN, title: "The text on screen, not saved" }] : []), ...versions.map((v) => ({ value: String(v.rev), title: `Version ${v.rev}${v.rev === whole.rev ? ", the newest" : ""}`, about: v.note || undefined })), { value: ORIGINAL, title: "The original" }]
  return (
    <div className="flex flex-col gap-4">
      <div className="grid gap-3 sm:grid-cols-2">
        <Field label="From">{(c) => <Select {...c} className="w-full" value={a} onChange={setFrom} options={options} />}</Field>
        <Field label="To">{(c) => <Select {...c} className="w-full" value={b} onChange={setTo} options={options} />}</Field>
      </div>
      <Between id={whole.id} a={a} b={b} known={{ [ORIGINAL]: original, [SCREEN]: screen, [whole.rev]: whole.source }} />
      {failed ? <ErrorNote>Not restored: {failed}</ErrorNote> : null}
      <ul className="divide-y divide-line border-t border-line" aria-label="Versions, newest first">
        {versions.map((v) => (
          <li key={v.rev} className="flex flex-wrap items-center gap-x-3 gap-y-1 py-1.5">
            <span className="num flex min-h-7 min-w-0 flex-1 flex-wrap items-center gap-x-2">Version {v.rev}<span className="text-sm text-fg-3">{ago(v.at, now)}</span>{v.rev === whole.rev ? <Badge>Newest</Badge> : null}{v.note ? <span className="w-full text-sm text-fg-2 [overflow-wrap:anywhere]">{v.note}</span> : null}</span>
            {v.rev === whole.rev ? null : <><Button size="sm" variant="ghost" onClick={() => { setFrom(String(v.rev)); setTo("") }}>Compare</Button><Button size="sm" disabled={busy} onClick={() => (dirty ? setAsking(v) : void back(v))}>Restore version {v.rev}</Button></>}
          </li>
        ))}
      </ul>
      <p className="text-sm text-fg-3">A restore is a new version, so nothing is lost by it.</p>
      <Confirm open={!!asking} onOpenChange={(o) => { if (!o) setAsking(null) }} title={`Restore version ${asking?.rev}?`} description="What you changed and did not save is lost." action={`Restore version ${asking?.rev}`} onConfirm={() => back(asking!)} />
    </div>
  )
}

function Between({ id, a, b, known }: { id: string; a: string; b: string; known: Record<string, string> }) {
  const [read, setRead] = useState<Record<string, string>>({}), [failed, setFailed] = useState(""), text = (k: string): string | undefined => known[k] ?? read[k], need = [a, b].filter((k) => text(k) === undefined).join()
  useEffect(() => {
    if (!need) return
    let gone = false
    setFailed("")
    for (const rev of need.split(",")) api.chatTemplates.version(id, Number(rev)).then((v) => { if (!gone) setRead((r) => ({ ...r, [rev]: (v as { source: string }).source })) }, (e) => { if (!gone) setFailed(errorText(e)) })
    return () => { gone = true }
  }, [id, need])
  const x = text(a), y = text(b)
  return failed ? <ErrorNote>The version could not be read: {failed}</ErrorNote> : x === undefined || y === undefined ? <Skeleton className="h-32" /> : <Diff from={x} to={y} label="What differs between the two" />
}
