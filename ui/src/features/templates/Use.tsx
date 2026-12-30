/** Which aliases use a template, with a switch for each, saved at once; and the way back to the original. */
import { useState } from "react"
import { Link } from "react-router"

import { Button } from "@/components/ui/button"
import { Switch } from "@/components/ui/fields"
import { ErrorNote, Skeleton } from "@/components/ui/panel"
import { toast } from "@/components/ui/toast"
import { errorText, type AliasesData, type AliasRow } from "@/features/models/domain"
import { useAliases } from "@/features/tools/feed"
import { setTemplateOf } from "./actions"
import { whyNot, type Row, type TemplatesData } from "./domain"
import type { Put } from "./feed"

/** `row`: undefined for the original. */
export function Use({ row, data, put, dirty }: { row?: Row; data: TemplatesData; put: Put; dirty: boolean }) {
  const feed = useAliases(), [busy, setBusy] = useState(""), all: AliasesData | undefined = feed.data
  /** What was set here, until the aliases are read again. */
  const print = JSON.stringify(all?.aliases.map((a) => [a.name, a.defaults?.chat_template])), [just, setJust] = useState<{ print: string; now: Record<string, string | null> }>({ print, now: {} })
  if (just.print !== print) setJust({ print, now: {} })
  const has = (a: AliasRow) => just.now[a.name] !== undefined ? just.now[a.name] : (a.defaults?.chat_template as string | undefined) ?? null, title = (id: string) => data.templates.find((t) => t.id === id)?.name ?? id
  const change = async (a: AliasRow, to: string | null, undo = false) => {
    const was = has(a)
    setBusy(a.name)
    try {
      await setTemplateOf(a, to)
      setJust((j) => ({ ...j, now: { ...j.now, [a.name]: to } }))
      for (const t of data.templates) if (t.id === was || t.id === to) put(t.id, { ...t, used_by: [...t.used_by.filter((n) => n !== a.name), ...(t.id === to ? [a.name] : [])] })
      feed.refresh()
      if (!undo) toast(to ? `${a.name} now uses ${title(to)}` : `${a.name} uses the original again`, { action: { label: "Undo", run: () => void change(a, was, true) } })
    } catch (e) { toast(`Not changed: ${errorText(e)}`, { tone: "err" }) }
    setBusy("")
  }
  if (!all) return feed.error ? <ErrorNote>The aliases did not load: {errorText(feed.error)}</ErrorNote> : <div aria-busy="true" className="grid gap-2"><Skeleton className="h-10" /><Skeleton className="h-10" /></div>
  const own = all.aliases.filter((a) => !a.protected), why = row ? whyNot(row) : "", other = own.filter((a) => has(a))
  if (!own.length) return <p className="text-sm text-pretty text-fg-3">There is no alias of your own yet. <Link to="/models/aliases/new" className="rounded-sm underline underline-offset-3 hover:text-fg">Make one</Link>, then give it the template here.</p>
  const problem = (a: AliasRow) => a.chat_template_problem && has(a) ? <span className="block text-sm text-pretty text-warn">It gets the original now: {a.chat_template_problem}</span> : null
  if (!row) return other.length ? (
    <div>
      <p className="mb-2 text-sm text-pretty text-fg-3">Every alias uses the original, but for these:</p>
      <ul className="divide-y divide-line">{other.map((a) => <li key={a.name} className="flex flex-wrap items-center gap-x-3 gap-y-1 py-2"><span className="min-w-0 flex-1 [overflow-wrap:anywhere]">{a.name}<span className="block text-sm text-fg-3">uses {title(has(a)!)}</span>{problem(a)}</span><Button size="sm" disabled={!!busy} onClick={() => void change(a, null)}>Back to the original</Button></li>)}</ul>
    </div>
  ) : <p className="text-sm text-fg-3">Every alias uses the original.</p>
  return (
    <div>
      {why ? <p role="status" className="mb-2 text-sm text-pretty text-err">{why}</p> : null}
      <ul className="divide-y divide-line">{own.map((a) => {
        const now = has(a), on = now === row.id
        return (
          <li key={a.name} className="flex min-h-11 flex-wrap items-center gap-x-3 gap-y-1 py-1.5">
            <label className="flex min-w-0 flex-1 items-center gap-3"><Switch label={`${row.name} for ${a.name}`} checked={on} disabled={!!busy || (!on && !!why)} onCheckedChange={() => void change(a, on ? null : row.id)} />
              <span className="min-w-0"><span className="[overflow-wrap:anywhere]">{a.name}</span>{now && !on ? <span className="block text-sm text-fg-3">uses {title(now)} now</span> : null}{on ? problem(a) : null}</span></label>
            {on ? <Button size="sm" disabled={!!busy} onClick={() => void change(a, null)}>Back to the original</Button> : null}
          </li>
        )
      })}</ul>
      <p className="mt-2 text-sm text-pretty text-fg-3">{dirty ? "They get the saved text, not what is on screen. " : ""}From the next request on. A chat that goes on is read once from its start.</p>
    </div>
  )
}
