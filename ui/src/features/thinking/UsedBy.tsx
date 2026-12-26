/** Which aliases think by a template, with a switch for each, saved at once. */
import { useEffect, useRef, useState } from "react"
import { Link } from "react-router"

import { Switch } from "@/components/ui/fields"
import { ErrorNote, Panel, Skeleton } from "@/components/ui/panel"
import { toast } from "@/components/ui/toast"
import { errorText, type AliasesData } from "@/features/models/domain"
import { useAliases } from "@/features/tools/feed"
import { setTemplateOf } from "./actions"
import type { Row } from "./domain"
import type { Put } from "./feed"

export function UsedBy({ row, rows, put, fresh, unsaved }: { row: Row; rows: Row[]; put: Put; /** It was made just now. */ fresh: boolean; unsaved: boolean }) {
  const feed = useAliases(), [busy, setBusy] = useState(""), box = useRef<HTMLDivElement>(null)
  /** What was set here, until the aliases are read again. */
  const data = feed.data, print = JSON.stringify(data?.aliases.map((a) => [a.name, a.defaults?.thinking_template])), [just, setJust] = useState<{ print: string; now: Record<string, string> }>({ print, now: {} })
  if (just.print !== print) setJust({ print, now: {} })
  useEffect(() => { if (fresh) { box.current!.focus({ preventScroll: true }); box.current!.scrollIntoView({ block: "center" }) } }, [fresh])
  const has = (a: AliasesData["aliases"][number]) => just.now[a.name] ?? String(a.defaults?.thinking_template ?? "")
  const change = async (a: AliasesData["aliases"][number], to: string, undo = false) => {
    const was = has(a)
    setBusy(a.name)
    try {
      await setTemplateOf(a, to || null)
      setJust((j) => ({ ...j, now: { ...j.now, [a.name]: to } }))
      for (const t of rows) {
        const used = t.name === to ? [...t.used_by.filter((n) => n !== a.name), a.name] : t.used_by.filter((n) => n !== a.name)
        if (used.length !== t.used_by.length) put(t.name, { ...t, used_by: used })
      }
      feed.refresh()
      if (!undo) toast(to ? `${a.name} now thinks by ${row.title || row.name}` : `${a.name} thinks without a template`, { action: { label: "Undo", run: () => void change(a, was, true) } })
    } catch (e) { toast(`Not changed: ${errorText(e)}`, { tone: "err" }) } finally { setBusy("") }
  }
  const own = data?.aliases.filter((a) => !a.protected) ?? []
  return (
    <div ref={box} tabIndex={-1} className="outline-none"><Panel title={fresh ? "Saved. Which aliases think this way?" : "Use it for an alias"} signal={fresh ? row.name : undefined} light="var(--ok)">
      {feed.error && !data ? <ErrorNote>The aliases did not load: {errorText(feed.error)}</ErrorNote> : !data ? <div aria-busy="true" className="grid gap-2"><Skeleton className="h-10" /><Skeleton className="h-10" /></div>
        : !own.length ? <p className="text-sm text-pretty text-fg-3">There is no alias of your own yet. <Link to="/models/aliases/new" className="rounded-sm underline underline-offset-3 hover:text-fg">Make one</Link> and pick the template there.</p> : <>
          <ul className="-mx-4 max-h-72 divide-y divide-line overflow-y-auto px-4">
            {own.map((a) => {
              const now = has(a), other = now && now !== row.name ? rows.find((t) => t.name === now)?.title || now : ""
              return (
                <li key={a.name}><label className="flex min-h-11 items-center gap-3 py-1.5">
                  <Switch label={`${row.title || row.name} for ${a.name}`} checked={now === row.name} disabled={!!busy} onCheckedChange={(on) => void change(a, on ? row.name : "")} />
                  <span className="min-w-0"><span className="[overflow-wrap:anywhere]">{a.name}</span>{other ? <span className="block text-sm text-fg-3">has {other} now</span> : null}</span>
                </label></li>
              )
            })}
          </ul>
          <p className="mt-2 text-sm text-pretty text-fg-3">{unsaved ? "They get the saved template, not the changes on screen. " : ""}From the next request on, unless a request names another one.</p>
        </>}
    </Panel></div>
  )
}
