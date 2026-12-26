/** Which aliases think by a template, with a switch for each, saved at once. */
import { useEffect, useRef, useState } from "react"
import { Link } from "react-router"

import { Switch } from "@/components/ui/fields"
import { ErrorNote, Panel, Skeleton } from "@/components/ui/panel"
import { toast } from "@/components/ui/toast"
import { errorText, type AliasesData } from "@/features/models/domain"
import { useAliases } from "@/features/tools/feed"
import { setTemplatesOf } from "./actions"
import { AMONG, namesOf, type Row } from "./domain"
import type { Put } from "./feed"

export function UsedBy({ row, rows, put, fresh, unsaved }: { row: Row; rows: Row[]; put: Put; /** It was made just now. */ fresh: boolean; unsaved: boolean }) {
  const feed = useAliases(), [busy, setBusy] = useState(""), box = useRef<HTMLDivElement>(null)
  /** What was set here, until the aliases are read again. */
  const data = feed.data, print = JSON.stringify(data?.aliases.map((a) => [a.name, a.defaults?.thinking_template])), [just, setJust] = useState<{ print: string; now: Record<string, string[]> }>({ print, now: {} })
  if (just.print !== print) setJust({ print, now: {} })
  useEffect(() => { if (fresh) { box.current!.focus({ preventScroll: true }); box.current!.scrollIntoView({ block: "center" }) } }, [fresh])
  const has = (a: AliasesData["aliases"][number]) => just.now[a.name] ?? namesOf(a.defaults?.thinking_template)
  const change = async (a: AliasesData["aliases"][number], to: string[], undo = false) => {
    const was = has(a), title = row.title || row.name, here = to.includes(row.name)
    setBusy(a.name)
    try {
      await setTemplatesOf(a, to)
      setJust((j) => ({ ...j, now: { ...j.now, [a.name]: to } }))
      for (const t of rows) {
        const used = to.includes(t.name) ? [...t.used_by.filter((n) => n !== a.name), a.name] : t.used_by.filter((n) => n !== a.name)
        if (used.length !== t.used_by.length) put(t.name, { ...t, used_by: used })
      }
      feed.refresh()
      if (!undo) toast(here ? (to.length > 1 ? `${a.name} may now pick ${title} too` : `${a.name} now thinks by ${title}`) : to.length ? `${a.name} does not pick ${title} any more` : `${a.name} thinks without a template`, { action: { label: "Undo", run: () => void change(a, was, true) } })
    } catch (e) { toast(`Not changed: ${errorText(e)}`, { tone: "err" }) } finally { setBusy("") }
  }
  const own = data?.aliases.filter((a) => !a.protected) ?? []
  return (
    <div ref={box} tabIndex={-1} className="outline-none"><Panel title={fresh ? "Saved. Which aliases think this way?" : "Use it for an alias"} signal={fresh ? row.name : undefined} light="var(--ok)">
      {feed.error && !data ? <ErrorNote>The aliases did not load: {errorText(feed.error)}</ErrorNote> : !data ? <div aria-busy="true" className="grid gap-2"><Skeleton className="h-10" /><Skeleton className="h-10" /></div>
        : !own.length ? <p className="text-sm text-pretty text-fg-3">There is no alias of your own yet. <Link to="/models/aliases/new" className="rounded-sm underline underline-offset-3 hover:text-fg">Make one</Link> and pick the template there.</p> : <>
          <ul className="-mx-4 max-h-72 divide-y divide-line overflow-y-auto px-4">
            {own.map((a) => {
              const now = has(a), on = now.includes(row.name), others = now.filter((n) => n !== row.name).map((n) => rows.find((t) => t.name === n)?.title || n), full = !on && now.length >= AMONG
              // one of its own is replaced; to a list it is added
              const to = on ? now.filter((n) => n !== row.name) : now.length > 1 ? [...now, row.name] : [row.name]
              return (
                <li key={a.name}><label className="flex min-h-11 items-center gap-3 py-1.5">
                  <Switch label={`${row.title || row.name} for ${a.name}`} checked={on} disabled={!!busy || full} onCheckedChange={() => void change(a, to)} />
                  <span className="min-w-0"><span className="[overflow-wrap:anywhere]">{a.name}</span>{others.length ? <span className="block text-sm text-fg-3 [overflow-wrap:anywhere]">{on || others.length > 1 ? `picks one for each message${on ? ", also" : ""} from ${others.join(", ")}${full ? `: ${AMONG} are the most` : ""}` : `has ${others[0]} now`}</span> : null}</span>
                </label></li>
              )
            })}
          </ul>
          <p className="mt-2 text-sm text-pretty text-fg-3">{unsaved ? "They get the saved template, not the changes on screen. " : ""}From the next request on, unless a request names another one.</p>
        </>}
    </Panel></div>
  )
}
