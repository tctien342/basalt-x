/** What narrows the two lists. It stands in the address, and is there again, with what was open, when one comes back to a list. */
import { useEffect, useRef, useState, type ReactNode } from "react"
import { Navigate, useLocation, useNavigationType, useParams, useSearchParams } from "react-router"
import { IconChevronDown } from "@tabler/icons-react"
import { cn } from "cn"

import type { Who } from "@/api/types"
import { SearchInput } from "@/components/ui/fields"
import { escEmpties } from "@/components/ui/find"
import { Menu } from "@/components/ui/overlay"
import { int } from "@/lib/format"
import { Logo } from "./Logo"
import { hasLogo } from "./logos"

const KEYS = ["show", "kind", "model", "who", "find"] as const
export type Asked = Record<(typeof KEYS)[number], string>
/** `newest` in the state of an address: this one opened by itself, so that next time it is the newest again. */
const last = new Map<string, { pathname?: string; search: string }>()

export function useFilters(tab: string) {
  const { pathname, search, state } = useLocation(), [params, setParams] = useSearchParams(), itself = !!(state as { newest?: boolean } | null)?.newest
  useEffect(() => { last.set(tab, { pathname: itself ? undefined : pathname, search }) }, [tab, pathname, search, itself])
  const asked = Object.fromEntries(KEYS.map((k) => [k, params.get(k) ?? ""])) as Asked
  const set = (next: Partial<Asked>) => setParams((p) => { const all = new URLSearchParams(p); for (const [k, v] of Object.entries(next)) if (v) all.set(k, v); else all.delete(k); return all }, { replace: true, state })
  return { asked, set, clear: () => setParams({}, { replace: true, state }) }
}
/** A list that one goes to as such, with nothing named, is as it was left. An address that was typed, an older one that leads here, and Back say themselves what to show. */
export function Restored({ tab, children }: { tab: string; children: ReactNode }) {
  const { pathname, search, state } = useLocation(), names = useParams(), bare = !search && !Object.values(names).some(Boolean), goes = useNavigationType() === "PUSH"
  const [back, setBack] = useState(() => { const was = bare && goes ? last.get(tab) : undefined; return was && (was.search || (was.pathname ?? pathname) !== pathname) ? was : null })
  if (back && !bare) setBack(null)
  return back && bare ? <Navigate to={{ pathname: back.pathname ?? pathname, search: back.search }} state={state} replace /> : children
}

/** Words go to the address a moment after the last key, so that not every letter asks the server. */
export function FindBox({ id, label, value, count, onChange }: { id: string; label: string; value: string; count: string; onChange(text: string): void }) {
  const [text, setText] = useState(value), told = useRef(value), tell = useRef(onChange)
  useEffect(() => { tell.current = onChange })
  useEffect(() => { if (value !== told.current) { told.current = value; setText(value) } }, [value])
  useEffect(() => { if (text === told.current) return; const t = setTimeout(() => { told.current = text; tell.current(text) }, 150); return () => clearTimeout(t) }, [text])
  return <SearchInput id={id} label={label} count={count} value={text} onChange={(e) => setText(e.target.value)} onKeyDown={escEmpties(text, () => setText(""))} />
}

/** So many clients stand there themselves; one more than that does too, for "More" would take its place. */
const FIRST = 5
/** The clients that asked, by how often; a press shows only one, another one all again. Those that share a sign have their name beside it. The one that is chosen is always there. */
export function Clients({ list, value, onChange }: { list: readonly (readonly [Who, number])[]; value: string; onChange(id: string): void }) {
  if (list.length < 2 && !value) return null
  const first = list.length <= FIRST + 1 ? list : list.filter(([who], i) => i < FIRST || who.id === value), rest = list.filter((x) => !first.includes(x))
  return (
    <div role="group" aria-label="Client" className="-ml-1 flex flex-wrap gap-0.5">
      {first.map(([who, n]) => (
        <button key={who.id} type="button" aria-pressed={who.id === value} title={who.name} onClick={() => onChange(who.id === value ? "" : who.id)}
          className={cn("flex h-7 items-center gap-1.5 rounded-md px-1.5 text-sm transition-colors", who.id === value ? "bg-raised font-medium text-fg shadow-[inset_0_0_0_1px_var(--line-strong)]" : value ? "text-fg-3 hover:bg-hover hover:text-fg" : "text-fg-2 hover:bg-hover hover:text-fg")}>
          <Logo who={who} silent />{who.id === value || !hasLogo(who) ? <span className="max-w-40 truncate">{who.name}</span> : <span className="sr-only">{who.name}</span>}<span className="num font-normal text-fg-3">{int(n)}</span>
        </button>
      ))}
      {rest.length ? (
        <Menu align="start" trigger={<button type="button" className="flex h-7 items-center gap-1 rounded-md px-1.5 text-sm text-fg-2 transition-colors hover:bg-hover hover:text-fg [&_svg]:size-4">More<span className="num font-normal text-fg-3">{int(rest.length)}</span><IconChevronDown /></button>}
          items={rest.map(([who, n]) => ({ label: who.name, icon: <Logo who={who} silent />, hint: <span className="num">{int(n)}</span>, onSelect: () => onChange(who.id) }))} />
      ) : null}
    </div>
  )
}
