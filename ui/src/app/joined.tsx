import { useCallback, useEffect, useMemo, useRef, useState } from "react"
import { Link, useLocation } from "react-router"
import { cn } from "cn"

import { Glider } from "@/components/motion"
import { useMediaQuery } from "@/lib/useMediaQuery"
import { KeptPages } from "./kept"
import { worthKeeping } from "./last"
import type { Counts, Head } from "./page"
import { placeOf, type NavEntry, type View } from "./routes"

/**
 * Around every page. One with views gets a head that stays while the view changes: the title, the views, and what the open
 * view puts there (`Page`). What is opened from a view (one alias, one skill) brings its own head and has the page for itself.
 */
export function Joined() {
  const { pathname, search } = useLocation(), at = placeOf(pathname), view = at?.view
  const wide = useMediaQuery("(min-width: 64rem)"), own = !!at?.detail && !view?.beside, bare = !view || (at.detail && !(view.beside && wide))
  const [note, setNote] = useState<HTMLElement | null>(null), [actions, setActions] = useState<HTMLElement | null>(null), [fill, setFill] = useState(false), [counts, setCounts] = useState<Counts>({})
  // a page that is kept has its filters in the address, so the link of its tab has them too: a bare one would bring it back without them
  const [filters, setFilters] = useState<Readonly<Record<string, string>>>({}), now = view?.kept && pathname === view.to ? worthKeeping(pathname, search)!.at : undefined
  if (now && filters[view!.to] !== now) setFilters({ ...filters, [view!.to]: now })
  const tell = useCallback<Head["tell"]>((told) => {
    setFill(told.fill)
    if (told.counts && Object.keys(told.counts).length) setCounts((was) => ({ ...was, ...told.counts }))
  }, [])
  const head = useMemo<Head>(() => ({ note, actions, tell }), [note, actions, tell])
  return (
    <div className={bare ? "contents" : cn("mx-auto flex w-full max-w-440 flex-col px-4 pt-4", fill ? "h-full min-h-0 pb-4" : "min-h-full pb-20")}>
      {bare ? null : (
        <div key={at.entry.to} data-page data-still className="arrive mb-3 flex flex-wrap items-center gap-x-2 gap-y-2 sm:gap-x-4">
          <div className="flex min-h-9 items-center"><h1 className="border-l border-ember pl-3 text-xl font-semibold tracking-tight">{at.entry.label}</h1></div>
          <div className="order-3 w-full lg:order-1 lg:w-auto"><Views entry={at.entry} at={view} counts={counts} leadsTo={filters} /></div>
          <div ref={setActions} className="order-2 ml-auto flex flex-wrap items-center justify-end gap-2 empty:hidden" />
          <div ref={setNote} className="order-4 w-full min-w-0 text-sm text-fg-3 empty:hidden" />
        </div>
      )}
      <KeptPages id={own ? `${view!.to}/*` : view?.to ?? at?.entry.to ?? pathname} of={at?.entry.to ?? ""} kept={!!(view ?? at?.entry)?.kept && !own} order={at?.entry.views?.indexOf(view!) ?? 0} head={bare ? null : head}
        className={bare ? "contents" : fill ? "min-h-0 flex-1" : undefined} />
    </div>
  )
}

/** The views of a page. Each is a link; the open one is marked, and on a phone brought into sight when they do not all fit. */
export function Views({ entry, at, counts = {}, leadsTo = {} }: { entry: NavEntry; at: View; counts?: Counts; /** Instead of the bare address of a view. The open one has that, so a click on it takes its filters off. */ leadsTo?: Readonly<Record<string, string>> }) {
  const box = useRef<HTMLElement>(null)
  // sideways only: `scrollIntoView` would move the page too, which has its own place to come back to
  useEffect(() => { const nav = box.current, on = nav?.querySelector<HTMLElement>("[data-on]"); if (nav && on) nav.scrollLeft = on.offsetLeft - (nav.clientWidth - on.offsetWidth) / 2 }, [at])
  return (
    <nav ref={box} aria-label={`${entry.label} views`} className="relative flex w-fit max-w-full gap-0.5 overflow-x-auto rounded-md bg-raised p-0.5 [scrollbar-width:none] max-sm:w-full">
      <Glider className="rounded-sm bg-surface shadow-[0_0_0_1px_var(--line-strong)]" />
      {entry.views!.map((v) => (
        <Link key={v.to} to={v === at ? v.to : leadsTo[v.to] ?? v.to} data-on={v === at ? "" : undefined} aria-current={v === at ? "page" : undefined}
          className={cn("relative flex h-8 items-center justify-center gap-1.5 rounded-sm px-3 text-sm font-medium whitespace-nowrap transition-colors max-sm:flex-auto max-sm:px-1.5", v === at ? "text-fg" : "text-fg-2 hover:text-fg")}>
          {v.label}{counts[v.to] != null ? <span className="num font-normal text-fg-3 max-sm:hidden">{counts[v.to]}</span> : null}
        </Link>
      ))}
    </nav>
  )
}
