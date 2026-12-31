import { useCallback, useEffect, useMemo, useRef, useState } from "react"
import { Link, Outlet, useLocation } from "react-router"
import { cn } from "cn"

import { Glider, Swap } from "@/components/motion"
import { useMediaQuery } from "@/lib/useMediaQuery"
import { HeadContext, type Counts, type Head } from "./page"
import { placeOf, type NavEntry, type View } from "./routes"

/**
 * Around every page. One with views gets a head that stays while the view changes: the title, the views, and what the open
 * view puts there (`Page`). What is opened from a view (one alias, one skill) brings its own head and has the page for itself.
 */
export function Joined() {
  const at = placeOf(useLocation().pathname)
  return at?.view ? <WithViews key={at.entry.to} entry={at.entry} view={at.view} detail={at.detail} /> : <Outlet />
}

function WithViews({ entry, view, detail }: { entry: NavEntry; view: View; detail: boolean }) {
  const wide = useMediaQuery("(min-width: 64rem)"), bare = detail && !(view.beside && wide)
  const [note, setNote] = useState<HTMLElement | null>(null), [actions, setActions] = useState<HTMLElement | null>(null), [fill, setFill] = useState(false), [counts, setCounts] = useState<Counts>({})
  const tell = useCallback<Head["tell"]>((told) => {
    setFill(told.fill)
    if (told.counts && Object.keys(told.counts).length) setCounts((was) => ({ ...was, ...told.counts }))
  }, [])
  const head = useMemo<Head>(() => ({ note, actions, tell }), [note, actions, tell])
  return (
    <div className={bare ? "contents" : cn("mx-auto flex w-full max-w-440 flex-col px-4 pt-4", fill ? "h-full min-h-0 pb-4" : "min-h-full pb-20")}>
      {bare ? null : (
        <div className="arrive mb-3 flex flex-wrap items-center gap-x-2 gap-y-2 sm:gap-x-4">
          <div className="flex min-h-9 items-center"><h1 className="border-l border-ember pl-3 text-xl font-semibold tracking-tight">{entry.label}</h1></div>
          <div className="order-3 w-full lg:order-1 lg:w-auto"><Views entry={entry} at={view} counts={counts} /></div>
          <div ref={setActions} className="order-2 ml-auto flex flex-wrap items-center justify-end gap-2 empty:hidden" />
          <div ref={setNote} className="order-4 w-full min-w-0 text-sm text-fg-3 empty:hidden" />
        </div>
      )}
      <HeadContext value={bare ? null : head}>
        <Swap id={view.to} order={entry.views!.indexOf(view)} className={bare ? "contents" : fill ? "min-h-0 flex-1" : undefined}><Outlet /></Swap>
      </HeadContext>
    </div>
  )
}

/** The views of a page. Each is a link; the open one is marked, and on a phone brought into sight when they do not all fit. */
export function Views({ entry, at, counts = {} }: { entry: NavEntry; at: View; counts?: Counts }) {
  const box = useRef<HTMLElement>(null)
  useEffect(() => { box.current?.querySelector("[data-on]")?.scrollIntoView?.({ inline: "center", block: "nearest" }) }, [at])
  return (
    <nav ref={box} aria-label={`${entry.label} views`} className="relative flex w-fit max-w-full gap-0.5 overflow-x-auto rounded-md bg-raised p-0.5 [scrollbar-width:none] max-sm:w-full">
      <Glider className="rounded-sm bg-surface shadow-[0_0_0_1px_var(--line-strong)]" />
      {entry.views!.map((v) => (
        <Link key={v.to} to={v.to} data-on={v === at ? "" : undefined} aria-current={v === at ? "page" : undefined}
          className={cn("relative flex h-8 items-center justify-center gap-1.5 rounded-sm px-3 text-sm font-medium whitespace-nowrap transition-colors max-sm:flex-auto max-sm:px-1.5", v === at ? "text-fg" : "text-fg-2 hover:text-fg")}>
          {v.label}{counts[v.to] != null ? <span className="num font-normal text-fg-3 max-sm:hidden">{counts[v.to]}</span> : null}
        </Link>
      ))}
    </nav>
  )
}
