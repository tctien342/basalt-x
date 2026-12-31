import { lazy, Suspense, use, useEffect, useState, type ComponentType } from "react"
import { createHashRouter, Navigate, RouterProvider, useLocation, useRouteError, type RouteObject } from "react-router"

import { Joined } from "@/app/joined"
import { HeadContext, Page } from "@/app/page"
import { MOVED, movedTo } from "@/app/routes"
import { Shell } from "@/app/shell"
import { Button } from "@/components/ui/button"
import { Empty, ErrorNote, Skeleton } from "@/components/ui/panel"
import OverviewPage from "@/features/overview"

/** A page whose code comes later: at once when it was fetched ahead, else with a skeleton while it is on its way. */
function later(load: () => Promise<{ default: ComponentType }>) {
  let ready: ComponentType | null = null
  const fetch = () => load().then((m) => { ready = m.default; return m }), Slow = lazy(fetch)
  function Later() {
    const [Page] = useState(() => ready ?? Slow), inHead = use(HeadContext)
    return <Suspense fallback={<div className={inHead ? "" : "p-4"}><Skeleton className="h-8 w-48" /></div>}><Page /></Suspense>
  }
  return { fetch, element: <Later /> }
}
const PAGES = {
  requests: later(() => import("@/features/requests")), sessions: later(() => import("@/features/requests/Sessions")), notes: later(() => import("@/features/notes")), sources: later(() => import("@/features/knowledge")), models: later(() => import("@/features/models")), skills: later(() => import("@/features/models/SkillsPage")), tools: later(() => import("@/features/tools")),
  thinking: later(() => import("@/features/thinking")), templates: later(() => import("@/features/templates")), chat: later(() => import("@/features/chat")), compare: later(() => import("@/features/compare")), engine: later(() => import("@/features/engine")),
}

/** Fetches the other pages while nothing else goes on, one after the other: the server takes few connections at a time. */
function fetchAhead(): () => void {
  const todo = Object.values(PAGES), idle = window.requestIdleCallback ?? ((then: () => void) => setTimeout(then, 200))
  let gone = false
  const next = () => { if (!gone) idle(() => { void todo.shift()?.fetch().then(next, next) }, { timeout: 3000 }) }
  const t = setTimeout(next, 1200)
  return () => { gone = true; clearTimeout(t) }
}

function Unknown() {
  const { pathname, search, hash, state } = useLocation(), now = movedTo(pathname)
  if (now) return <Navigate to={{ pathname: now, search, hash }} state={state} replace />
  return <Page title="Not found"><Empty title="There is no page here">Pick one from the menu.</Empty></Page>
}

/** Also what an open page meets after a new release: its older files are gone, and reading it anew brings the new ones. */
function Broken() {
  const error = useRouteError()
  return (
    <Page title="This page stopped">
      <ErrorNote action={<Button size="sm" onClick={() => location.reload()}>Load it again</Button>}>{error instanceof Error ? error.message : String(error)}</ErrorNote>
      <p className="mt-3 text-fg-2">The engine is not affected. The other pages still work.</p>
    </Page>
  )
}

export const ROUTES: RouteObject[] = [{
  path: "/", element: <Shell />,
  // an error stays in its page: the menu around it goes on working
  children: [{ element: <Joined />, errorElement: <Broken />, children: [
    { index: true, element: <OverviewPage /> },
    { path: "requests/sessions/:session?", element: PAGES.sessions.element },
    { path: "requests/:id?", element: PAGES.requests.element },
    { path: "notes/:category?/:note?", element: PAGES.notes.element },
    { path: "knowledge/:id?", element: PAGES.sources.element },
    { path: "models/:section?/:name?", element: PAGES.models.element },
    { path: "skills/:id?", element: PAGES.skills.element },
    { path: "tools/:name?", element: PAGES.tools.element },
    { path: "thinking/:name?", element: PAGES.thinking.element },
    { path: "templates/:id?", element: PAGES.templates.element },
    { path: "chat/:id?", element: PAGES.chat.element },
    { path: "compare/:id?", element: PAGES.compare.element },
    { path: "engine/:section?", element: PAGES.engine.element },
    // before "models/:section?/:name?" in rank, so they lead on
    ...Object.keys(MOVED).map((old) => ({ path: `${old.slice(1)}/*`, element: <Unknown /> })),
    { path: "*", element: <Unknown /> },
  ] }],
}]
const router = createHashRouter(ROUTES)

// not as a transition: the engine's frames keep React busy, and a page change would wait behind them
export default function App() {
  useEffect(fetchAhead, [])
  return <RouterProvider router={router} useTransitions={false} />
}
