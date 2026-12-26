import { lazy, Suspense, type ReactNode } from "react"
import { createHashRouter, Navigate, RouterProvider, useLocation, useRouteError } from "react-router"

import { Page } from "@/app/page"
import { OLD_ROUTES } from "@/app/routes"
import { Shell } from "@/app/shell"
import { Button } from "@/components/ui/button"
import { Empty, ErrorNote, Skeleton } from "@/components/ui/panel"
import OverviewPage from "@/features/overview"

const RequestsPage = lazy(() => import("@/features/requests"))
const NotesPage = lazy(() => import("@/features/notes"))
const ModelsPage = lazy(() => import("@/features/models"))
const ChatPage = lazy(() => import("@/features/chat"))
const ToolsPage = lazy(() => import("@/features/tools"))
const ThinkingPage = lazy(() => import("@/features/thinking"))
const EnginePage = lazy(() => import("@/features/engine"))

const later = (page: ReactNode) => <Suspense fallback={<div className="p-6"><Skeleton className="h-8 w-48" /></div>}>{page}</Suspense>

function Unknown() {
  const { pathname } = useLocation(), old = OLD_ROUTES[pathname.slice(1)]
  if (old) return <Navigate to={old} replace />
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

const router = createHashRouter([{
  path: "/", element: <Shell />,
  // an error stays in its page: the menu around it goes on working
  children: [{ errorElement: <Broken />, children: [
    { index: true, element: <OverviewPage /> },
    { path: "requests/:id?", element: later(<RequestsPage />) },
    { path: "notes/:category?/:note?", element: later(<NotesPage />) },
    { path: "models/:section?/:name?", element: later(<ModelsPage />) },
    { path: "tools/:name?", element: later(<ToolsPage />) },
    { path: "thinking/:name?", element: later(<ThinkingPage />) },
    { path: "chat", element: later(<ChatPage />) },
    { path: "engine/:section?", element: later(<EnginePage />) },
    { path: "*", element: <Unknown /> },
  ] }],
}])

// not as a transition: the engine's frames keep React busy, and a page change would wait behind them
export default function App() { return <RouterProvider router={router} useTransitions={false} /> }
