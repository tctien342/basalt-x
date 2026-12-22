import { lazy, Suspense, type ReactNode } from "react"
import { createHashRouter, Navigate, RouterProvider, useLocation } from "react-router"

import { Page } from "@/app/page"
import { OLD_ROUTES } from "@/app/routes"
import { Shell } from "@/app/shell"
import { Empty, Skeleton } from "@/components/ui/panel"
import OverviewPage from "@/features/overview"

const RequestsPage = lazy(() => import("@/features/requests"))
const NotesPage = lazy(() => import("@/features/notes"))
const ModelsPage = lazy(() => import("@/features/models"))
const ChatPage = lazy(() => import("@/features/chat"))
const EnginePage = lazy(() => import("@/features/engine"))

const later = (page: ReactNode) => <Suspense fallback={<div className="p-6"><Skeleton className="h-8 w-48" /></div>}>{page}</Suspense>

function Unknown() {
  const { pathname } = useLocation(), old = OLD_ROUTES[pathname.slice(1)]
  if (old) return <Navigate to={old} replace />
  return <Page title="Not found"><Empty title="There is no page here">Pick one from the menu.</Empty></Page>
}

const router = createHashRouter([{
  path: "/", element: <Shell />,
  children: [
    { index: true, element: <OverviewPage /> },
    { path: "requests/:id?", element: later(<RequestsPage />) },
    { path: "notes/:category?/:note?", element: later(<NotesPage />) },
    { path: "models/:section?/:name?", element: later(<ModelsPage />) },
    { path: "chat", element: later(<ChatPage />) },
    { path: "engine/:section?", element: later(<EnginePage />) },
    { path: "*", element: <Unknown /> },
  ],
}])

// not as a transition: the engine's frames keep React busy, and a page change would wait behind them
export default function App() { return <RouterProvider router={router} useTransitions={false} /> }
