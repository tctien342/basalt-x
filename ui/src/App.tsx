// The routing table (plan Task 1 step 3): the handler-served page URLs keep
// their old paths; /api-monitor and /monitor.html both land on Monitor;
// /notes /lora /aliases /chat are the feature routes; anything else is the
// 404 card inside the shell. Legacy hashes redirect in <LegacyHashRedirect/>
// (inside the shell), so deep links like /#monitor keep working.
import { createBrowserRouter, RouterProvider, type RouteObject } from "react-router"

import AliasesPage from "@/features/aliases"
import ChatPage from "@/features/chat"
import LoraPage from "@/features/lora"
import MonitorPage from "@/features/monitor"
import NotFoundPage from "@/features/not-found"
import NotesPage from "@/features/notes"
import OverviewPage from "@/features/overview"
import { AppShell } from "@/shell/AppShell"

export const appRoutes: RouteObject[] = [
  {
    path: "/",
    element: <AppShell />,
    children: [
      { index: true, element: <OverviewPage /> },
      { path: "api-monitor", element: <MonitorPage /> },
      { path: "monitor.html", element: <MonitorPage /> },
      { path: "notes", element: <NotesPage /> },
      { path: "lora", element: <LoraPage /> },
      { path: "aliases", element: <AliasesPage /> },
      { path: "chat", element: <ChatPage /> },
      { path: "*", element: <NotFoundPage /> },
    ],
  },
]

export default function App() {
  return <RouterProvider router={createBrowserRouter(appRoutes)} />
}