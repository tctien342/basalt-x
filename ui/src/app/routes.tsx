import type { ReactNode } from "react"
import { IconActivity, IconAdjustmentsHorizontal, IconBulb, IconColumns3, IconEraser, IconLayoutDashboard, IconMessageCircle, IconNotebook, IconStack2, IconTemplate, IconTool } from "@tabler/icons-react"

export interface NavEntry { to: string; label: string; icon: ReactNode; /** Under its icon on a phone. */ short?: string }

/** The one list behind the sidebar, the phone bar and the command palette. */
export const NAV: readonly NavEntry[] = [
  { to: "/", label: "Overview", icon: <IconLayoutDashboard /> },
  { to: "/requests", label: "Requests", icon: <IconActivity /> },
  { to: "/notes", label: "Notes", icon: <IconNotebook /> },
  { to: "/models", label: "Models", icon: <IconStack2 /> },
  { to: "/tools", label: "Tools", icon: <IconTool /> },
  { to: "/thinking", label: "Thinking studio", short: "Thinking", icon: <IconBulb /> },
  { to: "/templates", label: "Template studio", short: "Template", icon: <IconTemplate /> },
  { to: "/chat", label: "Chat", icon: <IconMessageCircle /> },
  { to: "/compare", label: "Comparison", short: "Compare", icon: <IconColumns3 /> },
  { to: "/engine", label: "Engine", icon: <IconAdjustmentsHorizontal /> },
  { to: "/cache", label: "Cache Prune", short: "Cache", icon: <IconEraser /> },
]

/** Hash routes and page URLs of the earlier console, still in bookmarks. */
export const OLD_ROUTES: Readonly<Record<string, string>> = {
  overview: "/", console: "/", monitor: "/requests", "api-monitor": "/requests", "monitor.html": "/requests", lora: "/models/adapters", aliases: "/models",
}

/** Page URLs become hash routes before the router starts: the bridge serves this one page for each of them. */
export function adoptPageUrl(): void {
  const page = location.pathname.replace(/^\/+|\/+$/g, "")
  if (!page || page.startsWith("web")) return
  const hash = location.hash || `#${OLD_ROUTES[page] ?? `/${page}`}`
  history.replaceState(null, "", `/${location.search}${hash}`)
}
