import type { ReactNode } from "react"
import { IconActivity, IconAdjustmentsHorizontal, IconBook2, IconBulb, IconColumns3, IconLayoutDashboard, IconMessageCircle, IconStack2, IconTool } from "@tabler/icons-react"

/** One view of a page, with an address of its own. */
export interface View {
  to: string; label: string
  /** Other words that find it in Go to, such as the name it had before. */ also?: string
  /** What is opened from it stands under this address and has a head of its own (one alias, one skill). */ detail?: string
  /** From 1024 px on its list stands beside what is open, so the head of the page stays there too. */ beside?: boolean
  /** It stays as it was left while another page is open (`kept.tsx`). For lists and figures; not for what holds unsaved text, a stream or a canvas in use. */ kept?: boolean
}
export interface NavEntry { to: string; label: string; icon: ReactNode; also?: string; views?: readonly View[]; /** As for a view, for one without views. */ kept?: boolean }
export interface Area { label?: string; entries: readonly NavEntry[] }

/** The one list behind the menu, the phone bar, the views of a page, the title of the window and Go to. */
export const AREAS: readonly Area[] = [
  { entries: [{ to: "/", label: "Overview", icon: <IconLayoutDashboard /> }] },
  { label: "Use", entries: [
    { to: "/chat", label: "Chat", kept: true, icon: <IconMessageCircle /> },
    { to: "/compare", label: "Comparison", icon: <IconColumns3 />, also: "comparison compare aliases" },
  ] },
  { label: "Build", entries: [
    { to: "/models", label: "Models", icon: <IconStack2 />, views: [
      { to: "/models", label: "Aliases", kept: true, detail: "/models/aliases/" },
      { to: "/models/adapters", label: "Adapters", kept: true, also: "lora" },
      { to: "/models/training", label: "Training", detail: "/models/training/" },
    ] },
    { to: "/thinking", label: "Prompting", icon: <IconBulb />, views: [
      { to: "/thinking", label: "Thinking", kept: true, also: "thinking studio templates", detail: "/thinking/" },
      { to: "/templates", label: "Chat templates", also: "template studio jinja", detail: "/templates/", beside: true },
    ] },
    { to: "/tools", label: "Tools", icon: <IconTool />, views: [
      { to: "/tools", label: "Tools", kept: true, detail: "/tools/" },
      { to: "/skills", label: "Skills", kept: true, also: "skill studio", detail: "/skills/" },
      { to: "/tools/runs", label: "Runs", kept: true, also: "tool runs" },
      { to: "/tools/shared", label: "Shared state", also: "shared state of the tools" },
    ] },
    { to: "/notes", label: "Knowledge", icon: <IconBook2 />, views: [
      { to: "/notes", label: "Notes" },
      { to: "/knowledge", label: "Sources", kept: true, also: "knowledge packs documentation", detail: "/knowledge/" },
    ] },
  ] },
  { label: "Run", entries: [
    { to: "/requests", label: "Requests", icon: <IconActivity />, views: [
      { to: "/requests", label: "Requests" },
      { to: "/requests/sessions", label: "Sessions", also: "conversations" },
    ] },
    { to: "/engine", label: "Engine", icon: <IconAdjustmentsHorizontal />, views: [
      { to: "/engine", label: "Control" },
      { to: "/engine/settings", label: "Settings", kept: true },
      { to: "/engine/cache", label: "Cache", kept: true, also: "cache prune" },
      { to: "/engine/benchmark", label: "Benchmark", kept: true },
      { to: "/engine/profile", label: "Profile", kept: true },
      { to: "/engine/log", label: "Log" },
    ] },
  ] },
]

const under = (to: string, path: string) => path === to || (to !== "/" && path.startsWith(`${to}/`))

export interface At { entry: NavEntry; view?: View; /** Something opened from the view: the page's own head makes room for its. */ detail: boolean }

/** Which entry of the menu and which view an address belongs to: the longest one that it starts with. */
export function placeOf(path: string): At | undefined {
  let best: At | undefined, long = 0
  for (const entry of AREAS.flatMap((a) => a.entries)) for (const v of entry.views ?? [entry]) {
    if (!under(v.to, path) || v.to.length <= long) continue
    const view = entry.views ? (v as View) : undefined
    long = v.to.length
    best = { entry, view, detail: !!view?.detail && path.startsWith(view.detail) && path.length > view.detail.length }
  }
  return best
}

export const titleOf = (path: string): string => {
  const at = placeOf(path)
  return [at?.view && at.view.label !== at.entry.label ? at.view.label : "", at?.entry.label, "Basalt-X"].filter(Boolean).join(" · ")
}

/** Hash routes and page URLs of the earlier console, still in bookmarks. */
export const OLD_ROUTES: Readonly<Record<string, string>> = {
  overview: "/", console: "/", monitor: "/requests", "api-monitor": "/requests", "monitor.html": "/requests", lora: "/models/adapters", aliases: "/models",
}

/** Views that went to another page on 2026-12-31. What stands behind such an address (a name, an id, a query) goes along. */
export const MOVED: Readonly<Record<string, string>> = { "/models/knowledge": "/knowledge", "/models/skills": "/skills", "/cache": "/engine/cache" }

/** Where an address that is no longer in use leads now. */
export function movedTo(path: string): string | undefined {
  const old = Object.keys(MOVED).find((m) => under(m, path))
  return old ? MOVED[old] + path.slice(old.length) : OLD_ROUTES[path.slice(1)]
}

/** Page URLs become hash routes before the router starts: the bridge serves this one page for each of them. */
export function adoptPageUrl(): void {
  const page = location.pathname.replace(/^\/+|\/+$/g, "")
  if (!page || page.startsWith("web")) return
  const hash = location.hash || `#${OLD_ROUTES[page] ?? `/${page}`}`
  history.replaceState(null, "", `/${location.search}${hash}`)
}
