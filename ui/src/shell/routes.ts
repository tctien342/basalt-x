// The shell's single route source (plan Task 1 steps 3/5): TabNav, MenuButton
// and the command palette all render from TAB_META — one list, three surfaces,
// parity by construction. Paths are the handler-served page URLs where one
// exists (/, /api-monitor, /notes); the rest are SPA routes.
import type { StringKey } from "@/lib/strings"

export const TABS = ["overview", "monitor", "notes", "lora", "aliases", "chat"] as const
export type TabId = (typeof TABS)[number]

export interface TabMeta {
  readonly id: TabId
  readonly labelKey: StringKey
  /** The canonical path nav links point at. */
  readonly path: string
  /** The count badge's emphasis: the monitor's in-flight count warns (DESIGN.md §3). */
  readonly badgeTone?: "default" | "warn"
}

export const TAB_META: Record<TabId, TabMeta> = {
  overview: { id: "overview", labelKey: "shell.tab.overview", path: "/" },
  monitor: { id: "monitor", labelKey: "shell.tab.monitor", path: "/api-monitor", badgeTone: "warn" },
  notes: { id: "notes", labelKey: "shell.tab.notes", path: "/notes" },
  lora: { id: "lora", labelKey: "shell.tab.lora", path: "/lora" },
  aliases: { id: "aliases", labelKey: "shell.tab.aliases", path: "/aliases" },
  chat: { id: "chat", labelKey: "shell.tab.chat", path: "/chat" },
}

/** The ordered nav entries — the one list every surface maps over. */
export const TAB_LIST: readonly TabMeta[] = TABS.map((id) => TAB_META[id])

// Legacy hash aliases (serve/web/shell.js ALIASES): the old deep links keep
// working — #api-monitor and #requests are the monitor, #console the overview.
export const HASH_ALIASES: Record<string, TabId> = {
  "api-monitor": "monitor",
  requests: "monitor",
  console: "overview",
}

/**
 * The tab a legacy hash points at, plus the remaining sub-route ("notes" from
 * "#notes/mistakes/3"). Null when the hash names no known tab.
 */
export function tabFromHash(hash: string): { tab: TabId; rest: string } | null {
  const bare = hash.replace(/^#\/?/, "")
  const head = bare.split("/")[0]?.toLowerCase() ?? ""
  if (!head) return null
  const id = HASH_ALIASES[head] ?? head
  return (TABS as readonly string[]).includes(id) ? { tab: id as TabId, rest: bare } : null
}

const PATH_TABS: Record<string, TabId> = {
  "": "overview",
  "/": "overview",
  "/api-monitor": "monitor",
  "/monitor.html": "monitor",
  "/notes": "notes",
  "/lora": "lora",
  "/aliases": "aliases",
  "/chat": "chat",
}

/** The tab a pathname routes to; null when it is not a console page (404). */
export function tabFromPathname(pathname: string): TabId | null {
  const normalized = pathname.replace(/\/+$/, "") || "/"
  return PATH_TABS[normalized] ?? null
}