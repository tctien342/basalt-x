// The wide-screen primary nav (DESIGN.md §3/§7): flat uppercase tabs with
// count badges, selected = mint text + 1px mint underline, never pills.
// Arrow keys move between tabs and wrap, focusing the target (ported from
// serve/web/shell.js). The entries come from routes.ts — the same list the
// menu and the palette render.
import { useRef, type KeyboardEvent } from "react"
import { Link, useLocation } from "react-router"
import { cn } from "cn"

import { t } from "@/lib/strings"

import { CountBadge } from "./CountBadge"
import { TAB_LIST, tabFromPathname } from "./routes"
import { useShellState } from "./shellState"

export function TabNav() {
  const { counts } = useShellState()
  const location = useLocation()
  const active = tabFromPathname(location.pathname)
  const linksRef = useRef<(HTMLAnchorElement | null)[]>([])

  const onKeyDown = (event: KeyboardEvent<HTMLElement>) => {
    const deltas: Record<string, number> = { ArrowRight: 1, ArrowLeft: -1 }
    let target: number | null = null
    if (event.key === "Home") target = 0
    else if (event.key === "End") target = TAB_LIST.length - 1
    else if (event.key in deltas) {
      const current = TAB_LIST.findIndex((meta) => meta.id === active)
      const from = current < 0 ? 0 : current
      target = (from + deltas[event.key] + TAB_LIST.length) % TAB_LIST.length
    }
    if (target === null) return
    event.preventDefault()
    const link = linksRef.current[target]
    link?.focus()
    link?.click() // the router follows the click; focus lands on the target tab
  }

  return (
    <nav
      aria-label={t("shell.sections")}
      className="flex h-full items-stretch gap-1"
      onKeyDown={onKeyDown}
    >
      {TAB_LIST.map((meta, index) => {
        const isActive = meta.id === active
        return (
          <Link
            key={meta.id}
            to={meta.path}
            ref={(node) => {
              linksRef.current[index] = node
            }}
            aria-current={isActive ? "page" : undefined}
            className={cn(
              "flex h-full items-center gap-1.5 border-b border-transparent px-2.5 font-sans text-[10px] font-medium uppercase tracking-[0.08em] text-fg-3 transition-colors hover:text-fg-2",
              isActive && "border-accent text-accent hover:text-accent",
            )}
          >
            {t(meta.labelKey)}
            <CountBadge count={counts[meta.id] ?? 0} tone={meta.badgeTone ?? "default"} />
          </Link>
        )
      })}
    </nav>
  )
}