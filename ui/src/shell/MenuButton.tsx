// The narrow-screen primary nav (<900px): ONE labelled menu button replacing
// the tab row — never both (DESIGN.md §3). Same TAB_META source as TabNav, so
// entries, badges and order stay in parity by construction.
import { useState } from "react"
import { Link, useLocation } from "react-router"
import { IconMenu } from "@tabler/icons-react"
import { cn } from "cn"

import { Button } from "@/components/ui/button"
import { Popover, PopoverContent, PopoverTrigger } from "@/components/ui/popover"
import { t } from "@/lib/strings"

import { CountBadge } from "./CountBadge"
import { TAB_LIST, tabFromPathname } from "./routes"
import { useShellState } from "./shellState"

export function MenuButton() {
  const [open, setOpen] = useState(false)
  const { counts } = useShellState()
  const location = useLocation()
  const active = tabFromPathname(location.pathname)

  return (
    <Popover open={open} onOpenChange={setOpen}>
      <PopoverTrigger asChild>
        <Button variant="outline" size="sm">
          <IconMenu data-icon="inline-start" />
          {t("shell.menu")}
        </Button>
      </PopoverTrigger>
      <PopoverContent align="start" className="w-[210px] gap-0 p-1.5">
        <nav aria-label={t("shell.sections")} className="flex flex-col">
          {TAB_LIST.map((meta) => {
            const isActive = meta.id === active
            return (
              <Link
                key={meta.id}
                to={meta.path}
                onClick={() => setOpen(false)}
                aria-current={isActive ? "page" : undefined}
                className={cn(
                  "flex items-center justify-between gap-2.5 rounded-[7px] px-2.5 py-2 font-sans text-[10px] font-medium uppercase tracking-[0.08em] text-fg-2 transition-colors hover:bg-surface-2 hover:text-fg",
                  isActive && "bg-accent/10 text-accent hover:bg-accent/10 hover:text-accent",
                )}
              >
                {t(meta.labelKey)}
                <CountBadge count={counts[meta.id] ?? 0} tone={meta.badgeTone ?? "default"} />
              </Link>
            )
          })}
        </nav>
      </PopoverContent>
    </Popover>
  )
}