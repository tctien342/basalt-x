// The one glass bar (DESIGN.md §3): wordmark, ONE primary nav per breakpoint
// (flat tabs ≥900px, the labelled menu below — never both), live status,
// theme switch and the palette trigger.
import { type RefObject } from "react"
import { Link } from "react-router"
import { IconSearch } from "@tabler/icons-react"

import { Button } from "@/components/ui/button"
import { t } from "@/lib/strings"
import { useMediaQuery } from "@/lib/useMediaQuery"

import { LiveStatus } from "./LiveStatus"
import { MenuButton } from "./MenuButton"
import { TabNav } from "./TabNav"
import { ThemeSwitch } from "./ThemeSwitch"

/** The nav breakpoint from DESIGN.md §3: below this, tabs become the menu. */
export const WIDE_NAV_QUERY = "(min-width: 900px)"

export function TopBar({
  onOpenPalette,
  paletteTriggerRef,
}: {
  onOpenPalette(): void
  paletteTriggerRef: RefObject<HTMLButtonElement | null>
}) {
  const wide = useMediaQuery(WIDE_NAV_QUERY)
  return (
    <header className="glass-bar relative z-30 flex h-11 flex-none items-center gap-[18px] px-3.5">
      <Link
        to="/"
        aria-label={t("app.home")}
        className="flex items-center gap-[7px] font-mono text-[11px] font-semibold uppercase tracking-[0.12em] text-accent"
      >
        <WordmarkGlyph />
        {t("app.wordmark")}
      </Link>
      {wide ? <TabNav /> : <MenuButton />}
      <span className="flex-1" aria-hidden="true" />
      <LiveStatus />
      <ThemeSwitch />
      <Button
        ref={paletteTriggerRef}
        variant="ghost"
        size="icon-sm"
        onClick={onOpenPalette}
        aria-label={t("palette.open")}
        title={t("palette.open")}
      >
        <IconSearch />
      </Button>
    </header>
  )
}

/** The owner-signed mark from docs/plans/javis-ui-preview.html: diamond in diamond. */
function WordmarkGlyph() {
  return (
    <svg
      viewBox="0 0 24 24"
      fill="none"
      stroke="currentColor"
      strokeWidth={2}
      aria-hidden="true"
      className="size-3"
    >
      <path d="M12 2l10 10-10 10L2 12z" />
      <path d="M12 8l4 4-4 4-4-4z" fill="currentColor" stroke="none" />
    </svg>
  )
}