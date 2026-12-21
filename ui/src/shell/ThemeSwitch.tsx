// The theme cycle button (vanilla shell.js parity): auto → light → dark.
// The icon shows what is on screen; the label states the current choice and
// the next step, including the resolved value while on "auto".
import { IconMoon, IconSun } from "@tabler/icons-react"

import { Button } from "@/components/ui/button"
import { t } from "@/lib/strings"
import { nextTheme, useTheme } from "@/lib/theme"

export function ThemeSwitch() {
  const { choice, resolved, cycle } = useTheme()
  const label = t("theme.switch", {
    choice: choice === "auto" ? `auto (${resolved})` : choice,
    next: nextTheme(choice),
  })
  return (
    <Button variant="ghost" size="icon-sm" onClick={cycle} aria-label={label} title={label}>
      {resolved === "light" ? <IconSun /> : <IconMoon />}
    </Button>
  )
}