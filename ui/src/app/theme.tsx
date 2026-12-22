import { IconDeviceDesktop, IconMoon, IconSun } from "@tabler/icons-react"

import { IconButton } from "@/components/ui/button"
import { useTheme } from "@/lib/theme"

const LOOK = { auto: { label: "Theme: follows the system", icon: <IconDeviceDesktop /> }, light: { label: "Theme: light", icon: <IconSun /> }, dark: { label: "Theme: dark", icon: <IconMoon /> } }

export function ThemeButton() {
  const { choice, cycle } = useTheme()
  return <IconButton label={LOOK[choice].label} onClick={cycle}>{LOOK[choice].icon}</IconButton>
}
