/** The client that asked, by its logo in the colour of the text around it. The logos and their licences: `logos/`. */
import { cn } from "cn"

import type { Who } from "@/api/types"
import { logoOf } from "./logos"

/** `silent`: its name stands beside it already. */
export function Logo({ who, silent = false, className }: { who?: Who; silent?: boolean; className?: string }) {
  if (!who) return null
  const mask = `url("${logoOf(who)}") center / contain no-repeat`
  return <span {...(silent ? { "aria-hidden": true } : { role: "img", "aria-label": who.name, title: who.version ? `${who.name} ${who.version}` : who.name })} className={cn("inline-block size-4 shrink-0 bg-current", className)} style={{ mask, WebkitMask: mask }} />
}
