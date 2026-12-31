import type { ReactNode } from "react"
import { Tooltip } from "radix-ui"

import { Comes } from "@/components/motion/comes"

export const TooltipProvider = Tooltip.Provider

/** A short hint on hover or focus. Never the only place a fact is shown. */
export function Tip({ label, children, side = "top" }: { label: ReactNode; children: ReactNode; side?: "top" | "right" | "bottom" | "left" }) {
  if (!label) return <>{children}</>
  return (
    <Tooltip.Root>
      <Tooltip.Trigger asChild>{children}</Tooltip.Trigger>
      <Tooltip.Portal>
        <Tooltip.Content side={side} sideOffset={6} collisionPadding={8}
          className="z-60 max-w-72 rounded-md bg-solid px-2.5 py-1.5 text-xs whitespace-pre-line text-on-solid shadow-float">
          <Comes kind="tip" />
          {label}
        </Tooltip.Content>
      </Tooltip.Portal>
    </Tooltip.Root>
  )
}
