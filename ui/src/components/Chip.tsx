// Thin rectangular chip — the DESIGN.md §7 badge mapping (word + colour,
// never colour alone), ported from the vanilla console's .badge levels
// (serve/web/ui.css): ok keeps the structural border, warn/err/accent tint,
// weight is the aliases-table accent chip. Adapter chips render
// sentence-case 11px (aliases.css) — callers override via className.
import type { ComponentProps } from "react"

import { cva, type VariantProps } from "class-variance-authority"
import { cn } from "cn"

const chipVariants = cva(
  "inline-flex w-fit shrink-0 items-center gap-1 rounded-[3px] border border-border-line px-1.5 py-px font-mono text-[10.5px] font-medium uppercase leading-[1.5] tracking-[0.03em] whitespace-nowrap text-fg-2",
  {
    variants: {
      tone: {
        plain: "",
        ok: "text-ok",
        warn: "border-warn/40 bg-warn/10 text-warn",
        err: "border-transparent bg-err/10 text-err",
        accent: "border-transparent bg-accent/10 text-accent",
        weight: "border-accent/40 bg-accent/10 text-accent",
      },
    },
    defaultVariants: { tone: "plain" },
  },
)

export interface ChipProps extends ComponentProps<"span">, VariantProps<typeof chipVariants> {}

export function Chip({ className, tone, ...props }: ChipProps) {
  return <span data-slot="chip" className={cn(chipVariants({ tone }), className)} {...props} />
}
