import type { ReactNode } from "react"
import { cn } from "cn"

import { Glider } from "@/components/motion"
import { Sideways } from "./sideways"

export interface Segment<T extends string> { value: T; label: ReactNode; count?: number | null }

/** One choice of a few that filters or switches the view beside it, on one line. */
export function Segmented<T extends string>({ label, value, onChange, options, className }: {
  label: string; value: T; onChange(value: T): void; options: readonly Segment<T>[]; className?: string
}) {
  return (
    <Sideways role="group" aria-label={label} at={value} className={cn("inline-flex rounded-md bg-raised", className)} row="gap-0.5 p-0.5">
      <Glider className="rounded-sm bg-surface shadow-[0_0_0_1px_var(--line-strong)]" />
      {options.map((o) => (
        <button key={o.value} type="button" data-on={o.value === value ? "" : undefined} aria-pressed={o.value === value} onClick={() => onChange(o.value)}
          className={cn("relative flex h-7 items-center gap-1.5 rounded-sm px-2.5 text-sm font-medium whitespace-nowrap max-sm:px-2 transition-colors", o.value === value ? "text-fg" : "text-fg-2 hover:text-fg")}>
          {o.label}
          {o.count != null ? <span className="num font-normal text-fg-3 max-sm:hidden">{o.count}</span> : null}
        </button>
      ))}
    </Sideways>
  )
}
