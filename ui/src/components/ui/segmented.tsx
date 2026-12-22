import type { ReactNode } from "react"
import { cn } from "cn"

export interface Segment<T extends string> { value: T; label: ReactNode; count?: number | null }

/** One choice of a few that filters or switches the view beside it. */
export function Segmented<T extends string>({ label, value, onChange, options, className }: {
  label: string; value: T; onChange(value: T): void; options: readonly Segment<T>[]; className?: string
}) {
  return (
    <div role="group" aria-label={label} className={cn("inline-flex max-w-full gap-0.5 overflow-x-auto rounded-md bg-raised p-0.5", className)}>
      {options.map((o) => (
        <button key={o.value} type="button" aria-pressed={o.value === value} onClick={() => onChange(o.value)}
          className={cn("flex h-7 items-center gap-1.5 rounded-sm px-2.5 text-sm font-medium whitespace-nowrap transition-colors", o.value === value ? "bg-surface text-fg shadow-[0_0_0_1px_var(--line-strong)]" : "text-fg-2 hover:text-fg")}>
          {o.label}
          {o.count != null ? <span className="num font-normal text-fg-3">{o.count}</span> : null}
        </button>
      ))}
    </div>
  )
}
