import { cn } from "cn"

// The count badge shared by both navs (DESIGN.md §3: tabs carry small count
// badges). Rendered only where a count exists — the slot, not the number, is
// the contract; features decide what to count.
export function CountBadge({
  count,
  tone = "default",
  className,
}: {
  count: number
  tone?: "default" | "warn"
  className?: string
}) {
  if (count <= 0) return null
  return (
    <span
      data-slot="count-badge"
      className={cn(
        "grid h-[15px] min-w-[15px] place-items-center rounded-[4px] border px-1 font-mono text-[9px] font-medium",
        tone === "warn"
          ? "border-warn/40 bg-warn/20 text-warn"
          : "border-border-line bg-surface-3 text-fg-2",
        className,
      )}
    >
      {count > 99 ? "99+" : count}
    </span>
  )
}