// Rich metadata (DESIGN.md §7): short hints are tooltips (hover/focus only);
// pinned detail expands INLINE UNDER ITS ROW and never covers neighbouring
// values — so InfoPopover is a disclosure, not a floating layer. The block
// geometry follows the owner-signed preview (.pop): accent-tinted line,
// surface-3 fill, mono body, uppercase title.
import { useId, useState, type ReactElement, type ReactNode } from "react"
import { IconInfoCircle } from "@tabler/icons-react"

import { Button } from "@/components/ui/button"
import { Tooltip, TooltipContent, TooltipProvider, TooltipTrigger } from "@/components/ui/tooltip"
import { t } from "@/lib/strings"
import { cn } from "cn"

export interface InfoPopoverProps {
  /** Uppercase title of the pinned block, e.g. "decode_mode · slot 1". */
  title: string
  /** The detail rows (mono metadata), shown under the row while open. */
  children: ReactNode
  /** Controlled open state; omit for internal state. */
  open?: boolean
  onOpenChange?(open: boolean): void
  className?: string
}

export function InfoPopover({ title, children, open: controlled, onOpenChange, className }: InfoPopoverProps) {
  const [internal, setInternal] = useState(false)
  const open = controlled ?? internal
  const setOpen = (next: boolean) => {
    setInternal(next)
    onOpenChange?.(next)
  }
  const contentId = useId()
  return (
    <div className={cn("flex min-w-0 flex-col items-start gap-1", className)}>
      <Button
        variant="ghost"
        size="icon-xs"
        aria-expanded={open}
        aria-controls={contentId}
        aria-label={t("info.details")}
        title={t("info.details")}
        onClick={() => setOpen(!open)}
      >
        <IconInfoCircle />
      </Button>
      {open && (
        <div id={contentId} className="pop-detail w-full p-2.5 font-mono text-[10px] text-fg-2">
          <div className="mb-1.5 text-[8.5px] font-medium uppercase tracking-[0.1em] text-fg-3">
            {title}
          </div>
          {children}
        </div>
      )}
    </div>
  )
}

/** Short hint affordance: tooltip only (hover/focus), never the sole carrier of state. */
export function InfoHint({ label, children }: { label: string; children: ReactElement }) {
  return (
    <TooltipProvider>
      <Tooltip>
        <TooltipTrigger asChild>{children}</TooltipTrigger>
        <TooltipContent>{label}</TooltipContent>
      </Tooltip>
    </TooltipProvider>
  )
}