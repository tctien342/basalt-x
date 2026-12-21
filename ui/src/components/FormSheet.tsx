// Sheet (right) carries every form and drawer (DESIGN.md §7): alias editor,
// add-adapter, dream drawer, note reader on narrow screens. shadcn Sheet
// restyled onto the glass tokens; the body scrolls inside the sheet so the
// page never does.
import { type ReactNode } from "react"

import {
  Sheet,
  SheetContent,
  SheetDescription,
  SheetFooter,
  SheetHeader,
  SheetTitle,
} from "@/components/ui/sheet"

export interface FormSheetProps {
  open: boolean
  onOpenChange(open: boolean): void
  title: string
  description?: ReactNode
  /** Sticky actions at the sheet bottom (Save / Cancel / …). */
  footer?: ReactNode
  children: ReactNode
}

export function FormSheet({
  open,
  onOpenChange,
  title,
  description,
  footer,
  children,
}: FormSheetProps) {
  return (
    <Sheet open={open} onOpenChange={onOpenChange}>
      <SheetContent side="right" className="sm:max-w-md">
        <SheetHeader>
          <SheetTitle>{title}</SheetTitle>
          {description != null && <SheetDescription>{description}</SheetDescription>}
        </SheetHeader>
        <div className="min-h-0 flex-1 overflow-auto px-4">{children}</div>
        {footer != null && <SheetFooter>{footer}</SheetFooter>}
      </SheetContent>
    </Sheet>
  )
}