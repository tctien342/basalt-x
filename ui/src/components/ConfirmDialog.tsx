// Confirm vs form (DESIGN.md §7): the Modal confirms every destructive or
// one-shot action. shadcn Dialog restyled onto the glass tokens — the panel
// geometry follows the owner-signed preview (≈430px, title + body + two
// buttons). Confirming closes the dialog; callers keep their own state.
import { type ReactNode } from "react"

import { Button } from "@/components/ui/button"
import {
  Dialog,
  DialogContent,
  DialogDescription,
  DialogFooter,
  DialogHeader,
  DialogTitle,
} from "@/components/ui/dialog"
import { t } from "@/lib/strings"

export interface ConfirmDialogProps {
  open: boolean
  onOpenChange(open: boolean): void
  title: string
  description?: ReactNode
  confirmLabel?: string
  cancelLabel?: string
  /** Destructive actions render the confirm button in the --err ink. */
  destructive?: boolean
  onConfirm(): void
}

export function ConfirmDialog({
  open,
  onOpenChange,
  title,
  description,
  confirmLabel,
  cancelLabel,
  destructive = false,
  onConfirm,
}: ConfirmDialogProps) {
  return (
    <Dialog open={open} onOpenChange={onOpenChange}>
      <DialogContent className="sm:max-w-[430px]">
        <DialogHeader>
          <DialogTitle>{title}</DialogTitle>
          {description != null && <DialogDescription>{description}</DialogDescription>}
        </DialogHeader>
        <DialogFooter>
          <Button variant="outline" onClick={() => onOpenChange(false)}>
            {cancelLabel ?? t("confirm.cancel")}
          </Button>
          <Button
            variant={destructive ? "destructive" : "default"}
            onClick={() => {
              onConfirm()
              onOpenChange(false)
            }}
          >
            {confirmLabel ?? t("confirm.ok")}
          </Button>
        </DialogFooter>
      </DialogContent>
    </Dialog>
  )
}