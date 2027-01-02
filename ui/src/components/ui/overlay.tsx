import { useRef, useState, type ReactNode } from "react"
import { IconX } from "@tabler/icons-react"
import { cn } from "cn"
import { Dialog, DropdownMenu } from "radix-ui"

import { Comes } from "@/components/motion/comes"
import { besideSeat } from "./beside"
import { Button, IconButton } from "./button"

/** The dimmed page behind a dialog. `beside`: the page stays usable, so nothing catches the clicks. */
export function Scrim({ beside = false, className }: { beside?: boolean; className?: string }) {
  const look = cn("fixed inset-0 z-50 bg-[oklch(0_0_0/0.5)]", className)
  return beside ? <div aria-hidden="true" className={look}><Comes kind="scrim" /></div> : <Dialog.Overlay className={look}><Comes kind="scrim" /></Dialog.Overlay>
}

/** How wide a dialog may become, by what is in it; below that it fills the window but for a margin. No page sets a width of its own. */
const SIZES = {
  /** A question, or one or two fields. */ small: "max-w-112",
  /** A form, or a text to read. */ medium: "max-w-160",
  /** A picture or two things side by side. */ large: "max-w-240",
  /** An editor with its preview. */ full: "max-w-300",
}
export type Size = keyof typeof SIZES

interface OverlayProps { open: boolean; onOpenChange(open: boolean): void; title: ReactNode; description?: ReactNode; children?: ReactNode; footer?: ReactNode; size?: Size
  /** The chat stays usable while this is open: the focus is not kept in, and a click elsewhere does not close it. */
  beside?: boolean
}

/** The first field, else the dialog itself: not the Close button, whose tooltip would open and take the first Escape. */
function focusInside(e: Event) {
  e.preventDefault()
  if (document.activeElement?.closest("#quick-chat")) return          // opened by the chat while somebody types there
  const box = e.currentTarget as HTMLElement
  ;(box.querySelector<HTMLElement>("[autofocus], input:not([disabled]), textarea:not([disabled])") ?? box).focus()
}

const besides = {
  onInteractOutside: (e: Event) => e.preventDefault(),
  onEscapeKeyDown: (e: KeyboardEvent) => { if (e.target instanceof Element && e.target.closest("#quick-chat")) e.preventDefault() },
}

function Head({ title, description, beside }: Pick<OverlayProps, "title" | "description" | "beside">) {
  return (
    <header className="flex items-start gap-3 px-5 pt-4 pb-3">
      <div className="min-w-0 flex-1">
        <Dialog.Title className="text-lg font-semibold text-balance">{title}</Dialog.Title>
        {description ? <Dialog.Description className="mt-0.5 max-w-[62ch] text-sm text-pretty text-fg-3">{description}</Dialog.Description> : null}
      </div>
      {beside ? <span ref={besideSeat.ref} className="-my-1.5 shrink-0" /> : null}
      <Dialog.Close asChild><IconButton label="Close" size="sm" className="-mr-1.5"><IconX /></IconButton></Dialog.Close>
    </header>
  )
}

/** Esc in a search that has something in it empties that, and what is around it stays open. */
export const keepForSearch = (e: KeyboardEvent) => { if (e.target instanceof HTMLInputElement && e.target.type === "search" && e.target.value) e.preventDefault() }

/** A panel from the right, for forms and detail that belong to the page behind it. */
export function Sheet({ open, onOpenChange, title, description, children, footer, size = "small", beside = false }: OverlayProps) {
  return (
    <Dialog.Root open={open} onOpenChange={onOpenChange} modal={!beside}>
      <Dialog.Portal>
        <Scrim beside={beside} />
        <Dialog.Content onEscapeKeyDown={keepForSearch} {...(beside ? besides : {})} onOpenAutoFocus={focusInside} aria-describedby={description ? undefined : ""} className={cn("fixed inset-y-0 right-0 z-50 flex w-full flex-col border-l border-line bg-surface shadow-float", SIZES[size])}>
          <Comes kind="sheet" />
          <Head title={title} description={description} beside={beside} />
          <div className="min-h-0 flex-1 overflow-y-auto px-5 pb-5">{children}</div>
          {footer ? <footer className="flex items-center justify-end gap-2 max-sm:flex-wrap border-t border-line px-5 py-3">{footer}</footer> : null}
        </Dialog.Content>
      </Dialog.Portal>
    </Dialog.Root>
  )
}

export function Modal({ open, onOpenChange, title, description, children, footer, size = "small", tall = false, beside = false, returnTo }: OverlayProps & { /** Where the focus goes on closing, when that is not what opened it. */ returnTo?(): HTMLElement | null; /** As high as the window, whatever is in it: for what fills the room it gets. */ tall?: boolean }) {
  const opener = useRef<Element | null>(null)   // without a Trigger the focus would fall back to the page's top on closing
  return (
    <Dialog.Root open={open} onOpenChange={onOpenChange} modal={!beside}>
      <Dialog.Portal>
        <Scrim beside={beside} />
        <Dialog.Content onEscapeKeyDown={keepForSearch} {...(beside ? besides : {})} onOpenAutoFocus={(e) => { opener.current = document.activeElement; focusInside(e) }} onCloseAutoFocus={beside ? undefined : (e) => { e.preventDefault(); (returnTo?.() ?? opener.current as HTMLElement | null)?.focus?.() }} aria-describedby={description ? undefined : ""} className={cn("fixed top-1/2 left-1/2 z-50 flex w-[calc(100vw-2rem)] -translate-1/2 flex-col hud hud-solid shadow-float", SIZES[size], tall ? "h-[92dvh]" : "max-h-[85dvh]")}>
          <Comes kind="dialog" />
          <Head title={title} description={description} beside={beside} />
          {children ? <div className="min-h-0 flex-1 overflow-y-auto px-5 pb-4">{children}</div> : null}
          {footer ? <footer className="flex items-center justify-end gap-2 max-sm:flex-wrap px-5 pt-1 pb-4">{footer}</footer> : null}
        </Dialog.Content>
      </Dialog.Portal>
    </Dialog.Root>
  )
}

/** Asks before something that cannot simply be undone. `action` names the act ("Delete alias"), never "OK". */
export function Confirm({ open, onOpenChange, title, description, action, danger = true, onConfirm }: {
  open: boolean; onOpenChange(open: boolean): void; title: ReactNode; description: ReactNode; action: string; danger?: boolean
  /** Rejecting keeps the dialog open and shows the message. */
  onConfirm(): void | Promise<unknown>
}) {
  const [busy, setBusy] = useState(false), [error, setError] = useState("")
  const run = async () => {
    setBusy(true); setError("")
    try { await onConfirm(); onOpenChange(false) } catch (e) { setError(e instanceof Error ? e.message : String(e)) } finally { setBusy(false) }
  }
  return (
    <Modal open={open} onOpenChange={(o) => { if (!busy) { setError(""); onOpenChange(o) } }} title={title} description={description}
      footer={<><Button onClick={() => onOpenChange(false)} disabled={busy}>Cancel</Button><Button variant={danger ? "danger" : "primary"} onClick={() => void run()} disabled={busy}>{action}</Button></>}>
      {error ? <p role="alert" className="text-sm text-err">{error}</p> : null}
    </Modal>
  )
}

export interface MenuItem { label: ReactNode; icon?: ReactNode; onSelect(): void; danger?: boolean; disabled?: boolean; hint?: ReactNode }

/** Actions behind one trigger. `null` in items draws a line. */
export function Menu({ trigger, items, header, align = "end", side }: { trigger: ReactNode; items: (MenuItem | null)[]; header?: ReactNode; align?: "start" | "end"; side?: "top" | "bottom" | "right" }) {
  return (
    <DropdownMenu.Root>
      <DropdownMenu.Trigger asChild>{trigger}</DropdownMenu.Trigger>
      <DropdownMenu.Portal>
        <DropdownMenu.Content align={align} side={side} sideOffset={6} collisionPadding={8} className="z-50 max-h-(--radix-dropdown-menu-content-available-height) min-w-52 origin-(--radix-dropdown-menu-content-transform-origin) overflow-y-auto hud hud-solid p-1 shadow-float">
          <Comes kind="menu" />
          {header ? <div className="px-2.5 py-2">{header}</div> : null}
          {items.map((it, i) => it === null ? <DropdownMenu.Separator key={i} className="-mx-1 my-1 h-px bg-line" /> : (
            <DropdownMenu.Item key={i} disabled={it.disabled} onSelect={it.onSelect} className={cn("flex min-h-8 cursor-pointer items-center gap-2 rounded-md px-2.5 py-1 text-base outline-none data-disabled:cursor-not-allowed data-disabled:opacity-45 data-highlighted:bg-raised [&_svg]:size-4", it.danger ? "text-err" : "[&_svg]:text-fg-3")}>
              {it.icon}<span className="min-w-0 flex-1">{it.label}</span>{it.hint ? <span className="text-sm text-fg-3">{it.hint}</span> : null}
            </DropdownMenu.Item>
          ))}
        </DropdownMenu.Content>
      </DropdownMenu.Portal>
    </DropdownMenu.Root>
  )
}
