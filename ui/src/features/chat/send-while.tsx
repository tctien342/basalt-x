// While a reply runs: the plain way to send, and beside it the choice of three.
import { useState, type ReactNode } from "react"
import { IconChevronDown } from "@tabler/icons-react"
import { Popover } from "radix-ui"
import { cn } from "cn"

import { Comes } from "@/components/motion/comes"
import { Button, type ButtonProps } from "@/components/ui/button"
import { KEYS, SENDS } from "./stacks"
import { SEND_MODES, type Mode } from "./steer"

export function Pop({ trigger, children, className, open, onOpenChange }: { trigger: ReactNode; children: ReactNode; className: string; open?: boolean; onOpenChange?(o: boolean): void }) {
  return (
    <Popover.Root open={open} onOpenChange={onOpenChange}>
      <Popover.Trigger asChild>{trigger}</Popover.Trigger>
      <Popover.Portal>
        <Popover.Content side="top" align="start" sideOffset={8} collisionPadding={8} className={cn("z-50 max-w-[calc(100vw-1rem)] origin-(--radix-popover-content-transform-origin) hud hud-solid shadow-float", className)}>
          <Comes kind="menu" />
          {children}
        </Popover.Content>
      </Popover.Portal>
    </Popover.Root>
  )
}

/** `children`: what the plain button shows; `label`: its name, when that is no text. `press`: it is no field's button, so the ways go by the mouse and not by Enter. */
export function SendWhile({ off, files, variant, label, press = false, note, children, onSend }: { off: boolean; files: boolean; variant?: ButtonProps["variant"]; label?: string; press?: boolean; note?: string; children: ReactNode; onSend(mode: Mode): void }) {
  const [open, setOpen] = useState(false)
  return (
    <div className="flex">
      <Button size="sm" variant={variant} disabled={off} aria-label={label} className="rounded-r-none" onClick={(e) => onSend(press && e.shiftKey ? "queue" : press && (e.ctrlKey || e.metaKey) ? "instant" : "next")}>{children}</Button>
      <Pop open={open} onOpenChange={setOpen} className="w-80 p-1"
        trigger={<Button size="sm" variant={variant} aria-label="Ways to send" className={cn("rounded-l-none px-1.5", variant === "primary" ? "border-l border-on-solid/30" : "border-l-0")}><IconChevronDown /></Button>}>
        {SEND_MODES.map((m) => (
          <button key={m} type="button" disabled={off} onClick={() => { setOpen(false); onSend(m) }} className="block w-full rounded-md px-2.5 py-2 text-left hover:bg-raised disabled:hover:bg-transparent">
            <span className="flex items-baseline gap-2 text-base font-medium">{SENDS[m].title}<kbd className="ml-auto font-sans text-xs font-normal text-fg-3">{press ? KEYS[m].replace(/^Enter/, "Click").replace("Enter", "click") : KEYS[m]}</kbd></span>
            <span className="block text-sm text-pretty text-fg-3">{files && m === "instant" ? "Files cannot go into a reply: this goes in as a message of its own once the text or the tool is done." : SENDS[m].about}</span>
          </button>
        ))}
        {note ? <p className="border-t border-line px-2.5 pt-2 pb-1.5 text-sm text-fg-3">{note}</p> : null}
      </Pop>
    </div>
  )
}
