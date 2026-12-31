import { useState } from "react"
import { Link } from "react-router"
import { IconDots, IconX } from "@tabler/icons-react"
import { cn } from "cn"
import { Dialog } from "radix-ui"

import { Glider } from "@/components/motion"
import { Comes } from "@/components/motion/comes"
import { IconButton } from "@/components/ui/button"
import { Scrim } from "@/components/ui/overlay"
import { LED } from "./last"
import { AREAS, type NavEntry } from "./routes"

/** What stands in the bar itself; everything else is behind More, in the areas of the menu. */
const IN_BAR = ["/", "/chat", "/requests", "/engine"]
const ALL = AREAS.flatMap((a) => a.entries), BAR = IN_BAR.map((to) => ALL.find((n) => n.to === to)!)
const REST = AREAS.map((a) => ({ label: a.label, entries: a.entries.filter((n) => !IN_BAR.includes(n.to)) })).filter((a) => a.entries.length)

const cell = (on: boolean) => cn("relative flex h-14 min-w-0 flex-1 flex-col items-center justify-center gap-0.5 text-xs [&_svg]:size-5.5", on ? "font-medium text-fg [&_svg]:text-ember" : "text-fg-3")

/** The menu of a phone, at the foot of the window. */
export function PhoneBar({ here, running, whereTo }: { here: NavEntry | undefined; running: number; whereTo(n: NavEntry): string }) {
  const [open, setOpen] = useState(false), behind = !!here && !BAR.includes(here)
  return (
    <nav aria-label="Pages" className="relative flex shrink-0 border-t border-line bg-surface/95 pb-[env(safe-area-inset-bottom)] md:hidden">
      <Glider className="before:absolute before:inset-x-4 before:top-0 before:h-0.5 before:bg-ember" />
      {BAR.map((n) => (
        <Link key={n.to} to={whereTo(n)} state={LED} data-on={n === here ? "" : undefined} aria-current={n === here ? "page" : undefined} className={cell(n === here)}>
          {n.icon}{n.label}
          {n.to === "/requests" && running ? <span className="num absolute top-1.5 left-1/2 ml-3 text-xs font-semibold text-ember" aria-label={`${running} running`}>{running}</span> : null}
        </Link>
      ))}
      <Dialog.Root open={open} onOpenChange={setOpen}>
        <Dialog.Trigger data-on={behind ? "" : undefined} aria-label={behind ? `More pages, ${here.label} is open` : "More pages"} className={cell(behind)}><IconDots />More</Dialog.Trigger>
        <Dialog.Portal>
          <Scrim className="md:hidden" />
          <Dialog.Content aria-describedby={undefined} tabIndex={-1} onOpenAutoFocus={(e) => { e.preventDefault(); (e.currentTarget as HTMLElement).focus() }} className="fixed inset-x-0 bottom-0 z-50 max-h-[85dvh] overflow-y-auto hud hud-solid px-3 pt-3 pb-[calc(1rem+env(safe-area-inset-bottom))] shadow-float outline-none md:hidden">
            <Comes kind="foot" />
            <header className="flex items-center justify-between pl-3"><Dialog.Title className="text-lg font-semibold">More pages</Dialog.Title><Dialog.Close asChild><IconButton label="Close"><IconX /></IconButton></Dialog.Close></header>
            {REST.map((a) => (
              <section key={a.label} aria-label={a.label} className="mt-2 border-t border-line pt-2 first-of-type:border-0 first-of-type:pt-0">
                <h3 className="px-3 py-1 text-xs text-fg-3">{a.label}</h3>
                {a.entries.map((n) => (
                  <Link key={n.to} to={whereTo(n)} state={LED} onClick={() => setOpen(false)} aria-current={n === here ? "page" : undefined} className={cn("flex min-h-12 items-center gap-3 rounded-md px-3 py-1.5 [&_svg]:size-5 [&_svg]:shrink-0", n === here ? "bg-raised [&_svg]:text-ember" : "[&_svg]:text-fg-3")}>
                    {n.icon}
                    <span className="min-w-0"><span className="block font-medium">{n.label}</span>{n.views ? <span className="block text-sm text-fg-3">{n.views.map((v) => v.label).join(", ")}</span> : null}</span>
                  </Link>
                ))}
              </section>
            ))}
          </Dialog.Content>
        </Dialog.Portal>
      </Dialog.Root>
    </nav>
  )
}
