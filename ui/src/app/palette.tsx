import { useEffect, useState } from "react"
import { useNavigate } from "react-router"
import { Command } from "cmdk"
import { IconBrain, IconPlus, IconSearch, IconSunMoon } from "@tabler/icons-react"
import { Dialog } from "radix-ui"

import { useTheme } from "@/lib/theme"
import { NAV } from "./routes"

const row = "flex h-10 cursor-pointer items-center gap-3 rounded-md px-3 text-base data-[selected=true]:bg-raised [&_svg]:size-4.5 [&_svg]:text-fg-3"
const group = "[&_[cmdk-group-heading]]:px-3 [&_[cmdk-group-heading]]:pt-2 [&_[cmdk-group-heading]]:pb-1 [&_[cmdk-group-heading]]:text-xs [&_[cmdk-group-heading]]:text-fg-3"

export function Palette({ open, onOpenChange }: { open: boolean; onOpenChange(open: boolean): void }) {
  const navigate = useNavigate(), { cycle } = useTheme(), [query, setQuery] = useState("")
  useEffect(() => {
    const onKey = (e: KeyboardEvent) => { if ((e.metaKey || e.ctrlKey) && e.key.toLowerCase() === "k") { e.preventDefault(); onOpenChange(!open) } }
    window.addEventListener("keydown", onKey)
    return () => window.removeEventListener("keydown", onKey)
  }, [open, onOpenChange])
  const run = (f: () => unknown) => () => { onOpenChange(false); setQuery(""); void f() }
  const q = query.trim()
  return (
    <Dialog.Root open={open} onOpenChange={(o) => { onOpenChange(o); if (!o) setQuery("") }}>
      <Dialog.Portal>
        <Dialog.Overlay className="fixed inset-0 z-50 bg-[oklch(0_0_0/0.5)] animate-in fade-in-0 duration-100" />
        <Dialog.Content aria-describedby="" className="fixed top-[14dvh] left-1/2 z-50 w-[calc(100vw-2rem)] max-w-140 -translate-x-1/2 overflow-hidden rounded-lg border border-line-strong bg-surface shadow-float animate-in fade-in-0 zoom-in-98 duration-100">
          <Dialog.Title className="sr-only">Go to or do</Dialog.Title>
          <Command label="Go to or do">
            <div className="flex items-center gap-3 border-b border-line px-4"><IconSearch aria-hidden="true" className="size-4.5 text-fg-3" />
              <Command.Input value={query} onValueChange={setQuery} placeholder="Go to a page or search notes" className="h-12 flex-1 bg-transparent text-lg outline-none placeholder:text-fg-3" />
            </div>
            <Command.List className="max-h-80 overflow-y-auto p-1.5">
              <Command.Group heading="Pages" className={group}>
                {NAV.map((n) => <Command.Item key={n.to} value={n.label} className={row} onSelect={run(() => navigate(n.to))}>{n.icon}{n.label}</Command.Item>)}
              </Command.Group>
              <Command.Group heading="Actions" className={group}>
                {q ? <Command.Item value={`search notes ${q}`} className={row} onSelect={run(() => navigate(`/notes?q=${encodeURIComponent(q)}`))}><IconSearch />Search notes for “{q}”</Command.Item> : null}
                <Command.Item value="new chat" className={row} onSelect={run(() => navigate("/chat?new=1"))}><IconPlus />New chat</Command.Item>
                <Command.Item value="new note" className={row} onSelect={run(() => navigate("/notes?new=1"))}><IconPlus />New note</Command.Item>
                <Command.Item value="skills library" className={row} onSelect={run(() => navigate("/models/skills"))}><IconBrain />Skills library</Command.Item>
                <Command.Item value="change theme light dark" className={row} onSelect={run(cycle)}><IconSunMoon />Change theme</Command.Item>
              </Command.Group>
            </Command.List>
          </Command>
        </Dialog.Content>
      </Dialog.Portal>
    </Dialog.Root>
  )
}
