import { useEffect, useMemo, useState, type ReactNode } from "react"
import { useNavigate } from "react-router"
import { Command } from "cmdk"
import { IconActivity, IconAdjustmentsHorizontal, IconAlertTriangle, IconArrowRight, IconPlus, IconPuzzle, IconSearch, IconStack2, IconSunMoon } from "@tabler/icons-react"
import { Dialog } from "radix-ui"

import { api } from "@/api/client"
import type { LoraAdapterRow, LoraAliasRow } from "@/api/types"
import { Comes } from "@/components/motion/comes"
import { Scrim } from "@/components/ui/overlay"
import { plain } from "@/lib/find"
import { useTheme } from "@/lib/theme"
import { useEngine } from "./engine"
import { LED } from "./last"
import { AREAS, type Area, type NavEntry } from "./routes"

const row = "group/row flex h-10 cursor-pointer items-center gap-3 rounded-md px-3 text-base data-[selected=true]:bg-raised [&_svg]:size-4.5 [&_svg]:shrink-0 [&_svg]:text-fg-3 data-[selected=true]:[&_svg]:text-ember"
const group = "[&_[cmdk-group-heading]]:px-3 [&_[cmdk-group-heading]]:pt-3 [&_[cmdk-group-heading]]:pb-1 [&_[cmdk-group-heading]]:text-xs [&_[cmdk-group-heading]]:text-fg-3"

/** The pages of an area, each with its views under it: found by its own name, that of its page and the ones it had before. A view named like its page is the page. */
export const placesIn = (area: Area) => area.entries.flatMap((n) => [
  { entry: n, to: n.to, label: n.label, value: n.label, page: "", icon: n.icon, keywords: [n.also ?? "", n.views?.find((v) => v.label === n.label)?.also ?? ""] },
  ...(n.views ?? []).filter((v) => v.label !== n.label).map((v) => ({ entry: undefined, to: v.to, label: v.label, value: v.label, page: n.label, icon: n.icon, keywords: [n.label, v.also ?? ""] })),
])

/** Every word typed must be in the entry; an entry whose name starts with them comes first. Letters scattered through a long name are no match. */
export function rank(value: string, search: string, keywords: string[] = []): number {
  const name = plain(value), all = `${name} ${plain(keywords.join(" "))}`, words = plain(search).split(/\s+/).filter(Boolean)
  if (!words.every((w) => all.includes(w))) return 0
  const first = words[0] ?? ""
  return name.startsWith(first) ? 1 : name.split(/[^\p{L}\p{N}]+/u).some((w) => w.startsWith(first)) ? 0.8 : name.includes(first) ? 0.6 : 0.3
}

interface Found { aliases: LoraAliasRow[]; adapters: LoraAdapterRow[]; settings: { key: string; label: string; line: string }[] }
const NOTHING: Found = { aliases: [], adapters: [], settings: [] }

/** What can be opened by name, read each time the window opens; what cannot be read is left out. */
function useFound(open: boolean): Found {
  const [found, setFound] = useState(NOTHING)
  useEffect(() => {
    if (!open) return
    let gone = false
    const put = (part: Partial<Found>) => { if (!gone) setFound((f) => ({ ...f, ...part })) }
    api.lora.aliases().then((r) => put({ aliases: r.aliases ?? [] }), () => {})
    api.lora.list().then((r) => put({ adapters: r.adapters ?? [] }), () => {})
    import("@/features/engine/settings-text").then((m) => put({ settings: Object.entries(m.SETTING_TEXT).map(([key, t]) => ({ key, label: t.label, line: t.line })) }), () => {})
    return () => { gone = true }
  }, [open])
  return found
}

export function Palette({ open, onOpenChange, whereTo }: { open: boolean; onOpenChange(open: boolean): void; whereTo(n: NavEntry): string }) {
  const navigate = useNavigate(), { cycle } = useTheme(), [query, setQuery] = useState(""), found = useFound(open), running = useEngine().frame?.live.slots?.active ?? 0
  useEffect(() => {
    const onKey = (e: KeyboardEvent) => { if ((e.metaKey || e.ctrlKey) && e.key.toLowerCase() === "k") { e.preventDefault(); onOpenChange(!open) } }
    window.addEventListener("keydown", onKey)
    return () => window.removeEventListener("keydown", onKey)
  }, [open, onOpenChange])
  const run = (f: () => unknown) => () => { onOpenChange(false); setQuery(""); void f() }, go = (to: string) => run(() => navigate(to))
  const q = query.trim()
  // the many settings only for a search
  const settings = useMemo(() => (q.length > 1 ? found.settings : []), [q, found.settings])
  return (
    <Dialog.Root open={open} onOpenChange={(o) => { onOpenChange(o); if (!o) setQuery("") }}>
      <Dialog.Portal>
        <Scrim />
        <Dialog.Content aria-describedby="" className="fixed top-[10dvh] left-1/2 z-50 w-[calc(100vw-2rem)] max-w-160 -translate-x-1/2 overflow-hidden hud hud-solid shadow-float">
          <Comes kind="dialog" />
          <Dialog.Title className="sr-only">Go to or do</Dialog.Title>
          <Command label="Go to or do" filter={rank}>
            <div className="flex items-center gap-3 border-b border-line px-4"><IconSearch aria-hidden="true" className="size-4.5 text-fg-3" />
              <Command.Input value={query} onValueChange={setQuery} placeholder="A page, an alias, a setting, words in your notes" className="h-14 min-w-0 flex-1 bg-transparent text-lg outline-none placeholder:text-fg-3" />
            </div>
            <Command.List className="max-h-[min(32rem,64dvh)] overflow-y-auto p-1.5">
              {AREAS.map((area) => (
                <Command.Group key={area.label ?? ""} heading={area.label} className={group}>
                  {placesIn(area).map((p) => <Item key={p.value} value={p.value} keywords={p.keywords} icon={p.icon} kind={p.to === "/requests" && running ? <span className="num text-ember">{running} running</span> : p.page} onSelect={p.entry ? run(() => navigate(whereTo(p.entry), { state: LED })) : go(p.to)}>{p.label}</Item>)}
                </Command.Group>
              ))}
              {found.aliases.length ? (
                <Command.Group heading="Aliases" className={group}>
                  {found.aliases.map((a) => a.name ? <Item key={a.name} value={a.name} keywords={["alias", a.display ?? ""]} icon={<IconStack2 />} kind={a.status === "testing" ? "Testing" : a.display && a.display !== a.name ? a.display : "Alias"} onSelect={go(a.protected ? "/models" : `/models/aliases/${encodeURIComponent(a.name)}`)}>{a.name}</Item> : null)}
                </Command.Group>
              ) : null}
              {found.adapters.length ? (
                <Command.Group heading="Adapters" className={group}>
                  {found.adapters.map((a) => a.id ? <Item key={a.id} value={`${a.id} adapter`} icon={<IconPuzzle />} kind="Adapter" onSelect={go("/models/adapters")}>{a.id}</Item> : null)}
                </Command.Group>
              ) : null}
              {settings.length ? (
                <Command.Group heading="Settings" className={group}>
                  {settings.map((s) => <Item key={s.key} value={`${s.label} ${s.key}`} icon={<IconAdjustmentsHorizontal />} kind={<span className="max-sm:hidden">{s.line}</span>} onSelect={go(`/engine/settings?q=${encodeURIComponent(s.label)}`)}>{s.label}</Item>)}
                </Command.Group>
              ) : null}
              <Command.Group heading="Do" className={group}>
                {q ? <Item value={`search notes ${q}`} icon={<IconSearch />} onSelect={go(`/notes?q=${encodeURIComponent(q)}`)}>Search notes for “{q}”</Item> : null}
                {q ? <Item value={`find in the log ${q}`} icon={<IconActivity />} onSelect={go(`/engine/log?q=${encodeURIComponent(q)}`)}>Find “{q}” in the log</Item> : null}
                <Item value="new chat" icon={<IconPlus />} onSelect={go("/chat?new=1")}>New chat</Item>
                <Item value="new note" icon={<IconPlus />} onSelect={go("/notes?new=1")}>New note</Item>
                <Item value="new alias" icon={<IconPlus />} onSelect={go("/models/aliases/new")}>New alias</Item>
                <Item value="new tool" icon={<IconPlus />} onSelect={go("/tools/new")}>New tool</Item>
                <Item value="new thinking template" icon={<IconPlus />} onSelect={go("/thinking/new")}>New thinking template</Item>
                <Item value="new chat template" keywords={["jinja", "prompt"]} icon={<IconPlus />} onSelect={go("/templates?new=1")}>New chat template</Item>
                <Item value="show errors in the log" icon={<IconAlertTriangle />} onSelect={go("/engine/log?show=err")}>Show errors in the log</Item>
                <Item value="change theme light dark" icon={<IconSunMoon />} onSelect={run(cycle)}>Change theme</Item>
              </Command.Group>
            </Command.List>
            <p aria-hidden="true" className="flex gap-4 border-t border-line px-4 py-2 text-xs text-fg-3 max-sm:hidden"><span>↑ ↓ to choose</span><span>Enter to open</span><span>Esc to close</span></p>
          </Command>
        </Dialog.Content>
      </Dialog.Portal>
    </Dialog.Root>
  )
}

function Item({ value, keywords, icon, kind, onSelect, children }: { value: string; keywords?: string[]; icon: ReactNode; kind?: ReactNode; onSelect(): void; children: ReactNode }) {
  return (
    <Command.Item value={value} keywords={keywords} onSelect={onSelect} className={row}>
      {icon}<span className="shrink-0 max-w-[75%] truncate">{children}</span>
      <span className="ml-auto min-w-0 truncate text-sm text-fg-3">{kind}</span>
      <IconArrowRight aria-hidden="true" className="opacity-0 group-data-[selected=true]/row:opacity-100" />
    </Command.Item>
  )
}
