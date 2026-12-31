import { useId, useRef, useState, type KeyboardEvent, type ReactNode } from "react"
import { IconCheck, IconChevronDown, IconSearch } from "@tabler/icons-react"
import { cn } from "cn"
import { Command } from "cmdk"
import { Popover } from "radix-ui"

import { Comes } from "@/components/motion/comes"
import { plain } from "@/lib/find"
import { box } from "./fields"

export interface Option { value: string; title: string; /** What picking it means, in a line or two. */ about?: ReactNode; /** Options with the same group stand together under this heading. */ group?: string; disabled?: boolean }

/** From this many on, the list has a search. */
const SEARCH_FROM = 9
/** Those with every word of `query` in their title, value, group or description; accents and case do not matter. */
export function matching(options: readonly Option[], query: string): Option[] {
  const words = plain(query).split(/\s+/).filter(Boolean)
  return options.filter((o) => { const text = plain([o.title, o.value, o.group, typeof o.about === "string" ? o.about : ""].join(" ")); return words.every((w) => text.includes(w)) })
}

/**
 * One of a list: each option has a title and, where there is something to say, a description. A long list can be searched; in a short one a
 * letter goes to the next title that begins with it. `value` that no option has shows `placeholder`, so a list that only adds things has value "".
 */
export function Select({ value, onChange, ...props }: Shared & { value: string; onChange(value: string): void }) {
  const now = props.options.find((o) => o.value === value)
  return <List {...props} title={now?.title} at={now} value={value} chosen={(o) => o.value === value} choose={(o) => { if (o.value !== value) onChange(o.value) }} />
}

/** Any number of a list, `most` of them at the most. The list stays open; an option with value "" stands for none and takes the others away. */
export function SelectMany({ value, onChange, most = Infinity, ...props }: Shared & { value: readonly string[]; onChange(value: string[]): void; most?: number }) {
  const { options } = props, chosen = (o: Option) => (o.value ? value.includes(o.value) : !value.length), on = value.flatMap((v) => options.find((o) => o.value === v)?.title ?? v), full = value.length >= most
  return <List {...props} many options={full ? options.map((o) => (o.value && !chosen(o) ? { ...o, disabled: true } : o)) : options} at={options.find(chosen)} value={value.join(",")}
    title={on.length > 1 ? `${on.length}: ${on.join(", ")}` : on[0] ?? options.find((o) => !o.value)?.title}
    chosen={chosen} choose={(o) => onChange(!o.value ? [] : chosen(o) ? value.filter((v) => v !== o.value) : [...value, o.value])} />
}

interface Shared { options: readonly Option[]; placeholder?: string; className?: string; disabled?: boolean; id?: string; "aria-label"?: string; "aria-describedby"?: string; "aria-invalid"?: boolean }
function List({ options, title, at: now, value, chosen, choose: pick, many = false, placeholder = "Choose…", className, disabled, id, ...aria }: Shared & {
  /** What the closed one says, and where the list opens. */ title?: string; at?: Option; value: string; chosen(o: Option): boolean; choose(o: Option): void; many?: boolean
}) {
  const [open, setOpen] = useState(false), [query, setQuery] = useState(""), [active, setActive] = useState("")
  const root = useRef<HTMLDivElement>(null), input = useRef<HTMLInputElement>(null), list = useId()
  const search = options.length >= SEARCH_FROM
  const found = search ? matching(options, query) : options
  // an option's value may be empty, which the list cannot name: they go by their place
  const name = (o: Option) => String(options.indexOf(o))
  const show = (to: boolean) => {
    if (to) { setQuery(""); setActive(name(now ?? options.find((o) => !o.disabled) ?? options[0])) }
    setOpen(to)
  }
  const choose = (o: Option) => { if (!many) setOpen(false); pick(o) }
  const letter = (e: KeyboardEvent) => {
    if (search || e.key.length !== 1 || e.key === " " || e.ctrlKey || e.metaKey || e.altKey) return
    const from = Number(active), next = [...options.slice(from + 1), ...options.slice(0, from + 1)].find((o) => !o.disabled && plain(o.title).startsWith(plain(e.key)))
    if (next) setActive(name(next))
  }
  const groups = [...new Set(found.map((o) => o.group))]
  return (
    <Popover.Root open={open} onOpenChange={show} modal>
      <Popover.Trigger asChild>
        <button type="button" role="combobox" id={id} aria-expanded={open} aria-controls={open ? list : undefined} aria-haspopup="listbox" {...aria} disabled={disabled} value={value}
          onKeyDown={(e) => { if (e.key === "ArrowDown" || e.key === "ArrowUp") { e.preventDefault(); show(true) } }}
          className={cn(box, "inline-flex h-9 w-auto min-w-0 items-center gap-2 pr-2.5 pl-3 text-left data-[state=open]:border-fg-3", className)}>
          <span className={cn("min-w-0 flex-1 truncate", title === undefined && "text-fg-3")}>{title ?? placeholder}</span>
          <IconChevronDown aria-hidden="true" className={cn("size-4 shrink-0 text-fg-3 transition-transform", open && "rotate-180")} />
        </button>
      </Popover.Trigger>
      <Popover.Portal>
        <Popover.Content align="start" sideOffset={6} collisionPadding={8} aria-label={aria["aria-label"]}
          onOpenAutoFocus={(e) => {
            e.preventDefault()
            // on a phone the keyboard would cover the list: it comes with a tap on the search
            const field = window.matchMedia?.("(pointer: coarse)").matches ? null : input.current
            ;(field ?? root.current)?.focus()
            root.current?.querySelector("[aria-selected=true]")?.scrollIntoView({ block: "center" })
          }}
          className="z-50 flex origin-(--radix-popover-content-transform-origin) max-h-[min(26rem,var(--radix-popover-content-available-height))] w-max max-w-[min(27rem,calc(100vw-1rem))] min-w-(--radix-popover-trigger-width) flex-col hud hud-solid shadow-float outline-none">
          <Comes kind="menu" />
          <Command ref={root} shouldFilter={false} value={active} onValueChange={setActive} onKeyDown={letter} label={aria["aria-label"] ?? "Options"} className="flex min-h-0 flex-col outline-none">
            {search ? (
              <div className="flex items-center gap-2 border-b border-line px-3">
                <IconSearch aria-hidden="true" className="size-4 shrink-0 text-fg-3" />
                <Command.Input ref={input} value={query} placeholder="Search" className="h-10 min-w-0 flex-1 bg-transparent outline-none placeholder:text-fg-3"
                  onValueChange={(q) => { setQuery(q); const first = matching(options, q).find((o) => !o.disabled); if (first) setActive(name(first)) }} />
                <span className="num text-sm text-fg-3">{found.length}</span>
              </div>
            ) : null}
            <Command.List id={list} aria-multiselectable={many || undefined} className="min-h-0 overflow-y-auto overscroll-contain p-1">
              {found.length ? groups.map((g) => (
                <Command.Group key={g ?? ""} heading={g} className="[&_[cmdk-group-heading]]:px-2.5 [&_[cmdk-group-heading]]:pt-2.5 [&_[cmdk-group-heading]]:pb-1 [&_[cmdk-group-heading]]:text-sm [&_[cmdk-group-heading]]:text-fg-3">
                  {found.filter((o) => o.group === g).map((o) => (
                    <Command.Item key={name(o)} value={name(o)} disabled={o.disabled} data-option={o.value} onSelect={() => choose(o)}
                      className="flex min-h-9 cursor-pointer items-start gap-2 rounded-md px-2.5 py-1.5 data-[disabled=true]:cursor-not-allowed data-[disabled=true]:opacity-45 data-[selected=true]:bg-hover">
                      <IconCheck aria-hidden="true" className={cn("mt-0.5 size-4 shrink-0 text-ember", !chosen(o) && "invisible")} />
                      <span className="min-w-0 flex-1 [overflow-wrap:anywhere]">
                        <span className={cn("block", chosen(o) && "font-medium")}>{o.title}{chosen(o) ? <span className="sr-only">, chosen</span> : null}</span>
                        {o.about ? <span className="line-clamp-3 text-sm text-pretty text-fg-3">{o.about}</span> : null}
                      </span>
                    </Command.Item>
                  ))}
                </Command.Group>
              )) : <p className="px-3 py-6 text-center text-sm text-fg-3">Nothing here matches “{query}”.</p>}
            </Command.List>
          </Command>
        </Popover.Content>
      </Popover.Portal>
    </Popover.Root>
  )
}

/** Plain names, such as columns or splits, as options. */
export const named = (names: readonly string[]): Option[] => names.map((n) => ({ value: n, title: n }))
