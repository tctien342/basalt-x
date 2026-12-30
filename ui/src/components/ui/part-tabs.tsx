import { useRef, type KeyboardEvent, type ReactNode } from "react"
import { cn } from "cn"

import { Glider } from "@/components/motion"

export interface Part<T extends string> { value: T; label: string; icon: ReactNode; /** What is set there, in a word or number. */ state?: string; bad?: boolean; changed?: boolean }

/** The parts of a form as tabs. One with a problem says so, whichever is open; arrow keys go from one to the next. */
export function PartTabs<T extends string>({ label, value, onChange, parts, panel }: { label: string; value: T; onChange(v: T): void; parts: Part<T>[]; /** Id of the element they switch. */ panel: string }) {
  const box = useRef<HTMLDivElement>(null)
  const key = (e: KeyboardEvent) => {
    const i = parts.findIndex((p) => p.value === value), last = parts.length - 1
    const to = e.key === "ArrowRight" ? (i === last ? 0 : i + 1) : e.key === "ArrowLeft" ? (i ? i - 1 : last) : e.key === "Home" ? 0 : e.key === "End" ? last : -1
    if (to < 0) return
    e.preventDefault()
    onChange(parts[to].value)
    box.current?.querySelectorAll<HTMLElement>("[role=tab]")[to]?.focus()
  }
  return (
    <div className="@container">
    <div ref={box} role="tablist" aria-label={label} onKeyDown={key} className="relative flex gap-0.5 hud px-1.5 py-1.5 max-sm:grid max-sm:grid-cols-4 max-sm:gap-1">
      <Glider className="rounded-md bg-raised shadow-[inset_0_0_0_1px_var(--line-strong)]" />
      {parts.map((p) => {
        const on = p.value === value
        return (
          <button key={p.value} id={`${panel}-${p.value}`} type="button" role="tab" aria-selected={on} aria-controls={panel} tabIndex={on ? 0 : -1} data-on={on ? "" : undefined} onClick={() => onChange(p.value)}
            className={cn("relative flex h-9 min-w-0 flex-auto items-center justify-center gap-1.5 rounded-md px-1.5 font-medium whitespace-nowrap max-sm:h-13 max-sm:flex-col max-sm:gap-0.5 max-sm:px-0.5 max-sm:text-sm transition-colors [&_svg]:size-4 [&_svg]:shrink-0", parts.length > 8 ? "sm:@max-[54rem]:px-1 sm:@max-[54rem]:[&_svg]:hidden" : parts.length > 7 ? "sm:@max-[46rem]:[&_svg]:hidden" : "sm:@max-[39rem]:[&_svg]:hidden", on ? "text-fg [&_svg]:text-ember" : "text-fg-2 hover:text-fg")}>
            {p.icon}{p.label}
            {p.state ? <span className={cn("num text-sm font-normal text-fg-3 max-sm:absolute max-sm:top-1 max-sm:right-2", parts.length > 8 && "sm:@max-[40rem]:hidden")}>{p.state}</span> : null}
            {p.bad ? <><i aria-hidden="true" className="size-2 rounded-full bg-err max-sm:absolute max-sm:top-1.5 max-sm:left-2" /><span className="sr-only">has a problem</span></>
              : p.changed ? <><i aria-hidden="true" className="size-1.5 rounded-full bg-ember max-sm:absolute max-sm:top-1.5 max-sm:left-2" /><span className="sr-only">changed</span></> : null}
          </button>
        )
      })}
    </div>
    </div>
  )
}
