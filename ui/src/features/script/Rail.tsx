/** The way of the rows: where they come from, the blocks in their order, and what the checks take. The band between two stops is as wide as the share of rows that goes on. */
import { cn } from "cn"
import { IconPlus } from "@tabler/icons-react"
import { Fragment, useEffect, useRef, type ReactNode } from "react"

import { IconButton } from "@/components/ui/button"
import { Roll, Rows } from "@/components/motion"
import { still } from "@/components/motion/clock"
import type { Tone } from "@/components/ui/badge"

export interface Stop { id: string; name: string; note: string; tone: Tone; live?: boolean; off?: boolean; /** Rows that go on from here. */ out?: number }
/** `add(n)`: a block after stop n. */
interface Props { stops: Stop[]; at: string; pick(id: string): void; add?(n: number): void; adding?: number | null; label: string }

export const DOT: Record<Tone, string> = { neutral: "border-line-strong bg-surface", ember: "border-ember bg-ember", read: "border-read bg-read", index: "border-fg bg-fg", ok: "border-ok bg-ok", warn: "border-warn bg-warn", err: "border-err bg-err" }

/** How wide the band is behind a stop from which `out` go on, when at most `most` do. */
export const wide = (out: number | undefined, most: number) => (out === undefined ? 2 : out ? 3 + 17 * Math.sqrt(out / most) : 1)

export function Rail({ stops, at, pick, add, adding, label }: Props) {
  const most = Math.max(1, ...stops.map((s) => s.out ?? 0))
  return (
    <Rows as="ol" label={label} className="flex flex-col">
      {stops.map((s, n) => (
        <li key={s.id} className="grid grid-cols-[1.75rem_minmax(0,1fr)]">
          <div className="relative flex justify-center pt-3">
            {n ? <Band width={wide(stops[n - 1].out, most)} className="top-0 h-3" count={stops[n - 1].out} /> : null}
            <i aria-hidden="true" className={cn("relative z-1 size-3 rounded-full border-2", DOT[s.tone], s.off && "border-dashed", s.live && "ping")} />
            {n < stops.length - 1 ? <Band width={wide(s.out, most)} className="top-6 bottom-0" count={s.out} /> : null}
          </div>
          <div className="min-w-0 pb-1">
            <button type="button" aria-current={at === s.id ? "step" : undefined} onClick={() => pick(s.id)}
              className={cn("block w-full rounded-md border px-3 py-1.5 text-left transition-colors", at === s.id ? "border-line-strong bg-raised" : "border-transparent hover:bg-hover")}>
              <span className={cn("block truncate font-medium", s.off && "text-fg-3 line-through")}>{s.name}</span>
              <span className={cn("num block text-sm", s.tone === "err" ? "text-err" : s.tone === "warn" ? "text-warn" : "text-fg-3")}><Note>{s.note}</Note></span>
            </button>
            {add && n < stops.length - 1 ? (
              <div className="flex h-7 items-center pl-1.5">
                <IconButton label={`Add a block after ${s.name}`} size="sm" className={cn("h-6 w-6 text-fg-3", adding === n && "bg-raised text-fg")} onClick={() => add(n)}><IconPlus /></IconButton>
              </div>
            ) : null}
          </div>
        </li>
      ))}
    </Rows>
  )
}

/** Every number of a note rolls when it changes. */
function Note({ children: text }: { children: string }): ReactNode {
  return /\d/.test(text) ? text.split(/(?<=\D,) /).map((part, n) => <Fragment key={n}>{n ? " " : null}<Roll>{part}</Roll></Fragment>) : text
}

/** When more rows went on since it was last looked at, a light goes down the band once. */
function Band({ width, className, count }: { width: number; className: string; count?: number }) {
  const light = useRef<HTMLElement>(null), before = useRef(count)
  useEffect(() => {
    const more = count !== undefined && count > (before.current ?? 0)
    before.current = count
    if (more && !still()) light.current?.animate?.([{ transform: "translateY(-100%)" }, { transform: "translateY(100%)" }], { duration: 1400, easing: "linear" })
  }, [count])
  return (
    <i aria-hidden="true" style={{ width }} className={cn("absolute left-1/2 -translate-x-1/2 overflow-hidden rounded-xs transition-[width] duration-(--t-arrive)", count === undefined ? "bg-line-strong" : "bg-read/35", className)}>
      <i ref={light} className="block h-full -translate-y-full bg-linear-to-b from-transparent via-read to-transparent" />
    </i>
  )
}
