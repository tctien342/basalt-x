/** The way of the rows: where they come from, the blocks in their order, and what the checks take. The band between two stops is as wide as the share of rows that goes on. */
import { cn } from "cn"
import { IconPlus } from "@tabler/icons-react"
import type { ReactNode } from "react"

import { IconButton } from "@/components/ui/button"
import { Roll, Rows } from "@/components/motion"
import type { Tone } from "@/components/ui/badge"

export interface Stop { id: string; name: string; note: string; tone: Tone; live?: boolean; off?: boolean; /** Rows that go on from here. */ out?: number }
/** `add(n)`: a block after stop n. */
interface Props { stops: Stop[]; at: string; pick(id: string): void; add?(n: number): void; adding?: number | null; label: string }

const DOT: Record<Tone, string> = { neutral: "border-line-strong bg-surface", ember: "border-ember bg-ember", read: "border-read bg-read", ok: "border-ok bg-ok", warn: "border-warn bg-warn", err: "border-err bg-err" }

export function Rail({ stops, at, pick, add, adding, label }: Props) {
  const most = Math.max(1, ...stops.map((s) => s.out ?? 0))
  const wide = (out?: number) => (out === undefined ? 2 : out ? 3 + 17 * Math.sqrt(out / most) : 1)
  return (
    <Rows as="ol" label={label} className="flex flex-col">
      {stops.map((s, n) => (
        <li key={s.id} className="grid grid-cols-[1.75rem_minmax(0,1fr)]">
          <div className="relative flex justify-center pt-3">
            {n ? <Band width={wide(stops[n - 1].out)} className="top-0 h-3" known={stops[n - 1].out !== undefined} /> : null}
            <i aria-hidden="true" className={cn("relative z-1 size-3 rounded-full border-2", DOT[s.tone], s.off && "border-dashed", s.live && "ping")} />
            {n < stops.length - 1 ? <Band width={wide(s.out)} className="top-6 bottom-0" known={s.out !== undefined} /> : null}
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

/** The first number of a note rolls when it changes. */
function Note({ children: text }: { children: string }): ReactNode {
  const m = /^([\d,.]+)( .*)$/s.exec(text)
  return m ? <><Roll>{m[1]}</Roll>{m[2]}</> : text
}

const Band = ({ width, className, known }: { width: number; className: string; known: boolean }) => (
  <i aria-hidden="true" style={{ width }} className={cn("absolute left-1/2 -translate-x-1/2 rounded-xs transition-[width] duration-(--t-arrive)", known ? "bg-read/35" : "bg-line-strong", className)} />
)
