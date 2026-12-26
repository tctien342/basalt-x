import type { ReactNode } from "react"
import { cn } from "cn"

import { Rows } from "@/components/motion"
import { Tip } from "./tooltip"

export interface Column { key: string; /** 0..1 of the height; null: nothing was measured. */ value: number | null; /** The reading in words, for the pointer and for screen readers. */ says: string; label?: ReactNode; className?: string; /** Several colours in one column, from its foot up, instead of `className`. */ parts?: string[] }

/** Columns side by side, one reading each; put the figures in a table too, where a keyboard gets at them. A new one comes in at its place and the others glide on. The dashed line is the half. */
export function Columns({ items, label, height = 96, className }: { items: Column[]; label: string; height?: number; className?: string }) {
  const many = items.length > 30   // on a phone too each has its place
  return (
    <div className={cn("relative", className)}>
      <i aria-hidden="true" className="absolute inset-x-0 top-0 border-t border-line" /><i aria-hidden="true" className="absolute inset-x-0 border-t border-dashed border-line" style={{ top: height / 2 }} />
      <Rows as="ol" label={label} className={cn("flex justify-between", many ? "gap-px" : "gap-1")}>
        {items.map((c, i) => (
          <li key={c.key} className="group min-w-0 flex-1">
            <Tip label={c.says}>
              <div className="flex w-full items-end justify-center rounded-t-sm border-b border-line hover:bg-hover" style={{ height }}>
                <i aria-hidden="true" className={cn("rise w-full max-w-9 rounded-t-xs transition-[height] duration-500 ease-(--ease-out)", !many && "min-w-1", c.parts ? "flex flex-col-reverse" : c.className ?? "bg-ember")}
                  style={{ height: c.value === null ? 2 : `${Math.max(2, Math.min(1, c.value) * 100)}%`, opacity: c.value === null ? 0.25 : undefined, "--i": Math.min(i, 24) } as never}>{c.parts?.map((p, k) => <b key={k} className={cn("min-h-0 flex-1 last:rounded-t-xs", p)} />)}</i>
                <span className="sr-only">{c.says}</span>
              </div>
            </Tip>
            {c.label !== undefined ? <span className="num mt-1 block truncate text-center text-xs text-fg-3">{c.label}</span> : null}
          </li>
        ))}
      </Rows>
    </div>
  )
}
