import { cn } from "cn"

/** In steps of a thousandth, less than a pixel of most bars: a reading that creeps would keep its bar gliding, and the page laid out anew in every frame, for nothing one can see. */
const share = (part: number, total: number) => `${Math.round(Math.min(1, part / total) * 1000) / 10}%`

export interface MeterPart { label: string; value: number; className: string }

/** Parts of one total as a bar. `label` says the reading in words for screen readers. `live`: it is filling now, and a light runs along it. */
export function Meter({ parts, total, label, className, live = false }: { parts: MeterPart[]; total: number; label: string; className?: string; live?: boolean }) {
  return (
    <div role="img" aria-label={label} className={cn("flex h-1.5 gap-px rounded-full bg-raised", live ? "*:first:rounded-l-full" : "overflow-hidden", className)}>
      {parts.map((p, i) => p.value > 0 && total > 0 ? (
        <div key={i} className={cn("grow-in h-full min-w-0.5 transition-[width] duration-500 ease-(--ease-out)", live && "sweep [--sweep:55%]", p.className)} style={{ width: share(p.value, total) }} />
      ) : null)}
    </div>
  )
}

export function Legend({ items }: { items: { label: string; value?: string; className: string }[] }) {
  return (
    <ul className="flex flex-wrap gap-x-4 gap-y-1 text-sm text-fg-2">
      {items.map((i) => (
        <li key={i.label} className="flex items-center gap-1.5">
          <i aria-hidden="true" className={cn("size-2 rounded-xs", i.className)} />
          {i.label}{i.value ? <span className="num text-fg">{i.value}</span> : null}
        </li>
      ))}
    </ul>
  )
}
