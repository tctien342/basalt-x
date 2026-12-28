/** What is hot or slowed down, on the panel of the devices and on the picture. */
import { cn } from "cn"

import type { Thermals } from "@/api/types"
import type { Frame } from "@/app/engine"
import { Badge } from "@/components/ui/badge"
import { deviceName, guarding, guardText } from "@/lib/guard"
import { hottest, slowed, slowText, WARM, type Place, type Slowed } from "@/lib/heat"
import { int, percent } from "@/lib/format"
import { cardName } from "./readings"

export function Slow({ all, place }: { all: readonly Slowed[]; place: Place }) {
  const s = all.find((x) => x.place === place)
  return s ? <Badge tone={s.capped ? "warn" : "err"} title={s.why}>{slowText(s)}</Badge> : null
}

/** A cell a memory channel, by processor, with the temperature of its module. */
export function RamHeat({ thermals: t, all }: { thermals: Thermals; all: readonly Slowed[] }) {
  const cpus = [...new Set(t.ram.map((c) => c.cpu))]
  if (!t.ram.length) return null
  return (
    <div>
      <p className="flex items-baseline justify-between gap-2 text-sm"><span className="text-fg-2">RAM by channel</span>
        {all.some((s) => s.place === "ram") ? <Slow all={all} place="ram" /> : <span className="num text-fg-3">{int(hottest(t))} °C at most</span>}</p>
      <div className="mt-1.5 grid gap-2" style={{ gridTemplateColumns: `repeat(${cpus.length}, minmax(0, 1fr))` }}>
        {cpus.map((cpu) => (
          <ul key={cpu} aria-label={`RAM of processor ${cpu + 1}`} className="flex gap-0.5">
            {t.ram.filter((c) => c.cpu === cpu).map((c) => {
              const held = (c.throttled ?? 0) >= 0.005, warm = (c.temp ?? 0) >= WARM
              return (
                <li key={c.channel} title={`Processor ${cpu + 1}, channel ${c.channel + 1}: ${int(c.temp)} °C${c.throttled === null ? "" : `, throttled ${percent(c.throttled, 1)} of the last 30 s`}`}
                  className={cn("num relative min-w-0 flex-1 rounded-xs py-0.5 text-center text-xs transition-colors duration-700", held ? "bg-err/30 font-semibold text-err" : warm ? "bg-warn/20 text-warn" : "bg-raised text-fg-2")}>
                  {int(c.temp)}°
                </li>
              )
            })}
          </ul>
        ))}
      </div>
      {t.ram_errors ? <p className="mt-1 text-sm text-fg-3" title="Since the machine started. One now and then is harmless; many mean a bad module.">{t.ram_errors === 1 ? "1 memory error" : `${int(t.ram_errors)} memory errors`} corrected</p> : null}
    </div>
  )
}

const WHERE = { ram: "RAM", cpu: "Processor", ssd: "SSD" } as const
/** Why blocks of the picture are red, in words on it. */
export function SlowLines({ frame, className }: { frame: Frame; className?: string }) {
  const all = slowed(frame.hardware).filter((s) => !s.capped)
  return (
    <div role="status" className={cn("pointer-events-none", className)}>
      {all.map((s) => (
        <p key={s.place} className="arrive num text-sm font-medium whitespace-nowrap text-err">
          {s.place === "gpu0" || s.place === "gpu1" ? cardName(frame, s.place === "gpu0" ? 0 : 1) : WHERE[s.place]}: {slowText(s).toLowerCase()}{s.temp === null ? "" : `, ${int(s.temp)} °C`}
        </p>
      ))}
      {guarding(frame.hardware).map((d) => (
        <p key={d.id} className="arrive num text-sm font-medium whitespace-nowrap text-warn">Guard holds {deviceName(d, null)} at {d.hold} °C: {guardText(d).toLowerCase()}</p>
      ))}
    </div>
  )
}
