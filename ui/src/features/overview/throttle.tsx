/** What is hot or slowed down, on the panel of the devices and on the picture. */
import { cn } from "cn"

import type { Thermals } from "@/api/types"
import type { Frame } from "@/app/engine"
import { Badge, Status } from "@/components/ui/badge"
import { deviceName, guarding, guardText } from "@/lib/guard"
import { hottest, slowed, slowText, WARM, type Place, type Slowed } from "@/lib/heat"
import { int, percent } from "@/lib/format"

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

const WHERE = { gpu0: "Card 0", gpu1: "Card 1", ram: "RAM", cpu: "CPU", ssd: "SSD" } as const
const HELD = { gpu: "card", ram: "RAM", cpu: "CPU", ssd: "SSD" } as const
/** Beside the title of Now: what is throttled, else what the guard holds back. The rest of them on hover. */
export function HeatStatus({ frame }: { frame: Frame }) {
  const all = [
    ...slowed(frame.hardware).filter((s) => !s.capped).map((s) => { const text = `${WHERE[s.place]} ${slowText(s).toLowerCase()}${s.temp === null ? "" : `, ${int(s.temp)} °C`}`; return { tone: "err" as const, text, full: `${text}. ${s.why}` } }),
    ...guarding(frame.hardware).map((d) => ({ tone: "warn" as const, text: `Guard holds ${HELD[d.kind]} at ${int(d.hold)} °C`, full: `Guard holds ${deviceName(d, null)} at ${int(d.hold)} °C: ${guardText(d).toLowerCase()}` })),
  ], first = all[0]
  return first ? (
    <span role="status" title={all.map((x) => x.full).join("\n")} className="arrive flex items-baseline gap-1.5 text-sm">
      <Status tone={first.tone} className={cn("num h-6 rounded-sm px-2 text-fg", first.tone === "err" ? "bg-err/25" : "bg-warn/15")}>{first.text}</Status>{all.length > 1 ? <span className="num text-fg-3">+{all.length - 1}</span> : null}
    </span>
  ) : null
}
