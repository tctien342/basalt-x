/**
 * KPI row (plan Task 3 step 2): stat tiles per DESIGN.md §7 — mono primary
 * value, unit + scope caption, optional meter. Values come from readings.ts
 * (the vanilla drawHero/drawVram/stateWord/cacheChip ports); missing values
 * are the vanilla dash, scopes always state what the number covers (§9).
 */
import type { Metrics, SlotRow } from "@/api/types"
import { cn } from "cn"

import { Meter } from "./Frame"
import { buildKpis, type KpiTile } from "./readings"

const TONE_SQUARE: Record<string, string> = {
  ok: "bg-ok",
  info: "bg-info",
  warn: "bg-warn",
  err: "bg-err",
  muted: "bg-fg-3",
}

function KpiTileView({ tile }: { tile: KpiTile }) {
  return (
    <div
      title={tile.title}
      className={cn(
        "min-w-0 rounded-lg border border-border-line bg-surface-2 px-3 py-2.5",
        tile.accent && "border-accent/30",
      )}
    >
      <div className="truncate font-mono text-[8.5px] font-medium uppercase tracking-[0.1em] text-fg-3">{tile.label}</div>
      <div
        className={cn(
          "mt-1 flex items-baseline gap-1.5 font-mono leading-[1.2] text-fg tnum",
          tile.accent ? "text-[15px] font-medium" : "text-[22px]",
          tile.idle && "text-fg-2",
        )}
      >
        {tile.accent && (
          <i
            aria-hidden="true"
            className={cn("h-[7px] w-[7px] flex-none rounded-[2px]", TONE_SQUARE[tile.tone ?? "ok"])}
            style={{ boxShadow: "0 0 7px var(--glow, color-mix(in oklab, var(--accent) 35%, transparent))" }}
          />
        )}
        <span className="truncate">{tile.value}</span>
        {tile.unit && <small className="flex-none text-[11px] text-fg-2">{tile.unit}</small>}
      </div>
      {tile.scope != null && tile.scope !== "" && (
        <div className="mt-0.5 truncate font-mono text-[9.5px] text-fg-3">{tile.scope}</div>
      )}
      {tile.meter && (
        <Meter className="mt-2" fraction={tile.meter.fraction} level={tile.meter.level} label={tile.meter.label} />
      )}
    </div>
  )
}

export function KpiRow({ metrics, slots }: { metrics: Metrics; slots: SlotRow[] }) {
  const tiles = buildKpis(metrics, slots)
  return (
    <div className="grid grid-cols-2 gap-2.5 md:grid-cols-3 xl:grid-cols-6" role="group" aria-label="At a glance">
      {tiles.map((tile) => (
        <KpiTileView key={tile.key} tile={tile} />
      ))}
    </div>
  )
}
