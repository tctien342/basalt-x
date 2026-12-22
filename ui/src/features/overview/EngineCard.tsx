/**
 * Engine card (panel 01) — the vanilla hero header figures ported from
 * serve/web/basalt-x.js: the KPI row, the LoRA usage chips (drawModel /
 * adapterAliases) and the session totals footer (drawTotals).
 */
import type { Metrics, ModelEntry, SlotRow } from "@/api/types"
import { cn } from "cn"

import { KpiRow } from "./KpiRow"
import { dur, fmt } from "./format"
import { variantParts } from "@/lib/variants"
import { t } from "@/lib/strings"

/** Vanilla `adapterAliases`: the served aliases carrying adapters (or the legacy `-ucen` twin). */
export function adapterAliases(base: string | null | undefined, catalog: ModelEntry[]): { id: string; adapters: string[] }[] {
  if (!base) return []
  return catalog
    .filter((x) => x.id !== base && (Array.isArray(x.adapters) ? x.adapters.length > 0 : x.id === `${base}-ucen`))
    .map((x) => ({ id: x.id, adapters: Array.isArray(x.adapters) ? x.adapters : ["ucen"] }))
}

/** Vanilla `drawModel`: one chip per variant; its ":looped" twin folds in as a marker. */
export function LoraChips({ engineModel, slots, active, catalog }: { engineModel: string | null | undefined; slots: SlotRow[]; active: number | null | undefined; catalog: ModelEntry[] }) {
  const aliases = adapterAliases(engineModel, catalog)
  if (!aliases.length) return null
  const running = slots.filter((s) => s.is_processing)
  const known = active === running.length && running.every((s) => s.model)
  const groups = new Map<string, { ids: string[]; tags: string[]; adapters: string[] }>()
  for (const a of aliases) {
    const v = variantParts(a.id, engineModel ?? undefined)
    const key = a.adapters.length ? v.name : variantParts(engineModel ?? "", engineModel ?? undefined).name
    const g = groups.get(key) ?? { ids: [], tags: [], adapters: a.adapters }
    g.ids.push(a.id)
    if (v.tag) g.tags.push(v.tag)
    groups.set(key, g)
  }
  return (
    <div className="flex flex-wrap gap-1.5" aria-label={t("ov.engine.loraUsage")}>
      {[...groups].map(([label, g]) => {
        const count = running.filter((s) => g.ids.includes(s.model ?? "")).length
        const status = known ? (count ? `${count} active` : t("ov.slots.idle")) : t("ov.slots.usageUnavailable")
        return (
          <span
            key={label}
            title={`${g.ids.join(", ")} · ${g.adapters.length ? g.adapters.join(" + ") : "no adapters"} · ${status}`}
            className={cn(
              "inline-flex items-center gap-1 rounded-[4px] border px-1.5 py-0.5 font-mono text-[10px]",
              known && count > 0 ? "border-accent/45 bg-accent/10 text-accent" : "border-border-line bg-surface-2 text-fg-2",
            )}
          >
            {label}
            {g.tags.length > 0 && <i title={g.tags.map((tag) => `:${tag}`).join(" ")} className="not-italic">⟳</i>}
            {known && count > 0 && <b className="font-medium">{count}</b>}
          </span>
        )
      })}
    </div>
  )
}

/** Vanilla `drawTotals`: the session figures footer; hidden until a request was served. */
export function TotalsLine({ metrics }: { metrics: Metrics }) {
  const n = metrics.totals && (metrics.totals.requests ?? 0) > 0 ? metrics.totals : null
  if (!n) return null
  return (
    <p
      title={
        n.since != null
          ? t("ov.totalsTip", {
              since: new Date(n.since * 1000).toLocaleString(),
              prompt: fmt(n.prompt),
              reused: fmt(n.reused),
              promptMs: dur(n.prompt_ms),
              decodeMs: dur(n.decode_ms),
            })
          : undefined
      }
      className="mt-2.5 truncate border-t border-border-line/60 pt-2 font-mono text-[10px] text-fg-3"
    >
      {t("ov.totals", { n: fmt(n.requests), w: fmt(n.written) })}
    </p>
  )
}

export function EngineCard({ metrics, slots, catalog }: { metrics: Metrics; slots: SlotRow[]; catalog: ModelEntry[] }) {
  return (
    <div className="flex min-w-0 flex-col">
      <KpiRow metrics={metrics} slots={slots} />
      <LoraChips
        engineModel={metrics.engine?.model}
        slots={slots}
        active={metrics.live?.slots?.active}
        catalog={catalog}
      />
      <TotalsLine metrics={metrics} />
    </div>
  )
}
