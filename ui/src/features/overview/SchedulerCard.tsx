/**
 * Scheduler card — the vanilla schedulerPane port (serve/web/basalt-x.js):
 * the queue/parked/prefix-cache summary rows (owner-signed preview), the
 * "Slots and admission" / "KV pool · physical cells" / "Engine policy" /
 * "PCIe" boxes and the queue table. The physical KV-pool box never folds the
 * logical slot context into it (§9).
 */
import type { Metrics, ModelEntry, SlotRow } from "@/api/types"

import { InfoBox, Meter } from "./Frame"
import { fmt, kvPool, link, reading, stateLabel } from "./format"
import { adapterAliases } from "./EngineCard"
import { t } from "@/lib/strings"

const num = (v: unknown): v is number => typeof v === "number" && Number.isFinite(v)

/** Vanilla kvRows: the physical K/V cell pool rows. */
export function kvRows(m: Pick<Metrics, "kv_pool">): [string, string | null][] {
  const p = kvPool(m)
  if (!p) return []
  return [
    [t("ov.scheduler.kvUsedTotal"), `${fmt(p.used_cells)} / ${fmt(p.total_cells)}`],
    [t("ov.scheduler.kvFree"), fmt(p.free_cells)],
    [t("ov.scheduler.kvShare"), `${fmt((p.used_cells / p.total_cells) * 100, 1)}%`],
  ]
}

/** The preview's summary rows: queue · parked · prefix cache, each with a meter. */
function SummaryRow({ name, sub, fraction, level, value }: { name: string; sub: string; fraction: number; level?: "" | "warn"; value: string }) {
  return (
    <div className="mb-2 flex min-w-0 items-center gap-2.5 rounded-lg border border-border-line bg-surface-2 px-2.5 py-2 last:mb-0">
      <span className="w-[108px] flex-none font-mono text-[10px] font-medium text-fg-2">
        {name}
        <i className="mt-0.5 block font-normal not-italic text-[9px] text-fg-3">{sub}</i>
      </span>
      <span className="min-w-0 flex-1">
        <Meter fraction={fraction} level={level} />
      </span>
      <span className="flex-none font-mono text-[12px] text-fg tnum">{value}</span>
    </div>
  )
}

export function SchedulerCard({ metrics, slots, catalog }: { metrics: Metrics; slots: SlotRow[]; catalog: ModelEntry[] }) {
  const e = metrics.engine ?? {}
  const live = metrics.live ?? {}
  const counts = live.slots ?? {}
  const q = live.queue ?? []
  const conv = metrics.conversation
  const contexts = new Set(slots.map((s) => s.n_ctx).filter(num))
  const ctx = contexts.size === 1 ? [...contexts][0] : e.max_context
  const gpu = metrics.hardware?.gpus ?? []
  const lastReq = (metrics.requests ?? [])[0]
  const hit = lastReq && num(lastReq.prompt_tokens) && lastReq.prompt_tokens > 0 && num(lastReq.reused)
    ? (lastReq.reused / lastReq.prompt_tokens) * 100
    : null
  const waited = q.length ? Math.max(...q.map((r) => r.waited_s ?? 0)) : null

  return (
    <div className="flex min-w-0 flex-col gap-3">
      <SummaryRow
        name={t("ov.scheduler.queue")}
        sub={t("ov.scheduler.waiting", { n: num(counts.queue_depth) ? counts.queue_depth : 0, m: num(counts.active) ? counts.active : 0 })}
        fraction={0}
        value={q.length ? reading(waited, " s", 1) : "—"}
      />
      <SummaryRow
        name={t("ov.scheduler.parked")}
        sub={t("ov.scheduler.parkedConv", { n: num(conv?.parked) ? conv.parked : 0, gib: num(conv?.bytes) ? (conv.bytes / 1024 ** 3).toFixed(1) : "-" })}
        fraction={num(e.conversation_cache_mib) && num(conv?.bytes) ? conv.bytes / (e.conversation_cache_mib * 1024 ** 2) : 0}
        level="warn"
        value={num(conv?.parked) ? String(conv.parked) : "—"}
      />
      <SummaryRow
        name={t("ov.scheduler.prefixCache")}
        sub={hit != null ? t("ov.scheduler.prefixHit", { p: fmt(hit, 1) }) : "-"}
        fraction={hit != null ? hit / 100 : 0}
        value={hit != null ? `${fmt(hit, 1)}%` : "—"}
      />

      <div className="grid gap-2.5 [grid-template-columns:repeat(auto-fit,minmax(min(100%,260px),1fr))]">
        <InfoBox
          title={t("ov.scheduler.slotsAdmission")}
          items={[
            [t("ov.scheduler.slotConfig"), num(counts.total) && num(ctx) ? `${fmt(counts.total)} × ${fmt(ctx)} tokens` : null],
            [t("ov.scheduler.activeSlots"), reading(counts.active)],
            [t("ov.scheduler.waitingWord"), reading(counts.queue_depth)],
            [t("ov.scheduler.oldestWaiter"), q.length ? reading(waited, " s", 1) : null],
            [t("ov.scheduler.preempted"), num(e.preempted) ? fmt(e.preempted) : null],
            [t("ov.scheduler.preemptions"), num(e.preemptions) ? fmt(e.preemptions) : null],
          ]}
        />
        <InfoBox title={t("ov.scheduler.kvPool")} items={kvRows(metrics)} />
        <InfoBox
          title={t("ov.scheduler.enginePolicy")}
          items={[
            [t("ov.scheduler.specWindow"), num(e.spec) ? reading(e.spec, " tokens") : null],
            [t("ov.scheduler.mtpLimit"), num(e.mtp_max) ? reading(e.mtp_max, " tokens") : null],
            [t("ov.scheduler.suffixMin"), num(e.lookup) ? reading(e.lookup, " tokens") : e.lookup === false ? t("ov.scheduler.off") : null],
            [t("ov.scheduler.visionPolicy"), typeof metrics.vision_policy === "string" && metrics.vision_policy.trim() ? metrics.vision_policy.trim() : null],
            [t("ov.scheduler.loraAliases"), adapterAliases(e.model, catalog).map((x) => x.id).join(", ") || null],
          ]}
        />
        <InfoBox
          title={t("ov.scheduler.pcie")}
          items={gpu.flatMap((g) => [
            [t("ov.scheduler.gpuLink", { i: g.index ?? 0 }), link(g) || null],
            [t("ov.gpus.rxTx"), num(g.pcie_rx_mb) && num(g.pcie_tx_mb) ? `${fmt(g.pcie_rx_mb, 2)} / ${fmt(g.pcie_tx_mb, 2)} MiB/s` : null],
          ])}
        />
      </div>

      {q.length > 0 && (
        <div className="min-w-0 overflow-x-auto">
          <table className="w-full border-collapse font-mono text-[11px]">
            <thead>
              <tr className="border-b border-border-line text-left text-[10px] text-fg-3">
                <th className="px-2 py-1.5 font-medium">{t("ov.scheduler.api")}</th>
                <th className="px-2 py-1.5 font-medium">{t("ov.scheduler.model")}</th>
                <th className="px-2 py-1.5 text-right font-medium">{t("ov.scheduler.prompt")}</th>
                <th className="px-2 py-1.5 text-right font-medium">{t("ov.scheduler.waited")}</th>
              </tr>
            </thead>
            <tbody>
              {q.map((r, i) => (
                <tr key={i} className="border-b border-border-line/60 last:border-t-0">
                  <td className="whitespace-nowrap px-2 py-1.5 text-fg-2">{r.api ?? "-"}</td>
                  <td className="whitespace-nowrap px-2 py-1.5 text-fg">{r.model ?? "-"}</td>
                  <td className="whitespace-nowrap px-2 py-1.5 text-right text-fg tnum">{reading(r.prompt_tokens)}</td>
                  <td className="whitespace-nowrap px-2 py-1.5 text-right text-fg tnum">{reading(r.waited_s, " s", 1)}</td>
                </tr>
              ))}
            </tbody>
          </table>
        </div>
      )}
      <p className="font-mono text-[10px] text-fg-3">{stateLabel(live.state)}</p>
    </div>
  )
}
