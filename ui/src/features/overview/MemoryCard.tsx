/**
 * Memory detail card — the vanilla memoryPane port: the LOGICAL slot-context
 * box (sum of used/limit + per-slot rows) and the PHYSICAL KV-pool box stay
 * separate (§9: logical slot context never folds into the physical pool),
 * then per-GPU VRAM (device used/total, expert allocation, expert slots),
 * host memory (system + the engine RAM expert complement) and the
 * conversation-cache box (parked/bytes/budget, evictions, refused, restore).
 */
import type { Metrics, SlotRow } from "@/api/types"

import { InfoBox } from "./Frame"
import { kvRows } from "./SchedulerCard"
import { fmt, memorySize, slotPhase } from "./format"
import { t } from "@/lib/strings"

const num = (v: unknown): v is number => typeof v === "number" && Number.isFinite(v)

export function MemoryCard({ metrics, slots }: { metrics: Metrics; slots: SlotRow[] }) {
  const e = metrics.engine ?? {}
  const h = metrics.hardware ?? {}
  const conv = metrics.conversation
  const live = metrics.live ?? {}
  const complete =
    slots.length > 0 && slots.length === live.slots?.total && slots.every((s) => num(s.n_ctx) && num(s.ctx_used))
  const used = slots.reduce((n, s) => n + (s.ctx_used ?? 0), 0)
  const cap = slots.reduce((n, s) => n + (s.n_ctx ?? 0), 0)

  return (
    <div className="grid gap-2.5 [grid-template-columns:repeat(auto-fit,minmax(min(100%,260px),1fr))]">
      {complete && (
        <InfoBox
          title={t("ov.memory.logical")}
          items={[
            [t("ov.memory.sumUsedLimit"), `${fmt(used)} / ${fmt(cap)} tokens`],
            ...slots.map((s) => [`Slot ${(s.id ?? 0) + 1} · ${slotPhase(s)}`, `${fmt(s.ctx_used)} / ${fmt(s.n_ctx)}`] as [string, string]),
          ]}
        />
      )}
      <InfoBox title={t("ov.memory.kvPool")} items={kvRows(metrics)} />
      {(h.gpus ?? []).map((g) => (
        <InfoBox
          key={g.index}
          title={t("ov.memory.gpuVram", { i: g.index ?? 0 })}
          items={[
            [t("ov.memory.deviceUsedTotal"), `${memorySize(g.mem_used)} / ${memorySize(g.mem_total)}`],
            [t("ov.memory.expertAlloc"), num(g.vram_parts?.experts) ? memorySize(g.vram_parts.experts) : null],
            [t("ov.memory.expertSlots"), num(g.expert_slots) ? fmt(g.expert_slots) : null],
          ]}
        />
      ))}
      <InfoBox
        title={t("ov.memory.host")}
        items={[
          [t("ov.memory.systemUsedTotal"), `${memorySize(h.ram_used)} / ${memorySize(h.ram_total)}`],
          [t("ov.memory.ramExperts"), num(e.ram_experts_mib) ? memorySize(e.ram_experts_mib * 1024 ** 2) : null],
        ]}
      />
      <InfoBox
        title={t("ov.memory.convCache")}
        items={[
          [t("ov.memory.parked"), num(conv?.parked) ? fmt(conv.parked) : null],
          [
            t("ov.memory.bytesBudget"),
            num(conv?.bytes) && num(e.conversation_cache_mib)
              ? `${memorySize(conv.bytes)} / ${memorySize(e.conversation_cache_mib * 1024 ** 2)}`
              : null,
          ],
          [t("ov.memory.evictions"), num(conv?.evictions) ? fmt(conv.evictions) : null],
          [t("ov.memory.refused"), num(conv?.refused) ? fmt(conv.refused) : null],
          [
            t("ov.memory.lastRestore"),
            num(conv?.restored)
              ? `${fmt(conv.restored)} ${t("ov.memory.tokens")}${num(conv.restored_ms) ? ` in ${fmt(conv.restored_ms, 1)} ms` : ""}`
              : null,
          ],
        ]}
      />
    </div>
  )
}
