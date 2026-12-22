/**
 * Slots card — the vanilla slotRows/slotPhaseLabel/identityCell port: one row
 * per scheduler slot with the phase word, decode_mode + native_slot badges,
 * rate (read % / tok/s / recent avg), the 60 s trend spark, output + TTFT,
 * context (used/limit + prefix hit) and draft acceptance. Rich metadata
 * (decode_mode · native_slot · spec · mtp-max-t · vision route/encoder ms)
 * pins under its row via InfoPopover (§7), never covering neighbours.
 */
import type { Metrics, SlotRow } from "@/api/types"

import { InfoPopover } from "@/components/InfoPopover"
import { Sparkline, Tag } from "./Frame"
import { busyStats, fmt, lim, nice, slotDecodeMode, slotPhase, tail } from "./format"
import { effortTip, visionBadge } from "./readings"
import { variantLabel } from "@/lib/variants"
import { t } from "@/lib/strings"
import { cn } from "cn"

const num = (v: unknown): v is number => typeof v === "number" && Number.isFinite(v)

const PHASE_TONE: Record<string, "ok" | "info" | "muted" | "warn"> = {
  decoding: "ok",
  prefill: "info",
  preempted: "warn",
}
const phaseTone = (state: string | null | undefined) => PHASE_TONE[state ?? ""] ?? "muted"

function SlotRowView({
  s,
  series,
  max,
  engineSpec,
  engineMtp,
}: {
  s: SlotRow
  series: (number | null)[]
  max: number
  engineSpec: number | null | undefined
  engineMtp: number | null | undefined
}) {
  const phase = slotPhase(s)
  const pre = phase === "Prefill"
  const dec = phase === "Decode"
  const mode = slotDecodeMode(s)
  const rate = pre
    ? num(s.prefill_done) && s.prompt_tokens
      ? `${Math.round((s.prefill_done / s.prompt_tokens) * 100)}%`
      : "…"
    : dec
      ? fmt(s.tok_s, 1)
      : "—"
  const recent = busyStats(series)
  const hit = num(s.reused) && num(s.prompt_tokens) && s.prompt_tokens > 0 ? Math.round((s.reused / s.prompt_tokens) * 100) : null
  const accepted = num(s.drafts_offered) && s.drafts_offered > 0 && num(s.drafts_accepted) ? (s.drafts_accepted / s.drafts_offered) * 100 : null
  const vision = visionBadge(s)

  return (
    <div
      data-phase={(s.state ?? "").toLowerCase()}
      className={cn(
        "grid min-w-0 grid-cols-[minmax(150px,1.85fr)_minmax(52px,0.42fr)_minmax(60px,0.8fr)_minmax(64px,0.48fr)_minmax(76px,0.55fr)_minmax(52px,0.4fr)] items-center gap-2 border-b border-border-line/60 px-1 py-2 font-mono text-[11px] last:border-b-0",
        dec && "bg-ok/5",
        pre && "bg-info/5",
      )}
    >
      {/* identity: slot + phase word (+ decode_mode), model/effort/vision badges */}
      <div className="min-w-0">
        <div className="flex flex-wrap items-center gap-x-2 gap-y-1 text-fg">
          <b className="font-medium">
            {t("ov.slots.slot")} {(s.id ?? 0) + 1}
          </b>
          <span className={cn("inline-flex items-center gap-1.5 text-[10px] font-medium uppercase", {
            ok: "text-ok",
            info: "text-info",
            warn: "text-warn",
            muted: "text-fg-3",
          }[phaseTone(s.state)])}>
            <i aria-hidden="true" className="h-1.5 w-1.5 rounded-[1px] bg-current" />
            {phase}
          </span>
          {mode && (
            <Tag tone="accent" title={`${t("ov.slots.decodeMode")} · ${t("ov.slots.nativeSlot")} ${s.native_slot ?? "?"} (zero-based)`}>
              {mode}
            </Tag>
          )}
        </div>
        {s.is_processing && (
          <div className="mt-1 flex flex-wrap items-center gap-1">
            <span className="min-w-0 font-mono text-[10px] text-fg-2 [overflow-wrap:anywhere]">{variantLabel(s.model) || "—"}</span>
            {s.reasoning_effort != null && (
              <Tag tone="accent" title={effortTip(s.reasoning_effort)}>
                {s.reasoning_effort}
              </Tag>
            )}
            {vision && (
              <Tag tone="line" title={vision.title}>
                {vision.route}
                {vision.ms != null ? ` · ${fmt(vision.ms, 1)} ms` : ""}
              </Tag>
            )}
          </div>
        )}
        {s.is_processing && (
          <InfoPopover
            className="mt-1"
            title={`${t("ov.slots.decodeMode")} · ${t("ov.slots.slot")} ${(s.id ?? 0) + 1}`}
          >
            <span className="block">
              <b className="font-medium text-accent">{mode || t("ov.slots.phase.decode")}</b> · {t("ov.slots.nativeSlot")} {s.native_slot ?? "—"}
              {engineSpec != null ? ` · spec ${fmt(engineSpec)}` : ""}
              {engineMtp != null ? ` · mtp-max-t ${fmt(engineMtp)}` : ""}
              <br />
              {t("ov.slots.visionRoute")}: <b className="font-medium text-accent">{vision?.route ?? "—"}</b>
              {vision?.ms != null ? ` · ${t("ov.slots.encoderMs", { ms: fmt(vision.ms, 1) })}` : ""}
            </span>
          </InfoPopover>
        )}
      </div>
      {/* rate */}
      <div className="text-right">
        <b className="font-medium text-fg">{rate}</b>
        <small className="mt-0.5 block text-[10px] text-fg-3">
          {pre ? t("ov.slots.read") : dec ? "tok/s" : !s.is_processing && recent ? `${t("ov.slots.recentAvg")} ${Math.round(recent.avg)} tok/s` : ""}
        </small>
      </div>
      {/* 60 s trend */}
      <div className="hidden h-[34px] min-w-0 sm:block">
        <Sparkline values={series} max={max} stroke="var(--fg-2)" fill="var(--fg-2)" />
      </div>
      {/* output */}
      <div className="text-right">
        <b className="font-medium text-fg">{s.is_processing ? fmt(s.generated) : "—"}</b>
        <small className="mt-0.5 block text-[10px] text-fg-3">
          {s.is_processing && num(s.max_tokens) ? `/ ${lim(s.max_tokens)}` : ""}
          {s.is_processing && num(s.ttft_s) ? `TTFT ${fmt(s.ttft_s, 2)} s` : ""}
        </small>
      </div>
      {/* context */}
      <div className="min-w-0 text-right">
        <b className="font-medium text-fg">{fmt(s.ctx_used)}</b>
        <small className="mt-0.5 block text-[10px] text-fg-3">
          / {fmt(s.n_ctx)}
          {hit != null ? ` · ${t("ov.slots.hit")} ${hit}%` : ""}
        </small>
        <span className="mt-1 ml-auto block h-[3px] max-w-16 overflow-hidden rounded-[2px] bg-surface-3">
          <i className="block h-full rounded-[2px] bg-accent" style={{ width: `${(Math.min(1, Math.max(0, s.n_ctx ? (s.ctx_used ?? 0) / s.n_ctx : 0)) * 100).toFixed(1)}%` }} />
        </span>
      </div>
      {/* accept */}
      <div className="text-right">
        <b className="font-medium text-fg" title={accepted != null ? `${fmt(s.drafts_accepted)} accepted / ${fmt(s.drafts_offered)} offered` : t("ov.slots.acceptNote")}>
          {accepted != null ? `${fmt(accepted, 1)}%` : "—"}
        </b>
        <small className="mt-0.5 block text-[10px] text-fg-3">{num(s.draft_len) ? `${s.draft_len.toFixed(2)} ${t("ov.slots.draftWindow")}` : ""}</small>
      </div>
    </div>
  )
}

export function SlotsCard({ metrics, slots }: { metrics: Metrics; slots: SlotRow[] }) {
  if (!slots.length) return <p className="px-1 py-2 font-mono text-[11px] text-fg-3">{t("ov.engine.noSlots")}</p>
  const hist = metrics.history ?? {}
  const series = slots.map((s) => tail(hist.slot_tok_s?.[s.id ?? 0]))
  const max = nice(Math.max(20, ...series.flat().filter((v): v is number => v != null)))
  const e = metrics.engine ?? {}
  return (
    <div className="min-w-0 overflow-x-auto">
      <div className="grid min-w-[560px] grid-cols-[minmax(150px,1.85fr)_minmax(52px,0.42fr)_minmax(60px,0.8fr)_minmax(64px,0.48fr)_minmax(76px,0.55fr)_minmax(52px,0.4fr)] gap-2 border-b border-border-line px-1 pb-1.5 font-sans text-[10px] text-fg-3">
        <span>{t("ov.slots.identityHeader")}</span>
        <span className="text-right">{t("ov.slots.rate")}</span>
        <span className="hidden sm:block">{t("ov.slots.trend")}</span>
        <span className="text-right">{t("ov.slots.output")}</span>
        <span className="text-right">{t("ov.slots.context")}</span>
        <span className="text-right" title={t("ov.slots.acceptNote")}>
          {t("ov.slots.accept")}
        </span>
      </div>
      {slots.map((s, i) => (
        <SlotRowView key={s.id ?? i} s={s} series={series[i]} max={max} engineSpec={e.spec} engineMtp={e.mtp_max} />
      ))}
    </div>
  )
}
