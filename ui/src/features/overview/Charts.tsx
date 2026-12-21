/**
 * Overview line charts (plan Task 3 step 4): Recharts line charts for the
 * decode/prefill rates and VRAM over the 60 s window, styled to the DESIGN.md
 * tokens — thin lines, subdued grid, hover crosshair, legend toggles (the
 * vanilla .ck chips ported to buttons) and scale names on the axis. The data
 * shaping (tail(), nice(), slot dash patterns) ports from basalt-x.js.
 */
import { useMemo, useState } from "react"
import { CartesianGrid, Line, LineChart, ResponsiveContainer, Tooltip, XAxis, YAxis } from "recharts"

import type { MetricsHistory } from "@/api/types"
import { t } from "@/lib/strings"

import { HIST, nice, tail, tick } from "./format"

/* ---------- data shaping ---------- */

export interface ChartRow {
  i: number
  [series: string]: number | null
}

/** The vanilla tail() padding, flattened into Recharts rows (newest at the right edge). */
export function chartRows(series: Record<string, (number | null | undefined)[] | undefined>): ChartRow[] {
  const keys = Object.keys(series)
  const padded = keys.map((k) => tail(series[k]))
  return Array.from({ length: HIST }, (_, i) => {
    const row: ChartRow = { i }
    keys.forEach((k, s) => {
      row[k] = padded[s][i]
    })
    return row
  })
}

/** Vanilla STEPS ceiling for a series set; 0 when everything is null. */
export function seriesMax(rows: ChartRow[], keys: string[], floor = 0): number {
  let peak = floor
  for (const row of rows)
    for (const k of keys) {
      const v = row[k]
      if (typeof v === "number" && v > peak) peak = v
    }
  return peak
}

/* ---------- shared chrome ---------- */

const AXIS = { fontSize: 9, fill: "var(--fg-3)", fontFamily: "var(--font-mono)" }

function ChartTip({
  active,
  payload,
  label,
  unit,
}: {
  active?: boolean
  payload?: { name?: string; value?: number | null; color?: string }[]
  label?: number | string
  unit: string
}) {
  if (!active || !payload?.length) return null
  return (
    <div className="rounded-md border border-border-line bg-surface-2/95 px-2 py-1.5 font-mono text-[10px] text-fg-2 shadow-lg">
      <div className="mb-0.5 text-fg-3">
        t−{HIST - 1 - Number(label ?? 0)} s
      </div>
      {payload.map((p, i) => (
        <div key={i} className="flex items-center gap-1.5">
          <i className="h-1.5 w-1.5 rounded-[1px]" style={{ background: p.color }} />
          {p.name}: <b className="font-medium text-fg">{p.value == null ? "-" : p.value}</b> {unit}
        </div>
      ))}
    </div>
  )
}

/* ---------- legend chips (the vanilla .ck toggles) ---------- */

export interface ChipDef {
  key: string
  label: string
  color: string
  dash?: string
}

export function LegendChips({
  chips,
  off,
  onToggle,
  ariaLabel,
}: {
  chips: ChipDef[]
  off: Set<string>
  onToggle(key: string): void
  ariaLabel: string
}) {
  return (
    <div role="group" aria-label={ariaLabel} className="flex min-w-0 flex-nowrap gap-[3px] overflow-x-auto">
      {chips.map((c) => (
        <button
          key={c.key}
          type="button"
          aria-pressed={!off.has(c.key)}
          onClick={() => onToggle(c.key)}
          title={c.label}
          className="inline-flex flex-none items-center gap-1 whitespace-nowrap rounded-[4px] border border-border-line px-1.5 py-0.5 font-mono text-[10px] leading-[1.2] disabled:opacity-40"
          style={{ color: off.has(c.key) ? "var(--fg-3)" : c.color, opacity: off.has(c.key) ? 0.45 : 1 }}
        >
          <i
            className="h-2 w-2 rounded-[2px] border"
            style={{ borderColor: "currentColor", background: off.has(c.key) ? "transparent" : "currentColor" }}
          />
          {c.label}
        </button>
      ))}
    </div>
  )
}

function useToggles(allOff: Set<string>): [Set<string>, (key: string) => void] {
  const [off, setOff] = useState<Set<string>>(allOff)
  const toggle = (key: string) =>
    setOff((prev) => {
      const next = new Set(prev)
      if (next.has(key)) next.delete(key)
      else next.add(key)
      return next
    })
  return [off, toggle]
}

/** Vanilla `offFor`: the chip toggles reset when the slot count changes. */
function useSlotToggles(slotCount: number): [Set<string>, (key: string) => void] {
  const [off, setOff] = useState<Set<string>>(() => new Set(slotCount >= 4 ? ["t"] : []))
  const [offFor, setOffFor] = useState(slotCount)
  if (offFor !== slotCount) {
    setOffFor(slotCount)
    setOff(new Set(slotCount >= 4 ? ["t"] : []))
  }
  const toggle = (key: string) =>
    setOff((prev) => {
      const next = new Set(prev)
      if (next.has(key)) next.delete(key)
      else next.add(key)
      return next
    })
  return [off, toggle]
}

/* ---------- decode throughput (vanilla drawHero decode chart) ---------- */

// the vanilla per-slot dash patterns (SD) — slot lines stay distinguishable in CVD
const SD = ["", "7 3", "1.5 3", "8 3 1.5 3"]
const SLOT_COLORS_DARK = ["#79F2D6", "#FFB66C", "#A0CEFF", "#D69FF3", "#E3CB76", "#82BFCC", "#ABD481", "#FF94A2"]

export function DecodeChart({ history, slotCount }: { history: MetricsHistory | null | undefined; slotCount: number }) {
  const multi = slotCount > 1
  const rows = useMemo(() => {
    const series: Record<string, (number | null | undefined)[] | undefined> = { t: history?.tok_s }
    if (multi) for (let k = 0; k < slotCount; k++) series[`s${k}`] = history?.slot_tok_s?.[k]
    return chartRows(series)
  }, [history, multi, slotCount])

  const chips: ChipDef[] = [{ key: "t", label: t("ov.engine.total"), color: "var(--fg)" }]
  if (multi)
    for (let k = 0; k < slotCount; k++)
      chips.push({ key: `s${k}`, label: `s${k + 1}`, color: SLOT_COLORS_DARK[k % 8], dash: SD[k % 4] || undefined })

  // vanilla: with 4+ slots the total line starts switched off so the slots read
  const [off, toggle] = useSlotToggles(slotCount)
  const keys = chips.map((c) => c.key).filter((k) => !off.has(k))
  const max = nice(Math.max(seriesMax(rows, keys, 0), 40))

  return (
    <div className="flex min-h-0 flex-1 flex-col">
      <div className="mb-1.5 flex items-center gap-2">
        <span className="flex-none font-mono text-[9px] font-medium uppercase tracking-[0.08em] text-fg-3">
          {t("ov.engine.decodeChart")}
        </span>
        <LegendChips chips={chips} off={off} onToggle={toggle} ariaLabel="Decode lines" />
      </div>
      <div className="min-h-[90px] flex-1">
        <ResponsiveContainer width="100%" height="100%">
          <LineChart data={rows} margin={{ top: 4, right: 34, bottom: 0, left: 0 }}>
            <CartesianGrid stroke="var(--border-line)" strokeOpacity={0.5} vertical={false} />
            <XAxis dataKey="i" hide domain={[0, HIST - 1]} />
            <YAxis
              domain={[0, max]}
              width={34}
              tickFormatter={(v: number) => tick(v)}
              tick={AXIS}
              axisLine={false}
              tickLine={false}
            />
            <Tooltip
              cursor={{ stroke: "var(--accent)", strokeOpacity: 0.55, strokeWidth: 1 }}
              content={<ChartTip unit="tok/s" />}
              isAnimationActive={false}
            />
            {chips.map((c) =>
              off.has(c.key) ? null : (
                <Line
                  key={c.key}
                  type="linear"
                  dataKey={c.key}
                  stroke={c.color}
                  strokeWidth={c.key === "t" ? 1.8 : 1.3}
                  strokeDasharray={c.dash}
                  dot={false}
                  connectNulls={false}
                  isAnimationActive={false}
                  name={c.label}
                />
              ),
            )}
          </LineChart>
        </ResponsiveContainer>
      </div>
    </div>
  )
}

/* ---------- prefill rate (vanilla pre-chart) ---------- */

export function PrefillChart({ history }: { history: MetricsHistory | null | undefined }) {
  const rows = useMemo(() => chartRows({ p: history?.prefill_tok_s_mean }), [history])
  const max = nice(Math.max(seriesMax(rows, ["p"], 0), 1000))
  return (
    <div className="flex min-h-0 flex-1 flex-col">
      <div className="mb-1.5 font-mono text-[9px] font-medium uppercase tracking-[0.08em] text-fg-3">
        {t("ov.engine.prefillChart")}
      </div>
      <div className="min-h-[60px] flex-1">
        <ResponsiveContainer width="100%" height="100%">
          <LineChart data={rows} margin={{ top: 4, right: 34, bottom: 0, left: 0 }}>
            <CartesianGrid stroke="var(--border-line)" strokeOpacity={0.5} vertical={false} />
            <XAxis dataKey="i" hide domain={[0, HIST - 1]} />
            <YAxis
              domain={[0, max]}
              width={34}
              tickFormatter={(v: number) => tick(v)}
              tick={AXIS}
              axisLine={false}
              tickLine={false}
            />
            <Tooltip
              cursor={{ stroke: "var(--accent)", strokeOpacity: 0.55, strokeWidth: 1 }}
              content={<ChartTip unit="tok/s" />}
              isAnimationActive={false}
            />
            <Line
              type="linear"
              dataKey="p"
              stroke="var(--fg)"
              strokeWidth={1.6}
              dot={false}
              connectNulls={false}
              isAnimationActive={false}
              name="Prefill"
            />
          </LineChart>
        </ResponsiveContainer>
      </div>
    </div>
  )
}

/* ---------- VRAM per GPU (the preview's VRAM chart) ---------- */

const GPU_COLORS = ["var(--accent)", "var(--accent-2)", "var(--info)", "var(--warn)"]

export function VramChart({ history }: { history: MetricsHistory | null | undefined }) {
  const gpus = history?.gpus ?? []
  const rows = useMemo(() => {
    const series: Record<string, (number | null | undefined)[] | undefined> = {}
    for (const g of gpus) series[`gpu${g.index ?? 0}`] = g.mem_used?.map((v) => (v == null ? null : v / 1024 ** 3))
    return chartRows(series)
  }, [gpus])
  const chips: ChipDef[] = gpus.map((g, i) => ({ key: `gpu${g.index ?? 0}`, label: `GPU${g.index ?? i}`, color: GPU_COLORS[i % GPU_COLORS.length] }))
  const [off, toggle] = useToggles(new Set<string>())
  const keys = chips.map((c) => c.key).filter((k) => !off.has(k))
  const maxGiB = Math.max(1, seriesMax(rows, keys, 0) * 1.15)

  if (!gpus.length)
    return (
      <div className="flex min-h-0 flex-1 flex-col">
        <div className="mb-1.5 font-mono text-[9px] font-medium uppercase tracking-[0.08em] text-fg-3">
          {t("ov.gpus.vram")}
        </div>
        <div className="grid min-h-[60px] flex-1 place-items-center font-mono text-[10px] text-fg-3">{t("ov.gpus.none")}</div>
      </div>
    )

  return (
    <div className="flex min-h-0 flex-1 flex-col">
      <div className="mb-1.5 flex items-center gap-2">
        <span className="flex-none font-mono text-[9px] font-medium uppercase tracking-[0.08em] text-fg-3">
          {t("ov.gpus.vram")} · GiB
        </span>
        <LegendChips chips={chips} off={off} onToggle={toggle} ariaLabel="VRAM lines" />
      </div>
      <div className="min-h-[60px] flex-1">
        <ResponsiveContainer width="100%" height="100%">
          <LineChart data={rows} margin={{ top: 4, right: 34, bottom: 0, left: 0 }}>
            <CartesianGrid stroke="var(--border-line)" strokeOpacity={0.5} vertical={false} />
            <XAxis dataKey="i" hide domain={[0, HIST - 1]} />
            <YAxis
              domain={[0, maxGiB]}
              width={34}
              tickFormatter={(v: number) => v.toFixed(0)}
              tick={AXIS}
              axisLine={false}
              tickLine={false}
            />
            <Tooltip
              cursor={{ stroke: "var(--accent)", strokeOpacity: 0.55, strokeWidth: 1 }}
              content={<ChartTip unit="GiB" />}
              isAnimationActive={false}
            />
            {chips.map((c) =>
              off.has(c.key) ? null : (
                <Line
                  key={c.key}
                  type="linear"
                  dataKey={c.key}
                  stroke={c.color}
                  strokeWidth={1.2}
                  dot={false}
                  connectNulls={false}
                  isAnimationActive={false}
                  name={c.label}
                />
              ),
            )}
          </LineChart>
        </ResponsiveContainer>
      </div>
    </div>
  )
}
