/**
 * GPUs card — the vanilla sidebar port (drawSide/sbGpu/sbTable/sbLoad/
 * sbPower/sbTemp/vramRow): per-GPU load/power/temp trends with min/avg/last
 * captions, the VRAM row with bar, and the System block (CPU/RAM/disk/
 * driver). 3+ GPUs fold into the vanilla aggregate table.
 */
import type { GpuReading, HardwareStaticGpu, MetricsHardware, MetricsHardwareStatic, MetricsHistoryGpu } from "@/api/types"

import { Sparkline } from "./Frame"
import { gib, link, r0, shortCpu, shortGpu, stats, tail } from "./format"
import { t } from "@/lib/strings"

const METRIC_ROW = "flex items-baseline gap-2 font-mono text-[11px] leading-tight"

function MetricLine({
  k,
  st,
  num: value,
  unit,
}: {
  k: string
  st?: string
  num: string
  unit?: string
}) {
  return (
    <div className={METRIC_ROW}>
      <span className="font-sans text-fg-2">{k}</span>
      {st && <span className="truncate text-[10px] text-fg-3 tnum">{st}</span>}
      <span className="ml-auto whitespace-nowrap font-medium text-fg tnum">
        {value}
        {unit && <span className="ml-1 text-[10px] text-fg-3">{unit}</span>}
      </span>
    </div>
  )
}

function Bar({ fraction }: { fraction: number }) {
  return (
    <span className="mt-1 block h-1 overflow-hidden rounded-[2px] bg-accent/15">
      <i
        className="block h-full rounded-[2px] bg-accent transition-[width] duration-[600ms] ease-out"
        style={{ width: `${(Math.min(1, Math.max(0, fraction || 0)) * 100).toFixed(1)}%` }}
      />
    </span>
  )
}

/** Vanilla sbLoad/sbPower/sbTemp: a labelled reading with its 60 s trend. */
function TrendMetric({
  label,
  now,
  unit,
  stat,
  values,
  lo,
  hi,
  max,
  limit,
  stroke = "var(--accent)",
}: {
  label: string
  now: string
  unit?: string
  stat?: string
  values: (number | null)[]
  lo?: number
  hi?: number
  max?: number
  limit?: number | null
  stroke?: string
}) {
  return (
    <div className="flex min-w-0 flex-col gap-1">
      <MetricLine k={label} st={stat} num={now} unit={unit} />
      <span className="relative block h-[22px]">
        <Sparkline values={values} lo={lo} hi={hi} max={max} limit={limit} stroke={stroke} fill={stroke} />
      </span>
    </div>
  )
}

function GpuBlock({
  g,
  h,
  name,
  alone,
}: {
  g: GpuReading
  h: MetricsHistoryGpu | undefined
  name: string
  alone: boolean
}) {
  const util = tail(h?.util)
  const power = tail(h?.power)
  const temp = tail(h?.temp)
  const us = stats(util)
  const ps = stats(power)
  const ts = stats(temp)
  const linkText = link(g)
  const powerLimit = g.power_limit ?? null
  return (
    <div className="flex min-w-0 flex-col gap-2 border-t border-border-line/60 px-1 py-2.5 first:border-t-0">
      <div className="flex min-w-0 items-baseline justify-between gap-3">
        <span className="min-w-0 truncate text-[12px] font-semibold text-fg">{name}</span>
        <span className="flex-none whitespace-nowrap font-mono text-[10px] text-fg-3">
          {!alone && g.temp != null && (
            <b className="mr-1 text-[11px] font-medium text-fg tnum">{Math.round(g.temp)}</b>
          )}
          {!alone && g.temp != null && linkText ? " · " : ""}
          {linkText}
        </span>
      </div>
      <div className="flex min-w-0 flex-col">
        <MetricLine
          k={t("ov.gpus.vram")}
          num={g.mem_used != null ? `${gib(g.mem_used)} / ${gib(g.mem_total)}` : "-"}
          unit="GiB"
        />
        <Bar fraction={g.mem_total ? (g.mem_used ?? 0) / g.mem_total : 0} />
      </div>
      <TrendMetric
        label={t("ov.gpus.load")}
        now={g.util != null ? `${Math.round(g.util)}%` : "-"}
        stat={us ? `Min ${Math.round(us.min)} · Avg ${Math.round(us.avg)}%` : undefined}
        values={util}
        lo={0}
        hi={100}
      />
      <TrendMetric
        label={t("ov.gpus.power")}
        now={`${r0(g.power)}${powerLimit != null ? ` / ${Math.round(powerLimit)}` : ""}`}
        unit="W"
        stat={ps ? `Avg ${Math.round(ps.avg)} W` : undefined}
        values={power}
        max={powerLimit != null && powerLimit > 0 ? powerLimit : Math.max(1, ps?.max ?? 1)}
        limit={powerLimit}
        stroke="var(--fg-2)"
      />
      {alone && ts && (
        <TrendMetric
          label={t("ov.gpus.temp")}
          now={r0(g.temp)}
          unit="°C"
          stat={`Min ${Math.round(ts.min)} · Max ${Math.round(ts.max)} °C`}
          values={temp}
          lo={Math.min(40, Math.floor(ts.min) - 5)}
          hi={Math.max(85, Math.ceil(ts.max) + 5)}
          stroke="var(--fg-2)"
        />
      )}
    </div>
  )
}

/** Vanilla sbTable: the ≥3-GPU aggregate table (Load/VRAM/Power/°C + all-GPU mean). */
function GpuTable({ gpus, hist, names }: { gpus: GpuReading[]; hist: Record<number, MetricsHistoryGpu | undefined>; names: Record<number, string> }) {
  const series = (k: "util" | "power") =>
    tail(hist[0] ? hist[0][k] : []).map((_, i) => {
      const v = gpus.map((g) => tail(hist[g.index ?? 0]?.[k])[i]).filter((x): x is number => x != null)
      return v.length ? v.reduce((a, b) => a + b, 0) / (k === "util" ? v.length : 1) : null
    })
  const load = gpus.filter((g) => g.util != null)
  const mean = load.length ? load.reduce((a, g) => a + (g.util ?? 0), 0) / load.length : null
  const sum = (k: "power" | "power_limit") => gpus.reduce((a, g) => a + (g[k] ?? 0), 0)
  return (
    <div className="flex min-w-0 flex-col gap-1 px-1 py-2">
      <div className="grid grid-cols-[48px_76px_72px_minmax(0,1fr)] gap-x-2.5 font-mono text-[10px] text-fg-3">
        <span className="text-left">{t("ov.gpus.load")}</span>
        <span className="text-right">VRAM GiB</span>
        <span className="text-right">Power W</span>
        <span className="text-right">°C</span>
      </div>
      {gpus.map((g) => (
        <div key={g.index} className="grid grid-cols-[48px_76px_72px_minmax(0,1fr)] items-baseline gap-x-2.5 border-t border-border-line/60 py-1.5 font-mono text-[11px] text-fg tnum">
          <span className="col-span-4 flex justify-between font-sans text-[11px] font-medium">
            <span className="min-w-0 truncate">{names[g.index ?? 0] ?? `GPU ${g.index}`}</span>
            <span className="font-mono text-[10px] font-normal text-fg-3">{link(g)}</span>
          </span>
          <span className="text-left">{g.util != null ? `${Math.round(g.util)}%` : "-"}</span>
          <span className="text-right">
            {gib(g.mem_used)}
            <span className="text-fg-3">/{gib(g.mem_total)}</span>
          </span>
          <span className="text-right">
            {r0(g.power)}
            <span className="text-fg-3">/{r0(g.power_limit)}</span>
          </span>
          <span className="text-right">{r0(g.temp)}</span>
        </div>
      ))}
      <div className="mt-1 flex flex-col gap-2 border-t border-border-line pt-2">
        <span className="text-[11px] font-semibold text-fg">{t("ov.gpus.all", { n: gpus.length })}</span>
        <TrendMetric label={t("ov.gpus.meanLoad")} now={mean != null ? `${Math.round(mean)}%` : "-"} values={series("util")} lo={0} hi={100} />
        <TrendMetric
          label={t("ov.gpus.power")}
          now={`${r0(sum("power"))}${sum("power_limit") ? ` / ${Math.round(sum("power_limit"))}` : ""}`}
          unit="W"
          values={series("power")}
          max={Math.max(1, sum("power_limit") || 1)}
          limit={sum("power_limit") || null}
          stroke="var(--fg-2)"
        />
      </div>
    </div>
  )
}

export function GpuCard({
  hardware,
  hardwareStatic,
  history,
}: {
  hardware: MetricsHardware | null | undefined
  hardwareStatic: MetricsHardwareStatic | null | undefined
  history: MetricsHistoryGpu[] | null | undefined
}) {
  const G = hardware?.gpus ?? []
  const H: Record<number, MetricsHistoryGpu | undefined> = Object.fromEntries((history ?? []).map((x) => [x.index ?? 0, x]))
  const named: Record<number, string> = Object.fromEntries((hardwareStatic?.gpus ?? []).map((g: HardwareStaticGpu) => [g.index ?? 0, shortGpu(g.name)]))
  const title = (g: GpuReading) => `GPU ${g.index} · ${named[g.index ?? 0] ?? "GPU"}`

  const cpu = shortCpu(hardwareStatic?.cpu_name)
  return (
    <div className="flex min-w-0 flex-col">
      {!G.length ? (
        <p className="px-1 py-2 font-mono text-[11px] text-fg-3">{t("ov.gpus.none")}</p>
      ) : G.length >= 3 ? (
        <GpuTable gpus={G} hist={H} names={named} />
      ) : (
        <div className="flex flex-col">
          {G.map((g) => (
            <GpuBlock key={g.index} g={g} h={H[g.index ?? 0]} name={title(g)} alone={G.length === 1} />
          ))}
        </div>
      )}
      <div className="mt-1 flex min-w-0 flex-col gap-1.5 border-t border-border-line pt-2.5">
        <div className="flex items-baseline justify-between gap-2">
          <span className="text-[11px] font-semibold text-fg">{t("ov.system.title")}</span>
          <span className="min-w-0 truncate font-mono text-[10px] text-fg-3" title={hardwareStatic?.cpu_name}>
            {cpu}
          </span>
        </div>
        <MetricLine k={t("ov.system.cpu")} num={hardware?.cpu != null ? `${Math.round(hardware.cpu)}%` : "-"} />
        <div className="flex min-w-0 flex-col">
          <MetricLine
            k={t("ov.system.ram")}
            num={hardware?.ram_total != null ? `${gib(hardware.ram_used)} / ${gib(hardware.ram_total)}` : "-"}
            unit="GiB"
          />
          <Bar fraction={hardware?.ram_total ? (hardware.ram_used ?? 0) / hardware.ram_total : 0} />
        </div>
        <MetricLine k={t("ov.system.disk")} num={hardware?.disk_read_mb != null ? hardware.disk_read_mb.toFixed(1) : "-"} unit="MiB/s" />
        {hardwareStatic?.driver && (
          <p className="truncate font-mono text-[10px] text-fg-3">
            {t("ov.system.driver")} {hardwareStatic.driver}
            {hardwareStatic.cuda ? ` · CUDA ${hardwareStatic.cuda}` : ""}
          </p>
        )}
      </div>
    </div>
  )
}
