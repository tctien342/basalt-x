/**
 * Number formatting + pure readings ports from serve/web/basalt-x.js (the
 * vanilla behavioural spec). Every KPI/caption string in the Overview flows
 * through here so units, scopes and the missing-value dash are one tested
 * place (plan Task 3 step 5: "KPI formatting (units, scopes, missing → dash)").
 */
import type { Metrics, SlotRow } from "@/api/types"

const num = (v: unknown): v is number => typeof v === "number" && Number.isFinite(v)

/** Vanilla `fmt`: en-US grouping with fixed decimals; missing → "-". */
export function fmt(v: unknown, d = 0): string {
  return num(v)
    ? v.toLocaleString("en-US", { minimumFractionDigits: d, maximumFractionDigits: d })
    : "-"
}

export const r0 = (v: unknown): string => (num(v) ? String(Math.round(v)) : "-")

/** Vanilla `gib`: bytes → GiB with one decimal; missing → "-". */
export function gib(n: unknown): string {
  return num(n) ? (n / 1024 ** 3).toFixed(1) : "-"
}

/** Vanilla `kt`: 41.2k / 262k token shortening. */
export function kt(n: unknown): string {
  if (!num(n)) return "-"
  return n >= 100_000 ? `${Math.round(n / 1000)}k` : n >= 1000 ? `${(n / 1000).toFixed(1)}k` : String(n)
}

/** Vanilla `lim`: token limits — 8,192 / 41.2k / 262k. */
export function lim(n: unknown): string {
  return num(n) ? (n >= 10_000 ? kt(n) : fmt(n)) : "-"
}

/** Vanilla `tick`: chart tick labels (1.5k / 8192). */
export function tick(n: number): string {
  return n >= 1000 ? `${+(n / 1000).toFixed(1)}k` : String(Math.round(n))
}

/** Vanilla `memorySize`: bytes → "34.20 GiB" / "512.0 MiB"; missing/negative → "—". */
export function memorySize(value: unknown): string {
  if (!num(value) || value < 0) return "—"
  return value >= 1024 ** 3 ? `${fmt(value / 1024 ** 3, 2)} GiB` : `${fmt(value / 1024 ** 2, 1)} MiB`
}

/** Vanilla `reading`: a labelled measurement; missing → "—". */
export function reading(value: unknown, unit = "", decimals = 0): string {
  return num(value) ? `${fmt(value, decimals)}${unit}` : "—"
}

const p2 = (n: number) => String(n).padStart(2, "0")

/** Vanilla `clock`: HH:MM:SS from epoch ms. */
export function clock(ms: number): string {
  const d = new Date(ms)
  return `${p2(d.getHours())}:${p2(d.getMinutes())}:${p2(d.getSeconds())}`
}

/** Vanilla `dur`: ms → "45 s" / "12 min" / "1.5 h"; missing/non-positive → "-". */
export function dur(ms: unknown): string {
  if (!num(ms) || ms <= 0) return "-"
  return ms < 60_000 ? `${Math.round(ms / 1000)} s` : ms < 3_600_000 ? `${Math.round(ms / 60_000)} min` : `${(ms / 3_600_000).toFixed(1)} h`
}

/** Vanilla `shortGpu`/`shortCpu`: marketing-name trimming for the GPU/System rows. */
export function shortGpu(s: string | null | undefined): string {
  return String(s || "").replace(/^NVIDIA\s+/i, "").replace(/^GeForce\s+/i, "")
}
export function shortCpu(s: string | null | undefined): string {
  return String(s || "")
    .replace(/\((R|TM)\)/gi, "")
    .replace(/\s+\d+-Core Processor$/i, "")
    .replace(/\s+CPU\s+@.*$/i, "")
    .replace(/\s+Processor$/i, "")
    .replace(/\s+/g, " ")
    .trim()
}

/* ---------- readings ---------- */

import { t } from "@/lib/strings"

const STATE_KEYS = {
  idle: "ov.state.idle",
  reading: "ov.state.reading",
  generating: "ov.state.generating",
  loading: "ov.state.loading",
  unloaded: "ov.state.unloaded",
  asleep: "ov.state.asleep",
} as const

export const stateLabel = (s: string | null | undefined): string =>
  s && s in STATE_KEYS ? t(STATE_KEYS[s as keyof typeof STATE_KEYS]) : t("ov.state.unavailable")

const PHASE_KEYS = {
  prefill: "ov.slots.phase.prefill",
  decoding: "ov.slots.phase.decode",
  idle: "ov.slots.phase.idle",
  preempted: "ov.slots.phase.preempted",
} as const

/** Vanilla `slotPhase`: the scheduler slot's word phase (never colour alone). */
export function slotPhase(s: SlotRow): string {
  return s.state && s.state in PHASE_KEYS ? t(PHASE_KEYS[s.state as keyof typeof PHASE_KEYS]) : t("ov.slots.phase.unknown")
}

/** Vanilla `slotDecodeMode`: decode_mode says nothing while the slot reads a prompt. */
export function slotDecodeMode(s: SlotRow | undefined): string {
  return s?.state === "decoding" && ["GEN", "SGEN", "BGEN"].includes(s.decode_mode ?? "") ? (s.decode_mode as string) : ""
}

/** Vanilla `freshTokens`: prompt tokens actually read (seen minus reused). */
export function freshTokens(seen: unknown, reused: unknown): number | null {
  return num(seen) && num(reused) ? Math.max(0, seen - reused) : null
}

/** Vanilla `prefixHit`: reused/prompt as a whole percent; null when unreported. */
export function prefixHit(s: { reused?: unknown; prompt_tokens?: unknown }): number | null {
  return num(s.reused) && num(s.prompt_tokens) && s.prompt_tokens > 0
    ? Math.round((s.reused / s.prompt_tokens) * 100)
    : null
}

/** Vanilla `accept`: drafts accepted/offered percent; null when nothing was offered. */
export function accept(s: { drafts_offered?: unknown; drafts_accepted?: unknown }): number | null {
  return num(s.drafts_offered) && s.drafts_offered > 0 && num(s.drafts_accepted)
    ? (s.drafts_accepted / s.drafts_offered) * 100
    : null
}

/** Vanilla `kvPool`: the physical K/V cell pool only when it reports consistently. */
export function kvPool(m: Pick<Metrics, "kv_pool">): { used_cells: number; free_cells: number; total_cells: number } | null {
  const p = m.kv_pool
  return p && num(p.used_cells) && num(p.free_cells) && num(p.total_cells) && p.total_cells > 0
    ? { used_cells: p.used_cells, free_cells: p.free_cells, total_cells: p.total_cells }
    : null
}

/** Vanilla `nicely`: the chart axis ceiling from the vanilla STEPS ladder. */
const STEPS = [10, 20, 50, 100, 120, 150, 160, 200, 250, 300, 400, 500, 600, 800, 1000, 1200, 1500, 2000, 3000, 4000, 5000, 8000, 10000, 16000, 20000, 32000, 50000]
export function nice(v: number): number {
  return STEPS.find((s) => s >= v * 1.15) || Math.ceil((v * 1.15) / 10_000) * 10_000
}

/** Vanilla `tail`: the last HIST samples, null-padded at the start so the newest sits at the right edge. */
export const HIST = 60
export function tail(a: (number | null | undefined)[] | null | undefined): (number | null)[] {
  const v = (a ?? []).slice(-HIST).map((x) => (num(x) ? x : null))
  while (v.length < HIST) v.unshift(null)
  return v
}

/** Vanilla `stats`: min/max/avg/last over the finite samples; null when none. */
export function stats(a: (number | null | undefined)[]): { min: number; max: number; avg: number; last: number } | null {
  const v = (a ?? []).filter((x): x is number => typeof x === "number" && Number.isFinite(x))
  return v.length
    ? { min: Math.min(...v), max: Math.max(...v), avg: v.reduce((t, x) => t + x, 0) / v.length, last: v[v.length - 1] }
    : null
}

/** Vanilla `busyStats`: stats over the samples that ran (> 0). */
export function busyStats(a: (number | null | undefined)[]) {
  return stats((a ?? []).map((x) => (typeof x === "number" && x > 0 ? x : null)))
}

/** Vanilla `link`: the PCIe device observation ("Gen4 ×16"); "" when unreported. */
export function link(g: { pcie_gen?: number | null; pcie_width?: number | null }): string {
  return num(g.pcie_gen) ? `Gen${g.pcie_gen}${num(g.pcie_width) ? ` ×${g.pcie_width}` : ""}` : ""
}

