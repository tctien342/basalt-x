/** What the engine's frame says, turned into what this page shows: model controls, setup, drafting and pauses. No React. */
import type { MetricsEngineInfo, ModelEntry } from "@/api/types"
import { waiting, type Frame } from "@/app/engine"
import type { Gaps } from "@/app/pause-log"
import type { Tone } from "@/components/ui/badge"
import { bytes, int, isNum } from "@/lib/format"

/** Engine facts read here beyond the shared type (the engine's own READY line, passed through by /metrics). */
export type EngineInfo = MetricsEngineInfo & {
  version?: string; commit?: string; quant?: string; continuous?: number
  batch_slots?: number; batch_slots_asked?: number; lora?: string; lora_lazy?: number
}
export type Model = ModelEntry & {
  status?: { error?: string | null } | null
  parked_mib?: number | null; running?: number; queued?: number
}

export const MIB = 1024 ** 2

export const shortGpu = (s?: string) => (s ?? "").replace(/^NVIDIA\s+(GeForce\s+)?/i, "")
export const shortCpu = (s?: string) => (s ?? "").replace(/\((R|TM)\)/gi, "").replace(/\s+\d+-Core Processor$/i, "")
  .replace(/\s+@.*$/, "").replace(/\s+(CPU|Processor)\b/gi, "").replace(/\s+/g, " ").trim()

/** "2 × RTX 5060 Ti", or "RTX 5090 + RTX 3060". */
export function cardNames(f: Frame): string {
  const count = new Map<string, number>()
  for (const g of f.hardware_static?.gpus ?? []) if (g.name) count.set(shortGpu(g.name), (count.get(shortGpu(g.name)) ?? 0) + 1)
  return [...count].map(([name, n]) => (n > 1 ? `${n} × ${name}` : name)).join(" + ")
}

/* ---- the models and their controls ---- */

export type ControlPath = "load" | "unload" | "sleep" | "wake"
export interface Pending { path: ControlPath; id: string }

export const models = (f: Frame): Model[] => (f.models ?? []) as Model[]

/** Requests running and waiting on one model: its own counts when several are loaded, else the engine's. */
export function traffic(m: Model, f: Frame): { running: number; waiting: number } {
  if (isNum(m.running)) return { running: m.running, waiting: m.queued ?? 0 }
  if (m.id !== f.engine.model) return { running: 0, waiting: 0 }
  const active = f.live.slots?.active ?? 0, busy = f.live.state === "reading" || f.live.state === "generating"
  return { running: active || (busy ? 1 : 0), waiting: waiting(f.live) }
}

export interface Action { path: ControlPath; label: string; off: boolean }
export interface ModelView {
  word: string; tone: Tone; busy: boolean
  /** Load progress in percent, while this model loads. */
  percent: number | null
  loading: boolean
  actions: Action[]
  /** Why Sleep and Unload are off. */
  blocked: string
}

export function modelView(m: Model, f: Frame, pending: Pending | null): ModelView {
  const status = m.status?.value ?? "unloaded", loaded = status === "loaded", asleep = loaded && !!m.asleep, parked = loaded && m.parked_mib != null
  const mine = pending && pending.id === m.id ? pending.path : null, held = !!pending
  const { running, waiting } = traffic(m, f), serving = loaded && (running > 0 || waiting > 0)
  const load = f.live.state === "loading" && m.id === f.engine.model ? f.live.load ?? {} : null
  const loading = status === "loading" || mine === "load" || !!load

  const [word, tone]: [string, Tone] =
    mine === "unload" ? ["Unloading", "read"] : mine === "sleep" ? ["Going to sleep", "read"]
    : mine === "wake" || load?.kind === "wake" ? ["Waking up", "read"] : loading ? ["Loading", "read"]
    : status === "starting" ? ["Checking", "read"] : status === "failed" ? ["Load failed", "err"] : !loaded ? ["Not loaded", "neutral"]
    : parked ? ["Parked in RAM", "neutral"] : asleep ? ["Asleep", "neutral"]
    : serving ? (m.id === f.engine.model && f.live.state === "reading" ? ["Reading", "read"] : ["Generating", "ember"]) : ["Ready", "ok"]

  const off = held || serving
  const actions: Action[] = loaded
    ? [
        // a parked model wakes through a load, which swaps it in beside the others
        parked ? { path: "load", label: "Wake", off: held } : asleep ? { path: "wake", label: "Wake", off } : { path: "sleep", label: "Sleep", off },
        { path: "unload", label: "Unload", off },
      ]
    : [{ path: "load", label: "Load", off: held || loading || !(status === "unloaded" || (status === "failed" && !m.status?.error)) }]

  return {
    word, tone, busy: serving || loading || !!mine, loading,
    percent: loading && isNum(f.live.load?.percent) && m.id === f.engine.model ? f.live.load.percent : null,
    actions,
    blocked: serving ? `${running} running${waiting ? `, ${waiting} waiting` : ""}. The engine refuses to sleep or unload until they finish.` : "",
  }
}

/** The models list shows that a control did its work (or the model is gone). */
export function took(p: Pending, list: Model[]): boolean {
  const m = list.find((x) => x.id === p.id), status = m?.status?.value
  if (p.path === "unload") return status !== "loaded"
  if (p.path === "sleep") return status === "loaded" && !!m?.asleep
  if (p.path === "wake") return status === "loaded" && !m?.asleep
  return status === "loading" || (status === "loaded" && !m?.asleep && m?.parked_mib == null)
}

/* ---- what runs, on which hardware ---- */

export interface Fact { label: string; value: string; hint?: string; mono?: boolean }

export function machineFacts(f: Frame): Fact[] {
  const e = f.engine as EngineInfo, hw = f.hardware, st = f.hardware_static, gpus = hw?.gpus ?? []
  const fact = (label: string, value: unknown, hint?: string, mono?: boolean): Fact | null => (value === undefined || value === null || value === "" ? null : { label, value: String(value), hint, mono })
  const slots = e.batch_slots ?? f.live.slots?.total
  const inputs = (models(f).find((m) => m.id === e.model)?.architecture?.input_modalities ?? []).join(", ")
  const cardSlots = gpus.filter((g) => isNum(g.expert_slots)).map((g, i) => `${int(g.expert_slots)} on card ${g.index ?? i}`).join(", ")
  const link = gpus.find((g) => isNum(g.pcie_gen))
  const traffic = gpus.filter((g) => isNum(g.pcie_rx_mb)).map((g, i) => `card ${g.index ?? i} ${int(g.pcie_rx_mb)} in, ${int(g.pcie_tx_mb)} out`).join("; ")
  return [
    // the engine says "Unknown" of a model file its registry has no entry for
    fact("Quantisation", e.quant?.toLowerCase() === "unknown" ? null : e.quant, "How the weights are packed. A smaller format takes less memory."),
    fact("Accepts", inputs, f.vision_policy ? `Where pictures are encoded: ${f.vision_policy}.` : undefined),
    // as many as were asked for is what the setting already says
    fact("Conversations at the same time", isNum(e.batch_slots_asked) && isNum(slots) && e.batch_slots_asked > slots ? slots : null, `${e.batch_slots_asked} were asked for; memory allowed fewer.`),
    fact("Expert places", cardSlots, isNum(e.expert_total) ? `Room for experts in graphics memory. The model has ${int(e.expert_total)}.` : undefined),
    fact("Experts in RAM", isNum(e.ram_experts_mib) ? bytes(e.ram_experts_mib * MIB) : null, "Kept in system memory for the cards to read from."),
    fact("Graphics cards", cardNames(f)),
    fact("PCIe link", link ? `Gen ${link.pcie_gen} ×${link.pcie_width}` : null, traffic ? `MiB/s now: ${traffic}.` : undefined),
    fact("Processor", shortCpu(st?.cpu_name), [isNum(st?.threads) ? `${st.threads} threads` : "", isNum(hw?.cpu) ? `${int(hw.cpu)}% busy` : ""].filter(Boolean).join(", ")),
    fact("Disk read", isNum(hw?.disk_read_mb) ? `${hw.disk_read_mb.toFixed(1)} MiB/s` : null),
    fact("Driver", st?.driver ? `${st.driver}${st.cuda ? `, CUDA ${st.cuda}` : ""}` : null),
    fact("Version", e.version),
    fact("Commit", e.commit && e.commit !== "unknown" ? e.commit : null, undefined, true),
  ].filter((x): x is Fact => x !== null)
}

/* ---- drafting and pauses ---- */

export interface Drafted { id: string; time: number | null; model: string; written: number | null; offered: number; accepted: number; step: number | null }

export function drafting(f: Frame, count = 8): { rows: Drafted[]; offered: number; accepted: number } {
  const rows: Drafted[] = []
  for (const r of f.requests) {
    const offered = r.drafts_offered, accepted = r.drafts_accepted
    if (!isNum(offered) || offered <= 0 || !isNum(accepted)) continue
    rows.push({ id: r.id ?? String(rows.length), time: r.time ?? null, model: r.model ?? "", written: r.output_tokens ?? null, offered, accepted, step: isNum(r.draft_len) ? r.draft_len : null })
    if (rows.length === count) break
  }
  return { rows, offered: rows.reduce((n, r) => n + r.offered, 0), accepted: rows.reduce((n, r) => n + r.accepted, 0) }
}

const CAUSES: Record<string, string> = {
  window_gpu: "A long step on the graphics cards", cpu_offload: "Experts computed on the processor", kv: "Making room in conversation memory",
  emit: "Sending tokens out", idle: "The engine was waiting for work", command: "Other work between steps, such as starting a request", other: "Not attributed",
}
export const causeWord = (c?: string) => CAUSES[c ?? ""] ?? c ?? "Not attributed"

/** How often a guess is kept, by its place in the step (0..1 each): the mean over what the slots wrote last. */
export function byPlace(f: Frame): number[] {
  const all = (f.slots ?? []).map((s) => s.accept_pos).filter((v): v is number[] => Array.isArray(v) && v.length > 0 && v.every(isNum))
  return Array.from({ length: Math.max(0, ...all.map((v) => v.length)) }, (_, i) => { const at = all.filter((v) => i < v.length); return at.reduce((n, v) => n + v[i], 0) / at.length })
}

/** At this limit and below, a step for several slots is a pause to the engine although nothing is wrong. */
const TIGHT_MS = 50

/** `total` and `causes` are the engine's own counts, once for each slot; `rows` are the moments, oldest first. `tight`: its limit is so low that normal steps count. */
export function pauses(f: Frame) {
  const g = f.gaps as Gaps | null
  if (!g?.counts) return null
  const causes = Object.entries(g.counts).filter(([, n]) => n > 0).sort((a, b) => b[1] - a[1])
  return {
    bar: g.bar_ms, tight: isNum(g.bar_ms) && g.bar_ms <= TIGHT_MS, longest: g.gap_max_ms, total: causes.reduce((n, [, v]) => n + v, 0),
    causes: causes.map(([c, n]) => ({ word: causeWord(c), n })), rows: f.pauses ?? [],
  }
}

/** "Slot 2", "Slots 1, 2 and 5". */
export function slotsText(slots: readonly number[], system?: number): string {
  const own = slots.filter((s) => s !== system).map((s) => s + 1), names = [...own.map(String), ...(own.length < slots.length ? ["System"] : [])]
  const list = names.length > 1 ? `${names.slice(0, -1).join(", ")} and ${names.at(-1)}` : names[0]
  return own.length ? `${own.length > 1 ? "Slots" : "Slot"} ${list}` : list
}
