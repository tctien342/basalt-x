/** What makes an alias fast or slow, in short words: kept with its benchmark, because the alias may be changed later. */
import type { EngineSetting } from "@/api/types"
import { keepBounds, modeRow, type AliasesData, type AliasRow } from "@/features/models/domain"
import type { EngineInfo } from "./info"

const MOST = 12, LONG = 120

export function setupOf(a: AliasRow | undefined, data: Pick<AliasesData, "expert_modes" | "missed_q2"> = {}): string[] {
  if (!a) return []
  const d = a.defaults ?? {}, mode = String(d.expert_mode ?? "full"), auto = keepBounds(mode), all = d.expert_reads === "full", copies = data.missed_q2 !== false      // without them on the engine an alias's wish for them does nothing
  return [
    a.adapters.length ? `${a.adapters.length === 1 ? "Adapter" : "Adapters"} ${a.adapters.join(", ")}` : "",
    a.looped ? (typeof a.looped === "number" ? `Looped, ${a.looped} passes` : "Looped") : "",
    auto ? `Auto ${auto[0]} to ${auto[1]} experts` : mode === "full" ? "" : `${modeRow(data.expert_modes, mode)?.name ?? mode} experts`,
    all && mode !== "full" && !mode.startsWith("auto-") ? "Prompts read with all experts" : "",
    d.adaptive_k === "fast" ? "Fast, 2 to 10 experts a word" : d.adaptive_k === "faster" ? "Faster, 1 to 10 experts a word" : d.adaptive_k ? `Adaptive K up to ${d.adaptive_k}` : "",
    d.expert_prior && d.expert_prior !== "off" ? `Experts on the cards preferred (${d.expert_prior})` : "",
    !copies ? "" : d.missed_q2 === "drafts" ? "2-bit copies for drafts" : d.missed_q2 === "all" ? "2-bit copies for all tokens" : "",
    copies && d.prompt_mode === "performance" ? "Short prompts in Performance" : "",
    d.layer_runs ? `Repeated layers run ${Number(d.layer_runs) === 1 ? "once" : `${d.layer_runs} times`}` : "",
    d.quality_mode ? `${String(d.quality_mode)[0].toUpperCase()}${String(d.quality_mode).slice(1)} mode` : "",
  ].filter(Boolean).slice(0, MOST).map((t) => (t.length > LONG ? `${t.slice(0, LONG - 1)}…` : t))
}

/** What of the engine's own settings makes the benchmark's prompts fast, in short words. Only what has an effect on them: they are written without thinking, and the document is too long for the short-prompt mode. */
export function speedupsOf(a: AliasRow | undefined, engine: EngineInfo, settings: readonly EngineSetting[] | null, parallel: number): string[] {
  const set = (key: string) => settings?.find((s) => s.key === key)?.value, d = a?.defaults ?? {}, list = !!d.expert_mode && d.expert_mode !== "full"
  const ahead = Math.min(Number(engine.mtp_max ?? 0), Number(engine.spec ?? 0)), by = String(set("drafter") ?? "mtp"), cards = String(set("gpu-mode") ?? ""), two = String(set("gpu") ?? "").includes(",")
  return [
    ahead > 1 ? `${{ mtp: "MTP", dflash2: "DFlash 2", dmtp: "MTP and DFlash 2" }[by] ?? by} drafting, up to ${ahead} tokens ahead` : "",
    Number(engine.lookup ?? 0) > 0 ? "Repeated text drafted from its copy" : "",
    two && cards === "peer" ? "Second card computes experts too" : two && cards === "split" ? "Layers divided between the cards" : two && cards === "pool" && parallel > 1 ? "Requests shared out between the cards" : "",
    // both work only while one reply runs
    parallel === 1 && Number(set(list ? "expert-preload" : "expert-preload-all") ?? 0) > 0 && (!list || keepBounds(String(d.expert_mode))) ? "Experts fetched ahead" : "",
    !d.quality_mode && String(set("quality-mode") ?? "0") === "2" ? "Performance mode" : "",
  ].filter(Boolean)
}
