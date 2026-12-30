/** What makes an alias fast or slow, in short words: kept with its benchmark, because the alias may be changed later. */
import { keepBounds, modeRow, type AliasesData, type AliasRow } from "@/features/models/domain"

const MOST = 12, LONG = 120

export function setupOf(a: AliasRow | undefined, data: Pick<AliasesData, "expert_modes"> = {}): string[] {
  if (!a) return []
  const d = a.defaults ?? {}, mode = String(d.expert_mode ?? "full"), auto = keepBounds(mode), all = d.expert_reads === "all"
  return [
    a.adapters.length ? `${a.adapters.length === 1 ? "Adapter" : "Adapters"} ${a.adapters.join(", ")}` : "",
    a.looped ? "Looped" : "",
    auto ? `Auto ${auto[0]} to ${auto[1]} experts` : mode === "full" ? "" : `${modeRow(data.expert_modes, mode)?.name ?? mode} experts`,
    all && mode !== "full" ? "Prompts read with all experts" : "",
    d.adaptive_k === "fast" ? "Fast, 2 to 10 experts a word" : d.adaptive_k === "faster" ? "Faster, 1 to 10 experts a word" : d.adaptive_k ? `Adaptive K up to ${d.adaptive_k}` : "",
    d.missed_q2 === "drafts" ? "2-bit copies for drafts" : d.missed_q2 === "all" ? "2-bit copies for all tokens" : "",
    d.prompt_mode === "performance" ? "Short prompts in Performance" : "",
    d.quality_mode ? `${String(d.quality_mode)[0].toUpperCase()}${String(d.quality_mode).slice(1)} mode` : "",
  ].filter(Boolean).slice(0, MOST).map((t) => (t.length > LONG ? `${t.slice(0, LONG - 1)}…` : t))
}
