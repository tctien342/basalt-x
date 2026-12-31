/**
 * What each optimisation of the Model tab gave and cost when it was measured: the only place with these figures.
 * They belong to one pack and one engine, so on another pack the page says that it was not measured there. Every reply that counts had its setting
 * proven at work (experts a word, 2-bit copies used) and ran in a known slot. A setting that gave nothing says so; null: not measured yet. Never an estimate.
 */
export const RUN = { pack: "Flash-Next NVFP4-DQ8", engine: "31f", date: "31 Dec 2026" }

export type Optimisation = "list" | "auto" | "needed" | "fast" | "faster" | "copies-drafts" | "copies-all" | "copies-prompt" | "performance" | "looped"
export const MEASURED: Record<Optimisation, string | null> = {
  list: null,
  auto: null,
  needed: null,
  fast: null,
  faster: null,
  "copies-drafts": null,
  "copies-all": null,
  "copies-prompt": null,
  performance: null,
  looped: null,
}

/** The line under a setting. `pack`: the one in use, undefined while it is not known. */
export function measuredLine(what: Optimisation, pack?: string, lines = MEASURED): string {
  if (pack && pack !== RUN.pack) return `Not measured on this pack (${pack}).`
  const said = lines[what]
  return said ? `Measured ${RUN.date} on ${RUN.pack}: ${said}` : "Not measured yet."
}
