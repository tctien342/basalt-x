/**
 * What each optimisation of the Model tab gave and cost when it was measured: the only place with these figures.
 * They belong to one pack and to the releases named here, so on another pack the page says that they were not measured there. Every reply that counts had its setting
 * proven at work (experts a word, 2-bit copies used) and ran in a known slot. A setting that gave nothing says so; null: not measured yet. Never an estimate.
 */
export const RUN = { pack: "Flash-Next NVFP4-DQ8", engine: "31g", date: "1 Jan 2027" }

export type Optimisation = "list" | "list-code" | "list-code-reads-all" | "auto" | "needed" | "fast" | "faster" | "copies-drafts" | "copies-all" | "copies-prompt" | "performance" | "looped"
export const MEASURED: Record<Optimisation, string | null> = {
  list: null,             // every list but Coding, and every number of experts but 128 to 512
  "list-code": "new prompts are read in 18% less time; no gain found while writing. On an older pack it broke Vietnamese and made more code wrong.",
  "list-code-reads-all": "takes away the list's faster reading. On an older pack it did not repair Vietnamese.",
  auto: "no gain in speed found with one chat, and prompts are read no faster. With four chats not measured well enough to say.",
  needed: "no gain in speed at 16. Answers stay very close to the full model.",
  fast: "about 11% faster, with one chat as with four. Answers stay close to the full model.",
  faster: null,           // a new rule since 1 Jan 2027: the figures of 31g do not hold for it
  "copies-drafts": null,
  "copies-all": "no gain in speed found with one chat, so a reply that runs alone does not use them.",
  "copies-prompt": "a new prompt of up to about 900 tokens is read in 12 to 26% less time. No gain found at 2,600 tokens.",
  performance: null,      // the same
  looped: null,
}

/** Whether these figures are of the pack in use; undefined while it is not known. */
export const ofPack = (pack?: string) => !pack || pack === RUN.pack

/** The line under a setting. */
export function measuredLine(what: Optimisation, pack?: string, lines = MEASURED): string {
  if (!ofPack(pack)) return `Not measured on this pack (${pack}).`
  const said = lines[what]
  return said ? `Measured ${RUN.date} on ${RUN.pack}, release ${RUN.engine}: ${said}` : "Not measured yet."
}

/** "Experts for each word", each against ten experts in turn with it. In the order of `COUNT_COLUMNS`; null: not measured. */
export const COUNT_COLUMNS = ["Code", "Prose", "3 turns", "4 chats", "word"]
export const COUNT_FIGURES: Record<"ten" | "needed" | "fast" | "faster", (string | null)[]> = {
  ten: ["0%", "0%", "0%", "0%", "98%"],
  needed: ["±0%", null, null, null, "98%"],
  fast: ["+11%", "+10%", "+12%", "+11%", "95%"],
  faster: [null, null, null, null, null],
}
export const COUNT_NOTES = [
  `31 Dec 2026 and 1 Jan 2027, ${RUN.pack} on this server, releases 31f and 31g, everything else off. Speed is tokens a second against ten experts in turn with it; each figure is good to 3 to 7 points.`,
  "Code: 10 rounds with one chat, As needed 17. Prose: 4. Three turns: 4 chats about code. Four chats: 4 rounds of code and prose together.",
  "Same next word: how often the likeliest next word is the full model's, over 12 texts of code, English and Vietnamese. The full model agrees with itself in 98%, so more cannot be seen.",
  "KL divergence, the distance from the full model: As needed 0.003, Fast 0.013. A second run of the full model: 0.001.",
  "Faster has a new rule, not measured yet: a word's best expert always counts, the others only if they weigh enough, more where no graphics card holds them. Performance beside it changes nothing.",
  "Prompts are always read with ten experts, and a looped reply uses ten. Max thinking uses its full number while it thinks; the choice counts from the answer on. It also counts in tool calls and JSON.",
]
