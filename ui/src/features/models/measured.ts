/**
 * What each optimisation of the Model tab gave and cost when it was measured: the only place with these figures.
 * They belong to one pack and to the releases named here, so on another pack the page says that they were not measured there. Every reply that counts had its setting
 * proven at work (experts a word, 2-bit copies used) and ran in a known slot. A setting that gave nothing says so; null: not measured yet. Never an estimate.
 */
export const RUN = { pack: "Flash-Next NVFP4-DQ8", engine: "1a", date: "1 Jan 2027" }
/** The repeated layers (`runs-`) were measured on the one pack that has them. */
export const REPEATED_RUN = { pack: "Agnes 3.1 Pro", engine: "1c", date: "1 Jan 2027" }
const runOf = (what: string) => (what.startsWith("runs-") ? REPEATED_RUN : RUN)

export type Optimisation = "list" | "list-code" | "list-code-reads-all" | "auto" | "needed" | "fast" | "faster" | "copies-drafts" | "copies-all" | "copies-prompt" | "performance" | "prior-light" | "prior-medium" | "prior-strong" | "runs-1" | "runs-2" | "runs-shared" | "looped"
/** The one run of "Prefer experts on the cards": a test build of that release with the setting in it, 1 Jan 2027. */
const PRIOR_RUN = "Performance in the same run: about 31% faster with four, KL divergence 0.015. A small run on a test build (n49-prior): two sets of four chats, each twice, and seven texts with one chat, English and code."
export const MEASURED: Record<Optimisation, string | null> = {
  list: null,             // every list but Coding, and every number of experts but 128 to 512
  "list-code": "no sure gain in speed found while writing. Code stays close (about 97% of the next words are the full model's). Languages other than English suffer much.",
  "list-code-reads-all": "not measured with this switch. The list alone: no sure gain in speed while writing, and languages other than English suffer much.",
  auto: "no gain in speed found, with one chat or with four. About 97% of the next words are the full model's.",
  needed: "no gain in speed found at 16. About 98% of the next words are the full model's.",
  fast: "about 7% faster with one chat. With four about 10%, in two rounds only, so not sure. About 96% of the next words are the full model's.",
  faster: "about 20% faster with one chat, about 40 to 65% with four. About 94% of the next words are the full model's, fewest in prose (about 88%).",
  "copies-drafts": "no gain in speed found with one chat, so a chat that runs alone uses none. With several not measured.",
  "copies-all": "no gain in speed found, with one chat or with four. A chat that runs alone uses none. About 99% of the next words are the full model's.",
  "copies-prompt": "a new prompt of about 150 tokens is read in about 13% less time. At 400 to 2,600 tokens no gain was found.",
  performance: "about 8% faster with one chat, about 25 to 45% with four. About 97% of the next words are the full model's. With several chats it is quicker and closer than Fast, with one about as quick.",
  "prior-light": `no gain in speed found with one chat, about 11% faster with four. About 98% of the next words are the full model's, KL divergence 0.006. ${PRIOR_RUN}`,
  "prior-medium": `no gain in speed found with one chat, about 26% faster with four. About 96% of the next words are the full model's, KL divergence 0.010. ${PRIOR_RUN}`,
  "prior-strong": `no gain in speed found with one chat, about 33% faster with four. About 95% of the next words are the full model's, KL divergence 0.021. ${PRIOR_RUN}`,
  "runs-1": "the answers differ more from the full model: KL divergence about 0.036 over four texts, from 0.001 to 0.07 by text, where two runs of the full model differ by about 0.006. With four chats 5 to 8% faster, in a single pair of runs. With one chat there is no sure figure for the speed yet.",
  "runs-2": "very close to the full model: KL divergence about 0.008, where two runs of the full model differ by 0.004 to 0.006. There is no sure figure for the speed yet.",
  "runs-shared": "the repeated layers keep their experts in memory once, whatever number of passes is chosen. That writes about 13.5% faster with four chats and 10.4% with one than a copy for each pass, and the answers differ no more than two runs do.",
  // on the build after that release, which counts passes for each alias (n49-loop, window 3)
  looped: "on the build after it, with one chat, 2 passes write about 27% slower than a plain reply and 3 passes about 40% slower (68 and 56 against 94 tokens a second). A new prompt of 5,000 tokens is read at about 700 and 500 tokens a second against 1,400. Whether the answers get better is not measured.",
}

/** The same in a few words, for a choice in a list before it is made. null: not measured. */
export const SHORT = {
  list: null,
  "list-code": "No gain in speed found",
  auto: "No gain in speed found",
  "copies-drafts": "No gain found with one chat, four not measured",
  "copies-all": "No gain in speed found",
  "copies-prompt": "13% less time for prompts of 150 tokens, no gain found from 400 on",
  performance: "+8% with one chat, +25 to 45% with four",
  "prior-light": "No gain found with one chat, +11% with four",
  "prior-medium": "No gain found with one chat, +26% with four",
  "prior-strong": "No gain found with one chat, +33% with four",
  "runs-1": "Differs more from the full model, speed not sure yet",
  "runs-2": "Very close to the full model, speed not sure yet",
} satisfies Partial<Record<Optimisation, string | null>>
/** What a choice does, behind what it was measured to give. */
export const withShort = (what: keyof typeof SHORT, pack: string | undefined, about: string): string =>
  `${ofPack(pack, runOf(what)) ? SHORT[what] ?? "Speed not measured" : "Speed not measured on this pack"}. ${about}`

/** Whether these figures are of the pack in use; undefined while it is not known. */
export const ofPack = (pack?: string, run = RUN) => !pack || pack === run.pack

/** The line under a setting. */
export function measuredLine(what: Optimisation, pack?: string, lines = MEASURED): string {
  const run = runOf(what)
  if (!ofPack(pack, run)) return `Not measured on this pack (${pack}).`
  const said = lines[what]
  return said ? `Measured ${run.date} on ${run.pack}, release ${run.engine}: ${said}` : "Not measured yet."
}

/** "Experts for each word", each against ten experts in turn with it. In the order of `COUNT_COLUMNS`; null: not measured. */
export const COUNT_COLUMNS = ["Code", "Prose", "4 chats", "word"]
export const COUNT_FIGURES: Record<"ten" | "needed" | "fast" | "faster", (string | null)[]> = {
  ten: ["0%", "0%", "0%", "99%"],
  needed: ["±0%", "±0%", null, "98%"],
  fast: ["+10%", "±0%", "+10%", "96%"],
  faster: ["+25%", "+10%", "+50%", "94%"],
}
export const COUNT_NOTES = [
  `${RUN.date}, ${RUN.pack} on this server, release ${RUN.engine}, everything else off. Speed is tokens a second against ten experts on the same given text, so every row wrote the same words.`,
  "One chat: 3 texts of code, 2 of English prose, 1 that thinks and 2 in another language, each once. The speeds are rounded to 5 points, for a single one is good to no more. Over all texts: Fast about +7%, Faster about +20%, As needed no gain found.",
  "Four chats: 2 rounds with Fast, 3 with Faster (about 40, 40 and 65%). The texts matter more than anything else there.",
  "Same next word: how often the likeliest next word is the full model's, over 8 texts of 200 tokens. The full model agrees with itself in 99%, so more cannot be seen.",
  "KL divergence, the distance from the full model: As needed 0.004, Fast 0.016, Faster 0.054 (about 0.02 in code, 0.11 in prose). A second run of the full model: 0.001.",
  "Faster always counts a word's best expert and the others only if they weigh enough, more where no graphics card holds them. Performance beside it changes nothing.",
  "Prompts are always read with ten experts, and a looped reply uses ten. Max thinking uses its full number while it thinks; the choice counts from the answer on. It also counts in tool calls and JSON.",
]
