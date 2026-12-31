/** Made-up past runs for the Benchmark view: `bench=8` so many of them, `bench=old` one from before the settings were kept, `bench=at4` four requests at once, `bench=busy` other work beside one, `bench=mixed` runs that were not measured alike. */
import type { Result } from "../src/features/engine/bench"

const MADE: [model: string, conv: number, prose: number, json: number, read: number, setup: string[]][] = [
  ["flash-next", 86.2, 78, 169, 1060, []],
  ["flash-coder", 104.6, 91.3, 188.4, 1595, ["Adapters plain, swift", "Coding experts", "2-bit copies for all tokens", "Performance mode"]],
  ["flash-writer", 71.8, 69.5, 141.2, 1048, ["Adapter vietnamese-prose", "Quality mode"]],
  ["flash-quick", 121.4, 112.9, 204, 1610, ["Auto 192 to 384 experts", "Faster, 1 to 10 experts a word", "2-bit copies for all tokens"]],
  ["flash-a-very-long-name-for-the-nightly-translations", 88.1, 80.2, 165.3, 1102, ["Adapters plain, translator-of-long-documents-v2", "Adaptive K up to 12"]],
  ["flash-tutor", 83.9, 75.4, 160.8, 1055, ["Adapter patient-tutor", "2-bit copies for drafts"]],
  ["flash-reviewer", 95.7, 84.6, 176.9, 1321, ["Coding experts", "Fast, 2 to 10 experts a word"]],
  ["flash-notes", 66.3, 61.7, 133.5, 987, ["Adapters plain, notes-1, notes-2", "Quality mode"]],
]
export function runs(kind: string): Result[] {
  const n = Number(kind) || (kind === "old" ? 1 : 3), at4 = kind === "at4", now = Date.UTC(2026, 11, 30, 9) / 1000
  return MADE.slice(0, Math.min(n, 8)).map(([model, conv, prose, json, read, setup], i): Result => {
    const row = (tps: number, tokens: number, acc: number, len: number) => ({ tps: at4 ? tps * 1.9 : tps, n: tokens * (at4 ? 4 : 1), est: false, acc: acc - i, len, ...(at4 && { each: tps * 0.5 }) }), other = kind === "mixed" && i
    return {
      id: 20 - i, at: now - i * 3600 - (other ? i * 86_400 : 0), model, base: "flash-next", pack: other ? "Flash-Next-IQ4.basalt" : "Flash-Next-DQ8.basalt", size: other ? 88_400_000_000 : 132_367_747_589, gpu: "2 × RTX 5060 Ti, 16 GB each", cpu: "Intel Xeon E5-2683 v4, 200 GB RAM",
      build: kind === "old" || other ? "v0.8.0 · 157d3e2c16" : "v0.11.0 · 5b057857c3", setup: ["Looped", ...setup], shared: kind === "busy" && i === 1, parallel: at4 || (other && i === 2) ? 4 : 1,
      ...(kind !== "old" && !other && { speedups: ["MTP drafting, up to 8 tokens ahead", "Repeated text drafted from its copy", "Second card computes experts too"] }),
      rows: { conv: row(conv, 1112, 63, 2.5), prose: row(prose, 1200, 50, 2), struct: row(json, 7230, 97, 7.7), prefill: { tps: at4 ? read * 1.2 : read, n: 16_721 * (at4 ? 4 : 1), est: kind === "busy" && i === 2 } },
    }
  })
}
