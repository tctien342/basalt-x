import { expect, test } from "bun:test"

import { placesIn, rank } from "../palette"
import { AREAS } from "../routes"

test("a part of a long name finds it; scattered letters do not", () => {
  expect(rank("qwen3.8-flash-next-swift", "swi")).toBeGreaterThan(0)
  expect(rank("Settings", "swi")).toBe(0)
  expect(rank("Overview", "ow")).toBe(0)
})
test("a name that starts with the words comes before one that only holds them, and before a keyword", () => {
  const scores = [rank("Log", "log"), rank("Find it in the log", "log"), rank("Catalog", "log"), rank("Adapters", "models", ["Models"])]
  expect(scores).toEqual([...scores].sort((a, b) => b - a))
  expect(new Set(scores).size).toBe(4)
  expect(rank("Free memory kept vram-reserve", "memory free")).toBeGreaterThan(0)
  expect(rank("Free memory kept vram-reserve", "memory disk")).toBe(0)
})
test("every view is found by its name, and by the one it had before", () => {
  const all = AREAS.flatMap(placesIn), best = (q: string) => all.map((p) => ({ to: p.to, r: rank(p.value, q, p.keywords) })).filter((p) => p.r).sort((a, b) => b.r - a.r)[0]?.to
  for (const v of AREAS.flatMap((a) => a.entries.flatMap((n) => n.views ?? [n]))) expect(best(v.label)).toBe(v.to)
  for (const [old, to] of [["Cache Prune", "/engine/cache"], ["Notes", "/notes"], ["Skills", "/skills"], ["Thinking studio", "/thinking"], ["Template studio", "/templates"], ["Tool runs", "/tools/runs"], ["Shared state of the tools", "/tools/shared"], ["Knowledge", "/notes"], ["Comparison", "/compare"]]) expect([old, best(old)]).toEqual([old, to])
  expect(new Set(all.map((p) => p.value)).size).toBe(all.length)
})
