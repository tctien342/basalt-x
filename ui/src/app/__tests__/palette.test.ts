import { expect, test } from "bun:test"

import { rank } from "../palette"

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
