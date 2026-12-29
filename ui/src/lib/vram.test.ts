import { expect, test } from "bun:test"

import { vramParts } from "./vram"

const names = (g: Parameters<typeof vramParts>[0]) => vramParts(g, "bg-gpu0").map((p) => [p.label, p.value])

test("a card's memory by what fills it", () => {
  expect(names({ mem_used: 100, vram_parts: { experts: 50, kv: 5, model: 20, draft: 6, lora: 2, other: 17 } })).toEqual([["Experts", 50], ["Conversations", 5], ["Model", 20], ["Draft", 6], ["LoRA", 2], ["Buffers", 17]])
  expect(names({ mem_used: 100, vram_parts: { experts: 90, kv: 0, lora: 4, other: 6 } })).toEqual([["Experts", 90], ["LoRA", 4], ["Other", 6]])
  expect(names({ mem_used: 100, vram_parts: null })).toEqual([["Used", 100]])
})
