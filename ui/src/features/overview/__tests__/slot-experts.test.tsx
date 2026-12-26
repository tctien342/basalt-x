import { expect, test } from "bun:test"
import { render, screen } from "@testing-library/react"

import type { SlotRow } from "@/api/types"
import { createRecall, RECALL_MS } from "@/app/recall"
import { slotKey, threadKey } from "@/lib/slots"
import { expertsText, SlotExperts } from "../slot-experts"

const slot = (experts: SlotRow["experts"], state = "decoding"): SlotRow => ({ is_processing: true, state, experts })

test("a slot with all experts, ten a word, says nothing", () => {
  expect(expertsText(slot(null))).toBeNull()
  expect(expertsText(slot({ kept: 512, of: 512 }))).toBeNull()
  expect(expertsText({ ...slot({ kept: 256, of: 512 }), is_processing: false })).toBeNull()
})
test("a list, Auto before and after it chose, and the two that move", () => {
  expect(expertsText(slot({ name: "Coding", kept: 256, of: 512 }))?.set).toBe("256 of 512")
  const auto = { name: "Auto", auto: true, kept: 192, of: 512 }
  expect([expertsText(slot(auto, "prefill"))?.set, expertsText(slot(auto))?.set]).toEqual(["Reads with all, then chooses", "192 of 512"])
  expect(expertsText(slot({ ...auto, least: 128, most: 512 }))?.how).toContain("between 128 and 512")
  const k = { least: 7, most: 16 }
  expect([expertsText(slot({ kept: 512, of: 512, k }))?.k, expertsText(slot({ kept: 512, of: 512, k: { ...k, mean: 9.44 } }))?.k]).toEqual(["7 to 16", "9.4"])
  expect(expertsText(slot({ kept: 512, of: 512, k }))?.set).toBeNull()
})
test("the card shows both rows", () => {
  render(<SlotExperts color="red" slot={slot({ name: "Auto", auto: true, kept: 192, of: 512, k: { least: 7, most: 16, mean: 9 } })} />)
  expect(screen.getByText("Auto")).toBeTruthy(); expect(screen.getByText("A word")).toBeTruthy()
})
test("adapters are named, also beside the whole model", () => {
  render(<SlotExperts color="red" slot={{ ...slot(null), loras: ["old-letters", "b"] }} />)
  expect(screen.getByText("old-letters")).toBeTruthy(); expect(screen.getByText("+1")).toBeTruthy()
})
test("an adapter never has the colour of its slot, nor of another of the same slot", () => {
  for (let i = 0; i < 6; i++) expect(new Set([slotKey(i), threadKey(i, 0), threadKey(i, 1), threadKey(i, 2)]).size).toBe(4)
})
test("a slot that just went idle keeps what it ran, and lets go of it after a while", () => {
  const recall = createRecall(), busy = { ...slot({ name: "Coding", kept: 256, of: 512 }), loras: ["old-letters"] }, idle: SlotRow = { is_processing: false, state: "idle" }
  expect(recall([busy, idle], 0)).toEqual([busy, idle])
  const [soon, never] = recall([idle, idle], RECALL_MS - 1)
  expect([soon!.last, never!.last]).toEqual([busy, undefined])
  render(<SlotExperts color="red" slot={soon!} />)
  expect(screen.getByText("256 of 512")).toBeTruthy()
  expect(recall([idle], RECALL_MS)[0]!.last).toBeUndefined()
})
