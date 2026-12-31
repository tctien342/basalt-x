import { expect, test } from "bun:test"

import { engineState, slotRate, slotState, type EngineValue } from "../engine"

const at = (live: object) => engineState({ status: "live", frame: { engine: { model: "flash-next" }, live, slots: [], requests: [] } as unknown as EngineValue["frame"] })

test("the engine says that it makes search vectors, and Ready while they rest", () => {
  const indexing = { source: "nextjs", name: "nextjs.org", done: 2136, total: 4823, per_s: 12, waits: null, layers: [16, 48] }
  expect(at({ state: "idle", indexing })).toMatchObject({ word: "Indexing", tone: "index", detail: "nextjs.org, 44%" })
  expect(at({ state: "idle", indexing: { ...indexing, waits: "a request is running" } }).word).toBe("Ready")
  expect(at({ state: "generating", indexing, slots: { active: 1, total: 4 } }).word).toBe("Generating")
})

test("work that stands still is no work, and hides no request that waits", () => {
  const queue = [{ background: "Comparison", paused: "hand" }, { background: "Comparison", paused: "request" }], slots = { active: 0, total: 4, aside: 2 }
  expect(at({ state: "idle", queued: 0, queue, slots })).toMatchObject({ word: "Ready", detail: "flash-next, 2 paused", busy: false })
  expect(at({ state: "generating", queued: 2, queue: [...queue, { background: "Notes" }, {}], slots: { ...slots, active: 4 } }).detail).toBe("4 of 4 slots, 1 waiting, 2 paused")
})

test("a slot that waits for a tool names it and counts the time, not a speed", () => {
  const row = { is_processing: true, state: "decoding", tok_s: 20.6, tool: { name: "python", calls: 1, s: 12.2 } }
  expect([slotState(row).word, slotRate(row)]).toEqual(["Running python", "12 s"])
  expect(slotState({ ...row, tool: { ...row.tool, calls: 3 } }).word).toBe("Running 3 tools")
  expect(slotState({ ...row, tool: { ...row.tool, name: "a_tool_with_a_long_name" } }).word).toBe("Running a tool")
  expect([slotState({ ...row, tool: null }).word, slotRate({ ...row, tool: null })]).toEqual(["Generating", "20.6 tok/s"])
  expect(slotState({ ...row, held: true }).word).toBe("Paused for you")
})
