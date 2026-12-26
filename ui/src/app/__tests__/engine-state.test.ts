import { expect, test } from "bun:test"

import { engineState, type EngineValue } from "../engine"

const at = (live: object) => engineState({ status: "live", frame: { engine: { model: "flash-next" }, live, slots: [], requests: [] } as unknown as EngineValue["frame"] })

test("the engine says that it makes search vectors, and Ready while they rest", () => {
  const indexing = { source: "nextjs", name: "nextjs.org", done: 2136, total: 4823, per_s: 12, waits: null, layers: [16, 48] }
  expect(at({ state: "idle", indexing })).toMatchObject({ word: "Indexing", tone: "index", detail: "nextjs.org, 44%" })
  expect(at({ state: "idle", indexing: { ...indexing, waits: "a request is running" } }).word).toBe("Ready")
  expect(at({ state: "generating", indexing, slots: { active: 1, total: 4 } }).word).toBe("Generating")
})
