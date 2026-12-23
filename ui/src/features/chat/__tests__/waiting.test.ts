import { expect, test } from "bun:test"

import { running, waiting } from "../waiting"

const slot = (id: number, started: number, over = {}) => ({ id, started, is_processing: true, state: "prefill", path: "/v1/chat/completions", model: "m", prompt_tokens: 1000, prefill_done: 250, ...over })
const at = (slots: object[], live = {}) => ({ live: { state: "reading", queued: 0, ...live }, slots }) as never

test("only a request that began after the question, with our model, is ours", () => {
  const other = slot(0, 10), before = running(at([other]))
  expect(waiting(at([other]), before, "m").text).toBe("Waiting for the engine")
  expect(waiting(at([other, slot(1, 20)]), before, "m")).toEqual({ text: "Reading the conversation", part: 0.25 })
  expect(waiting(at([slot(1, 20, { model: "n" })]), before, "m").part).toBeNull()
  expect(waiting(at([slot(1, 20), slot(2, 21)]), before, "m").part).toBeNull()   // nobody can tell which
})

test("an engine that sleeps, wakes or is full says so", () => {
  const none = new Set<string>()
  expect(waiting(at([], { state: "asleep" }), none, "m").text).toBe("Waking the engine")
  expect(waiting(at([], { state: "loading", load: { kind: "wake", percent: 42 } }), none, "m")).toEqual({ text: "Waking the engine", part: 0.42 })
  expect(waiting(at([], { queued: 2 }), none, "m").text).toBe("Waiting for a free slot")
  expect(waiting(null, none, "").text).toBe("Waiting for the engine")
})
