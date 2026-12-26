import { expect, test } from "bun:test"

import type { Indexing, MetricsLive, SlotRow } from "@/api/types"
import { doneText, indexing, paceText, stillText, waitsFor } from "../indexing"

const now: Indexing = { source: "nextjs", name: "nextjs.org", done: 2136, total: 4823, per_s: 12.04, waits: null, layers: [16, 48] }
const frame = (state: string, x: Indexing | null | undefined, slots: object[] = []) => ({ live: { state, indexing: x } as unknown as MetricsLive, slots: slots as SlotRow[] })

test("a request, a rest and another state of the engine go before it", () => {
  expect(indexing(frame("idle", now))).toBe(now)
  expect(indexing(frame("idle", now, [{ is_processing: true }]))).toBeNull()
  expect(indexing(frame("generating", now))).toBeNull()
  expect(indexing(frame("idle", { ...now, waits: "a request is running" }))).toBeNull()
  expect(indexing(frame("idle", null))).toBeNull()
  expect(indexing(frame("idle", undefined))).toBeNull()         // an older server
})
test("how far, how fast and how long still", () => {
  expect([doneText(now), paceText(12.04), paceText(3.21), paceText(null)]).toEqual(["2,136 of 4,823", "12 a second", "3.2 a second", ""])
  expect([stillText(2687, 12), stillText(100, 12), stillText(90_000, 10), stillText(5, null), stillText(0, 12)]).toEqual(["about 4 min left", "less than a minute left", "about 3 h left", "", ""])
  expect([waitsFor("a request is running"), waitsFor("the cards are in use")]).toEqual(["", "the cards are in use"])
})
