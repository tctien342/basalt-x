import { expect, test } from "bun:test"

import type { SlotRow } from "@/api/types"
import { createSettler } from "../settle"

const idle = (held = 0) => ({ state: "idle", is_processing: false, started: null, ctx_used: held }) as unknown as SlotRow
const run = (started: number, state: string, native: number | null) => ({ state, is_processing: true, started, native_slot: native, ctx_used: 9 }) as unknown as SlotRow
const words = (rows: SlotRow[]) => rows.map((s) => s.state)

test("a request shows up in its real slot only, not first in the one the server guessed", () => {
  const settle = createSettler()
  settle([idle(70), idle()], 0)
  const guess = settle([run(5, "prefill", null), idle()], 500)
  expect([words(guess), guess[0].ctx_used]).toEqual([["idle", "idle"], 70])
  expect(words(settle([idle(70), run(5, "prefill", 1)], 1000))).toEqual(["idle", "prefill"])
  expect(words(settle([idle(70), run(5, "decoding", 1)], 1500))).toEqual(["idle", "decoding"])
})
test("one that never gets a number is shown after a while, and one already shown stays", () => {
  const settle = createSettler()
  expect(words(settle([run(5, "prefill", null)], 0))).toEqual(["idle"])
  expect(words(settle([run(5, "prefill", null)], 1600))).toEqual(["prefill"])
  expect(words(settle([run(5, "decoding", null)], 2000))).toEqual(["decoding"])
})
test("a new request guessed into a row that was busy leaves the row idle", () => {
  const settle = createSettler()
  settle([run(5, "decoding", 0)], 0)
  const [s] = settle([run(6, "prefill", null)], 700)
  expect([s.state, s.is_processing, s.started]).toEqual(["idle", false, null])
})
