import { afterEach, expect, test } from "bun:test"
import { cleanup, renderHook } from "@testing-library/react"

import { useCameUp } from "../engine"

afterEach(cleanup)
const after = (...states: (string | null)[]) => {
  const { result, rerender } = renderHook(({ s }) => useCameUp(s), { initialProps: { s: states[0] } })
  return [result.current, ...states.slice(1).map((s) => { rerender({ s }); return result.current })]
}

test("the engine came up only when this page saw it load or wake", () => {
  expect(after("idle", "generating")).toEqual([false, false])
  expect(after("loading", "idle", "generating")).toEqual([false, true, true])
  expect(after("asleep", "loading", "generating")).toEqual([false, false, true])
  expect(after("loading", "unloaded")).toEqual([false, false])
  expect(after("loading", "idle", "asleep")).toEqual([false, true, false])
})
