import { expect, spyOn, test } from "bun:test"
import { act } from "react"
import { createRoot } from "react-dom/client"
import { PassedRows } from "../Passed"

/** 20 rows in batches of n, every row goes on. */
const batches = (n: number) => Array.from({ length: 20 / n }, (_, b) => {
  const before = Array.from({ length: Math.min(n, 8) }, (_, i) => ({ text: `${b}.${i}` }))
  return { before, of: n, made: n, after: before, from: before.map((_, i) => i), error: null }
})
test("another number of rows at a time leaves no batch of the try before", async () => {
  const said = spyOn(console, "error").mockImplementation(() => undefined)
  const box = document.createElement("div"), root = createRoot(box)
  for (const n of [5, 10, 4, 20]) {
    await act(async () => root.render(<PassedRows label="Before and after" rows={batches(n)} />))
    expect([n, box.querySelectorAll("li").length]).toEqual([n, (20 / n) * (1 + Math.min(n, 8))])
  }
  expect(said.mock.calls.filter((c) => /same key/.test(String(c[0]))).length).toBe(0)
  said.mockRestore()
  await act(async () => root.unmount())
})
