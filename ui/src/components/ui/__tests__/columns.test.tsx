import { afterEach, expect, test } from "bun:test"
import { cleanup, render, screen } from "@testing-library/react"

import { Columns } from "../columns"
import { TooltipProvider } from "../tooltip"

afterEach(cleanup)

test("a column is as high as its reading, and one without a reading is no full nor empty claim", () => {
  render(<TooltipProvider><Columns label="Kept" items={[{ key: "a", value: 0.62, says: "62% kept" }, { key: "b", value: 1.4, says: "more than all" }, { key: "c", value: null, says: "not measured" }]} /></TooltipProvider>)
  const bars = [...screen.getByRole("list", { name: "Kept" }).children].map((li) => (li.querySelector("i") as HTMLElement).style.height)
  expect(bars).toEqual(["62%", "100%", "2px"])
  expect(screen.getByText("62% kept")).toBeTruthy()
})
