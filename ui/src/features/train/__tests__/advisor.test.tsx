import { afterEach, expect, mock, test } from "bun:test"
import { cleanup, fireEvent, render, screen, waitFor } from "@testing-library/react"
import { TooltipProvider } from "@/components/ui/tooltip"
import { MemoryRouter } from "react-router"

import { api } from "@/api/client"
import { AdvisorButton, changeText } from "../Advisor"

const act = api.train.act
afterEach(() => { cleanup(); api.train.act = act })
const point = (severity: string, change: object | null, more = {}) => ({ severity, about: severity, finding: "f", advice: `do ${severity}`, change, ...more })

test("asks, shows the weightiest first, and takes a proposal over only when told to", async () => {
  const asked: unknown[] = [], apply = mock(async () => {})
  api.train.act = (async (...a: unknown[]) => { asked.push(a); return { verdict: "change", summary: "Small set.", points: [point("could", null, { refused: "at most 64" }), point("must", { epochs: 2 })], questions: ["Which language?"], by: { model: "bolt", at: "nas" }, seconds: 12.4 } }) as typeof act
  render(<TooltipProvider><MemoryRouter><AdvisorButton of="job" id="t-1" name="One" apply={apply} /></MemoryRouter></TooltipProvider>)
  fireEvent.click(screen.getByText("Feedback from the advisor"))
  fireEvent.change(screen.getByLabelText("Your question (optional)"), { target: { value: " enough? " } })
  fireEvent.click(screen.getByText("Ask the advisor"))
  await waitFor(() => screen.getByText("Change something first"))
  expect(asked).toEqual([["t-1", "advise", { question: "enough?" }]])
  expect(screen.getAllByText(/^do /).map((e) => e.textContent)).toEqual(["do must", "do could"])
  expect([screen.getAllByText("Use this").length, apply.mock.calls.length, !!screen.getByText(/at most 64/), !!screen.getByText(/By bolt in 12 s/)]).toEqual([1, 0, true, true])
  fireEvent.click(screen.getByText("Use this"))
  await waitFor(() => screen.getByText("Saved"))
  expect(apply.mock.calls as unknown[]).toEqual([[{ epochs: 2 }]])
})

test("a run that cannot be changed has no button for it; a failure is said", async () => {
  api.train.act = (async () => { throw new Error("no room now") }) as typeof act
  render(<TooltipProvider><MemoryRouter><AdvisorButton of="job" id="t-1" name="One" /></MemoryRouter></TooltipProvider>)
  fireEvent.click(screen.getByText("Feedback from the advisor"))
  fireEvent.click(screen.getByText("Ask the advisor"))
  await waitFor(() => screen.getByText(/no room now/))
  expect(changeText({ targets: ["a", "b"], init_from: null })).toBe("targets = a, b, init_from = none")
})
