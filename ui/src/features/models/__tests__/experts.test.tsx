import { cleanup, fireEvent, render, screen } from "@testing-library/react"
import { afterEach, expect, mock, test } from "bun:test"
import { keepBounds, modeRow, type ExpertModeRow } from "../domain"
import { AdaptiveK, ExpertMode, ExpertPrior, LayerRuns, MissedExperts, PromptMode } from "../ExpertMode"

const row = (id: string, name: string): ExpertModeRow => ({ id, name, about: `${name}.`, source: "", kept: 1, of: 2, fewest: 1, most: 2 })
const modes = [row("auto-128-512", "Moving"), row("auto-256", "Auto 256"), row("code", "Code")]

afterEach(cleanup)

test("every pair of bounds is the moving mode's", () => {
  expect(keepBounds("auto-160-384")).toEqual([160, 384])
  expect(keepBounds("auto-256")).toBeNull()
  expect(modeRow(modes, "auto-160-384")?.name).toBe("Moving")
  expect(modeRow(modes, "auto-256")?.name).toBe("Auto 256")
  expect(modeRow(modes, "gone")).toBeUndefined()
})

test("only the moving mode asks for bounds", () => {
  const { rerender } = render(<ExpertMode modes={modes} value="auto-160-384" onChange={() => {}} readsAll={false} onReadsAll={() => {}} />)
  expect(screen.getByLabelText("At least").textContent).toContain("160")
  expect(screen.getByLabelText("At most").textContent).toContain("384")
  rerender(<ExpertMode modes={modes} value="code" onChange={() => {}} readsAll={false} onReadsAll={() => {}} />)
  expect(screen.queryByLabelText("At least")).toBeNull()
})

test("only a fixed list asks what the prompt is read with", () => {
  const set = mock()
  const form = (value: string, on: boolean) => <ExpertMode modes={modes} value={value} onChange={() => {}} readsAll={on} onReadsAll={set} />
  const { rerender } = render(form("code", false))
  const control = () => screen.queryByRole("switch", { name: "Read the prompt with all experts" })
  expect(control()!.getAttribute("aria-checked")).toBe("false")
  fireEvent.click(control()!)
  expect(set).toHaveBeenCalledWith(true)
  rerender(form("code", true))
  expect(control()!.getAttribute("aria-checked")).toBe("true")
  for (const other of ["full", "auto-256", "auto-128-512"]) {
    rerender(form(other, true))
    expect(control()).toBeNull()
  }
})

test("experts for each word: four choices, and a limit only for as needed", () => {
  const set = mock()
  const { rerender } = render(<AdaptiveK value={0} onChange={set} />)
  const radio = (name: RegExp) => screen.getByRole("radio", { name }) as HTMLInputElement
  expect(radio(/^Always ten/).checked).toBe(true)
  expect(screen.queryByLabelText("At most")).toBeNull()
  expect(screen.getByText("(7 to 16)")).toBeTruthy()
  fireEvent.click(radio(/^As needed/))
  fireEvent.click(radio(/^Fast,/))
  fireEvent.click(radio(/^Faster/))
  expect(set.mock.calls).toEqual([[16], ["fast"], ["faster"]])
  rerender(<AdaptiveK value={14} onChange={set} />)
  expect(radio(/^As needed/).checked).toBe(true)
  expect(screen.getByLabelText("At most").textContent).toContain("14 experts")
  expect(screen.getByText("(7 to 14)")).toBeTruthy()
  rerender(<AdaptiveK value="faster" onChange={set} />)
  expect(radio(/^Faster/).checked).toBe(true)
  expect(screen.queryByLabelText("At most")).toBeNull()
  fireEvent.click(radio(/^Always ten/))
  expect(set).toHaveBeenLastCalledWith(0)
})

test("missed experts: three choices, and none on an engine without the copies", () => {
  const set = mock()
  const { rerender } = render(<MissedExperts value="off" there onChange={set} />)
  const control = () => screen.getByLabelText("2-bit copies while writing") as HTMLButtonElement
  fireEvent.click(control())
  expect(screen.getAllByRole("option").map((o) => o.getAttribute("data-option"))).toEqual(["off", "drafts", "all"])
  fireEvent.click(screen.getByRole("option", { name: /Drafted tokens only/ }))
  expect(set).toHaveBeenCalledWith("drafts")
  rerender(<MissedExperts value="off" there={false} onChange={set} />)
  expect(control().disabled).toBe(true)
  expect(screen.getByText(/started without 2-bit copies/)).toBeTruthy()
})

test("reading short prompts: quality or performance, and quality only on an engine without the copies", () => {
  const set = mock()
  const { rerender } = render(<PromptMode performance={false} there onChange={set} />)
  const control = () => screen.getByLabelText("2-bit copies while reading a prompt") as HTMLButtonElement
  fireEvent.click(control())
  expect(screen.getAllByRole("option").map((o) => o.getAttribute("data-option"))).toEqual(["quality", "performance"])
  fireEvent.click(screen.getByRole("option", { name: /performance/ }))
  expect(set).toHaveBeenCalledWith(true)
  rerender(<PromptMode performance={false} there={false} onChange={set} />)
  expect(control().disabled).toBe(true)
  expect(screen.getByText(/started without 2-bit copies/)).toBeTruthy()
})

test("experts on the cards: four strengths", () => {
  const set = mock()
  render(<ExpertPrior value="off" onChange={set} />)
  fireEvent.click(screen.getByLabelText("Prefer experts on the cards"))
  expect(screen.getAllByRole("option").map((o) => o.getAttribute("data-option"))).toEqual(["off", "light", "medium", "strong"])
  fireEvent.click(screen.getByRole("option", { name: /Medium/ }))
  expect(set).toHaveBeenCalledWith("medium")
})

test("the repeated layers: as the model was made, and a number over that is that", () => {
  const { rerender } = render(<LayerRuns value={3} made={3} onChange={() => {}} />)
  const field = () => screen.getByLabelText("Passes of the repeated layers").textContent
  expect(field()).toContain("3, as the model was made")
  rerender(<LayerRuns value={4} made={3} onChange={() => {}} />)
  expect(field()).toContain("3, as the model was made")
  rerender(<LayerRuns value={1} made={3} onChange={() => {}} />)
  expect(field()).toContain("1 pass")
  expect(field()).not.toContain("made")
})
