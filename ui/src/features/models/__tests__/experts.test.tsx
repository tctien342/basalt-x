import { cleanup, fireEvent, render, screen } from "@testing-library/react"
import { afterEach, expect, mock, test } from "bun:test"
import { keepBounds, modeRow, type ExpertModeRow } from "../domain"
import { AdaptiveK, ExpertMode } from "../ExpertMode"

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
  const { rerender } = render(<ExpertMode modes={modes} value="auto-160-384" onChange={() => {}} />)
  expect(screen.getByLabelText("At least").textContent).toContain("160")
  expect(screen.getByLabelText("At most").textContent).toContain("384")
  rerender(<ExpertMode modes={modes} value="code" onChange={() => {}} />)
  expect(screen.queryByLabelText("At least")).toBeNull()
})

test("adaptive K starts at 16 and shows its limit only when on", () => {
  const set = mock()
  const { rerender } = render(<AdaptiveK value={0} onChange={set} />)
  expect(screen.queryByLabelText("At most")).toBeNull()
  fireEvent.click(screen.getByRole("switch"))
  expect(set).toHaveBeenCalledWith(16)
  rerender(<AdaptiveK value={14} onChange={set} />)
  expect(screen.getByLabelText("At most").textContent).toContain("14 experts")
  fireEvent.click(screen.getByRole("switch"))
  expect(set).toHaveBeenLastCalledWith(0)
})
