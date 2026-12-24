import { afterEach, expect, test } from "bun:test"
import { cleanup, render, screen } from "@testing-library/react"
import { MemoryRouter } from "react-router"

import { Modal, Sheet } from "@/components/ui/overlay"
import { TooltipProvider } from "@/components/ui/tooltip"
import { QuickChat } from "../quick"

afterEach(cleanup)
const page = (sheet: boolean, modal = false) => (
  <TooltipProvider><MemoryRouter>
    <QuickChat />
    <Sheet beside open={sheet} onOpenChange={() => {}} title="Prepare the rows">.</Sheet>
    <Modal beside open={modal} onOpenChange={() => {}} title="Add source">.</Modal>
  </MemoryRouter></TooltipProvider>
)
const home = () => screen.getByRole("button", { name: /Open chat/ }).closest("[role=dialog]")?.querySelector("h2")?.textContent ?? "the page"

// It used to stand at a fixed place and lay over the side bar, or over the dialog where that fills the window.
test("the chat's button sits in the head of the dialog that leaves the chat usable, the last opened one", () => {
  const { rerender } = render(page(false))
  const seen = [home()]
  for (const now of [page(true), page(true, true), page(true), page(false)]) { rerender(now); seen.push(home()) }
  expect(seen).toEqual(["the page", "Prepare the rows", "Add source", "Prepare the rows", "the page"])
})
